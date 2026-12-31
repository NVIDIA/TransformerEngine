/*************************************************************************
 * Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * See LICENSE for license information.
 ************************************************************************/

/*! \file ep_backend.cpp
 *  \brief EPBackend implementation. See ep_backend.h for the op flow.
 */

#include "ep_backend.h"

#include <nccl_ep.h>
#include <strings.h>

#include <algorithm>
#include <climits>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "../common.h"
#include "../util/cuda_runtime.h"
#include "../util/logging.h"
#include "../util/system.h"
#include "ep_gemm_config.h"
#include "nccl_ep_provider.h"

namespace transformer_engine {
namespace ep {

namespace {

ncclDataType_t te_dtype_to_nccl_dtype(NVTEDType dtype) {
  switch (dtype) {
    case kNVTEFloat32:
      return ncclFloat32;
    case kNVTEFloat16:
      return ncclFloat16;
    case kNVTEBFloat16:
      return ncclBfloat16;
    case kNVTEInt32:
      return ncclInt32;
    case kNVTEInt64:
      return ncclInt64;
    case kNVTEByte:
      return ncclUint8;
    case kNVTEFloat8E4M3:
      return ncclFloat8e4m3;
    case kNVTEFloat8E5M2:
      return ncclFloat8e5m2;
    case kNVTEFloat8E8M0:
      return ncclUint8;
    default:
      NVTE_ERROR("Unsupported NVTEDType for NCCL dtype conversion: ", static_cast<int>(dtype));
  }
  return ncclFloat32;  // unreachable
}

// Reject a payload tensor whose element size exceeds the group's max_token_dtype, since the NCCL
// EP staging buffers are sized for it.
void check_token_width(const NVTETensor t, const char* name, NVTEDType max_token_dtype) {
  const NVTEDType dtype = nvte_tensor_type(t);
  NVTE_CHECK(
      typeToSize(static_cast<DType>(dtype)) <= typeToSize(static_cast<DType>(max_token_dtype)),
      name, " dtype (", static_cast<int>(dtype), ") wider than group max_token_dtype (",
      static_cast<int>(max_token_dtype), ")");
}

// Which part of a TE tensor an NCCL descriptor points at: the data payload, or
// (for block-scaled tensors) the rowwise scale-inverse that rides alongside it.
enum class DescSource { kData, kScaleInv };

// Build an NCCL descriptor for a TE tensor's data (kData) or its rowwise
// scale-inverse (kScaleInv). shape_out is caller-owned; desc.sizes aliases
// shape_out.data and must outlive the NCCL EP call. Uses the matching window
// field (win.window / win.scale_window) when set, else the raw pointer.
inline ncclEpTensor_t make_nccl_ep_tensor(const NVTETensor t, NVTEShape& shape_out,
                                          const NVTECommWindow& win = {},
                                          DescSource source = DescSource::kData) {
  ncclEpTensor_t desc = NCCL_EP_TENSOR_INIT;
  void* raw_ptr = nullptr;
  ncclWindow_t win_hdl = nullptr;
  uint64_t win_offset = 0;
  if (source == DescSource::kData) {
    shape_out = nvte_tensor_shape(t);
    desc.datatype = te_dtype_to_nccl_dtype(nvte_tensor_type(t));
    raw_ptr = nvte_tensor_data(t);
    win_hdl = win.window;
    win_offset = win.offset;
  } else {
    const SimpleTensor& si = convertNVTETensorCheck(t)->scale_inv;
    shape_out = nvte_make_shape(si.shape.data(), si.shape.size());
    desc.datatype = te_dtype_to_nccl_dtype(static_cast<NVTEDType>(si.dtype));
    raw_ptr = si.dptr;
    win_hdl = win.scale_window;
    win_offset = win.scale_offset;
  }
  desc.ndim = shape_out.ndim;
  desc.sizes = shape_out.data;
  if (win_hdl != nullptr) {
    desc.win_hdl = win_hdl;
    desc.win_offset = win_offset;
  } else {
    desc.data = raw_ptr;
    NVTE_CHECK(desc.data != nullptr || nvte_tensor_numel(t) == 0,
               "non-empty tensor data must not be null");
  }
  return desc;
}

// A runtime older than NCCL EP 0.3.1 ignores the signal and never raises the flags, so the
// overlapped GEMM would wait forever. Reject a signaled op on such a runtime up front.
void require_signal_capable(const char* call) {
  constexpr int kMinSignalVersion = 301;  // NCCL EP 0.3.1
  const int version = nccl_ep::runtime_version();
  NVTE_CHECK(version >= kMinSignalVersion, "The loaded NCCL EP runtime ", version / 10000, ".",
             (version / 100) % 100, ".", version % 100,
             " does not support the overlap completion signal required by the ", call,
             "; it needs NCCL EP >= 0.3.1. Use a compatible runtime or disable the overlap.");
}

// attach() returns the NCCL EP signal to wire into a call, or nullptr when no signal is given.
struct SignalDesc {
  NVTEShape shape;
  ncclEpTensor_t desc = NCCL_EP_TENSOR_INIT;
  ncclEpSignal_t sig = NCCL_EP_SIGNAL_INIT;

  // Tiles are `granularity` rows (dispatch) or hidden columns (combine).
  ncclEpSignal_t* attach(const EpSignal* signal, bool row_tiles, const char* call) {
    if (signal == nullptr) {
      return nullptr;
    }
    require_signal_capable(call);
    NVTE_CHECK(
        nvte_tensor_type(signal->ready) == kNVTEInt32 && nvte_tensor_shape(signal->ready).ndim == 1,
        call, " signal must be a 1D int32 tensor");
    NVTE_CHECK(signal->granularity > 0, call, " signal granularity must be positive");
    desc = make_nccl_ep_tensor(signal->ready, shape);
    const int tile = static_cast<int>(signal->granularity);
    sig.tile_rows = row_tiles ? tile : NCCL_EP_SIGNAL_TILE_FULL;
    sig.tile_cols = row_tiles ? NCCL_EP_SIGNAL_TILE_FULL : tile;
    sig.signal = &desc;
    return &sig;
  }
};

// NCCL EP returns ncclInvalidUsage for a signaled call on a group of more than one LSA team.
void check_signaled_call(ncclResult_t status, bool signaled, const char* call) {
  NVTE_CHECK(!signaled || status != ncclInvalidUsage, "NCCL EP rejected the signaled ", call,
             " (invalid usage): the overlapped EP ops need the EP group within one NVLink domain "
             "(one LSA team); NCCL EP prints the cause to stderr");
  NVTE_CHECK_NCCL(status);
}

int current_device() {
  int device = 0;
  NVTE_CHECK_CUDA(cudaGetDevice(&device));
  return device;
}

inline void* handle_mem_ptr(NVTETensor handle_mem) {
  NVTE_CHECK(handle_mem != nullptr, "handle_mem must not be null");
  NVTE_CHECK(nvte_tensor_type(handle_mem) == kNVTEByte, "handle_mem must have byte dtype");
  void* p = nvte_tensor_data(handle_mem);
  NVTE_CHECK(p != nullptr, "handle_mem tensor data must not be null");
  return p;
}

// Destroys the handle on scope exit.
class ScopedHandle {
 public:
  explicit ScopedHandle(ncclEpHandle_t handle) : handle_(handle) {}
  ~ScopedHandle() {
    if (handle_ != nullptr) nccl_ep::handle_destroy(handle_);
  }
  ScopedHandle(const ScopedHandle&) = delete;
  ScopedHandle& operator=(const ScopedHandle&) = delete;
  ncclEpHandle_t get() const { return handle_; }

 private:
  ncclEpHandle_t handle_;
};

}  // namespace

// ---------------------------------------------------------------------------
// Per-device instances + bootstrap
// ---------------------------------------------------------------------------

std::mutex EPBackend::devices_mutex_;
std::unordered_map<int, std::unique_ptr<EPBackend>> EPBackend::devices_;

EPBackend& EPBackend::instance(int device) {
  std::lock_guard<std::mutex> lock(devices_mutex_);
  auto it = devices_.find(device);
  if (it == devices_.end()) {
    it = devices_.emplace(device, std::unique_ptr<EPBackend>(new EPBackend())).first;
  }
  return *it->second;
}

EPBackend& EPBackend::get() {
  const int device = current_device();
  EPBackend& inst = instance(device);
  NVTE_CHECK(inst.initialized_, "EPBackend not initialized on device ", device,
             ". Call nvte_ep_initialize() first.");
  return inst;
}

void EPBackend::validate_config(const NVTEEpGroupConfig& config) {
  NVTE_CHECK(config.ep_size > 0, "ep_size must be positive, got ", config.ep_size);
  NVTE_CHECK(config.num_experts > 0, "num_experts must be positive, got ", config.num_experts);
  NVTE_CHECK(config.max_tokens_per_rank > 0, "max_tokens_per_rank must be positive, got ",
             config.max_tokens_per_rank);
  // 0 selects eager mode (NCCL_EP_AUTO); any explicit budget must be positive.
  NVTE_CHECK(config.max_recv_tokens_per_rank >= 0,
             "max_recv_tokens_per_rank must be non-negative, got ",
             config.max_recv_tokens_per_rank);
  NVTE_CHECK(!(config.zero_copy && config.max_recv_tokens_per_rank == 0),
             "zero-copy and eager (max_recv_tokens_per_rank = 0) modes are mutually exclusive");
  NVTE_CHECK(!(config.drop_on_overflow && config.max_recv_tokens_per_rank == 0),
             "drop_on_overflow (overflow drop) is not supported in eager mode "
             "(max_recv_tokens_per_rank = 0)");
  NVTE_CHECK(config.hidden_dim > 0, "hidden_dim must be positive, got ", config.hidden_dim);
  NVTE_CHECK(config.max_token_dtype >= 0 && config.max_token_dtype < kNVTENumTypes,
             "max_token_dtype out of range, got ", static_cast<int>(config.max_token_dtype));
  const size_t elem_bytes = typeToSize(static_cast<DType>(config.max_token_dtype));
  const size_t row_bytes = static_cast<size_t>(config.hidden_dim) * elem_bytes;
  NVTE_CHECK(row_bytes >= 16,
             "hidden_dim * sizeof(max_token_dtype) must be >= 16 (NCCL EP 16B row alignment); "
             "got hidden_dim=",
             config.hidden_dim, ", element_bytes=", elem_bytes);
  // NCCL EP packs row size into ncclEpGroupConfig::max_token_bytes (unsigned int).
  NVTE_CHECK(row_bytes <= static_cast<size_t>(UINT_MAX),
             "hidden_dim * sizeof(max_token_dtype) exceeds 4 GiB; got ", row_bytes, " bytes");
  NVTE_CHECK(config.num_experts % config.ep_size == 0, "num_experts (", config.num_experts,
             ") must be divisible by ep_size (", config.ep_size, ")");
  for (const int num_sms :
       {config.dispatch_fwd_num_sms, config.combine_fwd_num_sms, config.dispatch_bwd_num_sms,
        config.combine_bwd_num_sms, config.shuffle_num_sms, config.preprocess_num_sms}) {
    NVTE_CHECK(num_sms >= 0, "EP num_sms must be >= 0 (0 = auto), got ", num_sms);
  }
  NVTE_CHECK(config.num_topk >= 0, "num_topk must be >= 0 (0 = unset), got ", config.num_topk);

  const int sm = cuda::sm_arch();
  NVTE_CHECK(sm >= 90, "NCCL EP requires SM_90+ (Hopper or later), but current device is SM_", sm);
}

void EPBackend::initialize(ncclComm_t ep_comm, NVTEEpGroupConfig config) {
  const int device = current_device();
  EPBackend& inst = instance(device);
  std::lock_guard<std::mutex> lock(inst.mutex_);
  NVTE_CHECK(!inst.initialized_, "EP already initialized on device ", device,
             ". Call initialize only once per device per process.");
  NVTE_CHECK(ep_comm != nullptr, "ep_comm must not be null");

  // Runtime gate: NCCL >= 2.30.4 (matches the submodule pin).
  constexpr int kMinNcclVersion = 23004;
  int nccl_version = 0;
  NVTE_CHECK_NCCL(ncclGetVersion(&nccl_version));
  NVTE_CHECK(nccl_version >= kMinNcclVersion, "NCCL EP requires NCCL >= 2.30.4, found ",
             nccl_version / 10000, ".", (nccl_version / 100) % 100, ".", nccl_version % 100,
             " at runtime.");

  // Load libnccl_ep only after the runtime NCCL version has been validated.
  nccl_ep::initialize();

  validate_config(config);

  int comm_size = 0;
  NVTE_CHECK_NCCL(ncclCommCount(ep_comm, &comm_size));
  NVTE_CHECK(comm_size == config.ep_size, "ep_comm size (", comm_size, ") must equal ep_size (",
             config.ep_size, "). Pass the EP sub-communicator, not the world comm.");

  inst.init(ep_comm, config);
}

void EPBackend::shutdown() {
  // Release the device map lock before NCCL/CUDA teardown.
  std::vector<std::pair<int, EPBackend*>> entries;
  {
    std::lock_guard<std::mutex> lock(devices_mutex_);
    entries.reserve(devices_.size());
    for (auto& kv : devices_) entries.emplace_back(kv.first, kv.second.get());
  }
  if (entries.empty()) return;
  // Tear down local peers concurrently without changing the caller's current device.
  std::vector<std::thread> workers;
  std::vector<std::exception_ptr> errors(entries.size());
  workers.reserve(entries.size());
  for (size_t i = 0; i < entries.size(); ++i) {
    const int device = entries[i].first;
    EPBackend* inst = entries[i].second;
    workers.emplace_back([device, inst, &errors, i]() {
      try {
        NVTE_CHECK_CUDA(cudaSetDevice(device));
        std::lock_guard<std::mutex> lock(inst->mutex_);
        inst->shutdown_locked();
      } catch (...) {
        errors[i] = std::current_exception();
      }
    });
  }
  for (auto& t : workers) t.join();
  for (auto& e : errors) {
    if (e) std::rethrow_exception(e);
  }
}

void EPBackend::shutdown_locked() {
  if (!initialized_) return;
  // ncclEpGroupDestroy reads from ep_comm_; destroy group while comm is still alive.
  if (ep_group_ != nullptr) {
    nccl_ep::group_destroy(ep_group_);
    ep_group_ = nullptr;
  }
  ep_comm_ = nullptr;  // borrowed; caller destroys
  initialized_ = false;
}

void EPBackend::check_top_k(int top_k) const {
  NVTE_CHECK(group_config_.num_topk == 0 || top_k <= group_config_.num_topk, "layer top_k (", top_k,
             ") exceeds the group's num_topk (", group_config_.num_topk, ")");
}

ncclEpHandle_t EPBackend::open_handle(void* handle_mem, size_t handle_mem_size, int num_topk,
                                      size_t dispatch_output_per_expert_alignment) {
  check_top_k(num_topk);
  size_t hm_sizes[1] = {handle_mem_size};
  ncclEpTensor_t routing_desc = NCCL_EP_TENSOR_INIT;
  routing_desc.ndim = 1;
  routing_desc.datatype = ncclUint8;
  routing_desc.data = handle_mem;
  routing_desc.sizes = hm_sizes;
  ncclEpHandleConfig_t hcfg = NCCL_EP_HANDLE_CONFIG_INIT;
  hcfg.dispatch_output_per_expert_alignment = dispatch_output_per_expert_alignment;
  size_t required = 0;
  NVTE_CHECK_NCCL(
      nccl_ep::handle_mem_size(ep_group_, NCCL_EP_LAYOUT_EXPERT_MAJOR, &hcfg, &required, num_topk));
  NVTE_CHECK(handle_mem_size >= required, "handle_mem buffer is too small: ", handle_mem_size,
             " bytes, requires ", required);
  ncclEpHandle_t handle;
  NVTE_CHECK_NCCL(nccl_ep::init_handle(&handle, ep_group_, NCCL_EP_LAYOUT_EXPERT_MAJOR, &hcfg,
                                       num_topk, &routing_desc));
  return handle;
}

ncclEpHandle_t EPBackend::import_handle_locked(void* handle_mem, size_t handle_mem_size,
                                               int num_tokens, NVTEEpLayerConfig layer_cfg) {
  check_top_k(layer_cfg.top_k);
  size_t hm_sizes[1] = {handle_mem_size};
  ncclEpTensor_t routing_desc = NCCL_EP_TENSOR_INIT;
  routing_desc.ndim = 1;
  routing_desc.datatype = ncclUint8;
  routing_desc.data = handle_mem;
  routing_desc.sizes = hm_sizes;
  ncclEpHandleConfig_t hcfg = NCCL_EP_HANDLE_CONFIG_INIT;
  hcfg.dispatch_output_per_expert_alignment = layer_cfg.dispatch_output_per_expert_alignment;
  ncclEpHandleState_t state = NCCL_EP_HANDLE_STATE_INIT;
  state.num_tokens = num_tokens;
  state.num_topk = layer_cfg.top_k;
  state.topk_idx_datatype = te_dtype_to_nccl_dtype(layer_cfg.topk_idx_dtype);
  ncclEpHandle_t handle;
  NVTE_CHECK_NCCL(nccl_ep::import_handle(&handle, ep_group_, NCCL_EP_LAYOUT_EXPERT_MAJOR, &hcfg,
                                         &state, &routing_desc));
  return handle;
}

// ---------------------------------------------------------------------------
// Lifecycle
// ---------------------------------------------------------------------------

// Static-dtor teardown: skip NCCL calls (CUDA context / borrowed ep_comm_ may
// already be gone) and release in-memory state only.
EPBackend::~EPBackend() {
  std::lock_guard<std::mutex> lock(mutex_);
  if (!initialized_) return;
  ep_group_ = nullptr;
  ep_comm_ = nullptr;
  initialized_ = false;
}

void EPBackend::init(ncclComm_t ep_comm, NVTEEpGroupConfig group_config) {
  NVTE_CHECK(!initialized_, "EPBackend already initialized");

  group_config_ = group_config;

  ncclEpGroupConfig_t cfg = NCCL_EP_GROUP_CONFIG_INIT;
  cfg.algorithm = NCCL_EP_ALGO_HIGH_THROUGHPUT;
  cfg.num_experts = static_cast<unsigned int>(group_config.num_experts);
  cfg.max_dispatch_tokens_per_rank = static_cast<unsigned int>(group_config.max_tokens_per_rank);
  const size_t elem_bytes = typeToSize(static_cast<DType>(group_config.max_token_dtype));
  cfg.max_token_bytes = static_cast<unsigned int>(group_config.hidden_dim * elem_bytes);
  cfg.rdma_buffer_size = NCCL_EP_AUTO;
  cfg.num_qp_per_rank = NCCL_EP_AUTO;
  cfg.num_channels = NCCL_EP_AUTO;
  // SM budgets; 0 is left to NCCL EP, which also resolves an unset backward budget to the forward
  // one. The overlapped GEMMs read the resolved per-direction counts from group_config(), so
  // resolve the backward-from-forward inheritance into group_config_ here as well.
  const int device_sms = cuda::sm_count();
  for (const int num_sms : {group_config.dispatch_fwd_num_sms, group_config.combine_fwd_num_sms,
                            group_config.dispatch_bwd_num_sms, group_config.combine_bwd_num_sms,
                            group_config.shuffle_num_sms, group_config.preprocess_num_sms}) {
    NVTE_CHECK(num_sms >= 0 && num_sms <= device_sms, "EP num_sms must be in [0, ", device_sms,
               "], the device SM count, got ", num_sms);
  }
  NVTE_CHECK(group_config.reserved_sms >= 0 && group_config.reserved_sms < device_sms,
             "reserved_sms must be in [0, ", device_sms, "), got ", group_config.reserved_sms);
  // The overlapped GEMM grids assume the device runs all its SMs as kClusterSize-SM clusters.
  if (group_config.overlap != 0) {
    const int clusters = cuda::max_active_clusters(static_cast<int>(kClusterSize));
    NVTE_CHECK(clusters == device_sms / static_cast<int>(kClusterSize), "the device runs ",
               clusters, " clusters of ", kClusterSize, " SMs at once, expected ",
               device_sms / static_cast<int>(kClusterSize));
  }
  unfused_sync_ = transformer_engine::getenv<bool>("NCCL_EP_HT_UNFUSED_SYNC");
  const auto inherit = [](int num_sms, int fallback) { return num_sms > 0 ? num_sms : fallback; };
  group_config_.dispatch_bwd_num_sms =
      inherit(group_config.dispatch_bwd_num_sms, group_config.dispatch_fwd_num_sms);
  group_config_.combine_bwd_num_sms =
      inherit(group_config.combine_bwd_num_sms, group_config.combine_fwd_num_sms);
  // reserved_sms caps the concurrent fused-EP SMs so the reserve stays free for other streams; the
  // GEMM grids size from the cap. The combine reduce runs on shuffle_num_sms + 1 CTAs (the reduce
  // plus its wait block) beside the GEMM, so the combine-side GEMM subtracts that.
  ep_sm_count_ = device_sms - group_config.reserved_sms;
  combine_reserve_sms_ = 0;
  if (group_config.reserved_sms > 0) {
    const int cap = ep_sm_count_;
    const int max_dispatch_sms =
        std::max(group_config.dispatch_fwd_num_sms, group_config_.dispatch_bwd_num_sms);
    NVTE_CHECK(cap - max_dispatch_sms >= static_cast<int>(kClusterSize),
               "reserved_sms=", group_config.reserved_sms, " leaves a cap of ", cap,
               " SMs, too few beside the ", max_dispatch_sms,
               "-SM dispatch budget for a two-SM GEMM cluster");
    const int max_combine_sms =
        std::max(group_config.combine_fwd_num_sms, group_config_.combine_bwd_num_sms);
    // S <= cap - P_c - 3: one reduce wait-block CTA plus one 2-SM cluster beside the combine.
    const int shuffle_headroom = cap - max_combine_sms - 1 - static_cast<int>(kClusterSize);
    NVTE_CHECK(shuffle_headroom >= 1, "reserved_sms=", group_config.reserved_sms,
               " leaves a cap of ", cap, " SMs, too few beside the ", max_combine_sms,
               "-SM combine budget for the combine reduce and a two-SM GEMM cluster");
    constexpr int kDefaultReserveShuffleSms = 32;
    const int shuffle = group_config.shuffle_num_sms > 0
                            ? group_config.shuffle_num_sms
                            : std::min(kDefaultReserveShuffleSms, shuffle_headroom);
    // Default the reduce / preprocess budgets to cap-aware values when unset; set_sm_env below
    // passes them to NCCL EP. A user value is kept and only warned about when it overruns the cap.
    if (group_config.shuffle_num_sms == 0) group_config_.shuffle_num_sms = shuffle;
    if (group_config.preprocess_num_sms == 0) group_config_.preprocess_num_sms = cap;
    if (group_config.shuffle_num_sms > 0 && shuffle > shuffle_headroom) {
      NVTE_WARN(
          "shuffle_num_sms=", shuffle, " exceeds the reserve-safe bound ", shuffle_headroom,
          " (cap ", cap, " minus the ", max_combine_sms,
          "-SM combine budget and a two-SM GEMM cluster); the reserve may not hold during the "
          "combine, and a value above ",
          cap - max_combine_sms - 1,
          " risks a gated-peer hang (the spinning reduce and push can hold reserved SMs).");
    }
    combine_reserve_sms_ = shuffle + 1;
  }
  const auto to_nccl_ep = [](int num_sms) {
    return num_sms > 0 ? static_cast<unsigned int>(num_sms) : NCCL_EP_AUTO;
  };
  cfg.max_num_sms = NCCL_EP_AUTO;
  cfg.dispatch_num_sms = to_nccl_ep(group_config.dispatch_fwd_num_sms);
  cfg.combine_num_sms = to_nccl_ep(group_config.combine_fwd_num_sms);
  cfg.dispatch_bwd_num_sms = to_nccl_ep(group_config_.dispatch_bwd_num_sms);
  cfg.combine_bwd_num_sms = to_nccl_ep(group_config_.combine_bwd_num_sms);
  // 0 = NCCL_EP_AUTO, which enables eager mode (recv buffers sized per routing).
  cfg.max_recv_tokens_per_rank = static_cast<unsigned int>(group_config.max_recv_tokens_per_rank);
  cfg.zero_copy = group_config.zero_copy ? NCCL_EP_ZERO_COPY_ON : NCCL_EP_ZERO_COPY_OFF;
  // Top-k bound; NCCL EP sizes internal buffers from it in eager mode.
  cfg.num_topk = static_cast<unsigned int>(group_config.num_topk);
  cfg.overflow_policy =
      group_config.drop_on_overflow ? NCCL_EP_OVERFLOW_DROP : NCCL_EP_OVERFLOW_AUTO;

  // The local shuffle/preprocess SM budgets are process-wide NCCL EP env vars; an unset (0)
  // budget leaves them to NCCL EP. Set before NCCL EP group creation on every init. A value
  // applied here is cleared when a later init leaves the budget unset; a user-set value is kept.
  static std::mutex sm_env_mutex;
  static std::string shuffle_sms_applied, preprocess_sms_applied;
  {
    std::lock_guard<std::mutex> lock(sm_env_mutex);
    auto set_sm_env = [](const char* name, int value, std::string& applied) {
      if (value > 0) {
        applied = std::to_string(value);
        transformer_engine::setenv(name, applied);
        return;
      }
      if (!applied.empty() && transformer_engine::getenv(name) == applied) {
        transformer_engine::unsetenv(name);
      }
      applied.clear();
    };
    set_sm_env("NCCL_EP_SHUFFLE_SMS", group_config_.shuffle_num_sms, shuffle_sms_applied);
    set_sm_env("NCCL_EP_PREPROCESS_NUM_SMS", group_config_.preprocess_num_sms,
               preprocess_sms_applied);
  }

  // NCCL EP reads NCCL_EP_DETERMINISTIC at group creation. A user-set value wins; otherwise apply
  // the bootstrap setting. The value last applied here is replaced on re-bootstrap; any other
  // value in the environment is the user's and is kept.
  static std::mutex deterministic_env_mutex;
  static std::string deterministic_env_applied;
  {
    std::lock_guard<std::mutex> lock(deterministic_env_mutex);
    const char* current = std::getenv("NCCL_EP_DETERMINISTIC");
    if (current == nullptr || deterministic_env_applied == current) {
      deterministic_env_applied = group_config.deterministic ? "1" : "0";
      transformer_engine::setenv("NCCL_EP_DETERMINISTIC", deterministic_env_applied);
    }
  }

  // NCCL EP reads its SM-count variables once, at group creation.
  sm_count_env_ = nullptr;
  for (const char* name : {"NCCL_EP_COMM_SMS", "NCCL_EP_DISPATCH_SMS", "NCCL_EP_COMBINE_SMS",
                           "NCCL_EP_DISPATCH_BWD_SMS", "NCCL_EP_COMBINE_BWD_SMS"}) {
    if (std::getenv(name) != nullptr) {
      sm_count_env_ = name;
      break;
    }
  }

  // Overlapped ops need the scan exchange for a fixed token order when deterministic; otherwise
  // NCCL EP chooses.
  // TODO(Phuong): drop once NCCL EP signaled dispatch supports deterministic row ordering.
  const bool force_scan = group_config.deterministic != 0 && group_config.overlap != 0;
  if (force_scan) {
    cfg.meta_exchange_policy = NCCL_EP_META_EXCHANGE_FORCE_SCAN;
  }
  const char* scan = std::getenv("NCCL_EP_HT_AG_SCAN_MODE");
  scan_metadata_ = force_scan ||
                   (scan != nullptr && (strcasecmp(scan, "1") == 0 || strcasecmp(scan, "on") == 0 ||
                                        strcasecmp(scan, "true") == 0));

  NVTE_CHECK_NCCL(nccl_ep::create_group(&ep_group_, ep_comm, &cfg));

  ep_comm_ = ep_comm;

  initialized_ = true;
}

// ---------------------------------------------------------------------------
// Per-step operations
// ---------------------------------------------------------------------------

size_t EPBackend::handle_mem_size(NVTEEpLayerConfig layer_cfg) {
  NVTE_CHECK(layer_cfg.top_k > 0, "top_k must be > 0, got ", layer_cfg.top_k);
  std::vector<EPBackend*> targets;
  {
    std::lock_guard<std::mutex> lock(devices_mutex_);
    for (auto& kv : devices_) {
      targets.push_back(kv.second.get());
    }
  }
  ncclEpHandleConfig_t hcfg = NCCL_EP_HANDLE_CONFIG_INIT;
  hcfg.dispatch_output_per_expert_alignment = layer_cfg.dispatch_output_per_expert_alignment;
  size_t max_size = 0;
  bool initialized = false;
  for (EPBackend* target : targets) {
    // Keep the group alive while querying its required buffer size.
    std::lock_guard<std::mutex> lock(target->mutex_);
    if (!target->initialized_) continue;
    size_t hm_size = 0;
    NVTE_CHECK_NCCL(nccl_ep::handle_mem_size(target->ep_group_, NCCL_EP_LAYOUT_EXPERT_MAJOR, &hcfg,
                                             &hm_size, layer_cfg.top_k));
    max_size = std::max(max_size, hm_size);
    initialized = true;
  }
  NVTE_CHECK(initialized, "EPBackend not initialized on any device");
  return max_size;
}

void EPBackend::prepare(NVTETensor handle_mem, const NVTETensor topk_idx,
                        NVTETensor recv_tokens_per_expert, NVTETensor total_recv_tokens_per_rank,
                        NVTETensor expert_offsets, NVTEEpLayerConfig layer_cfg,
                        cudaStream_t stream) {
  void* hm_ptr = handle_mem_ptr(handle_mem);
  NVTE_CHECK(layer_cfg.top_k > 0, "top_k must be > 0, got ", layer_cfg.top_k);
  NVTE_CHECK(nvte_tensor_shape(topk_idx).ndim == 2, "topk_idx must be 2D [T, top_k]");

  NVTEShape topk_idx_shape;
  ncclEpTensor_t nccl_topk_idx = make_nccl_ep_tensor(topk_idx, topk_idx_shape);

  // ncclEpUpdateHandle writes per-expert counts via expert_counters and, when
  // provided, the scalar padded recv-slot total via recv_total_counter and the
  // per-expert start rows via expert_offsets.
  NVTEShape recv_tokens_per_expert_shape;
  ncclEpTensor_t recv_tokens_per_expert_desc;
  if (recv_tokens_per_expert != nullptr) {
    recv_tokens_per_expert_desc =
        make_nccl_ep_tensor(recv_tokens_per_expert, recv_tokens_per_expert_shape);
  }
  NVTEShape total_recv_shape;
  ncclEpTensor_t total_recv_desc;
  if (total_recv_tokens_per_rank != nullptr) {
    total_recv_desc = make_nccl_ep_tensor(total_recv_tokens_per_rank, total_recv_shape);
  }
  NVTEShape expert_offsets_shape;
  ncclEpTensor_t expert_offsets_desc;
  if (expert_offsets != nullptr) {
    expert_offsets_desc = make_nccl_ep_tensor(expert_offsets, expert_offsets_shape);
  }
  ncclEpLayoutInfo_t layout_info = NCCL_EP_LAYOUT_INFO_INIT;
  layout_info.expert_counters =
      (recv_tokens_per_expert != nullptr) ? &recv_tokens_per_expert_desc : nullptr;
  layout_info.recv_total_counter =
      (total_recv_tokens_per_rank != nullptr) ? &total_recv_desc : nullptr;
  layout_info.expert_offsets = (expert_offsets != nullptr) ? &expert_offsets_desc : nullptr;

  std::lock_guard<std::mutex> lock(mutex_);
  NVTE_CHECK(initialized_, "EPBackend not initialized");
  // Later per-step ops rebind handle_mem via ncclEpImportHandle.
  ScopedHandle guard(open_handle(hm_ptr, nvte_tensor_size_bytes(handle_mem), layer_cfg.top_k,
                                 layer_cfg.dispatch_output_per_expert_alignment));
  NVTE_CHECK_NCCL(nccl_ep::update_handle(guard.get(), &nccl_topk_idx, &layout_info, stream));
}

void EPBackend::issue_dispatch_locked(
    ncclEpHandle_t handle, const NVTETensor topk_idx, const NVTETensor tokens,
    const NVTECommWindow& tokens_win, const NVTETensor topk_weights,
    const NVTECommWindow& topk_weights_win, NVTETensor recv_tokens,
    const NVTECommWindow& recv_tokens_win, NVTETensor recv_topk_weights,
    const NVTECommWindow& recv_topk_weights_win, NVTETensor recv_tokens_per_expert,
    NVTETensor total_recv_tokens_per_rank, NVTETensor expert_token_offsets,
    const EpSignal* dispatch_signal, cudaStream_t stream) {
  NVTE_CHECK(nvte_tensor_shape(tokens).ndim == 2, "tokens must be 2D [T, hidden_dim]");
  NVTE_CHECK(nvte_tensor_shape(recv_tokens).ndim == 2,
             "recv_tokens must be 2D [recv_T, hidden_dim]");

  NVTEDType tok_dtype = nvte_tensor_type(tokens);
  NVTE_CHECK(typeToSize(static_cast<DType>(tok_dtype)) <=
                 typeToSize(static_cast<DType>(group_config_.max_token_dtype)),
             "tokens dtype (", static_cast<int>(tok_dtype), ") wider than group max_token_dtype (",
             static_cast<int>(group_config_.max_token_dtype), ")");
  NVTEDType recv_dtype = nvte_tensor_type(recv_tokens);
  NVTE_CHECK(typeToSize(static_cast<DType>(recv_dtype)) <=
                 typeToSize(static_cast<DType>(group_config_.max_token_dtype)),
             "recv_tokens dtype (", static_cast<int>(recv_dtype),
             ") wider than group max_token_dtype (",
             static_cast<int>(group_config_.max_token_dtype), ")");

  NVTEShape tokens_shape, recv_tokens_shape;
  ncclEpTensor_t nccl_tokens_in = make_nccl_ep_tensor(tokens, tokens_shape, tokens_win);
  ncclEpTensor_t nccl_tokens_out =
      make_nccl_ep_tensor(recv_tokens, recv_tokens_shape, recv_tokens_win);

  // Routing is stored in handle_mem by ep_prepare; dispatch only needs
  // topk_weights to reconstruct the sparse-to-dense prob map.
  const bool is_forward = (topk_weights != nullptr);
  NVTEShape topk_weights_shape, recv_topk_weights_shape;
  ncclEpTensor_t nccl_topk_weights_in;
  ncclEpTensor_t nccl_topk_weights_out;
  if (is_forward) {
    NVTE_CHECK(topk_idx != nullptr, "topk_idx required in forward dispatch");
    NVTE_CHECK(nvte_tensor_shape(topk_idx).ndim == 2, "topk_idx must be 2D [T, top_k]");
    NVTE_CHECK(nvte_tensor_shape(topk_weights).ndim == 2, "topk_weights must be 2D [T, top_k]");
    NVTE_CHECK(recv_topk_weights != nullptr,
               "recv_topk_weights must not be null in forward dispatch");
    NVTE_CHECK(nvte_tensor_shape(recv_topk_weights).ndim == 1,
               "recv_topk_weights must be 1D [recv_capacity]");
    nccl_topk_weights_in = make_nccl_ep_tensor(topk_weights, topk_weights_shape, topk_weights_win);
    nccl_topk_weights_out =
        make_nccl_ep_tensor(recv_topk_weights, recv_topk_weights_shape, recv_topk_weights_win);
  }

  // Block-scaled (e.g. MXFP8): route the per-token scale-inverse alongside the
  // data. High-precision (bf16/fp16/fp32) and per-tensor FP8 payloads carry the
  // default delayed scaling mode and skip this. Keys on is_block_scaling so
  // NVFP4 can reuse this path later.
  const NVTEScalingMode tokens_scaling_mode = nvte_tensor_scaling_mode(tokens);
  const bool is_scaled = is_block_scaling(tokens_scaling_mode);
  NVTEShape scales_in_shape, scales_out_shape;
  ncclEpTensor_t nccl_scales_in = NCCL_EP_TENSOR_INIT, nccl_scales_out = NCCL_EP_TENSOR_INIT;
  if (is_scaled) {
    NVTE_CHECK(is_mxfp8_scaling(tokens_scaling_mode),
               "EP dispatch supports MXFP8 block scaling only; got scaling mode ",
               static_cast<int>(tokens_scaling_mode));
    NVTE_CHECK(nvte_tensor_scaling_mode(recv_tokens) == tokens_scaling_mode,
               "recv_tokens scaling mode must match tokens scaling mode");
    nccl_scales_in =
        make_nccl_ep_tensor(tokens, scales_in_shape, tokens_win, DescSource::kScaleInv);
    nccl_scales_out =
        make_nccl_ep_tensor(recv_tokens, scales_out_shape, recv_tokens_win, DescSource::kScaleInv);
  } else {
    NVTE_CHECK(!is_fp8_dtype(static_cast<DType>(tok_dtype)),
               "EP dispatch of FP8 tokens requires a block scaling mode (e.g. MXFP8); "
               "per-tensor (delayed) FP8 scaling is not supported");
  }

  ncclEpDispatchInputs_t in_struct = NCCL_EP_DISPATCH_INPUTS_INIT;
  in_struct.tokens = &nccl_tokens_in;
  in_struct.topk_weights = is_forward ? &nccl_topk_weights_in : nullptr;
  in_struct.scales = is_scaled ? &nccl_scales_in : nullptr;

  ncclEpDispatchOutputs_t out_struct = NCCL_EP_DISPATCH_OUTPUTS_INIT;
  out_struct.tokens = &nccl_tokens_out;
  out_struct.topk_weights = is_forward ? &nccl_topk_weights_out : nullptr;
  out_struct.scales = is_scaled ? &nccl_scales_out : nullptr;

  SignalDesc dispatch_signal_desc;
  out_struct.dispatch_signal =
      dispatch_signal_desc.attach(dispatch_signal, /*row_tiles=*/true, "dispatch");

  ncclEpDispatchConfig_t dispatch_cfg = NCCL_EP_DISPATCH_CONFIG_INIT;
  dispatch_cfg.pass_direction = is_forward ? NCCL_EP_FWD_PASS : NCCL_EP_BWD_PASS;
  // Block-scaled payloads forward the per-token scale-inverse; select the matching recipe.
  dispatch_cfg.quant_recipe = is_scaled ? NCCL_EP_DISP_QUANT_FWD : NCCL_EP_DISP_QUANT_NONE;
  dispatch_cfg.pdl = dispatch_pdl(dispatch_signal != nullptr, is_forward);

  // Count mode: wire the caller's per-expert counts and the scalar pre-drop recv total so the
  // fused dispatch writes them (the count scan is fused into the dispatch). NULL leaves
  // layout_info unset (non-count callers).
  ncclEpLayoutInfo_t layout_info = NCCL_EP_LAYOUT_INFO_INIT;
  NVTEShape recv_counts_shape, total_recv_shape, recv_offsets_shape;
  ncclEpTensor_t recv_counts_desc, total_recv_desc, recv_offsets_desc;
  const ncclEpLayoutInfo_t* layout_info_ptr = nullptr;
  if (recv_tokens_per_expert != nullptr) {
    recv_counts_desc = make_nccl_ep_tensor(recv_tokens_per_expert, recv_counts_shape);
    layout_info.expert_counters = &recv_counts_desc;
    layout_info_ptr = &layout_info;
  }
  if (total_recv_tokens_per_rank != nullptr) {
    total_recv_desc = make_nccl_ep_tensor(total_recv_tokens_per_rank, total_recv_shape);
    layout_info.recv_total_counter = &total_recv_desc;
    layout_info_ptr = &layout_info;
  }
  if (expert_token_offsets != nullptr) {
    recv_offsets_desc = make_nccl_ep_tensor(expert_token_offsets, recv_offsets_shape);
    layout_info.expert_offsets = &recv_offsets_desc;
    layout_info_ptr = &layout_info;
  }

  check_signaled_call(
      nccl_ep::dispatch(handle, &in_struct, &out_struct, layout_info_ptr, &dispatch_cfg, stream),
      out_struct.dispatch_signal != nullptr, "dispatch");
}

void EPBackend::dispatch(NVTETensor handle_mem, const NVTETensor topk_idx, const NVTETensor tokens,
                         const NVTECommWindow& tokens_win, const NVTETensor topk_weights,
                         const NVTECommWindow& topk_weights_win, NVTETensor recv_tokens,
                         const NVTECommWindow& recv_tokens_win, NVTETensor recv_topk_weights,
                         const NVTECommWindow& recv_topk_weights_win,
                         const EpSignal* dispatch_signal, const NVTEEpLayerConfig& layer_cfg,
                         cudaStream_t stream) {
  void* hm_ptr = handle_mem_ptr(handle_mem);
  const int num_tokens = static_cast<int>(nvte_tensor_shape(tokens).data[0]);
  std::lock_guard<std::mutex> lock(mutex_);
  NVTE_CHECK(initialized_, "EPBackend not initialized");
  ncclEpHandle_t h =
      import_handle_locked(hm_ptr, nvte_tensor_size_bytes(handle_mem), num_tokens, layer_cfg);
  ScopedHandle guard(h);
  issue_dispatch_locked(h, topk_idx, tokens, tokens_win, topk_weights, topk_weights_win,
                        recv_tokens, recv_tokens_win, recv_topk_weights, recv_topk_weights_win,
                        /*recv_tokens_per_expert=*/nullptr,
                        /*total_recv_tokens_per_rank=*/nullptr,
                        /*expert_token_offsets=*/nullptr, dispatch_signal, stream);
}

void EPBackend::prepare_and_dispatch(
    NVTETensor handle_mem, const NVTETensor topk_idx, const NVTETensor tokens,
    const NVTECommWindow& tokens_win, const NVTETensor topk_weights,
    const NVTECommWindow& topk_weights_win, NVTETensor recv_tokens,
    const NVTECommWindow& recv_tokens_win, NVTETensor recv_topk_weights,
    const NVTECommWindow& recv_topk_weights_win, NVTETensor recv_tokens_per_expert,
    NVTETensor total_recv_tokens_per_rank, NVTETensor expert_token_offsets,
    const EpSignal* dispatch_signal, NVTEEpLayerConfig layer_cfg, cudaStream_t stream) {
  // The scan metadata exchange leaves the counts to the handle update, not the dispatch.
  if (scan_metadata_) {
    prepare(handle_mem, topk_idx, recv_tokens_per_expert, total_recv_tokens_per_rank,
            expert_token_offsets, layer_cfg, stream);
    dispatch(handle_mem, topk_idx, tokens, tokens_win, topk_weights, topk_weights_win, recv_tokens,
             recv_tokens_win, recv_topk_weights, recv_topk_weights_win, dispatch_signal, layer_cfg,
             stream);
    return;
  }
  void* hm_ptr = handle_mem_ptr(handle_mem);
  NVTE_CHECK(layer_cfg.top_k > 0, "top_k must be > 0, got ", layer_cfg.top_k);
  NVTE_CHECK(nvte_tensor_shape(topk_idx).ndim == 2, "topk_idx must be 2D [T, top_k]");

  NVTEShape topk_idx_shape;
  ncclEpTensor_t nccl_topk_idx = make_nccl_ep_tensor(topk_idx, topk_idx_shape);

  // The per-expert recv counts and the scalar pre-drop per-rank recv total are produced by the
  // dispatch, which fuses the count scan into itself. Leave UpdateHandle's layout_info NULL so the
  // fused path stays active, then wire both tensors into the dispatch below.
  std::lock_guard<std::mutex> lock(mutex_);
  NVTE_CHECK(initialized_, "EPBackend not initialized");
  // A single fresh handle serves both the routing update and the fused dispatch.
  ScopedHandle guard(open_handle(hm_ptr, nvte_tensor_size_bytes(handle_mem), layer_cfg.top_k,
                                 layer_cfg.dispatch_output_per_expert_alignment));
  NVTE_CHECK_NCCL(
      nccl_ep::update_handle(guard.get(), &nccl_topk_idx, /*layout_info=*/nullptr, stream));
  issue_dispatch_locked(guard.get(), topk_idx, tokens, tokens_win, topk_weights, topk_weights_win,
                        recv_tokens, recv_tokens_win, recv_topk_weights, recv_topk_weights_win,
                        recv_tokens_per_expert, total_recv_tokens_per_rank, expert_token_offsets,
                        dispatch_signal, stream);
}

// A signaled dispatch starts beside the kernel before it and lets its consumer start early. An
// unsignaled backward one does when the last forward dispatch was signaled. Holds mutex_.
ncclEpPdl_t EPBackend::dispatch_pdl(bool signaled, bool forward) {
  const bool pdl = signaled || (!forward && last_forward_signaled_ && !unfused_sync_);
  if (forward) last_forward_signaled_ = signaled;
  return pdl ? NCCL_EP_PDL_WAIT_AT_ENTRY : NCCL_EP_PDL_OFF;
}

// A signaled combine ends after the kernel before it and lets its consumer start early. An
// unsignaled backward one does when the last forward dispatch was signaled. Holds mutex_.
ncclEpPdl_t EPBackend::combine_pdl(bool signaled, bool backward) const {
  const bool pdl = signaled || (backward && last_forward_signaled_ && !unfused_sync_);
  return pdl ? NCCL_EP_PDL_WAIT_AT_EXIT : NCCL_EP_PDL_OFF;
}

void EPBackend::combine(NVTETensor handle_mem, const NVTETensor expert_out,
                        const NVTECommWindow& expert_out_win, NVTETensor result,
                        const EpSignal* combine_signal, const NVTEEpLayerConfig& layer_cfg,
                        cudaStream_t stream) {
  void* hm_ptr = handle_mem_ptr(handle_mem);
  NVTE_CHECK(nvte_tensor_shape(expert_out).ndim == 2, "expert_out must be 2D [recv_T, hidden_dim]");
  NVTE_CHECK(nvte_tensor_shape(result).ndim == 2, "result must be 2D [T, hidden_dim]");
  const int num_tokens = static_cast<int>(nvte_tensor_shape(result).data[0]);

  NVTEShape expert_out_shape, result_shape;
  ncclEpTensor_t nccl_expert_in = make_nccl_ep_tensor(expert_out, expert_out_shape, expert_out_win);
  ncclEpTensor_t nccl_result_out = make_nccl_ep_tensor(result, result_shape);

  ncclEpCombineInputs_t in_struct = NCCL_EP_COMBINE_INPUTS_INIT;
  in_struct.tokens = &nccl_expert_in;

  SignalDesc combine_signal_desc;
  in_struct.combine_signal =
      combine_signal_desc.attach(combine_signal, /*row_tiles=*/false, "combine");

  ncclEpCombineOutputs_t out_struct = NCCL_EP_COMBINE_OUTPUTS_INIT;
  out_struct.tokens = &nccl_result_out;

  ncclEpCombineConfig_t cfg = NCCL_EP_COMBINE_CONFIG_INIT;

  std::lock_guard<std::mutex> lock(mutex_);
  NVTE_CHECK(initialized_, "EPBackend not initialized");
  cfg.pdl = combine_pdl(combine_signal != nullptr, /*backward=*/false);
  check_token_width(expert_out, "expert_out", group_config_.max_token_dtype);
  check_token_width(result, "result", group_config_.max_token_dtype);
  ncclEpHandle_t h =
      import_handle_locked(hm_ptr, nvte_tensor_size_bytes(handle_mem), num_tokens, layer_cfg);
  ScopedHandle guard(h);
  check_signaled_call(nccl_ep::combine(h, &in_struct, &out_struct, &cfg, stream),
                      combine_signal != nullptr, "combine");
}

void EPBackend::dispatch_bwd(NVTETensor handle_mem, const NVTETensor grad,
                             const NVTECommWindow& grad_win, const NVTETensor g_recv_topk_weights,
                             const NVTECommWindow& g_recv_topk_weights_win, NVTETensor grad_tokens,
                             NVTETensor grad_topk_weights, const EpSignal* combine_signal,
                             const NVTEEpLayerConfig& layer_cfg, cudaStream_t stream) {
  void* hm_ptr = handle_mem_ptr(handle_mem);
  const int num_tokens = static_cast<int>(nvte_tensor_shape(grad_tokens).data[0]);
  NVTE_CHECK(nvte_tensor_shape(grad).ndim == 2, "grad must be 2D [recv_capacity, hidden_dim]");
  NVTE_CHECK(nvte_tensor_shape(grad_tokens).ndim == 2, "grad_tokens must be 2D [T, hidden_dim]");

  // g_recv_topk_weights must be 1D [recv_capacity]; caller flattens.
  NVTE_CHECK(nvte_tensor_shape(g_recv_topk_weights).ndim == 1,
             "g_recv_topk_weights must be 1D [recv_capacity]; caller must flatten leading dims");
  NVTE_CHECK(nvte_tensor_shape(grad_topk_weights).ndim == 2,
             "grad_topk_weights must be 2D [T, top_k]");

  NVTEShape grad_shape, g_recv_w_shape, grad_tokens_shape, grad_w_shape;
  ncclEpTensor_t nccl_tok_in = make_nccl_ep_tensor(grad, grad_shape, grad_win);
  ncclEpTensor_t nccl_w_in =
      make_nccl_ep_tensor(g_recv_topk_weights, g_recv_w_shape, g_recv_topk_weights_win);
  ncclEpTensor_t nccl_tok_out = make_nccl_ep_tensor(grad_tokens, grad_tokens_shape);
  ncclEpTensor_t nccl_w_out = make_nccl_ep_tensor(grad_topk_weights, grad_w_shape);

  ncclEpCombineInputs_t in_struct = NCCL_EP_COMBINE_INPUTS_INIT;
  in_struct.tokens = &nccl_tok_in;
  in_struct.topk_weights = &nccl_w_in;

  SignalDesc combine_signal_desc;
  in_struct.combine_signal =
      combine_signal_desc.attach(combine_signal, /*row_tiles=*/false, "combine");

  ncclEpCombineOutputs_t out_struct = NCCL_EP_COMBINE_OUTPUTS_INIT;
  out_struct.tokens = &nccl_tok_out;
  out_struct.topk_weights = &nccl_w_out;

  ncclEpCombineConfig_t cfg = NCCL_EP_COMBINE_CONFIG_INIT;
  cfg.pass_direction = NCCL_EP_BWD_PASS;

  std::lock_guard<std::mutex> lock(mutex_);
  NVTE_CHECK(initialized_, "EPBackend not initialized");
  cfg.pdl = combine_pdl(combine_signal != nullptr, /*backward=*/true);
  check_token_width(grad, "grad", group_config_.max_token_dtype);
  check_token_width(grad_tokens, "grad_tokens", group_config_.max_token_dtype);
  ncclEpHandle_t h =
      import_handle_locked(hm_ptr, nvte_tensor_size_bytes(handle_mem), num_tokens, layer_cfg);
  ScopedHandle guard(h);
  check_signaled_call(nccl_ep::combine(h, &in_struct, &out_struct, &cfg, stream),
                      combine_signal != nullptr, "dispatch backward");
}

void EPBackend::dispatch_bwd_return(NVTETensor handle_mem, const NVTETensor grad,
                                    const NVTECommWindow& grad_win,
                                    const NVTETensor g_recv_topk_weights,
                                    const NVTECommWindow& g_recv_topk_weights_win, int num_tokens,
                                    const EpSignal* combine_signal,
                                    const NVTEEpLayerConfig& layer_cfg, cudaStream_t stream) {
  void* hm_ptr = handle_mem_ptr(handle_mem);
  NVTE_CHECK(combine_signal != nullptr, "the dispatch backward return needs a combine signal");
  NVTE_CHECK(nvte_tensor_shape(grad).ndim == 2, "grad must be 2D [recv_capacity, hidden_dim]");
  NVTE_CHECK(nvte_tensor_shape(g_recv_topk_weights).ndim == 1,
             "g_recv_topk_weights must be 1D [recv_capacity]; caller must flatten leading dims");

  NVTEShape grad_shape, g_recv_w_shape;
  ncclEpTensor_t nccl_tok_in = make_nccl_ep_tensor(grad, grad_shape, grad_win);
  ncclEpTensor_t nccl_w_in =
      make_nccl_ep_tensor(g_recv_topk_weights, g_recv_w_shape, g_recv_topk_weights_win);

  ncclEpCombineInputs_t in_struct = NCCL_EP_COMBINE_INPUTS_INIT;
  in_struct.tokens = &nccl_tok_in;
  in_struct.topk_weights = &nccl_w_in;

  SignalDesc combine_signal_desc;
  in_struct.combine_signal =
      combine_signal_desc.attach(combine_signal, /*row_tiles=*/false, "combine");

  ncclEpCombineConfig_t cfg = NCCL_EP_COMBINE_CONFIG_INIT;
  cfg.pass_direction = NCCL_EP_BWD_PASS;
  // Starts beside the dgrad GEMM and ends after it.
  cfg.pdl = NCCL_EP_PDL_WAIT_AT_EXIT;

  std::lock_guard<std::mutex> lock(mutex_);
  NVTE_CHECK(initialized_, "EPBackend not initialized");
  check_token_width(grad, "grad", group_config_.max_token_dtype);
  ncclEpHandle_t h =
      import_handle_locked(hm_ptr, nvte_tensor_size_bytes(handle_mem), num_tokens, layer_cfg);
  ScopedHandle guard(h);
  check_signaled_call(nccl_ep::combine_return(h, &in_struct, &cfg, stream),
                      combine_signal != nullptr, "dispatch backward return");
}

void EPBackend::dispatch_bwd_reduce(NVTETensor handle_mem, NVTETensor grad_tokens,
                                    NVTETensor grad_topk_weights,
                                    const NVTEEpLayerConfig& layer_cfg, cudaStream_t stream) {
  void* hm_ptr = handle_mem_ptr(handle_mem);
  NVTE_CHECK(nvte_tensor_shape(grad_tokens).ndim == 2, "grad_tokens must be 2D [T, hidden_dim]");
  NVTE_CHECK(nvte_tensor_shape(grad_topk_weights).ndim == 2,
             "grad_topk_weights must be 2D [T, top_k]");

  NVTEShape grad_tokens_shape, grad_w_shape;
  ncclEpTensor_t nccl_tok_out = make_nccl_ep_tensor(grad_tokens, grad_tokens_shape);
  ncclEpTensor_t nccl_w_out = make_nccl_ep_tensor(grad_topk_weights, grad_w_shape);

  ncclEpCombineOutputs_t out_struct = NCCL_EP_COMBINE_OUTPUTS_INIT;
  out_struct.tokens = &nccl_tok_out;
  out_struct.topk_weights = &nccl_w_out;

  const int num_tokens = static_cast<int>(nvte_tensor_shape(grad_tokens).data[0]);
  std::lock_guard<std::mutex> lock(mutex_);
  NVTE_CHECK(initialized_, "EPBackend not initialized");
  check_token_width(grad_tokens, "grad_tokens", group_config_.max_token_dtype);
  ncclEpHandle_t h =
      import_handle_locked(hm_ptr, nvte_tensor_size_bytes(handle_mem), num_tokens, layer_cfg);
  ScopedHandle guard(h);
  ncclEpCombineConfig_t cfg = NCCL_EP_COMBINE_CONFIG_INIT;
  // Ends after the weight gradient.
  cfg.pdl = NCCL_EP_PDL_WAIT_AT_EXIT;
  NVTE_CHECK_NCCL(nccl_ep::combine_reduce(h, &out_struct, &cfg, stream));
}

void EPBackend::combine_bwd(NVTETensor handle_mem, const NVTETensor grad,
                            const NVTECommWindow& grad_win, NVTETensor grad_expert_out,
                            const NVTECommWindow& grad_expert_out_win,
                            const EpSignal* dispatch_signal, const NVTEEpLayerConfig& layer_cfg,
                            cudaStream_t stream) {
  // Backward of combine = reverse-direction dispatch.
  dispatch(handle_mem, /*topk_idx=*/nullptr, grad, grad_win,
           /*topk_weights=*/nullptr, /*topk_weights_win=*/NVTECommWindow{}, grad_expert_out,
           grad_expert_out_win,
           /*recv_topk_weights=*/nullptr, /*recv_topk_weights_win=*/NVTECommWindow{},
           dispatch_signal, layer_cfg, stream);
}

}  // namespace ep
}  // namespace transformer_engine
