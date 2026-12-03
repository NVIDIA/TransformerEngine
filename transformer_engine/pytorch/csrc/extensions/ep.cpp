/*************************************************************************
 * Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * See LICENSE for license information.
 ************************************************************************/

#ifdef NVTE_WITH_NCCL_EP

#include "transformer_engine/ep.h"

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAStream.h>
#include <nccl.h>
#include <torch/extension.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "transformer_engine/comm_window.h"
#include "transformer_engine/ep_gemm.h"

// torch's NCCL symm-mem headers (zero-copy path) exist only since torch 2.11;
// without them NCCL_HAS_SYMMEM_SUPPORT stays undefined and zero-copy is compiled out.
#if __has_include(<torch/csrc/distributed/c10d/symm_mem/nccl_dev_cap.hpp>)
#include <torch/csrc/distributed/c10d/symm_mem/SymmetricMemory.hpp>
#include <torch/csrc/distributed/c10d/symm_mem/nccl_dev_cap.hpp>
#endif

#ifdef NCCL_HAS_SYMMEM_SUPPORT
#include <torch/csrc/distributed/c10d/symm_mem/NCCLSymmetricMemory.hpp>
#endif

#include "../common.h"
#include "../extensions.h"
#include "../pybind.h"
#include "transformer_engine/gemm.h"

namespace transformer_engine::pytorch {

namespace {

// EP process group name, captured at ep_initialize. Used by the symm-mem
// window resolver below to look up SymmetricMemory for payload tensors.
// Empty until ep_initialize.
std::string g_ep_group_name;  // NOLINT(runtime/string)

// True while the EP backend holds a borrowed reference to torch's NCCL comm.
bool g_ep_initialized = false;

// Zero-copy IO toggle captured at ep_initialize. Atomic so the Python-side
// toggle is safe against concurrent ep_dispatch/combine (which release the GIL).
std::atomic<bool> g_zero_copy_enabled{false};

// Sentinel returned by maybe_make_window when zero-copy is off or the tensor
// is not symm-mem-backed; the backend treats it as "no window, use staged copy".
constexpr NVTECommWindow kNoWindow = {nullptr, 0};

#ifdef NCCL_HAS_SYMMEM_SUPPORT
// Offset of a symm-mem allocation relative to the start of its NCCL window.
// Newer torch places the signal pad at the front of the allocation and exposes
// get_window_offset() for it; on older torch the window starts at the buffer
// base, where get_offset() is already window-relative.
template <typename T>
auto symm_mem_window_offset(T* sm, int) -> decltype(sm->get_window_offset()) {
  return sm->get_window_offset();
}
template <typename T>
size_t symm_mem_window_offset(T* sm, ...) {
  return sm->get_offset();
}
#endif

// Resolve ``t`` to its NCCL symm-mem window. Returns ``kNoWindow`` when symm-mem
// support isn't compiled in, no group is set, or ``t`` isn't symm-mem-backed.
NVTECommWindow make_window(const at::Tensor& t) {
#ifdef NCCL_HAS_SYMMEM_SUPPORT
  if (g_ep_group_name.empty()) return kNoWindow;
  c10::intrusive_ptr<c10d::symmetric_memory::SymmetricMemory> sm;
  try {
    sm = c10d::symmetric_memory::rendezvous(t, g_ep_group_name);
  } catch (const std::exception&) {
    return kNoWindow;  // Tensor not symm-mem-backed; fall back to staged copy.
  }
  if (sm == nullptr) return kNoWindow;
  auto* nccl_sm = dynamic_cast<c10d::symmetric_memory::NCCLSymmetricMemory*>(sm.get());
  NVTE_CHECK(nccl_sm != nullptr,
             "Symm-mem backend mismatch: expected NCCLSymmetricMemory. Set the backend to "
             "\"NCCL\" before allocating EP payload buffers.");
  // NCCL EP consumes window-relative offsets. Add ``t``'s own storage offset so a
  // slice/view of a symm-mem allocation (e.g. the scale region carved from a shared
  // recv buffer) resolves to its true position in the window.
  const uint64_t offset =
      static_cast<uint64_t>(symm_mem_window_offset(nccl_sm, 0)) +
      static_cast<uint64_t>(t.storage_offset()) * static_cast<uint64_t>(t.element_size());
  return NVTECommWindow{static_cast<ncclWindow_t>(nccl_sm->get_window()), offset};
#else
  (void)t;
  return kNoWindow;
#endif
}

// Resolve ``t`` to an NCCL symm-mem window for the zero-copy one-sided path.
// Returns ``kNoWindow`` when zero-copy is disabled or make_window finds none;
// callers pass the resulting window unconditionally to the backend.
NVTECommWindow maybe_make_window(const at::Tensor& t) {
  if (!g_zero_copy_enabled.load(std::memory_order_relaxed)) return kNoWindow;
  return make_window(t);
}

// Window of a symm-mem input and, for MXFP8, of its scales, whatever the
// zero-copy setting. Throws when either is not symm-mem-backed on the EP group.
NVTECommWindow make_input_window(const at::Tensor& t, const std::optional<at::Tensor>& scale_inv) {
  NVTECommWindow win = make_window(t);
  NVTE_CHECK(win.window != nullptr, "symm_input needs a symm-mem input on the EP group");
  if (scale_inv.has_value()) {
    const NVTECommWindow scale_win = make_window(*scale_inv);
    NVTE_CHECK(scale_win.window != nullptr,
               "symm_input needs symm-mem input scales on the EP group");
    win.scale_window = scale_win.window;
    win.scale_offset = scale_win.offset;
  }
  return win;
}

// When zero-copy is enabled, the named tensor must be symm-mem-backed on the
// EP group. Throws a clear error otherwise. No-op when zero-copy is off or
// symm-mem support isn't compiled in. Mirrors maybe_make_window's resolution
// path but turns the "not symm-mem" outcome into a hard error.
void check_symm_mem_required(const at::Tensor& t, const char* name) {
#ifdef NCCL_HAS_SYMMEM_SUPPORT
  if (!g_zero_copy_enabled.load(std::memory_order_relaxed)) return;
  NVTE_CHECK(!g_ep_group_name.empty(),
             "Zero-copy is enabled but EP group name is unset; call ep_initialize first.");
  c10::intrusive_ptr<c10d::symmetric_memory::SymmetricMemory> sm;
  try {
    sm = c10d::symmetric_memory::rendezvous(t, g_ep_group_name);
  } catch (const std::exception&) {
    sm = nullptr;
  }
  NVTE_CHECK(sm != nullptr, "ep zero-copy: ", name,
             " must be symm-mem-backed on the EP group (allocate via symm_mem_alloc).");
#else
  (void)t;
  (void)name;
#endif
}

// Returns the TE dtype for a topk_idx torch dtype; errors unless int32 or int64.
DType get_topk_idx_te_dtype(at::ScalarType dtype) {
  NVTE_CHECK(dtype == at::kLong || dtype == at::kInt,
             "topk_idx must be int32 or int64; got dtype=", c10::toString(dtype));
  return GetTransformerEngineDType(dtype);
}

// Returns the TE dtype of topk_idx; errors unless it is contiguous int32 or int64.
DType get_contiguous_topk_idx_te_dtype(at::Tensor topk_idx) {
  NVTE_CHECK(topk_idx.is_contiguous(), "topk_idx must be contiguous");
  return get_topk_idx_te_dtype(topk_idx.scalar_type());
}

using Shape = std::vector<size_t>;

// EP block scaling supports only E4M3 MXFP8 today. A future block-scaled recipe (e.g. NVFP4)
// would also set is_scaled but carry a non-FP8 token dtype, so key the guard on the FP8 dtype.
bool is_mxfp8_scaled(bool is_scaled, const at::Tensor& data) {
  return is_scaled && data.scalar_type() == at::kFloat8_e4m3fn;
}

// Validate the scale-inverse pair of a block-scaled EP op and return the scale column count
// (hidden/block). Both scales must be 2D contiguous with matching cols dividing H and numels
// equal to their row counts times cols; the recv scale must be symm-mem-backed under zero-copy.
size_t check_mxfp8_scale_pair(const at::Tensor& send_scale, const at::Tensor& recv_scale,
                              size_t send_rows, size_t recv_rows, size_t H, const char* recv_name) {
  NVTE_CHECK(send_scale.dim() >= 2 && recv_scale.dim() >= 2,
             "scale-inverses must be at least 2D [., H/block]");
  NVTE_CHECK(send_scale.is_contiguous() && recv_scale.is_contiguous(),
             "scale-inverses must be contiguous");
  const size_t sc_cols = static_cast<size_t>(send_scale.size(-1));
  NVTE_CHECK(sc_cols > 0 && H % sc_cols == 0, "scale cols (", sc_cols,
             ") must be a non-zero divisor of hidden (", H, ")");
  NVTE_CHECK(static_cast<size_t>(recv_scale.size(-1)) == sc_cols,
             "recv scale cols must match send scale cols");
  NVTE_CHECK(static_cast<size_t>(send_scale.numel()) == send_rows * sc_cols,
             "send scale numel must equal rows * cols");
  NVTE_CHECK(static_cast<size_t>(recv_scale.numel()) == recv_rows * sc_cols,
             "recv scale numel must equal rows * cols");
  check_symm_mem_required(recv_scale, recv_name);
  return sc_cols;
}

// Whether an operand of the overlapped ops is an MXFP8 tensor; otherwise it is a torch tensor.
bool is_mxfp8_object(const py::object& obj) { return detail::IsMXFP8Tensor(obj.ptr()); }

// Torch tensor of an MXFP8 tensor attribute, undefined when absent.
at::Tensor mxfp8_part(const py::object& obj, const char* name) {
  py::object part = obj.attr(name);
  return part.is_none() ? at::Tensor() : part.cast<at::Tensor>();
}

// Window of a symm-mem input: its data and, for an MXFP8 tensor, its scales.
NVTECommWindow make_input_window(const py::object& input) {
  if (!is_mxfp8_object(input)) {
    return make_input_window(input.cast<at::Tensor>(), std::nullopt);
  }
  return make_input_window(mxfp8_part(input, "_rowwise_data"),
                           mxfp8_part(input, "_rowwise_scale_inv"));
}

// TE tensor of an operand; an MXFP8 operand carries its own data, scales and scale layout.
TensorWrapper operand_tensor(const py::object& obj) {
  return makeTransformerEngineTensor(obj, py::none());
}

// TE tensor of a weight [num_experts, out_features, in_features]. An MXFP8 weight carries flat
// data, whose shape is set here from the experts and the input features.
TensorWrapper weight_operand(const py::object& weight, size_t num_experts, size_t in_features) {
  TensorWrapper t = operand_tensor(weight);
  if (!is_mxfp8_object(weight)) {
    return t;
  }
  NVTE_CHECK(num_experts > 0 && in_features > 0,
             "MXFP8 weight needs at least one expert and input");
  for (const bool columnwise : {false, true}) {
    const NVTEBasicTensor data =
        nvte_get_tensor_param(t.data(), columnwise ? kNVTEColumnwiseData : kNVTERowwiseData);
    if (data.data_ptr == nullptr) {
      continue;
    }
    size_t numel = 1;
    for (size_t i = 0; i < data.shape.ndim; ++i) {
      numel *= data.shape.data[i];
    }
    NVTE_CHECK(numel % (num_experts * in_features) == 0, "MXFP8 weight with ", numel,
               " elements is not [", num_experts, ", out_features, ", in_features, "]");
    const std::vector<size_t> shape = {num_experts, numel / (num_experts * in_features),
                                       in_features};
    if (columnwise) {
      t.set_columnwise_data(data.data_ptr, DType::kFloat8E4M3, shape);
    } else {
      t.set_rowwise_data(data.data_ptr, DType::kFloat8E4M3, shape);
    }
  }
  return t;
}

// The EP backend reads the rowwise scales of an MXFP8 input as [rows, cols / 32], without the
// 128-row padding of the quantizer's scale tensor.
TensorWrapper compact_scales_operand(const py::object& obj) {
  TensorWrapper t = operand_tensor(obj);
  if (is_mxfp8_object(obj)) {
    const NVTEShape shape = t.shape();
    size_t rows = 1;
    for (size_t i = 0; i + 1 < shape.ndim; ++i) {
      rows *= shape.data[i];
    }
    const NVTEBasicTensor scales = nvte_get_tensor_param(t.data(), kNVTERowwiseScaleInv);
    t.set_rowwise_scale_inv(scales.data_ptr, DType::kFloat8E8M0,
                            std::vector<size_t>{rows, shape.data[shape.ndim - 1] / 32});
  }
  return t;
}

// Optional weight gradient of an overlapped backward GEMM and the activations it reads: plain, or
// columnwise MXFP8 data with its GEMM-swizzled scales. An input that also holds rowwise data is the
// one the call requantizes into its columnwise copy.
class WeightGradTensors {
 public:
  WeightGradTensors(const std::optional<py::object>& input,
                    const std::optional<at::Tensor>& weight_grad)
      : enabled_(weight_grad.has_value()) {
    NVTE_CHECK(input.has_value() == enabled_, "wgrad_input and weight_grad must be given together");
    if (enabled_) {
      NVTE_CHECK(weight_grad->is_contiguous(), "weight_grad must be contiguous");
      input_ = operand_tensor(*input);
      output_ = makeTransformerEngineTensor(*weight_grad);
    }
  }
  NVTETensor input() { return enabled_ ? input_.data() : nullptr; }
  NVTETensor output() { return enabled_ ? output_.data() : nullptr; }

 private:
  bool enabled_;
  TensorWrapper input_;
  TensorWrapper output_;
};

// A tensor the native call reads or writes through a raw pointer: dense, on the current device.
void check_dense_cuda(const at::Tensor& t, const char* name) {
  NVTE_CHECK(t.is_cuda() && t.is_contiguous() && t.device().index() == c10::cuda::current_device(),
             name, " must be a contiguous tensor on the current CUDA device");
}

// Experts of expert_token_offsets [num_experts + 1].
size_t num_experts_of(const at::Tensor& expert_token_offsets) {
  NVTE_CHECK(expert_token_offsets.numel() >= 2,
             "expert_token_offsets must have num_experts + 1 entries");
  return static_cast<size_t>(expert_token_offsets.numel() - 1);
}

using NamedOperand = std::pair<const char*, const at::Tensor*>;

const at::Tensor* operand(const at::Tensor& t) { return &t; }
const at::Tensor* operand(const std::optional<at::Tensor>& t) {
  return t.has_value() ? &*t : nullptr;
}

// The common layer treats every operand pointer as device memory, so each given operand must be a
// CUDA tensor on the current device.
void check_cuda_operands(std::initializer_list<NamedOperand> operands) {
  const auto device = c10::cuda::current_device();
  for (const auto& [name, t] : operands) {
    NVTE_CHECK(t == nullptr || (t->is_cuda() && t->device().index() == device), name,
               " must be a tensor on the current CUDA device");
  }
}

// A torch tensor or the tensors of an MXFP8 tensor: contiguous on the current CUDA device.
void check_cuda_object(const char* name, const py::object& obj) {
  std::vector<at::Tensor> parts;
  if (is_mxfp8_object(obj)) {
    for (const char* part :
         {"_rowwise_data", "_rowwise_scale_inv", "_columnwise_data", "_columnwise_scale_inv"}) {
      if (at::Tensor t = mxfp8_part(obj, part); t.defined()) {
        parts.push_back(t);
      }
    }
  } else {
    parts.push_back(obj.cast<at::Tensor>());
  }
  for (const at::Tensor& t : parts) {
    NVTE_CHECK(
        t.is_cuda() && t.device().index() == c10::cuda::current_device() && t.is_contiguous(), name,
        " must be contiguous tensors on the current CUDA device");
  }
}

void check_cuda_object(const char* name, const std::optional<py::object>& obj) {
  if (obj.has_value()) {
    check_cuda_object(name, *obj);
  }
}

}  // namespace

bool ep_get_zero_copy() { return g_zero_copy_enabled.load(std::memory_order_relaxed); }

bool ep_zero_copy_supported() {
#ifdef NCCL_HAS_SYMMEM_SUPPORT
  return true;
#else
  return false;
#endif
}

// ── Bootstrap ────────────────────────────────────────────────────────────────
// ``comm_ptr`` is torch's borrowed NCCL host comm (see get_nccl_comm_ptr).
// ``group_name`` is captured for the symm-mem window resolver.

void ep_initialize(uintptr_t comm_ptr, const std::string& group_name, int64_t num_experts,
                   int64_t max_tokens_per_rank, int64_t max_recv_tokens_per_rank,
                   int64_t hidden_dim, int64_t max_num_sms, pybind11::object max_token_dtype,
                   bool zero_copy, int64_t num_topk, bool drop_on_overflow,
                   int64_t dispatch_fwd_num_sms, int64_t combine_fwd_num_sms,
                   int64_t dispatch_bwd_num_sms, int64_t combine_bwd_num_sms,
                   int64_t dispatch_chunk_tokens, int64_t combine_chunk_hidden,
                   int64_t combine_push_last_chunk_sms, int64_t combine_reduce_last_chunk_sms) {
  NVTE_CHECK(!group_name.empty(), "group_name must be non-empty (used for symm-mem lookup)");
  NVTE_CHECK(comm_ptr != 0, "comm_ptr must be non-null (torch NCCL host comm pointer)");
  NVTE_CHECK(!g_ep_initialized, "ep_initialize called twice without ep_finalize");

  auto ep_comm = reinterpret_cast<ncclComm_t>(comm_ptr);
  int ep_size = 0;
  NVTE_CHECK(ncclCommCount(ep_comm, &ep_size) == ncclSuccess, "ncclCommCount failed");
  auto torch_dtype = max_token_dtype.cast<at::ScalarType>();
  NVTEEpGroupConfig cfg{
      .struct_size = sizeof(NVTEEpGroupConfig),
      .ep_size = ep_size,
      .num_experts = static_cast<int>(num_experts),
      .max_tokens_per_rank = static_cast<int>(max_tokens_per_rank),
      .max_recv_tokens_per_rank = static_cast<int>(max_recv_tokens_per_rank),
      .hidden_dim = static_cast<int>(hidden_dim),
      .num_comm_sms = static_cast<int>(max_num_sms),
      .max_token_dtype = static_cast<NVTEDType>(GetTransformerEngineDType(torch_dtype)),
      .zero_copy = zero_copy ? 1 : 0,
      .num_topk = static_cast<int>(num_topk),
      .drop_on_overflow = drop_on_overflow ? 1 : 0,
      .sm_config = {static_cast<int>(dispatch_fwd_num_sms), static_cast<int>(combine_fwd_num_sms),
                    static_cast<int>(dispatch_bwd_num_sms), static_cast<int>(combine_bwd_num_sms)},
      .overlap_config = {static_cast<int>(dispatch_chunk_tokens),
                         static_cast<int>(combine_chunk_hidden),
                         static_cast<int>(combine_push_last_chunk_sms),
                         static_cast<int>(combine_reduce_last_chunk_sms)},
  };
  // Release the GIL only around the native init. It must stay held while pybind11 casts
  // the ``max_token_dtype`` object above and destroys the by-value ``pybind11::object``
  // parameter on return; releasing it across those trips pybind11's dec_ref GIL assertion.
  {
    pybind11::gil_scoped_release nogil;
    nvte_ep_initialize(static_cast<void*>(ep_comm), &cfg);
  }
  g_zero_copy_enabled.store(zero_copy, std::memory_order_relaxed);
  g_ep_initialized = true;
  g_ep_group_name = group_name;
}

void ep_finalize() {
  if (!g_ep_initialized) return;
  // The borrowed comm is owned by torch's symm-mem layer; don't destroy it.
  nvte_ep_shutdown();
  g_ep_initialized = false;
  g_ep_group_name.clear();
  g_zero_copy_enabled.store(false, std::memory_order_relaxed);
}

namespace {

NVTEEpLayerConfig make_layer_cfg(int64_t top_k, int64_t dispatch_output_per_expert_alignment,
                                 DType topk_idx_dtype = DType::kInt32,
                                 bool allow_nondeterministic = false) {
  return NVTEEpLayerConfig{
      .struct_size = sizeof(NVTEEpLayerConfig),
      .top_k = static_cast<int>(top_k),
      .dispatch_output_per_expert_alignment =
          static_cast<size_t>(dispatch_output_per_expert_alignment),
      .topk_idx_dtype = static_cast<NVTEDType>(topk_idx_dtype),
      .allow_nondeterministic = allow_nondeterministic ? 1 : 0,
  };
}

}  // namespace

int64_t ep_handle_mem_size(int64_t top_k, int64_t dispatch_output_per_expert_alignment) {
  auto layer_cfg = make_layer_cfg(top_k, dispatch_output_per_expert_alignment);
  return static_cast<int64_t>(nvte_ep_handle_mem_size(&layer_cfg));
}

// ── Per-step ops ─────────────────────────────────────────────────────────────

void ep_prepare(at::Tensor handle_mem, at::Tensor topk_idx, at::Tensor tokens_per_expert,
                int64_t top_k, int64_t dispatch_output_per_expert_alignment,
                at::Tensor total_recv_tokens, std::optional<at::Tensor> expert_offsets) {
  auto stream = at::cuda::getCurrentCUDAStream().stream();
  NVTE_CHECK(topk_idx.dim() >= 2, "topk_idx must be at least 2D [..., top_k]");
  auto idx_dtype = get_contiguous_topk_idx_te_dtype(topk_idx);
  // NCCL EP requires all prepare int outputs to share a dtype, int32 or int64.
  NVTE_CHECK(
      tokens_per_expert.scalar_type() == at::kLong || tokens_per_expert.scalar_type() == at::kInt,
      "tokens_per_expert must be int64 or int32");
  NVTE_CHECK(total_recv_tokens.scalar_type() == tokens_per_expert.scalar_type(),
             "total_recv_tokens must have the dtype of tokens_per_expert");
  const DType count_dtype = GetTransformerEngineDType(tokens_per_expert.scalar_type());
  const size_t T_flat = topk_idx.numel() / topk_idx.size(-1);
  const size_t topk_n = static_cast<size_t>(topk_idx.size(-1));

  auto topk_idx_te =
      makeTransformerEngineTensor(topk_idx.data_ptr(), Shape{T_flat, topk_n}, idx_dtype);
  auto tokens_per_expert_te = makeTransformerEngineTensor(
      tokens_per_expert.data_ptr(), Shape{static_cast<size_t>(tokens_per_expert.numel())},
      count_dtype);
  auto handle_mem_te = makeTransformerEngineTensor(
      handle_mem.data_ptr(), Shape{static_cast<size_t>(handle_mem.numel())}, DType::kByte);
  // [1] scalar recv-slot total; lets the caller size dispatch outputs
  // (eager) or detect overflow past recv_capacity_per_rank (graph mode).
  auto total_recv_tokens_te = makeTransformerEngineTensor(
      total_recv_tokens.data_ptr(), Shape{static_cast<size_t>(total_recv_tokens.numel())},
      count_dtype);
  // [num_local_experts] padded start row of each expert, for the overlapped GEMMs' layout.
  TensorWrapper expert_offsets_te;
  if (expert_offsets.has_value()) {
    NVTE_CHECK(expert_offsets->scalar_type() == tokens_per_expert.scalar_type() &&
                   expert_offsets->numel() == tokens_per_expert.numel() &&
                   expert_offsets->is_contiguous(),
               "expert_offsets must be contiguous with the dtype and size of tokens_per_expert");
    check_dense_cuda(*expert_offsets, "expert_offsets");
    expert_offsets_te = makeTransformerEngineTensor(
        expert_offsets->data_ptr(), Shape{static_cast<size_t>(expert_offsets->numel())},
        count_dtype);
  }

  auto layer_cfg = make_layer_cfg(top_k, dispatch_output_per_expert_alignment, idx_dtype);
  nvte_ep_prepare(handle_mem_te.data(), topk_idx_te.data(), tokens_per_expert_te.data(),
                  total_recv_tokens_te.data(),
                  expert_offsets.has_value() ? expert_offsets_te.data() : nullptr, &layer_cfg,
                  stream);
}

// tokens_scale_inv / recv_scale_inv are set only for block-scaled dispatch (for
// now MXFP8): tokens/recv_tokens carry e4m3 data and the scale tensors carry the
// unswizzled e8m0 scale-inverses [T, H/block]. Both null => bf16/fp16/fp32.
void ep_dispatch(at::Tensor handle_mem, at::Tensor topk_idx, at::Tensor tokens,
                 at::Tensor topk_weights, at::Tensor recv_tokens, at::Tensor recv_topk_weights,
                 int64_t top_k, int64_t dispatch_output_per_expert_alignment,
                 std::optional<at::Tensor> tokens_scale_inv,
                 std::optional<at::Tensor> recv_scale_inv) {
  auto stream = at::cuda::getCurrentCUDAStream().stream();
  NVTE_CHECK(tokens.dim() >= 2, "tokens must be at least 2D [..., H]");
  NVTE_CHECK(topk_idx.dim() >= 2, "topk_idx must be at least 2D [..., top_k]");
  NVTE_CHECK(topk_weights.dim() >= 2, "topk_weights must be at least 2D [..., top_k]");
  NVTE_CHECK(recv_tokens.dim() >= 2, "recv_tokens must be at least 2D [..., recv_pr, H]");
  auto idx_dtype = get_contiguous_topk_idx_te_dtype(topk_idx);
  NVTE_CHECK(tokens.is_contiguous(), "tokens must be contiguous");
  NVTE_CHECK(topk_weights.is_contiguous(), "topk_weights must be contiguous");
  NVTE_CHECK(recv_tokens.is_contiguous(), "recv_tokens must be contiguous");
  NVTE_CHECK(recv_topk_weights.is_contiguous(), "recv_topk_weights must be contiguous");

  const size_t H = static_cast<size_t>(tokens.size(-1));
  const size_t T_flat = tokens.numel() / H;
  const size_t topk_n = static_cast<size_t>(topk_idx.size(-1));
  const size_t recv_pr = recv_tokens.numel() / H;

  NVTE_CHECK(static_cast<size_t>(topk_weights.size(-1)) == topk_n,
             "topk_weights last dim must equal topk_idx last dim");
  NVTE_CHECK(static_cast<size_t>(topk_idx.numel()) == T_flat * topk_n,
             "topk_idx token count must equal tokens token count");
  NVTE_CHECK(static_cast<size_t>(topk_weights.numel()) == T_flat * topk_n,
             "topk_weights token count must equal tokens token count");
  NVTE_CHECK(static_cast<size_t>(recv_topk_weights.numel()) == recv_pr,
             "recv_topk_weights total size must equal recv_tokens recv_pr");
  NVTE_CHECK(recv_tokens.scalar_type() == tokens.scalar_type(), "recv_tokens dtype (",
             c10::toString(recv_tokens.scalar_type()), ") must match tokens dtype (",
             c10::toString(tokens.scalar_type()), ")");
  check_symm_mem_required(recv_tokens, "recv_tokens");
  check_symm_mem_required(recv_topk_weights, "recv_topk_weights");

  // Block-scaled dispatch: tokens carry e4m3 data and the scale tensors carry
  // unswizzled e8m0 scale-inverses [T, H/block]. Scales ride in the tensor; the
  // backend keys on the tensor's scaling mode. is_mxfp8 is split from is_scaled
  // so future block-scaled recipes can reuse the scale-routing plumbing while
  // building their own TE tensors; only MXFP8 is supported for now.
  const bool is_scaled = tokens_scale_inv.has_value();
  const bool is_mxfp8 = is_mxfp8_scaled(is_scaled, tokens);
  size_t sc_cols = 0;
  if (is_scaled) {
    NVTE_CHECK(recv_scale_inv.has_value(),
               "recv_scale_inv must be provided together with tokens_scale_inv");
    NVTE_CHECK(is_mxfp8, "EP dispatch currently supports only E4M3 MXFP8 block scaling");
    sc_cols = check_mxfp8_scale_pair(*tokens_scale_inv, *recv_scale_inv, T_flat, recv_pr, H,
                                     "recv_scale_inv");
  }

  auto tok_dtype = GetTransformerEngineDType(tokens.scalar_type());
  auto handle_mem_te = makeTransformerEngineTensor(
      handle_mem.data_ptr(), Shape{static_cast<size_t>(handle_mem.numel())}, DType::kByte);
  auto topk_idx_te =
      makeTransformerEngineTensor(topk_idx.data_ptr(), Shape{T_flat, topk_n}, idx_dtype);
  auto tokens_te =
      is_mxfp8 ? makeTransformerEngineTensor(tokens.data_ptr(), Shape{T_flat, H}, tok_dtype,
                                             nullptr, nullptr, tokens_scale_inv->data_ptr(),
                                             Shape{T_flat, sc_cols}, NVTE_MXFP8_1D_SCALING)
               : makeTransformerEngineTensor(tokens.data_ptr(), Shape{T_flat, H}, tok_dtype);
  auto topk_w_te =
      makeTransformerEngineTensor(topk_weights.data_ptr(), Shape{T_flat, topk_n}, DType::kFloat32);
  auto recv_tokens_te =
      is_mxfp8 ? makeTransformerEngineTensor(recv_tokens.data_ptr(), Shape{recv_pr, H}, tok_dtype,
                                             nullptr, nullptr, recv_scale_inv->data_ptr(),
                                             Shape{recv_pr, sc_cols}, NVTE_MXFP8_1D_SCALING)
               : makeTransformerEngineTensor(recv_tokens.data_ptr(), Shape{recv_pr, H}, tok_dtype);
  auto recv_topk_w_te =
      makeTransformerEngineTensor(recv_topk_weights.data_ptr(), Shape{recv_pr}, DType::kFloat32);

  auto layer_cfg = make_layer_cfg(top_k, dispatch_output_per_expert_alignment, idx_dtype);
  NVTECommWindow tokens_win = maybe_make_window(tokens);
  NVTECommWindow topk_w_win = maybe_make_window(topk_weights);
  NVTECommWindow recv_tokens_win = maybe_make_window(recv_tokens);
  NVTECommWindow recv_topk_w_win = maybe_make_window(recv_topk_weights);
  // Block-scaled zero-copy: the scale-inverse rides on the data tensor's window.
  // Send scales (tokens_scale_inv) stay staged like the send data; recv scales
  // are the one-sided write target and must be symm-mem-backed under zero-copy.
  if (is_scaled) {
    const NVTECommWindow tsi_win = maybe_make_window(*tokens_scale_inv);
    const NVTECommWindow rsi_win = maybe_make_window(*recv_scale_inv);
    tokens_win.scale_window = tsi_win.window;
    tokens_win.scale_offset = tsi_win.offset;
    recv_tokens_win.scale_window = rsi_win.window;
    recv_tokens_win.scale_offset = rsi_win.offset;
  }
  nvte_ep_dispatch(handle_mem_te.data(), topk_idx_te.data(), tokens_te.data(), tokens_win,
                   topk_w_te.data(), topk_w_win, recv_tokens_te.data(), recv_tokens_win,
                   recv_topk_w_te.data(), recv_topk_w_win, &layer_cfg, stream);
}

namespace {

// Non-eager path with caller-supplied recv buffers: routes through the fused NCCL count-mode
// dispatch (nvte_ep_prepare_and_dispatch) instead of a separate ep_prepare + ep_dispatch.
// tokens_per_expert is derived from the dispatch's own scan rather than a prior AllGather
// round trip; recv buffers are caller-owned (static capacity), so no allocation or host read.
// Received row order within an expert's block can differ from the AllGather-based path.
void ep_prepare_and_dispatch_fused(at::Tensor handle_mem, at::Tensor topk_idx, at::Tensor tokens,
                                   at::Tensor topk_weights, at::Tensor recv_tokens,
                                   at::Tensor recv_topk_weights, at::Tensor tokens_per_expert,
                                   at::Tensor total_recv_tokens, int64_t top_k,
                                   int64_t dispatch_output_per_expert_alignment,
                                   std::optional<at::Tensor> tokens_scale_inv,
                                   std::optional<at::Tensor> recv_scale_inv) {
  auto stream = at::cuda::getCurrentCUDAStream().stream();
  NVTE_CHECK(tokens.dim() >= 2, "tokens must be at least 2D [..., H]");
  NVTE_CHECK(topk_idx.dim() >= 2, "topk_idx must be at least 2D [..., top_k]");
  NVTE_CHECK(topk_weights.dim() >= 2, "topk_weights must be at least 2D [..., top_k]");
  NVTE_CHECK(recv_tokens.dim() >= 2, "recv_tokens must be at least 2D [..., recv_pr, H]");
  auto idx_dtype = get_contiguous_topk_idx_te_dtype(topk_idx);
  NVTE_CHECK(tokens.is_contiguous(), "tokens must be contiguous");
  NVTE_CHECK(topk_weights.is_contiguous(), "topk_weights must be contiguous");
  NVTE_CHECK(topk_weights.scalar_type() == at::kFloat, "topk_weights must be float32");
  NVTE_CHECK(recv_tokens.is_contiguous(), "recv_tokens must be contiguous");
  NVTE_CHECK(recv_topk_weights.is_contiguous(), "recv_topk_weights must be contiguous");
  NVTE_CHECK(recv_topk_weights.scalar_type() == at::kFloat, "recv_topk_weights must be float32");
  NVTE_CHECK(tokens_per_expert.is_contiguous(), "tokens_per_expert must be contiguous");
  NVTE_CHECK(
      tokens_per_expert.scalar_type() == at::kInt || tokens_per_expert.scalar_type() == at::kLong,
      "tokens_per_expert must be int32 or int64");
  NVTE_CHECK(total_recv_tokens.is_contiguous(), "total_recv_tokens must be contiguous");
  NVTE_CHECK(
      total_recv_tokens.scalar_type() == at::kInt || total_recv_tokens.scalar_type() == at::kLong,
      "total_recv_tokens must be int32 or int64");

  const size_t H = static_cast<size_t>(tokens.size(-1));
  const size_t T_flat = tokens.numel() / H;
  const size_t topk_n = static_cast<size_t>(topk_idx.size(-1));
  const size_t recv_pr = recv_tokens.numel() / H;

  NVTE_CHECK(static_cast<size_t>(topk_weights.size(-1)) == topk_n,
             "topk_weights last dim must equal topk_idx last dim");
  NVTE_CHECK(static_cast<size_t>(topk_idx.numel()) == T_flat * topk_n,
             "topk_idx token count must equal tokens token count");
  NVTE_CHECK(static_cast<size_t>(topk_weights.numel()) == T_flat * topk_n,
             "topk_weights token count must equal tokens token count");
  NVTE_CHECK(static_cast<size_t>(recv_topk_weights.numel()) == recv_pr,
             "recv_topk_weights total size must equal recv_tokens recv_pr");
  NVTE_CHECK(recv_tokens.scalar_type() == tokens.scalar_type(), "recv_tokens dtype (",
             c10::toString(recv_tokens.scalar_type()), ") must match tokens dtype (",
             c10::toString(tokens.scalar_type()), ")");
  check_symm_mem_required(recv_tokens, "recv_tokens");
  check_symm_mem_required(recv_topk_weights, "recv_topk_weights");

  const bool is_scaled = tokens_scale_inv.has_value();
  const bool is_mxfp8 = is_mxfp8_scaled(is_scaled, tokens);
  size_t sc_cols = 0;
  if (is_scaled) {
    NVTE_CHECK(recv_scale_inv.has_value(),
               "recv_scale_inv must be provided together with tokens_scale_inv");
    NVTE_CHECK(is_mxfp8, "EP dispatch currently supports only E4M3 MXFP8 block scaling");
    sc_cols = check_mxfp8_scale_pair(*tokens_scale_inv, *recv_scale_inv, T_flat, recv_pr, H,
                                     "recv_scale_inv");
  }

  auto tok_dtype = GetTransformerEngineDType(tokens.scalar_type());
  auto handle_mem_te = makeTransformerEngineTensor(
      handle_mem.data_ptr(), Shape{static_cast<size_t>(handle_mem.numel())}, DType::kByte);
  auto topk_idx_te =
      makeTransformerEngineTensor(topk_idx.data_ptr(), Shape{T_flat, topk_n}, idx_dtype);
  auto tokens_te =
      is_mxfp8 ? makeTransformerEngineTensor(tokens.data_ptr(), Shape{T_flat, H}, tok_dtype,
                                             nullptr, nullptr, tokens_scale_inv->data_ptr(),
                                             Shape{T_flat, sc_cols}, NVTE_MXFP8_1D_SCALING)
               : makeTransformerEngineTensor(tokens.data_ptr(), Shape{T_flat, H}, tok_dtype);
  auto topk_w_te =
      makeTransformerEngineTensor(topk_weights.data_ptr(), Shape{T_flat, topk_n}, DType::kFloat32);
  auto recv_tokens_te =
      is_mxfp8 ? makeTransformerEngineTensor(recv_tokens.data_ptr(), Shape{recv_pr, H}, tok_dtype,
                                             nullptr, nullptr, recv_scale_inv->data_ptr(),
                                             Shape{recv_pr, sc_cols}, NVTE_MXFP8_1D_SCALING)
               : makeTransformerEngineTensor(recv_tokens.data_ptr(), Shape{recv_pr, H}, tok_dtype);
  auto recv_topk_w_te =
      makeTransformerEngineTensor(recv_topk_weights.data_ptr(), Shape{recv_pr}, DType::kFloat32);
  auto tokens_per_expert_te = makeTransformerEngineTensor(
      tokens_per_expert.data_ptr(), Shape{static_cast<size_t>(tokens_per_expert.numel())},
      GetTransformerEngineDType(tokens_per_expert.scalar_type()));
  auto total_recv_tokens_te = makeTransformerEngineTensor(
      total_recv_tokens.data_ptr(), Shape{static_cast<size_t>(total_recv_tokens.numel())},
      GetTransformerEngineDType(total_recv_tokens.scalar_type()));

  NVTECommWindow tokens_win = maybe_make_window(tokens);
  NVTECommWindow topk_w_win = maybe_make_window(topk_weights);
  NVTECommWindow recv_tokens_win = maybe_make_window(recv_tokens);
  NVTECommWindow recv_topk_w_win = maybe_make_window(recv_topk_weights);
  if (is_scaled) {
    const NVTECommWindow tsi_win = maybe_make_window(*tokens_scale_inv);
    const NVTECommWindow rsi_win = maybe_make_window(*recv_scale_inv);
    tokens_win.scale_window = tsi_win.window;
    tokens_win.scale_offset = tsi_win.offset;
    recv_tokens_win.scale_window = rsi_win.window;
    recv_tokens_win.scale_offset = rsi_win.offset;
  }
  auto layer_cfg = make_layer_cfg(top_k, dispatch_output_per_expert_alignment, idx_dtype);
  nvte_ep_prepare_and_dispatch(
      handle_mem_te.data(), topk_idx_te.data(), tokens_te.data(), tokens_win, topk_w_te.data(),
      topk_w_win, recv_tokens_te.data(), recv_tokens_win, recv_topk_w_te.data(), recv_topk_w_win,
      tokens_per_expert_te.data(), total_recv_tokens_te.data(), &layer_cfg, stream);
}

}  // namespace

std::vector<at::Tensor> ep_prepare_and_dispatch(
    at::Tensor handle_mem, at::Tensor topk_idx, at::Tensor tokens, at::Tensor topk_weights,
    at::Tensor tokens_per_expert, at::Tensor total_recv_tokens, int64_t top_k,
    int64_t dispatch_output_per_expert_alignment, std::optional<at::Tensor> recv_tokens,
    std::optional<at::Tensor> recv_topk_weights, std::optional<at::Tensor> recv_scale_inv,
    std::optional<at::Tensor> tokens_scale_inv) {
  auto stream = at::cuda::getCurrentCUDAStream().stream();
  NVTE_CHECK(tokens.dim() == 2, "dispatch tokens must be 2D [T, H]");
  const bool is_scaled = tokens_scale_inv.has_value();
  // Eager sizes the recv outputs from the per-step count and allocates them here; a caller
  // that supplies them (non-eager) uses static recv capacity, so no count read is needed.
  const bool caller_omitted_recv = !recv_tokens.has_value();

  // Opt-in: the fused NCCL count-mode dispatch replaces the AllGather-based prepare + dispatch.
  // Off by default; the standard path stays unfused.
  static const bool fused_prepare_dispatch = [] {
    const char* env = std::getenv("NVTE_EP_FUSED_PREPARE_DISPATCH");
    const bool enabled = env != nullptr && env[0] == '1';
    if (enabled) {
      TORCH_WARN_ONCE(
          "NVTE_EP_FUSED_PREPARE_DISPATCH is set: fused prepare+dispatch only supports EP within a "
          "single NVLink domain.");
    }
    return enabled;
  }();

  if (fused_prepare_dispatch && !caller_omitted_recv) {
    ep_prepare_and_dispatch_fused(handle_mem, topk_idx, tokens, topk_weights, *recv_tokens,
                                  *recv_topk_weights, tokens_per_expert, total_recv_tokens, top_k,
                                  dispatch_output_per_expert_alignment, tokens_scale_inv,
                                  recv_scale_inv);
    return {};
  }

  ep_prepare(handle_mem, topk_idx, tokens_per_expert, top_k, dispatch_output_per_expert_alignment,
             total_recv_tokens);

  at::Tensor rt, rw, rsi;
  if (caller_omitted_recv) {
    // Prepare writes the per-step recv total straight into pinned host total_recv_tokens
    // (UVA), so a stream sync makes it host-readable with no D2H copy. Kept in one C++ op
    // so no Python runs between the count read and the dispatch launch below.
    NVTE_CHECK(total_recv_tokens.is_pinned(), "eager total_recv_tokens must be pinned host memory");
    NVTE_CHECK_CUDA(cudaStreamSynchronize(stream));
    const int64_t num_recv = *total_recv_tokens.data_ptr<int64_t>();
    // Recv outputs sized to the host count (eager forbids zero-copy, so plain allocations).
    const int64_t H = tokens.size(-1);
    rt = at::empty({num_recv, H}, tokens.options());
    rw = at::empty({num_recv}, topk_weights.options());
    if (is_scaled)
      rsi = at::empty({num_recv, tokens_scale_inv->size(-1)}, tokens_scale_inv->options());
  } else {
    rt = *recv_tokens;
    rw = *recv_topk_weights;
    if (is_scaled) {
      NVTE_CHECK(recv_scale_inv.has_value(),
                 "recv_scale_inv must be provided together with tokens_scale_inv");
      rsi = *recv_scale_inv;
    }
  }

  ep_dispatch(handle_mem, topk_idx, tokens, topk_weights, rt, rw, top_k,
              dispatch_output_per_expert_alignment, tokens_scale_inv,
              is_scaled ? std::optional<at::Tensor>(rsi) : std::nullopt);
  if (!caller_omitted_recv) return {};  // caller buffers were mutated in place
  if (is_scaled) return {rt, rw, rsi};
  return {rt, rw};
}

void ep_combine(at::Tensor handle_mem, at::Tensor expert_out, at::Tensor result, int64_t top_k,
                int64_t dispatch_output_per_expert_alignment, at::ScalarType topk_idx_dtype) {
  auto stream = at::cuda::getCurrentCUDAStream().stream();
  NVTE_CHECK(expert_out.dim() >= 2, "expert_out must be at least 2D [..., recv_pr, H]");
  NVTE_CHECK(result.dim() >= 2, "result must be at least 2D [..., H]");
  NVTE_CHECK(expert_out.is_contiguous(), "expert_out must be contiguous");

  const size_t H = static_cast<size_t>(expert_out.size(-1));
  const size_t recv_pr = expert_out.numel() / H;
  const size_t T_flat = result.numel() / H;
  NVTE_CHECK(static_cast<size_t>(result.size(-1)) == H,
             "result hidden dim must equal expert_out hidden dim");
  NVTE_CHECK(result.scalar_type() == expert_out.scalar_type(), "result dtype (",
             c10::toString(result.scalar_type()), ") must match expert_out dtype (",
             c10::toString(expert_out.scalar_type()), ")");
  check_symm_mem_required(expert_out, "expert_out");

  auto eo_dtype = GetTransformerEngineDType(expert_out.scalar_type());
  auto handle_mem_te = makeTransformerEngineTensor(
      handle_mem.data_ptr(), Shape{static_cast<size_t>(handle_mem.numel())}, DType::kByte);
  auto expert_out_te =
      makeTransformerEngineTensor(expert_out.data_ptr(), Shape{recv_pr, H}, eo_dtype);
  auto result_te = makeTransformerEngineTensor(result.data_ptr(), Shape{T_flat, H}, eo_dtype);

  NVTECommWindow expert_out_win = maybe_make_window(expert_out);
  auto layer_cfg = make_layer_cfg(top_k, dispatch_output_per_expert_alignment,
                                  get_topk_idx_te_dtype(topk_idx_dtype));
  nvte_ep_combine(handle_mem_te.data(), expert_out_te.data(), expert_out_win, result_te.data(),
                  &layer_cfg, stream);
}

void ep_dispatch_bwd(at::Tensor handle_mem, at::Tensor grad, at::Tensor g_recv_topk_weights,
                     at::Tensor grad_tokens, at::Tensor grad_topk_weights, int64_t top_k,
                     int64_t dispatch_output_per_expert_alignment, at::ScalarType topk_idx_dtype) {
  auto stream = at::cuda::getCurrentCUDAStream().stream();
  NVTE_CHECK(grad.dim() >= 2, "grad must be at least 2D [..., recv_pr, H]");
  NVTE_CHECK(grad_tokens.dim() >= 2, "grad_tokens must be at least 2D [..., H]");
  NVTE_CHECK(grad_topk_weights.dim() >= 2, "grad_topk_weights must be at least 2D [..., top_k]");
  NVTE_CHECK(grad.is_contiguous(), "grad must be contiguous");
  NVTE_CHECK(g_recv_topk_weights.is_contiguous(), "g_recv_topk_weights must be contiguous");

  const size_t H = static_cast<size_t>(grad.size(-1));
  const size_t recv_pr = grad.numel() / H;
  const size_t T_flat = grad_tokens.numel() / H;
  const size_t topk_n = static_cast<size_t>(grad_topk_weights.size(-1));
  NVTE_CHECK(static_cast<size_t>(g_recv_topk_weights.numel()) == recv_pr,
             "g_recv_topk_weights total size must equal grad recv_pr");
  NVTE_CHECK(static_cast<size_t>(grad_tokens.size(-1)) == H,
             "grad_tokens hidden dim must equal grad H");
  NVTE_CHECK(static_cast<size_t>(grad_topk_weights.numel()) == T_flat * topk_n,
             "grad_topk_weights numel (", grad_topk_weights.numel(),
             ") must equal T_flat * top_k (", T_flat * topk_n, ")");
  NVTE_CHECK(grad_tokens.scalar_type() == grad.scalar_type(), "grad_tokens dtype (",
             c10::toString(grad_tokens.scalar_type()), ") must match grad dtype (",
             c10::toString(grad.scalar_type()), ")");
  // Upstream grads are autograd-allocated, so they take the staged-copy path.

  auto g_dtype = GetTransformerEngineDType(grad.scalar_type());
  auto handle_mem_te = makeTransformerEngineTensor(
      handle_mem.data_ptr(), Shape{static_cast<size_t>(handle_mem.numel())}, DType::kByte);
  auto grad_te = makeTransformerEngineTensor(grad.data_ptr(), Shape{recv_pr, H}, g_dtype);
  auto g_recv_w_te =
      makeTransformerEngineTensor(g_recv_topk_weights.data_ptr(), Shape{recv_pr}, DType::kFloat32);
  auto grad_tokens_te =
      makeTransformerEngineTensor(grad_tokens.data_ptr(), Shape{T_flat, H}, g_dtype);
  auto grad_topk_w_te = makeTransformerEngineTensor(grad_topk_weights.data_ptr(),
                                                    Shape{T_flat, topk_n}, DType::kFloat32);

  NVTECommWindow grad_win = maybe_make_window(grad);
  NVTECommWindow g_recv_w_win = maybe_make_window(g_recv_topk_weights);
  auto layer_cfg = make_layer_cfg(top_k, dispatch_output_per_expert_alignment,
                                  get_topk_idx_te_dtype(topk_idx_dtype));
  nvte_ep_dispatch_bwd(handle_mem_te.data(), grad_te.data(), grad_win, g_recv_w_te.data(),
                       g_recv_w_win, grad_tokens_te.data(), grad_topk_w_te.data(), &layer_cfg,
                       stream);
}

void ep_combine_bwd(at::Tensor handle_mem, at::Tensor grad, at::Tensor grad_expert_out,
                    int64_t top_k, int64_t dispatch_output_per_expert_alignment,
                    at::ScalarType topk_idx_dtype, std::optional<at::Tensor> grad_scale_inv,
                    std::optional<at::Tensor> grad_expert_out_scale_inv) {
  auto stream = at::cuda::getCurrentCUDAStream().stream();
  NVTE_CHECK(grad.dim() >= 2, "grad must be at least 2D [..., H]");
  NVTE_CHECK(grad_expert_out.dim() >= 2, "grad_expert_out must be at least 2D [..., recv_pr, H]");
  NVTE_CHECK(grad.is_contiguous(), "grad must be contiguous");
  NVTE_CHECK(grad_expert_out.is_contiguous(), "grad_expert_out must be contiguous");

  const size_t H = static_cast<size_t>(grad.size(-1));
  const size_t T_flat = grad.numel() / H;
  const size_t recv_pr = grad_expert_out.numel() / H;
  NVTE_CHECK(static_cast<size_t>(grad_expert_out.size(-1)) == H,
             "grad_expert_out hidden dim must match grad H");
  NVTE_CHECK(grad_expert_out.scalar_type() == grad.scalar_type(), "grad_expert_out dtype (",
             c10::toString(grad_expert_out.scalar_type()), ") must match grad dtype (",
             c10::toString(grad.scalar_type()), ")");
  // grad is autograd-allocated (staged-copy path); grad_expert_out is the
  // EpBuffer-owned scatter target and must be symm-mem in zero-copy mode.
  check_symm_mem_required(grad_expert_out, "grad_expert_out");

  // Block-scaled (MXFP8) backward: grad/grad_expert_out carry e4m3 data and the scale
  // tensors carry the unswizzled e8m0 scale-inverses [., H/block]; the reverse-direction
  // dispatch forwards them like the forward path. is_mxfp8 is split from is_scaled so
  // future block-scaled recipes can reuse the plumbing; only MXFP8 is supported for now.
  const bool is_scaled = grad_scale_inv.has_value();
  const bool is_mxfp8 = is_mxfp8_scaled(is_scaled, grad);
  size_t sc_cols = 0;
  if (is_scaled) {
    NVTE_CHECK(grad_expert_out_scale_inv.has_value(),
               "grad_expert_out_scale_inv must be provided together with grad_scale_inv");
    NVTE_CHECK(is_mxfp8, "EP combine backward currently supports only E4M3 MXFP8 block scaling");
    sc_cols = check_mxfp8_scale_pair(*grad_scale_inv, *grad_expert_out_scale_inv, T_flat, recv_pr,
                                     H, "grad_expert_out_scale_inv");
  }

  auto g_dtype = GetTransformerEngineDType(grad.scalar_type());
  auto handle_mem_te = makeTransformerEngineTensor(
      handle_mem.data_ptr(), Shape{static_cast<size_t>(handle_mem.numel())}, DType::kByte);
  auto grad_te = is_mxfp8
                     ? makeTransformerEngineTensor(grad.data_ptr(), Shape{T_flat, H}, g_dtype,
                                                   nullptr, nullptr, grad_scale_inv->data_ptr(),
                                                   Shape{T_flat, sc_cols}, NVTE_MXFP8_1D_SCALING)
                     : makeTransformerEngineTensor(grad.data_ptr(), Shape{T_flat, H}, g_dtype);
  auto grad_expert_out_te =
      is_mxfp8
          ? makeTransformerEngineTensor(grad_expert_out.data_ptr(), Shape{recv_pr, H}, g_dtype,
                                        nullptr, nullptr, grad_expert_out_scale_inv->data_ptr(),
                                        Shape{recv_pr, sc_cols}, NVTE_MXFP8_1D_SCALING)
          : makeTransformerEngineTensor(grad_expert_out.data_ptr(), Shape{recv_pr, H}, g_dtype);

  // grad is autograd-allocated (staged); grad_expert_out resolves to a symm-mem
  // window in zero-copy mode, else kNoWindow for the staged path.
  NVTECommWindow grad_win = maybe_make_window(grad);
  NVTECommWindow grad_expert_out_win = maybe_make_window(grad_expert_out);
  // Block-scaled zero-copy: the scale-inverse rides on the data tensor's window,
  // mirroring the forward dispatch. Send scales stay staged like the send data;
  // recv scales are the one-sided write target and must be symm-mem-backed.
  if (is_scaled) {
    const NVTECommWindow gsi_win = maybe_make_window(*grad_scale_inv);
    const NVTECommWindow gesi_win = maybe_make_window(*grad_expert_out_scale_inv);
    grad_win.scale_window = gsi_win.window;
    grad_win.scale_offset = gsi_win.offset;
    grad_expert_out_win.scale_window = gesi_win.window;
    grad_expert_out_win.scale_offset = gesi_win.offset;
  }
  auto layer_cfg = make_layer_cfg(top_k, dispatch_output_per_expert_alignment,
                                  get_topk_idx_te_dtype(topk_idx_dtype));
  nvte_ep_combine_bwd(handle_mem_te.data(), grad_te.data(), grad_win, grad_expert_out_te.data(),
                      grad_expert_out_win, &layer_cfg, stream);
}

// Fresh per-call scratch for the overlapped GEMMs, sized for the group by
// nvte_ep_overlap_workspace_size. Allocated per call like the op's other IO tensors and kept alive
// by the stream until the async GEMM completes; under graph capture it is served from the graph
// pool, as those IO tensors are.
at::Tensor overlap_workspace(int64_t hidden_dim, int64_t ffn_dim, int64_t num_local_experts,
                             int64_t rows, bool with_weight_grad, bool mxfp8,
                             const NVTEEpLayerConfig& layer_cfg, const at::Tensor& like) {
  size_t bytes = 0;
  {
    // The sizing queries the CuTeDSL layouts through Python, which takes the GIL itself.
    py::gil_scoped_release release;
    bytes = nvte_ep_overlap_workspace_size(hidden_dim, ffn_dim, num_local_experts, rows,
                                           with_weight_grad, mxfp8, &layer_cfg);
  }
  return at::empty({static_cast<int64_t>(bytes)}, like.options().dtype(at::kByte));
}

// MXFP8 operands are MXFP8 tensors (their data, scales and scale layout travel with them), BF16
// ones torch tensors; every operand of a call is of the one kind. The weights are
// [experts, out_features, in_features].
void ep_dispatch_gemm_fwd(at::Tensor handle_mem, at::Tensor topk_idx, py::object tokens,
                          at::Tensor topk_weights, py::object weight, py::object recv_tokens,
                          at::Tensor recv_topk_weights, at::Tensor tokens_per_expert,
                          at::Tensor expert_token_offsets, at::Tensor gemm_out, py::object act_out,
                          int64_t top_k, int64_t dispatch_output_per_expert_alignment,
                          std::optional<at::Tensor> total_recv_tokens, bool symm_input) {
  check_cuda_operands({{"handle_mem", operand(handle_mem)},
                       {"topk_idx", operand(topk_idx)},
                       {"topk_weights", operand(topk_weights)},
                       {"recv_topk_weights", operand(recv_topk_weights)},
                       {"tokens_per_expert", operand(tokens_per_expert)},
                       {"expert_token_offsets", operand(expert_token_offsets)},
                       {"gemm_out", operand(gemm_out)}});
  check_cuda_object("tokens", tokens);
  check_cuda_object("weight", weight);
  check_cuda_object("recv_tokens", recv_tokens);
  check_cuda_object("act_out", act_out);
  auto stream = at::cuda::getCurrentCUDAStream().stream();
  const bool mxfp8 = is_mxfp8_object(tokens);
  NVTE_CHECK(is_mxfp8_object(weight) == mxfp8 && is_mxfp8_object(recv_tokens) == mxfp8 &&
                 is_mxfp8_object(act_out) == mxfp8,
             "pass all of tokens, weight, recv_tokens and act_out as MXFP8 tensors, or none");
  NVTE_CHECK(!total_recv_tokens.has_value() || total_recv_tokens->is_pinned() ||
                 (total_recv_tokens->is_cuda() &&
                  total_recv_tokens->device().index() == c10::cuda::current_device()),
             "total_recv_tokens must be pinned host memory or on the current CUDA device");
  NVTE_CHECK(gemm_out.is_contiguous(), "gemm_out must be contiguous");
  auto tokens_te = compact_scales_operand(tokens);
  NVTE_CHECK(tokens_te.shape().ndim == 2, "tokens must be [num_tokens, hidden]");
  auto weight_te = weight_operand(weight, tokens_per_expert.numel(), tokens_te.shape().data[1]);
  auto recv_tokens_te = operand_tensor(recv_tokens);
  auto act_out_te = operand_tensor(act_out);
  const NVTEShape tokens_shape = tokens_te.shape();
  const NVTEShape weight_shape = weight_te.shape();
  const NVTEShape recv_shape = recv_tokens_te.shape();
  const NVTEShape act_shape = act_out_te.shape();
  const int64_t hidden = tokens_shape.ndim == 2 ? tokens_shape.data[1] : 0;
  NVTE_CHECK(tokens_shape.ndim == 2 && weight_shape.ndim == 3 && weight_shape.data[1] % 2 == 0 &&
                 weight_shape.data[2] == static_cast<size_t>(hidden),
             "tokens must be [num_tokens, hidden] and weight [experts, 2 * ffn, hidden]");
  const int64_t num_experts = weight_shape.data[0];
  const int64_t ffn = weight_shape.data[1] / 2;
  const int64_t recv_rows = recv_shape.ndim == 2 ? recv_shape.data[0] : 0;
  NVTE_CHECK(recv_shape.ndim == 2 && recv_shape.data[1] == static_cast<size_t>(hidden) &&
                 recv_topk_weights.numel() == recv_rows && gemm_out.dim() == 2 &&
                 gemm_out.size(0) == recv_rows && gemm_out.size(1) == 2 * ffn &&
                 act_shape.ndim == 2 && act_shape.data[0] == static_cast<size_t>(recv_rows) &&
                 act_shape.data[1] == static_cast<size_t>(ffn),
             "recv_tokens, recv_topk_weights, gemm_out and act_out must have the rows of the "
             "recv buffer and the hidden, 2 * ffn and ffn columns of the operands");
  check_dense_cuda(tokens_per_expert, "tokens_per_expert");
  check_dense_cuda(expert_token_offsets, "expert_token_offsets");
  check_dense_cuda(topk_weights, "topk_weights");
  check_dense_cuda(recv_topk_weights, "recv_topk_weights");
  auto handle_mem_te = makeTransformerEngineTensor(handle_mem);
  auto topk_idx_te = makeTransformerEngineTensor(topk_idx);
  auto topk_weights_te = makeTransformerEngineTensor(topk_weights);
  auto recv_topk_weights_te = makeTransformerEngineTensor(recv_topk_weights);
  auto tokens_per_expert_te = makeTransformerEngineTensor(tokens_per_expert);
  auto gemm_out_te = makeTransformerEngineTensor(gemm_out);
  auto expert_token_offsets_te = makeTransformerEngineTensor(expert_token_offsets);
  // Eager: the prepare before this call wrote the total and the expert starts.
  TensorWrapper total_recv_tokens_te;
  if (total_recv_tokens.has_value()) {
    total_recv_tokens_te = makeTransformerEngineTensor(*total_recv_tokens);
  }
  const NVTECommWindow tokens_win = symm_input ? make_input_window(tokens) : kNoWindow;
  auto layer_cfg = make_layer_cfg(top_k, dispatch_output_per_expert_alignment,
                                  get_contiguous_topk_idx_te_dtype(topk_idx));
  // Forward: no weight gradient.
  auto workspace_t = overlap_workspace(hidden, ffn, num_experts, recv_rows, false, mxfp8, layer_cfg,
                                       tokens_per_expert);
  auto workspace_te = makeTransformerEngineTensor(workspace_t);
  {
    py::gil_scoped_release release;
    nvte_ep_dispatch_gemm_fwd(
        handle_mem_te.data(), topk_idx_te.data(), tokens_te.data(), tokens_win,
        topk_weights_te.data(), weight_te.data(), recv_tokens_te.data(),
        recv_topk_weights_te.data(), gemm_out_te.data(), act_out_te.data(),
        tokens_per_expert_te.data(), expert_token_offsets_te.data(),
        total_recv_tokens.has_value() ? total_recv_tokens_te.data() : nullptr, workspace_te.data(),
        NVTE_Activation_Type::SWIGLU, &layer_cfg, stream);
  }
}

void ep_combine_gemm_fwd(at::Tensor handle_mem, py::object gemm_in, at::Tensor expert_token_offsets,
                         py::object weight, at::Tensor expert_out, at::Tensor result, int64_t top_k,
                         int64_t dispatch_output_per_expert_alignment,
                         at::ScalarType topk_idx_dtype,
                         std::optional<at::Tensor> recv_topk_weights) {
  check_cuda_operands({{"handle_mem", operand(handle_mem)},
                       {"expert_token_offsets", operand(expert_token_offsets)},
                       {"expert_out", operand(expert_out)},
                       {"result", operand(result)},
                       {"recv_topk_weights", operand(recv_topk_weights)}});
  check_cuda_object("gemm_in", gemm_in);
  check_cuda_object("weight", weight);
  auto stream = at::cuda::getCurrentCUDAStream().stream();
  const bool mxfp8 = is_mxfp8_object(gemm_in);
  NVTE_CHECK(is_mxfp8_object(weight) == mxfp8,
             "pass gemm_in and weight as MXFP8 tensors, or both as torch tensors");
  NVTE_CHECK(expert_out.is_contiguous() && result.is_contiguous(), "operands must be contiguous");
  auto gemm_in_te = operand_tensor(gemm_in);
  NVTE_CHECK(gemm_in_te.shape().ndim == 2, "gemm_in must be [rows, ffn]");
  auto weight_te =
      weight_operand(weight, num_experts_of(expert_token_offsets), gemm_in_te.shape().data[1]);
  const NVTEShape gemm_in_shape = gemm_in_te.shape();
  const NVTEShape weight_shape = weight_te.shape();
  NVTE_CHECK(gemm_in_shape.ndim == 2 && weight_shape.ndim == 3 &&
                 weight_shape.data[2] == gemm_in_shape.data[1] && expert_out.dim() == 2 &&
                 expert_out.size(0) == static_cast<int64_t>(gemm_in_shape.data[0]) &&
                 expert_out.size(1) == static_cast<int64_t>(weight_shape.data[1]) &&
                 result.dim() == 2 && result.size(1) == static_cast<int64_t>(weight_shape.data[1]),
             "gemm_in must be [rows, ffn], weight [experts, hidden, ffn], expert_out [rows, "
             "hidden] and result [num_tokens, hidden]");
  check_dense_cuda(expert_token_offsets, "expert_token_offsets");
  auto handle_mem_te = makeTransformerEngineTensor(handle_mem);
  TensorWrapper recv_topk_weights_te;
  if (recv_topk_weights.has_value()) {
    check_dense_cuda(*recv_topk_weights, "recv_topk_weights");
    recv_topk_weights_te = makeTransformerEngineTensor(*recv_topk_weights);
  }
  auto expert_token_offsets_te = makeTransformerEngineTensor(expert_token_offsets);
  auto expert_out_te = makeTransformerEngineTensor(expert_out);
  auto result_te = makeTransformerEngineTensor(result);
  auto layer_cfg = make_layer_cfg(top_k, dispatch_output_per_expert_alignment,
                                  get_topk_idx_te_dtype(topk_idx_dtype));
  // FC2 weight is [experts, hidden, ffn]; the combine GEMM has no weight gradient.
  auto workspace_t =
      overlap_workspace(weight_shape.data[1], weight_shape.data[2], weight_shape.data[0],
                        gemm_in_shape.data[0], false, mxfp8, layer_cfg, expert_token_offsets);
  auto workspace_te = makeTransformerEngineTensor(workspace_t);
  py::gil_scoped_release release;
  nvte_ep_combine_gemm_fwd(handle_mem_te.data(), gemm_in_te.data(),
                           recv_topk_weights.has_value() ? recv_topk_weights_te.data() : nullptr,
                           expert_token_offsets_te.data(), weight_te.data(), expert_out_te.data(),
                           result_te.data(), workspace_te.data(), &layer_cfg, stream);
}

// MXFP8: the weight and act_out are columnwise with GEMM-swizzled scales; grad_result is rowwise
// with compact scales, grad_expert_out rowwise with compact scales and columnwise when the weight
// gradient is computed, and grad_gemm_out rowwise with swizzled scales. The columnwise
// grad_gemm_out and act_out, the weight gradient operands, are written when given. deterministic
// reduces the routing-weight gradient in a fixed order.
void ep_combine_gemm_bwd(at::Tensor handle_mem, py::object grad_result, at::Tensor gemm_out,
                         at::Tensor recv_topk_weights, at::Tensor expert_token_offsets,
                         py::object weight, py::object grad_expert_out, py::object grad_gemm_out,
                         at::Tensor grad_recv_topk_weights, int64_t top_k,
                         int64_t dispatch_output_per_expert_alignment,
                         at::ScalarType topk_idx_dtype, std::optional<py::object> act_out,
                         std::optional<py::object> wgrad_input,
                         std::optional<at::Tensor> weight_grad, bool accumulate_weight_grad,
                         bool symm_input, bool deterministic) {
  check_cuda_operands({{"handle_mem", operand(handle_mem)},
                       {"gemm_out", operand(gemm_out)},
                       {"recv_topk_weights", operand(recv_topk_weights)},
                       {"expert_token_offsets", operand(expert_token_offsets)},
                       {"grad_recv_topk_weights", operand(grad_recv_topk_weights)},
                       {"weight_grad", operand(weight_grad)}});
  check_cuda_object("grad_result", grad_result);
  check_cuda_object("weight", weight);
  check_cuda_object("grad_expert_out", grad_expert_out);
  check_cuda_object("grad_gemm_out", grad_gemm_out);
  check_cuda_object("act_out", act_out);
  check_cuda_object("wgrad_input", wgrad_input);
  auto stream = at::cuda::getCurrentCUDAStream().stream();
  NVTE_CHECK(gemm_out.is_contiguous(), "gemm_out must be contiguous");
  check_dense_cuda(expert_token_offsets, "expert_token_offsets");
  check_dense_cuda(grad_recv_topk_weights, "grad_recv_topk_weights");
  const bool mxfp8 = is_mxfp8_object(grad_result);
  NVTE_CHECK(is_mxfp8_object(weight) == mxfp8 && is_mxfp8_object(grad_expert_out) == mxfp8 &&
                 is_mxfp8_object(grad_gemm_out) == mxfp8 && (mxfp8 || !act_out.has_value()) &&
                 (!act_out.has_value() || is_mxfp8_object(*act_out)) &&
                 (!wgrad_input.has_value() || is_mxfp8_object(*wgrad_input) == mxfp8),
             "pass all of the operands as MXFP8 tensors, or all as torch tensors");
  auto handle_mem_te = makeTransformerEngineTensor(handle_mem);
  auto grad_result_te = compact_scales_operand(grad_result);
  auto gemm_out_te = makeTransformerEngineTensor(gemm_out);
  auto recv_topk_weights_te = makeTransformerEngineTensor(recv_topk_weights);
  auto expert_token_offsets_te = makeTransformerEngineTensor(expert_token_offsets);
  auto grad_expert_out_te = operand_tensor(grad_expert_out);
  auto grad_gemm_out_te = operand_tensor(grad_gemm_out);
  auto grad_recv_topk_weights_te = makeTransformerEngineTensor(grad_recv_topk_weights);
  TensorWrapper act_out_te;
  if (act_out.has_value()) {
    act_out_te = operand_tensor(*act_out);
  }
  // The weight is [experts, hidden, ffn], and grad_gemm_out is [rows, 2 * ffn].
  NVTE_CHECK(grad_gemm_out_te.shape().ndim == 2, "grad_gemm_out must be [rows, 2 * ffn]");
  auto weight_te = weight_operand(weight, num_experts_of(expert_token_offsets),
                                  mxfp8 ? grad_gemm_out_te.shape().data[1] / 2 : 0);
  WeightGradTensors wgrad(wgrad_input, weight_grad);
  const NVTECommWindow grad_result_win = symm_input ? make_input_window(grad_result) : kNoWindow;
  auto layer_cfg = make_layer_cfg(top_k, dispatch_output_per_expert_alignment,
                                  get_topk_idx_te_dtype(topk_idx_dtype),
                                  /*allow_nondeterministic=*/!deterministic);
  // FC2 weight is [experts, hidden, ffn]; size the wgrad region when a weight gradient is written.
  const NVTEShape weight_shape = weight_te.shape();
  auto workspace_t =
      overlap_workspace(weight_shape.data[1], weight_shape.data[2], weight_shape.data[0],
                        grad_expert_out_te.shape().data[0], weight_grad.has_value(), mxfp8,
                        layer_cfg, expert_token_offsets);
  auto workspace_te = makeTransformerEngineTensor(workspace_t);
  py::gil_scoped_release release;
  nvte_ep_combine_gemm_bwd(
      handle_mem_te.data(), grad_result_te.data(), grad_result_win, gemm_out_te.data(),
      recv_topk_weights_te.data(), expert_token_offsets_te.data(), weight_te.data(), wgrad.input(),
      grad_expert_out_te.data(), grad_gemm_out_te.data(), grad_recv_topk_weights_te.data(),
      act_out.has_value() ? act_out_te.data() : nullptr, wgrad.output(), accumulate_weight_grad,
      workspace_te.data(), NVTE_Activation_Type::SWIGLU, &layer_cfg, stream);
}

// MXFP8: the weight is columnwise with GEMM-swizzled scales, grad_gemm_out has swizzled scales and
// is columnwise as well when the weight gradient is computed. wgrad_input is the columnwise input
// of the weight gradient; when it also holds the rowwise data (compact scales), the call writes the
// columnwise data from there.
void ep_dispatch_gemm_bwd(at::Tensor handle_mem, py::object grad_gemm_out,
                          at::Tensor grad_recv_topk_weights, at::Tensor expert_token_offsets,
                          py::object weight, at::Tensor grad_recv_tokens, at::Tensor grad_tokens,
                          at::Tensor grad_topk_weights, int64_t top_k,
                          int64_t dispatch_output_per_expert_alignment,
                          at::ScalarType topk_idx_dtype, std::optional<py::object> wgrad_input,
                          std::optional<at::Tensor> weight_grad, bool accumulate_weight_grad) {
  check_cuda_operands({{"handle_mem", operand(handle_mem)},
                       {"grad_recv_topk_weights", operand(grad_recv_topk_weights)},
                       {"expert_token_offsets", operand(expert_token_offsets)},
                       {"grad_recv_tokens", operand(grad_recv_tokens)},
                       {"grad_tokens", operand(grad_tokens)},
                       {"grad_topk_weights", operand(grad_topk_weights)},
                       {"weight_grad", operand(weight_grad)}});
  check_cuda_object("grad_gemm_out", grad_gemm_out);
  check_cuda_object("weight", weight);
  check_cuda_object("wgrad_input", wgrad_input);
  auto stream = at::cuda::getCurrentCUDAStream().stream();
  NVTE_CHECK(grad_recv_tokens.is_contiguous(), "grad_recv_tokens must be contiguous");
  check_dense_cuda(expert_token_offsets, "expert_token_offsets");
  check_dense_cuda(grad_recv_topk_weights, "grad_recv_topk_weights");
  check_dense_cuda(grad_tokens, "grad_tokens");
  check_dense_cuda(grad_topk_weights, "grad_topk_weights");
  const bool mxfp8 = is_mxfp8_object(grad_gemm_out);
  NVTE_CHECK(is_mxfp8_object(weight) == mxfp8 &&
                 (!wgrad_input.has_value() || is_mxfp8_object(*wgrad_input) == mxfp8),
             "pass all of the operands as MXFP8 tensors, or all as torch tensors");
  auto handle_mem_te = makeTransformerEngineTensor(handle_mem);
  auto grad_gemm_out_te = operand_tensor(grad_gemm_out);
  auto grad_recv_topk_weights_te = makeTransformerEngineTensor(grad_recv_topk_weights);
  auto expert_token_offsets_te = makeTransformerEngineTensor(expert_token_offsets);
  NVTE_CHECK(grad_recv_tokens.dim() == 2, "grad_recv_tokens must be [rows, hidden]");
  auto weight_te =
      weight_operand(weight, num_experts_of(expert_token_offsets), grad_recv_tokens.size(1));
  auto grad_recv_tokens_te = makeTransformerEngineTensor(grad_recv_tokens);
  auto grad_tokens_te = makeTransformerEngineTensor(grad_tokens);
  auto grad_topk_weights_te = makeTransformerEngineTensor(grad_topk_weights);
  WeightGradTensors wgrad(wgrad_input, weight_grad);
  auto layer_cfg = make_layer_cfg(top_k, dispatch_output_per_expert_alignment,
                                  get_topk_idx_te_dtype(topk_idx_dtype));
  // FC1 weight is [experts, 2 * ffn, hidden]; size the wgrad region when a weight gradient is
  // written.
  const NVTEShape weight_shape = weight_te.shape();
  auto workspace_t =
      overlap_workspace(weight_shape.data[2], weight_shape.data[1] / 2, weight_shape.data[0],
                        grad_gemm_out_te.shape().data[0], weight_grad.has_value(), mxfp8, layer_cfg,
                        expert_token_offsets);
  auto workspace_te = makeTransformerEngineTensor(workspace_t);
  py::gil_scoped_release release;
  nvte_ep_dispatch_gemm_bwd(handle_mem_te.data(), grad_gemm_out_te.data(),
                            grad_recv_topk_weights_te.data(), expert_token_offsets_te.data(),
                            weight_te.data(), wgrad.input(), grad_recv_tokens_te.data(),
                            grad_tokens_te.data(), grad_topk_weights_te.data(), wgrad.output(),
                            accumulate_weight_grad, workspace_te.data(), &layer_cfg, stream);
}

void register_ep_bindings(pybind11::module_& m) {
  namespace py = pybind11;
  m.def("ep_initialize", &ep_initialize,
        "Initialize the EP backend; borrows torch's NCCL comm pointed to by ``comm_ptr``.",
        py::arg("comm_ptr"), py::arg("group_name"), py::arg("num_experts"),
        py::arg("max_tokens_per_rank"), py::arg("max_recv_tokens_per_rank"), py::arg("hidden_dim"),
        py::arg("max_num_sms") = 0, py::arg("max_token_dtype"), py::arg("zero_copy") = false,
        py::arg("num_topk") = 0, py::arg("drop_on_overflow") = false,
        py::arg("dispatch_fwd_num_sms") = 0, py::arg("combine_fwd_num_sms") = 0,
        py::arg("dispatch_bwd_num_sms") = 0, py::arg("combine_bwd_num_sms") = 0,
        py::arg("dispatch_chunk_tokens") = 0, py::arg("combine_chunk_hidden") = 0,
        py::arg("combine_push_last_chunk_sms") = 0, py::arg("combine_reduce_last_chunk_sms") = 0);
  m.def("ep_finalize", &ep_finalize, "Tear down the EP backend. Idempotent.",
        py::call_guard<py::gil_scoped_release>());
  m.def("ep_get_zero_copy", &ep_get_zero_copy, "Return the current EP zero-copy toggle state.");
  m.def("ep_zero_copy_supported", &ep_zero_copy_supported,
        "Return True when the extension was built with NCCL symm-mem (zero-copy) support.");
  m.def("ep_handle_mem_size", &ep_handle_mem_size,
        "Return the handle_mem byte size for the given layer config.", py::arg("top_k"),
        py::arg("dispatch_output_per_expert_alignment") = 0);
  m.def("ep_prepare", &ep_prepare, "EP prepare", py::arg("handle_mem"), py::arg("topk_idx"),
        py::arg("tokens_per_expert"), py::arg("top_k"),
        py::arg("dispatch_output_per_expert_alignment"), py::arg("total_recv_tokens"),
        py::arg("expert_offsets") = std::nullopt, py::call_guard<py::gil_scoped_release>());
  m.def("ep_dispatch", &ep_dispatch, "EP dispatch", py::arg("handle_mem"), py::arg("topk_idx"),
        py::arg("tokens"), py::arg("topk_weights"), py::arg("recv_tokens"),
        py::arg("recv_topk_weights"), py::arg("top_k"),
        py::arg("dispatch_output_per_expert_alignment"), py::arg("tokens_scale_inv") = std::nullopt,
        py::arg("recv_scale_inv") = std::nullopt, py::call_guard<py::gil_scoped_release>());
  m.def("ep_prepare_and_dispatch", &ep_prepare_and_dispatch, "Fused EP prepare + dispatch",
        py::arg("handle_mem"), py::arg("topk_idx"), py::arg("tokens"), py::arg("topk_weights"),
        py::arg("tokens_per_expert"), py::arg("total_recv_tokens"), py::arg("top_k"),
        py::arg("dispatch_output_per_expert_alignment"), py::arg("recv_tokens") = std::nullopt,
        py::arg("recv_topk_weights") = std::nullopt, py::arg("recv_scale_inv") = std::nullopt,
        py::arg("tokens_scale_inv") = std::nullopt, py::call_guard<py::gil_scoped_release>());
  m.def("ep_combine", &ep_combine, "EP combine", py::arg("handle_mem"), py::arg("expert_out"),
        py::arg("result"), py::arg("top_k"), py::arg("dispatch_output_per_expert_alignment"),
        py::arg("topk_idx_dtype"), py::call_guard<py::gil_scoped_release>());
  m.def("ep_dispatch_gemm_fwd", &ep_dispatch_gemm_fwd,
        "EP dispatch overlapped with the first GEMM; writes the expert layout expert_token_offsets",
        py::arg("handle_mem"), py::arg("topk_idx"), py::arg("tokens"), py::arg("topk_weights"),
        py::arg("weight"), py::arg("recv_tokens"), py::arg("recv_topk_weights"),
        py::arg("tokens_per_expert"), py::arg("expert_token_offsets"), py::arg("gemm_out"),
        py::arg("act_out"), py::arg("top_k"), py::arg("dispatch_output_per_expert_alignment"),
        py::arg("total_recv_tokens") = std::nullopt, py::arg("symm_input") = false);
  m.def("ep_combine_gemm_fwd", &ep_combine_gemm_fwd, "EP second GEMM overlapped with the combine",
        py::arg("handle_mem"), py::arg("gemm_in"), py::arg("expert_token_offsets"),
        py::arg("weight"), py::arg("expert_out"), py::arg("result"), py::arg("top_k"),
        py::arg("dispatch_output_per_expert_alignment"), py::arg("topk_idx_dtype"),
        py::arg("recv_topk_weights") = std::nullopt);
  m.def("ep_combine_gemm_bwd", &ep_combine_gemm_bwd,
        "Backward of the second GEMM and the combine, with the activation backward",
        py::arg("handle_mem"), py::arg("grad_result"), py::arg("gemm_out"),
        py::arg("recv_topk_weights"), py::arg("expert_token_offsets"), py::arg("weight"),
        py::arg("grad_expert_out"), py::arg("grad_gemm_out"), py::arg("grad_recv_topk_weights"),
        py::arg("top_k"), py::arg("dispatch_output_per_expert_alignment"),
        py::arg("topk_idx_dtype"), py::arg("act_out") = std::nullopt,
        py::arg("wgrad_input") = std::nullopt, py::arg("weight_grad") = std::nullopt,
        py::arg("accumulate_weight_grad") = false, py::arg("symm_input") = false,
        py::arg("deterministic") = true);
  m.def("ep_dispatch_gemm_bwd", &ep_dispatch_gemm_bwd,
        "Backward of the first GEMM and the dispatch", py::arg("handle_mem"),
        py::arg("grad_gemm_out"), py::arg("grad_recv_topk_weights"),
        py::arg("expert_token_offsets"), py::arg("weight"), py::arg("grad_recv_tokens"),
        py::arg("grad_tokens"), py::arg("grad_topk_weights"), py::arg("top_k"),
        py::arg("dispatch_output_per_expert_alignment"), py::arg("topk_idx_dtype"),
        py::arg("wgrad_input") = std::nullopt, py::arg("weight_grad") = std::nullopt,
        py::arg("accumulate_weight_grad") = false);
  m.def("ep_dispatch_bwd", &ep_dispatch_bwd, "EP dispatch backward", py::arg("handle_mem"),
        py::arg("grad"), py::arg("g_recv_topk_weights"), py::arg("grad_tokens"),
        py::arg("grad_topk_weights"), py::arg("top_k"),
        py::arg("dispatch_output_per_expert_alignment"), py::arg("topk_idx_dtype"),
        py::call_guard<py::gil_scoped_release>());
  m.def("ep_combine_bwd", &ep_combine_bwd, "EP combine backward", py::arg("handle_mem"),
        py::arg("grad"), py::arg("grad_expert_out"), py::arg("top_k"),
        py::arg("dispatch_output_per_expert_alignment"), py::arg("topk_idx_dtype"),
        py::arg("grad_scale_inv") = std::nullopt,
        py::arg("grad_expert_out_scale_inv") = std::nullopt,
        py::call_guard<py::gil_scoped_release>());
}

}  // namespace transformer_engine::pytorch

#endif  // NVTE_WITH_NCCL_EP
