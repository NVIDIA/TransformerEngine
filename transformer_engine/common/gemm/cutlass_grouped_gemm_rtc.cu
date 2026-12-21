/*************************************************************************
 * Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * See LICENSE for license information.
 ************************************************************************/

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstring>
#include <map>
#include <mutex>
#include <utility>
#include <vector>

#include "cutlass/gemm/kernel/nvte_grouped_gemm_traits.hpp"
#include "cutlass_grouped_gemm_rtc.h"
#include "cutlass_grouped_gemm_rtc_kernel.h"
#include "nvte/grouped.hpp"
#include "ppu_adaptive_tile.hpp"
#include "te_profiling_interface.h"
#include "v900_mx_pack.cuh"

namespace transformer_engine::grouped_gemm_rtc {
namespace {
constexpr size_t kCPUWorkSpaceSize = 4 * 1024 * 1024;

// A slot stays reserved while the host reads its shapes. Its event also
// protects the pinned memory until the asynchronous H2D copy has consumed it.
constexpr unsigned kHostWsSlots = 8;
constexpr size_t kHostWsSlotSize = kCPUWorkSpaceSize / kHostWsSlots;

struct StagingSlot {
  std::mutex mutex;
  cudaEvent_t copied = nullptr;
  bool copy_pending = false;
};
}  // namespace

struct DeviceWorkspace {
  std::once_flag init;
  std::atomic<unsigned> next{0};
  StagingSlot slots[kHostWsSlots];
  char* pinned = nullptr;

  std::mutex cache_mutex;
  std::condition_variable available;
  WorkspaceGuard* active = nullptr;
  size_t waiters = 0;
  char* last_workspace = nullptr;
  cudaStream_t last_stream = nullptr;
  std::vector<char> last_params;

  void init_staging() {
    if (cudaHostAlloc(&pinned, kCPUWorkSpaceSize, cudaHostAllocDefault) != cudaSuccess) {
      (void)cudaGetLastError();
      return;  // Fall back to pageable memory when the locked-memory quota is exhausted.
    }
    for (unsigned i = 0; i < kHostWsSlots; ++i) {
      if (cudaEventCreateWithFlags(&slots[i].copied, cudaEventDisableTiming) != cudaSuccess) {
        (void)cudaGetLastError();
        for (unsigned j = 0; j < i; ++j) cudaEventDestroy(slots[j].copied);
        cudaFreeHost(pinned);
        pinned = nullptr;
        return;
      }
    }
  }
};

namespace {
DeviceWorkspace& device_workspace(int device) {
  static std::mutex mutex;
  static std::map<int, DeviceWorkspace> workspaces;
  std::lock_guard<std::mutex> lock(mutex);
  return workspaces[device];
}

class HostStaging {
 public:
  HostStaging(int device, size_t param_bytes)
      : device_(device_workspace(device)), param_bytes_(param_bytes) {
    std::call_once(device_.init, [&] { device_.init_staging(); });
    if (device_.pinned && param_bytes <= kHostWsSlotSize) {
      const unsigned index = device_.next.fetch_add(1, std::memory_order_relaxed) % kHostWsSlots;
      auto& slot = device_.slots[index];
      lock_ = std::unique_lock<std::mutex>(slot.mutex, std::try_to_lock);
      if (lock_.owns_lock()) {
        slot_ = &slot;
        if (slot_->copy_pending) {
          NVTE_CHECK_CUDA(cudaEventSynchronize(slot_->copied));
          slot_->copy_pending = false;
        }
        data_ = device_.pinned + index * kHostWsSlotSize;
        return;
      }
    }
    heap_.resize(param_bytes);
    data_ = heap_.data();
  }

  char* data() const { return data_; }

  void upload(char* dest, size_t total, bool scratch_unused, cudaStream_t stream) {
    if (slot_ && total > kHostWsSlotSize) {
      heap_.assign(data_, data_ + param_bytes_);
      slot_ = nullptr;
      lock_.unlock();
    }
    if (!slot_) {
      heap_.resize(total);
      data_ = heap_.data();
    }

    {
      std::lock_guard<std::mutex> lock(device_.cache_mutex);
      if (scratch_unused && device_.last_workspace == dest && device_.last_stream == stream &&
          device_.last_params.size() == param_bytes_ &&
          std::memcmp(device_.last_params.data(), data_, param_bytes_) == 0)
        return;
      device_.last_workspace = nullptr;
    }
    std::memset(data_ + param_bytes_, 0, total - param_bytes_);
    NVTE_CHECK_CUDA(cudaMemcpyAsync(dest, data_, total, cudaMemcpyHostToDevice, stream));
    if (slot_) {
      auto status = cudaEventRecord(slot_->copied, stream);
      if (status != cudaSuccess) {
        // The H2D was already submitted. Finish it before releasing the slot.
        NVTE_CHECK_CUDA(cudaStreamSynchronize(stream));
        NVTE_CHECK_CUDA(status);
      }
      slot_->copy_pending = true;
    }
    if (scratch_unused) {
      std::lock_guard<std::mutex> lock(device_.cache_mutex);
      device_.last_params.assign(data_, data_ + param_bytes_);
      device_.last_stream = stream;
      device_.last_workspace = dest;
    }
  }

 private:
  DeviceWorkspace& device_;
  size_t param_bytes_;
  StagingSlot* slot_ = nullptr;
  std::unique_lock<std::mutex> lock_;
  std::vector<char> heap_;
  char* data_ = nullptr;
};

using ExpertShape = cute::Shape<int, int, int>;

// Both the host staging buffer and the device workspace use this layout.
struct DescriptorLayout {
  explicit DescriptorLayout(size_t groups)
      : shapes(DIVUP_TO_MULTIPLE(groups * sizeof(ExpertShape), size_t(128))),
        pointers(DIVUP_TO_MULTIPLE(groups * sizeof(void*), size_t(128))),
        strides(DIVUP_TO_MULTIPLE(groups * sizeof(int64_t), size_t(128))) {}

  size_t shapes, pointers, strides;
  size_t bytes() const { return shapes + 3 * (pointers + strides); }

  struct View {
    ExpertShape* shapes;
    void *a, *b, *d;
    int64_t *lda, *ldb, *ldd;
  };

  View view(char* base) const {
    char* ptr = base + shapes;
    char* ld = ptr + 3 * pointers;
    return {reinterpret_cast<ExpertShape*>(base),
            ptr,
            ptr + pointers,
            ptr + 2 * pointers,
            reinterpret_cast<int64_t*>(ld),
            reinterpret_cast<int64_t*>(ld + strides),
            reinterpret_cast<int64_t*>(ld + 2 * strides)};
  }
};

// All tile, architecture and element-type specializations consume the same list
// descriptors. Only CUTLASS argument conversion and kernel geometry are typed.
struct ListGemm {
  KernelConfig kernel;
  int groups, device, sms;
  bool accumulate;
  cudaStream_t stream;
  Tensor& workspace;
  DescriptorLayout layout{size_t(groups)};
  HostStaging staging{device, layout.bytes()};
  TileConfig tile{};

  char* device_data() const { return static_cast<char*>(workspace.data.dptr); }
  ExpertShape* host_shapes() const { return reinterpret_cast<ExpertShape*>(staging.data()); }

  void prepare(const NVTETensor* A, const NVTETensor* B, const NVTETensor* D) {
    const auto h = layout.view(staging.data());
    int64_t sum_m = 0, sum_n = 0, sum_k = 0;
    const bool overwrite_bf16 =
        kernel.sm_arch == 89 && kernel.input_dtype == DType::kBFloat16 && !accumulate;
    bool ne4 = overwrite_bf16 && !kernel.trans_a;
    bool shared_weights_shape = overwrite_bf16 && kernel.output_dtype == DType::kBFloat16;
    uint64_t expanded = 0;
    for (int i = 0; i < groups; ++i) {
      const auto& a = convertNVTETensorCheck(A[i])->data;
      const auto& b = convertNVTETensorCheck(B[i])->data;
      const auto& d = convertNVTETensorCheck(D[i])->data;
      const int m = a.shape[kernel.trans_a ? 1 : 0];
      const int k = a.shape[kernel.trans_a ? 0 : 1];
      const int n = b.shape[kernel.trans_b ? 0 : 1];
      h.shapes[i] = ExpertShape(m, n, k);
      static_cast<void**>(h.a)[i] = a.dptr;
      static_cast<void**>(h.b)[i] = b.dptr;
      static_cast<void**>(h.d)[i] = d.dptr;
      // A and B are packed in their physical row-major tensor shapes. The
      // transpose flags change their GEMM axes, not their leading dimensions.
      h.lda[i] = a.shape[1];
      h.ldb[i] = b.shape[1];
      h.ldd[i] = n;
      sum_m += m;
      sum_n += n;
      sum_k += k;
      shared_weights_shape = shared_weights_shape && n == cute::get<1>(h.shapes[0]) &&
                             k == cute::get<2>(h.shapes[0]);
      if (ne4) {
        ne4 = ne4_shape(m, n, k) &&
              ((reinterpret_cast<uintptr_t>(a.dptr) | reinterpret_cast<uintptr_t>(b.dptr) |
                reinterpret_cast<uintptr_t>(d.dptr)) %
                   16 ==
               0);
        expanded += uint64_t(m / 256) * (n / 1024);
      }
    }
    // The tuning table uses TE layout order, which swaps the CUTLASS operands.
    tile = select_grouped_tile(sum_m / groups, sum_n / groups, sum_k / groups, groups,
                               kernel.trans_b, kernel.trans_a, kernel.sm_arch, sms);
    if (ne4) select_n_expand(tile, expanded, sms);

    const int n = cute::get<1>(h.shapes[0]), k = cute::get<2>(h.shapes[0]);
    if (shared_weights_shape && select_common_shape(tile, kernel.trans_b, sum_m, n, k, sms)) {
      kernel.common_n = n;
      kernel.common_k = k;
    }
  }

  void* upload(size_t scratch) {
    // Keep the scheduler's scratch pointer valid even when its size is zero.
    const size_t total =
        layout.bytes() + DIVUP_TO_MULTIPLE(std::max(size_t(128), scratch), size_t(128));
    NVTE_CHECK(total <= kCPUWorkSpaceSize && total <= workspace.numel(),
               "Insufficient workspace for RTC grouped GEMM (required=", total,
               ", host capacity=", kCPUWorkSpaceSize, ", device capacity=", workspace.numel(),
               ").");
    staging.upload(device_data(), total, scratch == 0, stream);
    return device_data() + layout.bytes();
  }

  dim3 launch_grid(dim3 grid, bool along_n, const CompiledKernel& compiled, int threads) const {
    const ExpertShape* shapes = host_shapes();
    int workers = 0;
    if (kernel.sm_arch == 80 && sms == 64 && groups == 16 && tile.workers_per_cu > 0) {
      // A tuned row allows ragged K for wgrad and ragged M for fprop/dgrad.
      workers = tile.workers_per_cu;
      for (int g = 1; g < groups; ++g) {
        const bool uniform = kernel.trans_a ? cute::get<0>(shapes[g]) == cute::get<0>(shapes[0])
                                            : cute::get<2>(shapes[g]) == cute::get<2>(shapes[0]);
        if (!uniform || cute::get<1>(shapes[g]) != cute::get<1>(shapes[0])) {
          workers = 0;
          break;
        }
      }
    }
    if (!workers && tile.tile_m <= 128) {
      if (cuOccupancyMaxActiveBlocksPerMultiprocessor(&workers, compiled.function, threads,
                                                      compiled.smem_size) != CUDA_SUCCESS)
        return grid;
    }
    if (workers <= 0) return grid;
    uint64_t tiles = 0;
    for (int g = 0; g < groups; ++g) {
      const auto m = uint64_t(cute::get<0>(shapes[g]));
      const auto n = uint64_t(cute::get<1>(shapes[g]));
      tiles += ((m + tile.tile_m - 1) / tile.tile_m) * ((n + tile.tile_n - 1) / tile.tile_n);
    }
    uint64_t blocks = uint64_t(sms) * workers;
    if (tiles) blocks = std::min(blocks, tiles);
    // Persistent workers advance along the scheduler's raster direction.
    return along_n ? dim3(1, blocks, 1) : dim3(blocks, 1, 1);
  }

  void launch(void* params, dim3 default_grid, bool along_n, int threads,
              const CompiledKernel& compiled) const {
    const auto grid = launch_grid(default_grid, along_n, compiled, threads);
    te_profiling::TeProfParam tag;
    if (te_profiling::TeProfilingInterface::Instance().enabled()) {
      std::vector<int> m(groups), n(groups), k(groups);
      const auto* shapes = host_shapes();
      for (int g = 0; g < groups; ++g) {
        m[g] = cute::get<0>(shapes[g]);
        n[g] = cute::get<1>(shapes[g]);
        k[g] = cute::get<2>(shapes[g]);
      }
      const int dims[] = {tile.tile_m, tile.tile_n, tile.tile_k, tile.stages};
      tag.set_grouped_gemm("GroupedGemmRtc",
                           kernel.input_dtype == DType::kFloat16 ? "fp16" : "bf16", groups,
                           kernel.trans_a ? "TN" : (kernel.trans_b ? "NT" : "NN"), accumulate,
                           m.data(), n.data(), k.data(), dims, device, stream);
    }
    void* args[] = {params};
    te_profiling::TeHgtxGuard guard(tag);
    NVTE_CALL_CHECK_CUDA_DRIVER(cuLaunchKernel, compiled.function, grid.x, grid.y, grid.z,
                                threads, 1, 1, compiled.smem_size, static_cast<CUstream>(stream),
                                args, nullptr);
  }

  template <class Traits>
  void run() {
    using Kernel = typename Traits::GemmKernel;
    const auto d = layout.view(device_data());
    typename Kernel::Arguments args{};
    args.mode = cutlass::gemm::GemmUniversalMode::kGrouped;
    args.problem_shape = {groups, d.shapes, host_shapes()};
    args.hw_info.cu_count = sms;
    auto& main = args.mainloop;
    main.ptr_A = static_cast<decltype(main.ptr_A)>(d.a);
    main.ptr_B = static_cast<decltype(main.ptr_B)>(d.b);
    main.dA = reinterpret_cast<decltype(main.dA)>(d.lda);
    main.dB = reinterpret_cast<decltype(main.dB)>(d.ldb);
    auto& ep = args.epilogue;
    ep.thread.alpha = 1.0f;
    // The direct FP32 epilogue takes beta from the presence of C.
    ep.thread.beta = accumulate && kernel.output_dtype != DType::kFloat32 ? 1.0f : 0.0f;
    ep.thread.dAlpha = {cute::_0{}, cute::_0{}, 0};
    ep.thread.dBeta = {cute::_0{}, cute::_0{}, 0};
    ep.ptr_C = accumulate ? static_cast<decltype(ep.ptr_C)>(d.d) : nullptr;
    ep.ptr_D = static_cast<decltype(ep.ptr_D)>(d.d);
    ep.dC = reinterpret_cast<decltype(ep.dC)>(d.ldd);
    ep.dD = reinterpret_cast<decltype(ep.dD)>(d.ldd);
    NVTE_CHECK(Kernel::can_implement(args), "CUTLASS cannot implement RTC grouped GEMM for ",
               groups, " groups.");
    const auto& compiled = get_or_compile(device, kernel, tile, Kernel::SharedStorageSize);
    WorkspaceGuard guard(device, &workspace.nvte_tensor, 1, /*reuse_list_descriptors=*/true);
    void* scratch = upload(Kernel::get_workspace_size(args));
    // A pageable staging buffer can move when scratch is appended.
    args.problem_shape.host_problem_shapes = host_shapes();
    NVTE_CHECK(Kernel::initialize_workspace(args, scratch, stream) == cutlass::Status::kSuccess,
               "Failed to initialize RTC grouped GEMM workspace.");
    auto params = Kernel::to_underlying_arguments(args, scratch);
    const bool along_n =
        params.scheduler.raster_order_ == decltype(params.scheduler)::RasterOrder::AlongN;
    launch(&params, Kernel::get_grid_shape(params), along_n, Kernel::MaxThreadsPerBlock, compiled);
  }
};

template <bool TA, bool TB, int Arch, bool FP32>
void launch_tile(ListGemm& gemm) {
#define NVTE_GG_LAUNCH(M, N, K, S)                                                 \
  if (gemm.tile.matches(M, N, K, S)) {                                             \
    if (gemm.kernel.input_dtype == DType::kFloat16)                                \
      gemm.run<GemmTraits<TA, TB, Arch, cutlass::half_t, M, N, K, S, FP32>>();     \
    else                                                                           \
      gemm.run<GemmTraits<TA, TB, Arch, cutlass::bfloat16_t, M, N, K, S, FP32>>(); \
    return;                                                                        \
  }
  NVTE_GG_TILE_TABLE(NVTE_GG_LAUNCH)
#undef NVTE_GG_LAUNCH
  NVTE_ERROR("No RTC grouped GEMM host specialization for tile ", gemm.tile.tile_m, "x",
             gemm.tile.tile_n, "x", gemm.tile.tile_k, " stages=", gemm.tile.stages);
}

template <int Arch, bool FP32>
void launch_layout(ListGemm& gemm) {
  if (gemm.kernel.trans_a)
    launch_tile<true, false, Arch, FP32>(gemm);
  else if (gemm.kernel.trans_b)
    launch_tile<false, true, Arch, FP32>(gemm);
  else
    launch_tile<false, false, Arch, FP32>(gemm);
}

// The list API supplies the dimensions, coefficients and scale addresses on
// the host. Only specialize complete, non-accumulating BF16 output tiles.
// Return the vector mode or zero to retain the usual list dispatch.
static int dense_mx_mode(const KernelConfig& config, int m, int n, int k, int sms) {
  if (!m || !n || !k || k % 256 || forced_tile()) return 0;

  // With complete column pairs, sharing A instead of B improves panel
  // reuse for wide forward projections and tall weight gradients.
  const bool wide = !config.trans_a && config.trans_b && m >= 4096 && m <= 8192 && n >= 4096 &&
                    n <= 8192 && k >= 2048 && k <= 2560;
  const bool tall = config.trans_a && !config.trans_b && m >= 16384 && m <= 32768 && n >= 1024 &&
                    n <= 2048 && k == 8192;
  if (sms >= 128 && (wide || tall) && m % 128 == 0 && n % 256 == 0) return 9;

  // For two full waves and a short N tail, share an A panel between
  // warpgroups. Three workers cover the last two column tiles in each row.
  if (config.trans_a && !config.trans_b && k == 4096 && m % 128 == 0 && n % 256 == 0 && n >= 2304 &&
      n <= 2560 && m >= 4096 && m <= 6144) {
    const int rows = m / 128, jobs = rows * (n / 256 - 2);
    const int width = jobs / 2;
    if (jobs % 2 == 0 && width >= 136 && width <= std::min(141, sms) && 3 * rows < width) return 9;
  }
  if (m % 256 || n % 128) return 0;
  const int64_t tiles = int64_t(m / 256) * (n / 128);
  const bool short_k =
      !config.trans_a && k >= 512 && k <= 1280 && m >= 4096 && m <= 8192 && n >= 4096 && n <= 32768;
  const bool small_grid = k >= 4096 && k <= 8192 && tiles <= 200;
  // Bound the fixed-K specialization. Longer expert reductions have
  // variable K and keep the generic descriptor path.
  const bool long_k = k >= 4096 && k <= (config.trans_a ? 8192 : 32768) && m >= 4096 &&
                      m <= 32768 && n >= 512 && n <= 8192;
  return short_k || small_grid || long_k ? 3 : 0;
}

// The list API knows every extent on the host. Upload the same sequence of
// expert descriptors that the GroupedTensor setup kernel produces on device.
bool v900_list(const NVTETensor* A, const NVTETensor* B, NVTETensor* D, int groups,
               KernelConfig config, Tensor& workspace, bool accumulate, int device, int sms,
               cudaStream_t stream) {
  using namespace cutlass::gemm::kernel;
  const bool mx = is_fp8_dtype(config.input_dtype);
  if (mx) {
    config.weight_dtype = convertNVTETensorCheck(B[0])->dtype();
    if (!is_fp8_dtype(config.weight_dtype)) return false;
  }
  static_assert(sizeof(NativeExpert) == 64 && sizeof(CUtensorMap) == 128);
  size_t bytes = size_t(groups) * (sizeof(NativeExpert) +
                                       (2 * sizeof(CUtensorMap) + (mx ? 2 * sizeof(ScalePair) : 0)));
  // Keep the original two-map ABI when an older caller supplies a small workspace.
  const size_t extra = size_t(groups) * 2 * sizeof(CUtensorMap);
  const bool dw48 = mx && accumulate && config.output_dtype == DType::kFloat32 &&
                    v900_dw48_enabled() && bytes + extra <= kCPUWorkSpaceSize &&
                    bytes + extra <= workspace.numel();
  if (dw48) bytes += extra;
  const size_t map_bytes = size_t(groups) * (dw48 ? 4 : 2) * sizeof(CUtensorMap);
  NVTE_CHECK(bytes <= kCPUWorkSpaceSize && bytes <= workspace.numel() && workspace.data.dptr,
             "Insufficient V900 grouped GEMM workspace");
  if (!mx && reinterpret_cast<uintptr_t>(workspace.data.dptr) % 64) return false;
  HostStaging staging(device, bytes);
  auto* experts = reinterpret_cast<NativeExpert*>(staging.data());
  auto* scales =
      reinterpret_cast<ScalePair*>(reinterpret_cast<char*>(experts + groups) + map_bytes);
  V900Packing pack(stream);
  config.mx_tma = mx && config.input_dtype == DType::kFloat8E4M3 &&
                  config.weight_dtype == DType::kFloat8E4M3 &&
                  reinterpret_cast<uintptr_t>(workspace.data.dptr) % 64 == 0;
  int dense_mode = 0;
  bool pad_k = false;
  auto pitch = [&](size_t k) { return v900_mx_pitch(k, pad_k); };
  size_t pack_bytes = 0;
  int64_t sum_m = 0, sum_n = 0, sum_k = 0;
  for (int i = 0; i < groups; ++i) {
    const auto& x = *convertNVTETensorCheck(A[i]);
    const auto& w = *convertNVTETensorCheck(B[i]);
    const auto& a = mx && config.trans_a ? x.columnwise_data : x.data;
    const auto& b = mx && !config.trans_b ? w.columnwise_data : w.data;
    const auto& d = convertNVTETensorCheck(D[i])->data;
    if (a.dtype != config.input_dtype || b.dtype != (mx ? config.weight_dtype : config.input_dtype) ||
        d.dtype != config.output_dtype || !a.dptr || !b.dptr || !d.dptr ||
        a.shape.size() != 2 || b.shape.size() != 2 || d.shape.size() != 2)
      return false;
    const size_t m = a.shape[config.trans_a], k = a.shape[!config.trans_a],
                 n = b.shape[!config.trans_b];
    NVTE_CHECK(m <= INT_MAX - 256 && n <= INT_MAX - 256 && k <= INT_MAX - 256 &&
                   b.shape[config.trans_b] == k && d.numel() >= m * n,
               "Invalid V900 grouped GEMM shape");
    if (mx) {
      const auto& sa = config.trans_a ? x.columnwise_scale_inv : x.scale_inv;
      const auto& sb = config.trans_b ? w.scale_inv : w.columnwise_scale_inv;
      const size_t scale_bytes = ((k + 127) / 128) * 512;
      if (x.scaling_mode != NVTE_MXFP8_1D_SCALING || w.scaling_mode != NVTE_MXFP8_1D_SCALING ||
          !x.with_gemm_swizzled_scales || !w.with_gemm_swizzled_scales ||
          !sa.dptr || !sb.dptr || sa.numel() < ((m + 127) / 128) * scale_bytes ||
          sb.numel() < ((n + 127) / 128) * scale_bytes ||
          k % 32 || a.shape[1] % 16 || b.shape[1] % 16 ||
          (reinterpret_cast<uintptr_t>(a.dptr) | reinterpret_cast<uintptr_t>(b.dptr)) % 16 ||
          (reinterpret_cast<uintptr_t>(sa.dptr) | reinterpret_cast<uintptr_t>(sb.dptr)) % 4)
        return false;
      scales[i] = {reinterpret_cast<uint64_t>(sa.dptr), reinterpret_cast<uint64_t>(sb.dptr)};
      config.mx_tma &= (scales[i].a | scales[i].b) % 16 == 0;
      if (groups == 1 && config.mx_tma && !accumulate && config.output_dtype == DType::kBFloat16 &&
          reinterpret_cast<uintptr_t>(d.dptr) % 16 == 0) {
        dense_mode = dense_mx_mode(config, m, n, k, sms);
        pad_k = dense_mode && config.trans_a && !config.trans_b;
      }
      const size_t extra = ((config.trans_a ? m : 0) + (config.trans_b ? 0 : n)) * pitch(k);
      NVTE_CHECK(extra <= SIZE_MAX - pack_bytes, "MXFP8 packing size overflow");
      pack_bytes += extra;
    }
    const auto out = reinterpret_cast<uint64_t>(d.dptr);
    experts[i] = {reinterpret_cast<uint64_t>(a.dptr), reinterpret_cast<uint64_t>(b.dptr),
                  out, out, 0, int(m), int(n), int(k), 1, 1.f, float(accumulate)};
    sum_m += m;
    sum_n += n;
    sum_k += k;
  }
  auto tile = select_grouped_tile(sum_m / groups, sum_n / groups, sum_k / groups, groups,
                                  config.trans_b, config.trans_a, 90, sms, !mx);
  if (config.mx_tma) config.mx_tma = pack.reserve(pack_bytes);
  const bool tma = !mx || config.mx_tma;
  tune_v900_tile(tile, sum_m / groups, sum_n / groups, sum_k / groups, mx, tma);
  config.direct_mx = config.mx_tma && dense_mode;
  if (config.direct_mx && dense_mode == 9) tile = {128, 256, 128, 4};
  auto next = reinterpret_cast<uint64_t>(pack.data);
  bool full_n = tma && !accumulate && config.output_dtype == DType::kBFloat16;
  bool full_m = true;
  uint64_t tiles = 0;
  for (int i = 0; i < groups; ++i) {
    auto& e = experts[i];
    full_n &= e.n % tile.tile_n == 0 && e.d % 16 == 0;
    full_m &= e.m % tile.tile_m == 0;
    if (config.mx_tma) {
      auto& packed = scales[groups + i];
      packed.a = config.trans_a ? next : e.a;
      if (config.trans_a) next += uint64_t(e.m) * pitch(e.k);
      packed.b = config.trans_b ? e.b : next;
      if (!config.trans_b) next += uint64_t(e.n) * pitch(e.k);
      alignas(64) CUtensorMap maps[2]{};
      if (e.m && e.n && e.k) {
        auto encode = [&](CUtensorMap& map, uint64_t ptr, int rows, int height) {
          const SimpleTensor src(reinterpret_cast<void*>(ptr), {size_t(rows), size_t(e.k)},
                                 DType::kByte);
          create_2D_tensor_map(map, src, rows, e.k, height, 128, pitch(e.k), 0, 8,
                               CU_TENSOR_MAP_SWIZZLE_128B);
        };
        encode(maps[0], packed.a, e.m, tile.tile_m);
        encode(maps[1], packed.b, e.n, tile.tile_n);
      }
      std::memcpy(reinterpret_cast<char*>(experts + groups) + i * sizeof(maps), maps, sizeof(maps));
    } else if (!mx) {
      // SW128 with MN-major inputs uses separate 64-column panels. TMA
      // zero-fills the last partial panel without padding expert storage.
      alignas(64) CUtensorMap maps[2]{};
      if (e.m && e.n && e.k) {
        const auto& a = convertNVTETensorCheck(A[i])->data;
        const auto& b = convertNVTETensorCheck(B[i])->data;
        create_2D_tensor_map(maps[0], a, a.shape[0], a.shape[1], config.trans_a ? 64 : tile.tile_m,
                             64, a.shape[1], 0, 16, CU_TENSOR_MAP_SWIZZLE_128B);
        create_2D_tensor_map(maps[1], b, b.shape[0], b.shape[1], config.trans_b ? tile.tile_n : 64,
                             64, b.shape[1], 0, 16, CU_TENSOR_MAP_SWIZZLE_128B);
      }
      std::memcpy(reinterpret_cast<char*>(experts + groups) + i * sizeof(maps), maps, sizeof(maps));
    }
    tiles += uint64_t((e.m + tile.tile_m - 1) / tile.tile_m) * ((e.n + tile.tile_n - 1) / tile.tile_n);
    e.end = tiles;
  }
  if (!tiles) return true;
  config.vector_mode = full_n ? (full_m ? 3 : 2) : 1;
  // Only full aligned MX output panels can use the FP32 striped epilogue.
  // Do not enter the BF16-only direct or split-K specializations below.
  const bool fp32_add = config.mx_tma && accumulate && config.output_dtype == DType::kFloat32 &&
                        v900_dual_m(tile, tma, 3) &&
                        std::all_of(experts, experts + groups, [&](const auto& e) {
                          return e.m % 256 == 0 && e.n % 128 == 0 && e.d % 16 == 0;
                        });
  if (fp32_add) config.vector_mode = 3;
  if (dw48 && fp32_add && tile.stages == 4 && sum_k >= int64_t(groups) * 1024) {
    // The scale data are already in 128-row panels. Treat each four-byte
    // E8M0 word as one opaque element so one TMA request spans both A panels.
    auto* scale_maps = reinterpret_cast<char*>(experts + groups) + extra;
    for (int i = 0; i < groups; ++i) {
      const auto& e = experts[i];
      if (!e.m || !e.n || !e.k) continue;
      const size_t pitch = size_t((e.k + 127) / 128) * 128;
      const size_t rows = size_t(e.n / 128) * (pitch / 32);
      const SimpleTensor sa(reinterpret_cast<void*>(scales[i].a), {size_t(e.m / 128), pitch},
                            DType::kFloat32);
      const SimpleTensor sb(reinterpret_cast<void*>(scales[i].b), {rows, 32}, DType::kFloat32);
      alignas(64) CUtensorMap map{};
      create_2D_tensor_map(map, sa, e.m / 128, pitch, 2, 128, pitch, 0, 32);
      std::memcpy(scale_maps + i * sizeof(map), &map, sizeof(map));
      create_2D_tensor_map(map, sb, rows, 32, 4, 32, 32, 0, 32, CU_TENSOR_MAP_SWIZZLE_128B);
      std::memcpy(scale_maps + (groups + i) * sizeof(map), &map, sizeof(map));
    }
    config.vector_mode = kV900MxDw48;
  }
  config.dual_m = v900_dual_m(tile, tma, config.vector_mode);
  // A fixed output grid also admits direct addressing when Wgrad K is ragged.
  // Prove each shared dimension independently before baking it into the RTC key.
  if (!fp32_add && config.dual_m && experts[0].n > 0 &&
      std::all_of(experts, experts + groups,
                  [&](const auto& e) { return e.n == experts[0].n; })) {
    const int k = experts[0].k;
    const bool same_m = full_m && experts[0].m > 0 &&
                        std::all_of(experts, experts + groups,
                                    [&](const auto& e) { return e.m == experts[0].m; });
    if (k > 0 && ((same_m && k <= 1024) || (mx && k >= 4096)) &&
        std::all_of(experts, experts + groups, [&](const auto& e) { return e.k == k; }))
      config.common_k = k;
    if (same_m && (config.common_k || config.trans_a)) config.common_m = experts[0].m;
    if (config.common_m || config.common_k) config.common_n = experts[0].n;
    // List sizes and coefficients are all known at launch. A zero-length K
    // has no valid TMA map and must stay on the generic path.
    if (config.trans_a && !config.trans_b && same_m && tile.stages == 4 &&
        (mx || config.input_dtype == DType::kBFloat16) && tiles <= INT_MAX) {
      config.short_wgrad = std::all_of(experts, experts + groups,
                                       [](const auto& e) { return e.k > 0 && e.k <= 128; });
    }
  }
  // Even a ragged batch can have one row tile per expert. Specialize
  // a short reduction only after checking K separately on every expert.
  bool wide_store = v900_widen_short_wgrad(config, tile);
  if (config.vector_mode >= 2 && tile.tile_m == 128 && groups >= 8 &&
      experts[0].n > 0 && std::all_of(experts, experts + groups, [&](const auto& e) {
        return e.m > 0 && e.m <= tile.tile_m && e.n == experts[0].n;
      })) {
    const int k = experts[0].k;
    if (config.input_dtype == DType::kBFloat16 && tile.tile_n == 256 &&
        k > 0 && k <= 1024 && k % 64 == 0 &&
        std::all_of(experts, experts + groups, [&](const auto& e) { return e.k == k; })) {
      config.common_k = k;
      wide_store = true;
    } else if (config.mx_tma && tile.tile_n == 256 && tile.stages == 4) {
      // Keep the exact per-expert K. Stage one 128-column strip at a time.
      wide_store = true;
    }
    // A full 128-row expert also has exactly one M panel. Reuse the
    // row-masked store and direct group indexing of the partial-tile kernel.
    if (wide_store) config.vector_mode = 2;
    if (config.vector_mode == 2) config.common_n = experts[0].n;
  }
  if (config.direct_mx) {
    config.dual_m = true;
    config.vector_mode = dense_mode;
    config.common_m = static_cast<int>(sum_m);
    config.common_n = static_cast<int>(sum_n);
    config.common_k = static_cast<int>(sum_k);
  }
  // Prefer full persistent waves. Only split a tail with enough K work to
  // amortize a separate merge and at least two participants per split tile.
  // The regular kernel remains available when stream-ordered scratch is unavailable.
  V900Packing partial(stream);
  unsigned producers = 0;
  void* stream_dst = nullptr;
  if (config.direct_mx && dense_mode == 3 && config.common_k >= 4096 && tiles >= 64 &&
      tiles <= 640 && sms >= 128) {
    const unsigned pairs = config.common_k / 256;
    unsigned count = std::min(std::min(141, sms), static_cast<int>(tiles * 2));
    // A small change in wave width can avoid empty K intervals.
    while (count > 128 && tiles % count * pairs < count) --count;
    // If the last half wave can be divided evenly in two, aim for
    // one full tile and one half tile per worker. Avoid tiny splits.
    const bool half_wave =
        tiles >= count && tiles < 3 * count / 2 && tiles % count * 3 > count && pairs >= 16;
    if (half_wave) count = unsigned(2 * tiles + 2) / 3;
    // In a single full wave followed by a short tail, dropping one CTA
    // can make the number of contributors identical for every tail tile.
    if (count > 128 && tiles > count && tiles < count + count / 4 && count % (tiles - count) &&
        (count - 1) % (tiles - count + 1) == 0)
      --count;
    const auto tail = tiles % count;
    const bool enough_work =
        half_wave || config.common_k >= 8192 || tail * 3 <= count || tiles < count;
    if (enough_work && tail * 2 <= count && tail * pairs >= count &&
        partial.reserve(size_t(count) * 256 * 128 * sizeof(float))) {
      producers = count;
      config.vector_mode = 4;
      // No accumulation on this path. Reuse the otherwise unused C pointer.
      experts[0].c = reinterpret_cast<uint64_t>(partial.data);
      stream_dst = reinterpret_cast<void*>(experts[0].d);
    }
  }
  // An output just over half a wave cannot fit a regular two-way split.
  // Process four tiles on seven workers when the reduction is long enough
  // to amortize ten FP32 fragments. Fall back to the regular grid on OOM.
  if (config.direct_mx && config.vector_mode == 3 && config.trans_a && !config.trans_b &&
      config.common_k == 8192 && sms >= 128 && tiles % 4 == 0 && tiles * 2 > unsigned(sms) &&
      tiles / 4 * 7 <= unsigned(std::min(141, sms)) &&
      partial.reserve(size_t(tiles / 4 * 10) * 256 * 128 * sizeof(float))) {
    producers = unsigned(tiles / 4 * 7);
    config.vector_mode = 8;
    experts[0].c = reinterpret_cast<uint64_t>(partial.data);
    stream_dst = reinterpret_cast<void*>(experts[0].d);
  }
  const int smem = v900_smem(tile, mx, tma, config.dual_m, wide_store);
  const auto& compiled = get_or_compile(device, config, tile, smem);
  WorkspaceGuard guard(device, &workspace.nvte_tensor, 1, true);
  auto* dest = static_cast<NativeExpert*>(workspace.data.dptr);
  // Copy from pinned staging before upload can release its slot.
  using cutlass::gemm::kernel::DirectMX;
  struct ListLaunch {
    V900Params params;
    DirectMX direct;
  };
  static_assert(offsetof(ListLaunch, direct) == sizeof(V900Params));
  ListLaunch launch{};
  if (config.direct_mx) launch.direct = {experts[0].d, experts[0].c, scales[0]};
  staging.upload(reinterpret_cast<char*>(dest), bytes, true, stream);
  auto* device_scales =
      reinterpret_cast<ScalePair*>(reinterpret_cast<char*>(dest + groups) + map_bytes);
  launch.params = {dest, mx ? device_scales : nullptr, groups, nullptr};
  if (config.mx_tma)
    pack_v900_mx(dest, device_scales, groups, config.trans_a, config.trans_b, sms, stream, false,
                 pad_k);
  te_profiling::TeProfParam tag;
  if (te_profiling::TeProfilingInterface::Instance().enabled()) {
    std::vector<int> m(groups), n(groups), k(groups);
    for (int i = 0; i < groups; ++i) {
      m[i] = experts[i].m;
      n[i] = experts[i].n;
      k[i] = experts[i].k;
    }
    const int dims[] = {tile.tile_m, tile.tile_n, tile.tile_k, tile.stages};
    tag.set_grouped_gemm("GroupedGemmRtc", mx ? "mxfp8" :
                         config.input_dtype == DType::kFloat16 ? "fp16" : "bf16", groups,
                         config.trans_a ? "TN" : config.trans_b ? "NT" : "NN", accumulate,
                         m.data(), n.data(), k.data(), dims, device, stream);
  }
  void* args[] = {&launch};
  te_profiling::TeHgtxGuard profile(tag);
  // Four-stage dual-warpgroup tiles do not co-reside. Avoid starting a
  // second wave for a single extra CTA on short reductions.
  // FP32 MX dW also uses four stages and one resident CTA per SM. Keep
  // workers persistent for the full reduction instead of relaunching waves.
  const int width = (config.direct_mx || fp32_add)
                        ? std::min(141, sms)
                        : v900_grid(sms, tiles, tma, config.dual_m, sum_m / groups, sum_n / groups,
                                    sum_k / groups, mx, config.short_wgrad);
  const int blocks =
      producers ? static_cast<int>(producers) : static_cast<int>(std::min<uint64_t>(tiles, width));
  const int threads = v900_threads(tile, tma, config.dual_m);
  NVTE_CALL_CHECK_CUDA_DRIVER(cuLaunchKernel, compiled.function, blocks, 1, 1, threads,
                              1, 1, compiled.smem_size, static_cast<CUstream>(stream), args, nullptr);
  if (producers) {
    // With seven workers, three workers each emit two adjacent fragments.
    const unsigned fragments = config.vector_mode == 8 ? producers / 7 * 10 : producers;
    merge_v900_stream_k<<<dim3(tiles % producers, 32), 256, 0, stream>>>(
        reinterpret_cast<const float4*>(partial.data), static_cast<unsigned*>(stream_dst),
        config.common_n / 128, unsigned(tiles), fragments);
    NVTE_CHECK_CUDA(cudaGetLastError());
  }
  return true;
}

bool dispatch(const NVTETensor* A, const NVTETensor* B, NVTETensor* D, int groups, bool transa,
              bool transb, NVTETensor* workspace, bool accumulate, int device, int sms,
              cudaStream_t stream) {
  // nvte_multi_tensor_gemm validates group dtypes, ranks and vector alignment.
  if (transa && transb) return false;
  const int arch = cuda::sm_arch(device);
  if (arch != 80 && arch != 89 && !(arch == 90 && is_ppu_device())) return false;
  if (sms <= 0) sms = cuda::sm_count(device);
  if (sms <= 0) sms = 39;
  cudaStreamCaptureStatus capture;
  NVTE_CHECK_CUDA(cudaStreamIsCapturing(stream, &capture));
  if (capture != cudaStreamCaptureStatusNone) return false;
  const auto input = convertNVTETensorCheck(A[0])->dtype();
  const auto output = convertNVTETensorCheck(D[0])->data.dtype;
  if (arch == 90)
    return v900_list(B, A, D, groups,
                      {90, transb, transa, convertNVTETensorCheck(B[0])->dtype(), output, false},
                      *convertNVTETensorCheck(workspace[0]), accumulate, device, sms, stream);
  ListGemm gemm{
      {arch, transb, transa, input, output, false}, groups, device, sms, accumulate, stream,
      *convertNVTETensorCheck(workspace[0])};
  gemm.prepare(B, A, D);
  const bool fp32 = output == DType::kFloat32;
  if (arch == 80)
    fp32 ? launch_layout<80, true>(gemm) : launch_layout<80, false>(gemm);
  else
    fp32 ? launch_layout<89, true>(gemm) : launch_layout<89, false>(gemm);
  return true;
}

}  // namespace

bool WorkspaceGuard::overlaps(uintptr_t address, size_t bytes) const {
  for (size_t i = 0; i < count_; ++i) {
    const auto& data = convertNVTETensorCheck(workspaces_[i])->data;
    const auto start = reinterpret_cast<uintptr_t>(data.dptr);
    const auto size = data.buffer_size_bytes();
    if (size && bytes && (start <= address ? address - start < size : start - address < bytes))
      return true;
  }
  return false;
}

WorkspaceGuard::WorkspaceGuard(int device, const NVTETensor* workspaces, size_t count,
                               bool reuse_list_descriptors)
    : device_(device_workspace(device)), workspaces_(workspaces), count_(count) {
  std::unique_lock<std::mutex> lock(device_.cache_mutex);
  auto available = [&] {
    for (auto* other = device_.active; other; other = other->next_) {
      for (size_t i = 0; i < count_; ++i) {
        const auto& data = convertNVTETensorCheck(workspaces_[i])->data;
        if (other->overlaps(reinterpret_cast<uintptr_t>(data.dptr), data.buffer_size_bytes()))
          return false;
      }
    }
    return true;
  };
  if (!available()) {
    ++device_.waiters;
    device_.available.wait(lock, available);
    --device_.waiters;
  }
  if (!reuse_list_descriptors && device_.last_workspace &&
      overlaps(reinterpret_cast<uintptr_t>(device_.last_workspace), device_.last_params.size())) {
    device_.last_workspace = nullptr;
  }
  next_ = std::exchange(device_.active, this);
}

WorkspaceGuard::~WorkspaceGuard() {
  std::lock_guard<std::mutex> lock(device_.cache_mutex);
  auto** entry = &device_.active;
  while (*entry != this) entry = &(*entry)->next_;
  *entry = next_;
  if (device_.waiters) device_.available.notify_all();
}

}  // namespace transformer_engine::grouped_gemm_rtc

bool cutlass_grouped_gemm_rtc(const NVTETensor* A, const NVTETensor* B, NVTETensor* D,
                              int num_gemms, bool transa, bool transb, NVTETensor* workspace,
                              bool accumulate, int device, int math_sm_count, cudaStream_t stream) {
  try {
    return transformer_engine::grouped_gemm_rtc::dispatch(
        A, B, D, num_gemms, transa, transb, workspace, accumulate, device, math_sm_count, stream);
  } catch (const std::exception& e) {
    if (transformer_engine::getenv<bool>("NVTE_FORCE_RTC_NO_FALLBACK", false)) throw;
    if (transformer_engine::getenv<bool>("NVTE_CUTLASS_GROUPED_GEMM_WARN_FALLBACK", false)) {
      NVTE_WARN("CUTLASS RTC grouped GEMM failed: ", e.what());
    }
    return false;
  }
}
