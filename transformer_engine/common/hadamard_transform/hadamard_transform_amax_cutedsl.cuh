/*************************************************************************
 * Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * See LICENSE for license information.
 ************************************************************************/

#ifndef TRANSFORMER_ENGINE_COMMON_HADAMARD_TRANSFORM_HADAMARD_TRANSFORM_AMAX_CUTEDSL_CUH_
#define TRANSFORMER_ENGINE_COMMON_HADAMARD_TRANSFORM_HADAMARD_TRANSFORM_AMAX_CUTEDSL_CUH_

#include <tvm/ffi/any.h>
#include <tvm/ffi/function.h>

#include <cstdint>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include "../common.h"
#include "../tvm_ffi_bridge.h"
#include "../util/cuda_runtime.h"

namespace transformer_engine {
namespace cutedsl_backend {

// DLTensorWrapper and TVMFFICentral live in transformer_engine::tvm_ffi_bridge.
using namespace tvm_ffi_bridge;

// Instantiation parameters of the CuTeDSL kernel of nvte_hadamard_transform_amax
struct NVFP4RHTAmaxConfig {
  // The NVFP4 entrypoint compiles this kernel too (its rht_amax flag).
  static constexpr const char *kEntrypointName = "get_nvfp4_quantization_function";

  bool rowwise_amax;     // If the amax of the input is computed
  bool columnwise_amax;  // If the amax of RHT(input^T) is computed
  uint32_t sm_arch = static_cast<uint32_t>(cuda::sm_arch());

  uint32_t to_id() const {
    return static_cast<uint32_t>(rowwise_amax) | (static_cast<uint32_t>(columnwise_amax) << 1) |
           (sm_arch << 2);
  }

  std::optional<tvm::ffi::Function> get_kernel() const {
    static TVMFFIConfigCache &cache = TVMFFIConfigCache::create();
    return cache.get_or_load(*this);
  }

  std::string to_key() const {
    return "cutedsl_nvfp4_rht_amax_sm" + std::to_string(sm_arch) + (rowwise_amax ? "_1" : "_0") +
           (columnwise_amax ? "_1" : "_0");
  }

  bool retrieve_func_from_python(const std::string &fn_name) const {
    auto entrypoint = tvm::ffi::Function::GetGlobal(kEntrypointName);
    if (!entrypoint.has_value()) {
      return false;
    }
    tvm::ffi::Any result = (*entrypoint)(
        tvm::ffi::String(fn_name), /*use_stochastic_rounding=*/false, /*use_fast_math=*/false,
        /*row_scaled_nvfp4=*/false, /*return_transpose=*/columnwise_amax, /*with_rht=*/true,
        /*return_rowwise=*/rowwise_amax, /*with_gemm_swizzled_scales=*/false, /*rht_amax=*/true);
    return result.try_cast<bool>().value_or(false);
  }
};

// Workspace of the RHT amax kernel: four 32-bit words, zero before and after every launch. The C
// API takes no workspace, so the library allocates its own. Launches on one stream run one after
// another, so they share a slot, which the stream keeps. A launch captured into a CUDA graph gets a
// slot of its own, since its replays may run beside any other launch; the graph owns it and gives
// it back once the graph and its instantiations are destroyed and their launches are done. Copies
// of one graph (its instantiations, clones and child-graph copies) share its slot, so they must not
// run at the same time.
inline int32_t *rht_amax_workspace(cudaStream_t stream) {
  constexpr size_t kSlotWords = 4;
  constexpr size_t kSlotsPerChunk = 1024;
  struct DeviceSlots {
    int32_t *chunk = nullptr;
    size_t used = kSlotsPerChunk;
    std::unordered_map<unsigned long long, int32_t *> by_stream_id;  // NOLINT(runtime/int)
    std::vector<int32_t *> returned;  // Slots of destroyed graphs, under returned_mutex
  };
  struct GraphSlot {
    std::vector<int32_t *> *returned;
    int32_t *slot;
  };
  static std::mutex mutex;
  // Graphs give their slots back from a CUDA thread, which must not wait on a CUDA call, so no CUDA
  // call is made under this mutex. It outlives the graphs destroyed at exit.
  static auto &returned_mutex = *new std::mutex();
  static auto &devices = *new std::unordered_map<int, DeviceSlots>();

  cudaStreamCaptureStatus capture_status;
  cudaGraph_t graph = nullptr;
  NVTE_CHECK_CUDA(cudaStreamGetCaptureInfo(stream, &capture_status, nullptr, &graph));
  const bool capturing = capture_status == cudaStreamCaptureStatusActive;
  // Stream IDs, unlike handles, are never reused, and tell apart the per-thread default streams.
  unsigned long long stream_id = 0;  // NOLINT(runtime/int)
  if (!capturing) {
    NVTE_CHECK_CUDA(cudaStreamGetId(stream, &stream_id));
  }
  std::lock_guard<std::mutex> lock(mutex);
  DeviceSlots &slots = devices[cuda::current_device()];
  if (!capturing) {
    const auto it = slots.by_stream_id.find(stream_id);
    if (it != slots.by_stream_id.end()) {
      return it->second;
    }
  }
  int32_t *slot = nullptr;
  {
    std::lock_guard<std::mutex> returned_lock(returned_mutex);
    if (!slots.returned.empty()) {
      slot = slots.returned.back();
      slots.returned.pop_back();
    }
  }
  if (slot == nullptr && slots.used == kSlotsPerChunk) {
    // The stream may be capturing a CUDA graph: allocate and zero outside the capture, on a
    // private stream, in relaxed capture mode.
    cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
    NVTE_CHECK_CUDA(cudaThreadExchangeStreamCaptureMode(&mode));
    const size_t bytes = kSlotsPerChunk * kSlotWords * sizeof(int32_t);
    int32_t *chunk = nullptr;
    cudaStream_t zero_stream;
    cudaError_t err = cudaMalloc(reinterpret_cast<void **>(&chunk), bytes);
    if (err == cudaSuccess) {
      err = cudaStreamCreateWithFlags(&zero_stream, cudaStreamNonBlocking);
    }
    if (err == cudaSuccess) {
      err = cudaMemsetAsync(chunk, 0, bytes, zero_stream);
      if (err == cudaSuccess) {
        err = cudaStreamSynchronize(zero_stream);
      }
      cudaStreamDestroy(zero_stream);
    }
    NVTE_CHECK_CUDA(cudaThreadExchangeStreamCaptureMode(&mode));
    NVTE_CHECK_CUDA(err);
    slots.chunk = chunk;
    slots.used = 0;
  }
  if (slot == nullptr) {
    slot = slots.chunk + kSlotWords * slots.used++;
  }
  if (!capturing) {
    slots.by_stream_id.emplace(stream_id, slot);
    return slot;
  }
  auto *owned_slot = new GraphSlot{&slots.returned, slot};
  cudaUserObject_t owner;
  cudaError_t err = cudaUserObjectCreate(
      &owner, owned_slot,
      [](void *ptr) {
        const std::unique_ptr<GraphSlot> graph_slot(static_cast<GraphSlot *>(ptr));
        std::lock_guard<std::mutex> returned_lock(returned_mutex);
        graph_slot->returned->push_back(graph_slot->slot);
      },
      1, cudaUserObjectNoDestructorSync);
  if (err != cudaSuccess) {
    delete owned_slot;
    std::lock_guard<std::mutex> returned_lock(returned_mutex);
    slots.returned.push_back(slot);
  } else {
    err = cudaGraphRetainUserObject(graph, owner, 1, cudaGraphUserObjectMove);
    if (err != cudaSuccess) {
      cudaUserObjectRelease(owner, 1);  // Its destructor gives the slot back
    }
  }
  NVTE_CHECK_CUDA(err);
  return slot;
}

// CuTeDSL counterpart of the CUDA kernels of hadamard_transform_amax (ZeroAmaxKernel and
// HadamardAmaxTmaKernel): writes the amax of the input to `amax` and the amax of RHT(input^T) to
// `columnwise_amax`, each if not null, without a separate zeroing launch. Returns false to fall
// back to the CUDA kernels.
inline bool hadamard_transform_amax_cutedsl(const Tensor &input, float *amax,
                                            float *columnwise_amax, uint16_t random_sign_mask_t,
                                            cudaStream_t stream) {
  if (!TVMFFICentral::getInstance().get_cutedsl_backend_enabled()) {
    return false;
  }
  // Inputs the CUDA kernels reject fall back to them, which report the error. The CuTeDSL NVFP4
  // kernels are built for SM 10.x.
  const auto [rows, cols] = input.flat_2d_dims();
  constexpr size_t kMaxDim = std::numeric_limits<int32_t>::max();
  if (cuda::sm_arch() / 10 != 10 || input.dtype() != DType::kBFloat16 || input.numel() == 0 ||
      rows % 16 != 0 || cols % 16 != 0 || rows > kMaxDim || cols > kMaxDim ||
      !is_aligned_ptr(input.data.dptr, 16)) {
    return false;
  }
  const NVFP4RHTAmaxConfig config{amax != nullptr, columnwise_amax != nullptr};
  std::optional<tvm::ffi::Function> func = config.get_kernel();
  if (!func.has_value()) {
    return false;
  }
  checkCuDriverContext(stream);

  // The input auto-flattens to 2D (DLTensorWrapper's default); the amaxes and the workspace are
  // rank-1. Absent amaxes pass as null wrappers (TVM-FFI None).
  const int32_t device_index = transformer_engine::cuda::current_device();
  DLTensorWrapper mX(input.data, true, device_index);
  DLTensorWrapper mAmaxRow, mAmaxCol;
  if (amax != nullptr) {
    mAmaxRow = DLTensorWrapper(SimpleTensor(amax, {1}, DType::kFloat32), false, device_index);
  }
  if (columnwise_amax != nullptr) {
    mAmaxCol =
        DLTensorWrapper(SimpleTensor(columnwise_amax, {1}, DType::kFloat32), false, device_index);
  }
  DLTensorWrapper mWorkspace(SimpleTensor(rht_amax_workspace(stream), {4}, DType::kInt32), false,
                             device_index);
  (*func)(&mX, &mAmaxRow, &mAmaxCol, &mWorkspace, static_cast<int32_t>(random_sign_mask_t),
          static_cast<void *>(stream));
  return true;
}

}  // namespace cutedsl_backend
}  // namespace transformer_engine

#endif  // TRANSFORMER_ENGINE_COMMON_HADAMARD_TRANSFORM_HADAMARD_TRANSFORM_AMAX_CUTEDSL_CUH_
