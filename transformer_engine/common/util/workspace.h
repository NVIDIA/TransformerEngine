/*************************************************************************
 * Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * See LICENSE for license information.
 ************************************************************************/

#ifndef TRANSFORMER_ENGINE_COMMON_UTIL_WORKSPACE_H_
#define TRANSFORMER_ENGINE_COMMON_UTIL_WORKSPACE_H_

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <vector>

#include "../common.h"
#include "cuda_runtime.h"

namespace transformer_engine {

// Workspace of a single-launch amax reduction: four 32-bit words, zero before and after every
// launch, for a kernel whose CTAs take their maxima into it and whose last CTA moves them out and
// zeroes it again. It serves C API functions that take no workspace, so the library allocates it.
// Launches on one stream run one after another, so they share a slot, which the stream keeps. A
// launch captured into a CUDA graph gets a slot of its own, since its replays may run beside any
// other launch; the graph owns it and gives it back once the graph and its instantiations are
// destroyed and their launches are done. Copies of one graph (its instantiations, clones and
// child-graph copies) share its slot, so they must not run at the same time.
inline int32_t *amax_reduction_workspace(cudaStream_t stream) {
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

inline void validate_workspace(const Tensor *workspace, size_t required_workspace_size,
                               size_t required_workspace_alignment) {
  if (workspace == nullptr) {
    NVTE_CHECK(required_workspace_size == 0, "Require a ", required_workspace_size,
               " byte workspace, but no workspace was provided.");
    return;
  }
  if (workspace->data.dptr == nullptr) return;
  NVTE_CHECK(workspace->data.buffer_size_bytes() >= std::max(size_t{1}, required_workspace_size),
             "Workspace tensor is smaller than the queried allocation requirement.");
  NVTE_CHECK(
      required_workspace_alignment <= 1 ||
          reinterpret_cast<uintptr_t>(workspace->data.dptr) % required_workspace_alignment == 0,
      "Workspace allocation does not satisfy the queried base alignment.");
}

// Returns false for a size query and true after invoking launch.
template <typename Launch>
bool query_workspace_or_launch_kernel(Tensor *workspace, size_t required_workspace_size,
                                      size_t required_workspace_alignment, Launch &&launch) {
  validate_workspace(workspace, required_workspace_size, required_workspace_alignment);
  if (workspace == nullptr) {
    launch(nullptr);
    return true;
  }
  // Execution needs a non-null pointer even when no temporary storage is used.
  const size_t required_bytes = std::max(size_t{1}, required_workspace_size);
  if (workspace->data.dptr == nullptr) {
    workspace->data.dtype = DType::kByte;
    workspace->data.shape = {required_bytes};
    return false;
  }
  launch(workspace);
  return true;
}

}  // namespace transformer_engine

#endif  // TRANSFORMER_ENGINE_COMMON_UTIL_WORKSPACE_H_
