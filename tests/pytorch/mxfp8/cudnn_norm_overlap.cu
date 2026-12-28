/*************************************************************************
 * Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * See LICENSE for license information.
 ************************************************************************/

#include <cuda_runtime.h>

#include <cstdint>

namespace {

constexpr int kStateSize = 4100;
struct Holder {
  int* state = nullptr;
  int* host = nullptr;
  int* peer = nullptr;
  cudaStream_t poll = nullptr;
  cudaStream_t work = nullptr;
  int shared = 0;
};

#define CHECK_CUDA(call)                      \
  do {                                        \
    const auto status = (call);               \
    if (status != cudaSuccess) return status; \
  } while (false)

__device__ uint64_t time_ns() {
  uint64_t value;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(value));
  return value;
}

__global__ void hold(int* state, uint64_t duration_ns) {
  extern __shared__ unsigned char reserved[];
  reserved[threadIdx.x] = static_cast<unsigned char>(threadIdx.x);
  __syncthreads();
  unsigned int sm;
  asm volatile("mov.u32 %0, %%smid;" : "=r"(sm));
  if (sm >= kStateSize - 4) {
    if (threadIdx.x == 0) atomicAdd(state + 2, 1);
    return;
  }
  if (threadIdx.x == 0) {
    atomicAdd(state + 4 + sm, 1);
    __threadfence();
    atomicAdd(state + 1, 1);
    const auto deadline = time_ns() + duration_ns;
    while (atomicAdd_system(state, 0) == 0) {
      if (time_ns() >= deadline) {
        atomicAdd(state + 2, 1);
        break;
      }
      __nanosleep(1000);
    }
    atomicAdd(state + 3, 1);
  }
  __syncthreads();
}

__global__ void release(int* state) { atomicExch_system(state, 1); }

}  // namespace

extern "C" int holder_create(void** result) {
  auto* holder = new Holder;
  *result = holder;
  int device;
  cudaDeviceProp properties;
  CHECK_CUDA(cudaGetDevice(&device));
  CHECK_CUDA(cudaGetDeviceProperties(&properties, device));
  holder->shared = properties.sharedMemPerBlockOptin;
  CHECK_CUDA(
      cudaFuncSetAttribute(hold, cudaFuncAttributeMaxDynamicSharedMemorySize, holder->shared));
  int occupancy;
  CHECK_CUDA(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occupancy, hold, 32, holder->shared));
  if (occupancy != 1) return cudaErrorNotSupported;
  CHECK_CUDA(cudaMalloc(&holder->state, kStateSize * sizeof(int)));
  CHECK_CUDA(cudaMallocHost(&holder->host, kStateSize * sizeof(int)));
  CHECK_CUDA(cudaStreamCreateWithFlags(&holder->poll, cudaStreamNonBlocking));
  // Prewarm both kernels: lazy loading while the holder runs can create a false wait.
  CHECK_CUDA(cudaMemset(holder->state, 0, kStateSize * sizeof(int)));
  hold<<<1, 32, holder->shared>>>(holder->state, 1000);
  release<<<1, 1>>>(holder->state);
  CHECK_CUDA(cudaGetLastError());
  CHECK_CUDA(cudaDeviceSynchronize());
  return cudaSuccess;
}

extern "C" int holder_start(void* pointer, int blocks, int timeout_ms, void* stream) {
  auto* holder = static_cast<Holder*>(pointer);
  holder->work = static_cast<cudaStream_t>(stream);
  CHECK_CUDA(cudaMemsetAsync(holder->state, 0, kStateSize * sizeof(int), holder->work));
  // Polling runs on a separate stream and must not observe the previous iteration.
  CHECK_CUDA(cudaStreamSynchronize(holder->work));
  hold<<<blocks, 32, holder->shared, holder->work>>>(holder->state, uint64_t(timeout_ms) * 1000000);
  return cudaGetLastError();
}

extern "C" int holder_read(void* pointer, int* result) {
  auto* holder = static_cast<Holder*>(pointer);
  CHECK_CUDA(cudaMemcpyAsync(holder->host, holder->state, kStateSize * sizeof(int),
                             cudaMemcpyDeviceToHost, holder->poll));
  CHECK_CUDA(cudaStreamSynchronize(holder->poll));
  for (int index = 0; index < 4; ++index) result[index] = holder->host[index];
  result[4] = 0;
  for (int index = 4; index < kStateSize; ++index) result[4] += holder->host[index] > 0;
  return cudaSuccess;
}

extern "C" int holder_export(void* pointer, void* handle) {
  return cudaIpcGetMemHandle(static_cast<cudaIpcMemHandle_t*>(handle),
                             static_cast<Holder*>(pointer)->state);
}

extern "C" int holder_import(void* pointer, const void* handle, int peer_device) {
  int device;
  int native_atomics;
  CHECK_CUDA(cudaGetDevice(&device));
  CHECK_CUDA(cudaDeviceGetP2PAttribute(&native_atomics, cudaDevP2PAttrNativeAtomicSupported, device,
                                       peer_device));
  if (!native_atomics) return cudaErrorNotSupported;
  auto* holder = static_cast<Holder*>(pointer);
  return cudaIpcOpenMemHandle(reinterpret_cast<void**>(&holder->peer),
                              *static_cast<const cudaIpcMemHandle_t*>(handle),
                              cudaIpcMemLazyEnablePeerAccess);
}

extern "C" int holder_release(void* pointer, void* stream, int peer) {
  auto* holder = static_cast<Holder*>(pointer);
  release<<<1, 1, 0, static_cast<cudaStream_t>(stream)>>>(peer ? holder->peer : holder->state);
  return cudaGetLastError();
}

extern "C" int holder_finish(void* pointer) {
  return cudaStreamSynchronize(static_cast<Holder*>(pointer)->work);
}

extern "C" int holder_destroy(void* pointer) {
  auto* holder = static_cast<Holder*>(pointer);
  cudaError_t status = cudaDeviceSynchronize();
  if (holder->peer) cudaIpcCloseMemHandle(holder->peer);
  if (holder->state) cudaFree(holder->state);
  if (holder->host) cudaFreeHost(holder->host);
  if (holder->poll) cudaStreamDestroy(holder->poll);
  delete holder;
  return status;
}
