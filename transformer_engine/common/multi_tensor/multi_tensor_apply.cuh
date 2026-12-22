/*************************************************************************
 * Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * See LICENSE for license information.
 ************************************************************************/
#pragma once

#include <assert.h>
#include <cuda_runtime.h>
#include <transformer_engine/multi_tensor.h>
#include <transformer_engine/transformer_engine.h>

#include <algorithm>
#include <cstdint>

#include "../common.h"

// This header is the one-stop shop for all your multi-tensor apply needs.

// Kernel parameter limit is 4 KB on pre-Hopper architectures (32 KB on SM90+).
// Storing per-tensor chunk prefix sums instead of flat per-block lookup tables
// removes the legacy 320-CTA launch cap while keeping metadata < 3.5 KB on all GPUs.
constexpr int depth_to_max_tensors[6] = {160, 112, 88, 72, 44, 48};
constexpr uint32_t kMultiTensorMaxChunksPerLaunch = 1u << 24;

inline int get_multi_tensor_persistent_grid_cap(int output_size) {
  int device = 0;
  if (cudaGetDevice(&device) != cudaSuccess || device < 0) return output_size;
  static int cached_sm_counts[64] = {0};
  int sm_count = 0;
  if (device < 64) {
    sm_count = cached_sm_counts[device];
    if (sm_count == 0) {
      if (cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, device) ==
              cudaSuccess &&
          sm_count > 0) {
        cached_sm_counts[device] = sm_count;
      }
    }
  } else {
    cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, device);
  }
  if (sm_count <= 0) return output_size;
  // BLOCK_SIZE=512 allows up to 4 resident CTAs/SM on Ampere/Hopper/Blackwell/Rubin.
  // Aligning the persistent grid cap to a full wave avoids tail-wave quantization.
  const int wave_ctas = sm_count * 4;
  if (output_size >= wave_ctas) {
    return (output_size / wave_ctas) * wave_ctas;
  }
  if (output_size >= sm_count) {
    return (output_size / sm_count) * sm_count;
  }
  return output_size;
}

template <int n, bool USE_FP8 = false>
struct TensorListMetadataBase {
  void *addresses[n][depth_to_max_tensors[n - 1]];
  int64_t sizes[depth_to_max_tensors[n - 1]];
  uint32_t chunk_offsets[depth_to_max_tensors[n - 1] + 1];
  int num_tensors;
  int start_tensor_this_launch;
  int64_t first_tensor_chunk_offset;

  __device__ __forceinline__ void get_tensor_and_chunk(uint32_t block_id, int &tensor_loc,
                                                       int64_t &chunk_idx) const {
    int lo = 0;
    int hi = num_tensors;
    while (lo + 1 < hi) {
      int mid = (lo + hi) >> 1;
      if (block_id >= chunk_offsets[mid]) {
        lo = mid;
      } else {
        hi = mid;
      }
    }
    tensor_loc = lo;
    chunk_idx = static_cast<int64_t>(block_id - chunk_offsets[lo]) +
                (lo == 0 ? first_tensor_chunk_offset : 0);
  }
};

template <int n, bool USE_FP8 = false>
struct TensorListMetadata : public TensorListMetadataBase<n, USE_FP8> {};

template <int n>
struct TensorListMetadata<n, true> : public TensorListMetadataBase<n, true> {
  void *fp8_meta_addresses[3][depth_to_max_tensors[n - 1]];
};

template <typename T, typename U, typename... ArgTypes>
__global__ void multi_tensor_apply_kernel(int64_t chunk_size, volatile int *noop_flag, T tl,
                                          U callable, ArgTypes... args) {
  // Hand the chunk information to the user-supplied functor to process however
  // it likes.
  callable(chunk_size, noop_flag, tl, args...);
}

template <int depth, bool USE_FP8 = false, typename T, typename... ArgTypes>
void multi_tensor_apply_with_max_blocks(
    int64_t block_size, int64_t chunk_size, int max_grid_size,
    const transformer_engine::Tensor &noop_flag,
    std::vector<std::vector<transformer_engine::Tensor *>> tensor_lists, T callable,
    cudaStream_t stream, ArgTypes... args) {
  static_assert(sizeof(TensorListMetadata<depth, USE_FP8>) <= 3584,
                "TensorListMetadata exceeds safe 4 KB CUDA kernel parameter budget");
  const size_t num_tensor_lists = tensor_lists.size();
  const size_t num_tensors_per_list = tensor_lists[0].size();

  if constexpr (USE_FP8) {
    NVTE_CHECK(num_tensor_lists == depth + 3,
               "tensor_lists.size() != depth + 3, tensor_lists should have 3 more tensors (scale, "
               "amax, scale_inv) for fp8");
  } else {
    NVTE_CHECK(num_tensor_lists == depth, "tensor_lists.size() != depth");
  }

  constexpr int max_tensors = depth_to_max_tensors[depth - 1];
  TensorListMetadata<depth, USE_FP8> tl;
  tl.chunk_offsets[0] = 0;
  tl.num_tensors = 0;
  tl.start_tensor_this_launch = 0;
  tl.first_tensor_chunk_offset = 0;
  uint32_t total_chunks = 0;

  auto flush_launch = [&]() {
    if (total_chunks == 0) return;
    uint32_t grid_size = total_chunks;
    if (max_grid_size > 0 && grid_size > static_cast<uint32_t>(max_grid_size)) {
      grid_size = static_cast<uint32_t>(max_grid_size);
    }
    multi_tensor_apply_kernel<<<grid_size, block_size, 0, stream>>>(
        chunk_size, reinterpret_cast<int *>(noop_flag.data.dptr), tl, callable, args...);
    NVTE_CHECK_CUDA(cudaGetLastError());
  };

  auto reset_batch = [&](size_t next_tensor, int64_t next_chunk_offset) {
    tl.num_tensors = 0;
    tl.chunk_offsets[0] = 0;
    tl.start_tensor_this_launch = static_cast<int>(next_tensor);
    tl.first_tensor_chunk_offset = next_chunk_offset;
    total_chunks = 0;
  };

  for (size_t t = 0; t < num_tensors_per_list; t++) {
    const int64_t n = tensor_lists[0][t]->numel();
    const int64_t chunks_this_tensor = (n + chunk_size - 1) / chunk_size;
    NVTE_CHECK(chunks_this_tensor > 0,
               "multi_tensor_apply expects tensors with at least one chunk; zero-sized tensors "
               "must be filtered before launch because they skip the chunk loop");

    int64_t chunk_start = 0;
    while (chunk_start < chunks_this_tensor) {
      if (tl.num_tensors == max_tensors || total_chunks == kMultiTensorMaxChunksPerLaunch) {
        flush_launch();
        reset_batch(t, chunk_start);
      }

      const int64_t rem_chunks = chunks_this_tensor - chunk_start;
      const uint32_t avail_chunks = kMultiTensorMaxChunksPerLaunch - total_chunks;
      if (rem_chunks > static_cast<int64_t>(avail_chunks) && tl.num_tensors > 0) {
        flush_launch();
        reset_batch(t, chunk_start);
      }

      const uint32_t chunks_to_take = static_cast<uint32_t>(
          std::min<int64_t>(chunks_this_tensor - chunk_start,
                            static_cast<int64_t>(kMultiTensorMaxChunksPerLaunch - total_chunks)));

      const int loc = tl.num_tensors;
      if (loc == 0) {
        tl.start_tensor_this_launch = static_cast<int>(t);
        tl.first_tensor_chunk_offset = chunk_start;
      }
      tl.sizes[loc] = n;
      for (int d = 0; d < depth; d++) {
        tl.addresses[d][loc] = tensor_lists[d][t]->data.dptr;
      }
      if constexpr (USE_FP8) {
        for (int i = 0; i < 3; i++) {
          tl.fp8_meta_addresses[i][loc] = tensor_lists[depth + i][t]->data.dptr;
        }
      }
      total_chunks += chunks_to_take;
      tl.chunk_offsets[loc + 1] = total_chunks;
      tl.num_tensors = loc + 1;
      chunk_start += chunks_to_take;

      if (chunk_start < chunks_this_tensor) {
        flush_launch();
        reset_batch(t, chunk_start);
      }
    }
  }
  flush_launch();
}

template <int depth, bool USE_FP8 = false, typename T, typename... ArgTypes>
void multi_tensor_apply(int64_t block_size, int64_t chunk_size,
                        const transformer_engine::Tensor &noop_flag,
                        std::vector<std::vector<transformer_engine::Tensor *>> tensor_lists,
                        T callable, cudaStream_t stream, ArgTypes... args) {
  multi_tensor_apply_with_max_blocks<depth, USE_FP8>(
      block_size, chunk_size, 0, noop_flag, std::move(tensor_lists), callable, stream, args...);
}
