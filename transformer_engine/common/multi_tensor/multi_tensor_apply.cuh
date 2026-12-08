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
#include <limits>
#include <vector>

#include "../common.h"

// This header is the one-stop shop for all your multi-tensor apply needs.

namespace {

// Small tier fits under 4 KB so small tensor lists pay minimal parameter-copy overhead.
// Large tier fits under 28 KB (CUDA 12.1+ on sm_70+ supports up to 32 KB kernel parameters).
template <int depth, bool USE_FP8>
constexpr int mta_small_max_tensors() {
  if constexpr (USE_FP8) {
    return 44;
  } else if constexpr (depth == 1) {
    return 144;
  } else if constexpr (depth == 2) {
    return 112;
  } else if constexpr (depth == 3) {
    return 92;
  } else if constexpr (depth == 4) {
    return 76;
  } else if constexpr (depth == 5) {
    return 64;
  } else {
    return 56;
  }
}

template <int depth, bool USE_FP8>
constexpr int mta_large_max_tensors() {
  if constexpr (USE_FP8) {
    return 320;
  } else if constexpr (depth == 1) {
    return 1024;
  } else if constexpr (depth == 2) {
    return 768;
  } else if constexpr (depth == 3) {
    return 640;
  } else if constexpr (depth == 4) {
    return 512;
  } else if constexpr (depth == 5) {
    return 448;
  } else {
    return 384;
  }
}

}  // namespace

template <int n, int MAX_TENSORS, bool USE_FP8 = false>
struct TensorListMetadataBase {
  void *addresses[n][MAX_TENSORS];
  int64_t sizes[MAX_TENSORS];
  int64_t chunk_offsets[MAX_TENSORS + 1];
  int num_tensors;
  int start_tensor_this_launch;
};

template <int n, int MAX_TENSORS, bool USE_FP8 = false>
struct TensorListMetadata : public TensorListMetadataBase<n, MAX_TENSORS, USE_FP8> {};

template <int n, int MAX_TENSORS>
struct TensorListMetadata<n, MAX_TENSORS, true>
    : public TensorListMetadataBase<n, MAX_TENSORS, true> {
  void *fp8_meta_addresses[3][MAX_TENSORS];
};

__device__ __forceinline__ int mta_find_tensor_loc(const int64_t *chunk_offsets, int num_tensors,
                                                   int64_t chunk_id) {
  int lo = 0;
  int hi = num_tensors;
  while (lo + 1 < hi) {
    int mid = (lo + hi) >> 1;
    if (chunk_offsets[mid] <= chunk_id) {
      lo = mid;
    } else {
      hi = mid;
    }
  }
  return lo;
}

template <typename T, typename U, typename... ArgTypes>
__global__ void multi_tensor_apply_kernel(int64_t chunk_size, volatile int *noop_flag, T tl,
                                          U callable, ArgTypes... args) {
  const int64_t total_chunks = tl.chunk_offsets[tl.num_tensors];
  for (int64_t chunk_id = blockIdx.x; chunk_id < total_chunks; chunk_id += gridDim.x) {
    const int tensor_loc = mta_find_tensor_loc(tl.chunk_offsets, tl.num_tensors, chunk_id);
    const int64_t chunk_idx = chunk_id - tl.chunk_offsets[tensor_loc];
    callable(chunk_size, noop_flag, tl, tensor_loc, chunk_idx, args...);
    if (chunk_id + gridDim.x < total_chunks) {
      __syncthreads();
    }
  }
}

template <int depth, int MAX_TENSORS, bool USE_FP8, typename T, typename... ArgTypes>
void multi_tensor_apply_impl(
    int64_t block_size, int64_t chunk_size, int64_t max_grid_size,
    const transformer_engine::Tensor &noop_flag,
    const std::vector<std::vector<transformer_engine::Tensor *>> &tensor_lists, T callable,
    cudaStream_t stream, ArgTypes... args) {
  static_assert(sizeof(TensorListMetadata<depth, MAX_TENSORS, USE_FP8>) <= 28672,
                "TensorListMetadata exceeds safe CUDA kernel parameter budget");

  const size_t num_tensors_per_list = tensor_lists[0].size();
  TensorListMetadata<depth, MAX_TENSORS, USE_FP8> tl;

  for (size_t start = 0; start < num_tensors_per_list; start += MAX_TENSORS) {
    const int batch_tensors =
        static_cast<int>(std::min<size_t>(MAX_TENSORS, num_tensors_per_list - start));
    tl.num_tensors = batch_tensors;
    tl.start_tensor_this_launch = static_cast<int>(start);
    tl.chunk_offsets[0] = 0;

    for (int i = 0; i < batch_tensors; i++) {
      const size_t t = start + i;
      const int64_t numel = tensor_lists[0][t]->numel();
      tl.sizes[i] = numel;
      for (int d = 0; d < depth; d++) {
        tl.addresses[d][i] = tensor_lists[d][t]->data.dptr;
      }
      if constexpr (USE_FP8) {
        for (int m = 0; m < 3; m++) {
          tl.fp8_meta_addresses[m][i] = tensor_lists[depth + m][t]->data.dptr;
        }
      }
      const int64_t chunks_this_tensor = (numel + chunk_size - 1) / chunk_size;
      NVTE_CHECK(chunks_this_tensor > 0,
                 "multi_tensor_apply expects tensors with at least one chunk; zero-sized tensors "
                 "must be filtered before launch because they skip the chunk loop");
      tl.chunk_offsets[i + 1] = tl.chunk_offsets[i] + chunks_this_tensor;
    }

    const int64_t total_chunks = tl.chunk_offsets[batch_tensors];
    const int grid_x = static_cast<int>(std::min<int64_t>(total_chunks, max_grid_size));
    multi_tensor_apply_kernel<<<grid_x, block_size, 0, stream>>>(
        chunk_size, reinterpret_cast<int *>(noop_flag.data.dptr), tl, callable, args...);
    NVTE_CHECK_CUDA(cudaGetLastError());
  }
}

template <int depth, bool USE_FP8 = false, typename T, typename... ArgTypes>
void multi_tensor_apply_grid(int64_t block_size, int64_t chunk_size, int64_t max_grid_size,
                             const transformer_engine::Tensor &noop_flag,
                             std::vector<std::vector<transformer_engine::Tensor *>> tensor_lists,
                             T callable, cudaStream_t stream, ArgTypes... args) {
  const size_t num_tensor_lists = tensor_lists.size();
  const size_t num_tensors_per_list = tensor_lists[0].size();

  if constexpr (USE_FP8) {
    NVTE_CHECK(num_tensor_lists == depth + 3,
               "tensor_lists.size() != depth + 3, tensor_lists should have 3 more tensors (scale, "
               "amax, scale_inv) for fp8");
  } else {
    NVTE_CHECK(num_tensor_lists == depth, "tensor_lists.size() != depth");
  }

  constexpr int small_max = mta_small_max_tensors<depth, USE_FP8>();
  constexpr int large_max = mta_large_max_tensors<depth, USE_FP8>();
  if (num_tensors_per_list <= small_max) {
    multi_tensor_apply_impl<depth, small_max, USE_FP8>(
        block_size, chunk_size, max_grid_size, noop_flag, tensor_lists, callable, stream, args...);
  } else {
    multi_tensor_apply_impl<depth, large_max, USE_FP8>(
        block_size, chunk_size, max_grid_size, noop_flag, tensor_lists, callable, stream, args...);
  }
}

template <int depth, bool USE_FP8 = false, typename T, typename... ArgTypes>
void multi_tensor_apply(int64_t block_size, int64_t chunk_size,
                        const transformer_engine::Tensor &noop_flag,
                        std::vector<std::vector<transformer_engine::Tensor *>> tensor_lists,
                        T callable, cudaStream_t stream, ArgTypes... args) {
  multi_tensor_apply_grid<depth, USE_FP8>(block_size, chunk_size, std::numeric_limits<int>::max(),
                                          noop_flag, std::move(tensor_lists), callable, stream,
                                          args...);
}
