/*************************************************************************
 * Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * See LICENSE for license information.
 ************************************************************************/
#pragma once

#include <algorithm>
#include <assert.h>
#include <cuda_runtime.h>
#include <transformer_engine/multi_tensor.h>
#include <transformer_engine/transformer_engine.h>

#include "../common.h"

// This header is the one-stop shop for all your multi-tensor apply needs.

// TODO:  Kernel arg size limit may be <4KB for some other cards (ie Jetson)
constexpr int depth_to_max_tensors[6] = {110, 64, 48, 36, 30, 24};
constexpr int depth_to_max_blocks[6] = {320, 320, 320, 320, 320, 320};

template <int n, bool USE_FP8 = false>
struct TensorListMetadataBase {
  void *addresses[n][depth_to_max_tensors[n - 1]];
  int64_t sizes[depth_to_max_tensors[n - 1]];
  unsigned char block_to_tensor[depth_to_max_blocks[n - 1]];
  int block_to_chunk[depth_to_max_blocks[n - 1]];
  int start_tensor_this_launch;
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
void multi_tensor_apply(int64_t block_size, int64_t chunk_size,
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

  TensorListMetadata<depth, USE_FP8> tl;

  tl.start_tensor_this_launch = 0;
  int loc_block_info = 0;
  int loc_tensor_info = 0;
  for (int t = 0; t < num_tensors_per_list; t++) {
    tl.sizes[loc_tensor_info] = tensor_lists[0][t]->numel();
    for (int d = 0; d < depth; d++)
      tl.addresses[d][loc_tensor_info] = tensor_lists[d][t]->data.dptr;
    if constexpr (USE_FP8) {
      for (int i = 0; i < 3; i++)
        tl.fp8_meta_addresses[i][loc_tensor_info] = tensor_lists[depth + i][t]->data.dptr;
    }
    loc_tensor_info++;

    auto chunks_this_tensor = (tensor_lists[0][t]->numel() + chunk_size - 1) / chunk_size;
    NVTE_CHECK(chunks_this_tensor > 0,
               "multi_tensor_apply expects tensors with at least one chunk; zero-sized tensors "
               "must be filtered before launch because they skip the chunk loop");

    for (auto chunk = 0; chunk < chunks_this_tensor; chunk++) {
      tl.block_to_tensor[loc_block_info] = loc_tensor_info - 1;
      tl.block_to_chunk[loc_block_info] = chunk;
      loc_block_info++;

      bool tensors_full =
          (loc_tensor_info == depth_to_max_tensors[depth - 1] && chunk == chunks_this_tensor - 1);
      bool blocks_full = (loc_block_info == depth_to_max_blocks[depth - 1]);
      bool last_chunk = (t == num_tensors_per_list - 1 && chunk == chunks_this_tensor - 1);
      if (tensors_full || blocks_full || last_chunk) {
        multi_tensor_apply_kernel<<<loc_block_info, block_size, 0, stream>>>(
            chunk_size, reinterpret_cast<int *>(noop_flag.data.dptr), tl, callable, args...);

        NVTE_CHECK_CUDA(cudaGetLastError());

        // Reset.  The control flow possibilities here make my brain hurt.
        loc_block_info = 0;
        if (chunk == chunks_this_tensor - 1) {
          loc_tensor_info = 0;
          tl.start_tensor_this_launch = t + 1;
        } else {
          tl.sizes[0] = tl.sizes[loc_tensor_info - 1];
          for (int d = 0; d < depth; d++) {
            tl.addresses[d][0] = tl.addresses[d][loc_tensor_info - 1];
          }
          if constexpr (USE_FP8) {
            for (int i = 0; i < 3; i++) {
              tl.fp8_meta_addresses[i][0] = tl.fp8_meta_addresses[i][loc_tensor_info - 1];
            }
          }
          loc_tensor_info = 1;
          tl.start_tensor_this_launch = t;
        }
      }
    }
  }
}

// Prefix-sum chunk metadata for multi_tensor_apply_prefix: replaces the legacy 320-block
// block_to_tensor/block_to_chunk lookup tables with per-tensor cumulative chunk counts,
// allowing large grids (eliminating repeated small-launch tail-wave drains on wide GPUs)
// while keeping kernel arguments comfortably under the universal 4 KB CUDA parameter limit.
constexpr int depth_to_max_prefix_tensors[6] = {110, 80, 64, 64, 64, 48};
constexpr int depth_to_max_prefix_tensors_fp8[6] = {80, 64, 56, 48, 48, 36};
constexpr int64_t kMaxPrefixBlocksPerLaunch = 1 << 20;

template <int n, bool USE_FP8 = false>
struct TensorListPrefixMetadataBase {
  static constexpr int kMaxTensors =
      USE_FP8 ? depth_to_max_prefix_tensors_fp8[n - 1] : depth_to_max_prefix_tensors[n - 1];
  void *addresses[n][kMaxTensors];
  int64_t sizes[kMaxTensors];
  int64_t first_chunk_offset;
  int cumulative_chunks[kMaxTensors];
  int num_tensors;
  int start_tensor_this_launch;

  template <typename index_t>
  __device__ __forceinline__ void resolve_block(const int block_idx, index_t &tensor_loc,
                                                index_t &chunk_idx) const {
    int lo = 0;
    int hi = num_tensors - 1;
    while (lo < hi) {
      const int mid = (lo + hi) >> 1;
      if (block_idx < cumulative_chunks[mid]) {
        hi = mid;
      } else {
        lo = mid + 1;
      }
    }
    tensor_loc = static_cast<index_t>(lo);
    const int prev_chunks = (lo > 0) ? cumulative_chunks[lo - 1] : 0;
    const int64_t base_chunk = (lo == 0) ? first_chunk_offset : 0;
    chunk_idx = static_cast<index_t>(base_chunk + static_cast<int64_t>(block_idx - prev_chunks));
  }
};

template <int n, bool USE_FP8 = false>
struct TensorListPrefixMetadata : public TensorListPrefixMetadataBase<n, USE_FP8> {};

template <int n>
struct TensorListPrefixMetadata<n, true> : public TensorListPrefixMetadataBase<n, true> {
  static constexpr int kMaxTensors = TensorListPrefixMetadataBase<n, true>::kMaxTensors;
  void *fp8_meta_addresses[3][kMaxTensors];
};

template <int BLOCK_THREADS, int MIN_BLOCKS_PER_SM, typename T, typename U, typename... ArgTypes>
__global__ void __launch_bounds__(BLOCK_THREADS, MIN_BLOCKS_PER_SM)
    multi_tensor_apply_prefix_kernel(int64_t chunk_size, volatile int *noop_flag, T tl, U callable,
                                     ArgTypes... args) {
  callable(chunk_size, noop_flag, tl, args...);
}

template <int depth, bool USE_FP8 = false, int BLOCK_THREADS = 512, int MIN_BLOCKS_PER_SM = 3,
          typename T, typename... ArgTypes>
void multi_tensor_apply_prefix(int64_t block_size, int64_t chunk_size,
                               const transformer_engine::Tensor &noop_flag,
                               std::vector<std::vector<transformer_engine::Tensor *>> tensor_lists,
                               T callable, cudaStream_t stream, ArgTypes... args) {
  static_assert(sizeof(TensorListPrefixMetadata<depth, USE_FP8>) <= 3800,
                "TensorListPrefixMetadata must fit comfortably within the 4 KB CUDA param limit.");
  NVTE_CHECK(block_size == BLOCK_THREADS, "Expected block_size=", BLOCK_THREADS, ", got ",
             block_size);
  const size_t num_tensor_lists = tensor_lists.size();
  const size_t num_tensors_per_list = tensor_lists[0].size();

  if constexpr (USE_FP8) {
    NVTE_CHECK(num_tensor_lists == depth + 3,
               "tensor_lists.size() != depth + 3, tensor_lists should have 3 more tensors (scale, "
               "amax, scale_inv) for fp8");
  } else {
    NVTE_CHECK(num_tensor_lists == depth, "tensor_lists.size() != depth");
  }

  constexpr int kMaxTensors = TensorListPrefixMetadata<depth, USE_FP8>::kMaxTensors;
  TensorListPrefixMetadata<depth, USE_FP8> tl;
  int loc_tensor_info = 0;
  int64_t total_blocks = 0;

  for (int t = 0; t < static_cast<int>(num_tensors_per_list); t++) {
    const int64_t numel = tensor_lists[0][t]->numel();
    const int64_t chunks_this_tensor = (numel + chunk_size - 1) / chunk_size;
    NVTE_CHECK(chunks_this_tensor > 0,
               "multi_tensor_apply_prefix expects tensors with at least one chunk; zero-sized "
               "tensors must be filtered before launch because they skip the chunk loop");

    int64_t chunk_offset = 0;
    while (chunk_offset < chunks_this_tensor) {
      const int64_t remaining = chunks_this_tensor - chunk_offset;
      const int64_t take = std::min(remaining, kMaxPrefixBlocksPerLaunch - total_blocks);
      if (loc_tensor_info == 0) {
        tl.start_tensor_this_launch = t;
        tl.first_chunk_offset = chunk_offset;
      }
      tl.sizes[loc_tensor_info] = numel;
      for (int d = 0; d < depth; d++) {
        tl.addresses[d][loc_tensor_info] = tensor_lists[d][t]->data.dptr;
      }
      if constexpr (USE_FP8) {
        for (int i = 0; i < 3; i++) {
          tl.fp8_meta_addresses[i][loc_tensor_info] = tensor_lists[depth + i][t]->data.dptr;
        }
      }
      total_blocks += take;
      tl.cumulative_chunks[loc_tensor_info] = static_cast<int>(total_blocks);
      loc_tensor_info++;
      chunk_offset += take;

      const bool tensors_full = (loc_tensor_info == kMaxTensors);
      const bool blocks_full = (total_blocks == kMaxPrefixBlocksPerLaunch);
      const bool last_work = (t == static_cast<int>(num_tensors_per_list) - 1 &&
                              chunk_offset == chunks_this_tensor);
      if (tensors_full || blocks_full || last_work) {
        tl.num_tensors = loc_tensor_info;
        multi_tensor_apply_prefix_kernel<BLOCK_THREADS, MIN_BLOCKS_PER_SM>
            <<<static_cast<unsigned int>(total_blocks), static_cast<unsigned int>(block_size), 0,
               stream>>>(chunk_size, reinterpret_cast<int *>(noop_flag.data.dptr), tl, callable,
                         args...);
        NVTE_CHECK_CUDA(cudaGetLastError());
        loc_tensor_info = 0;
        total_blocks = 0;
      }
    }
  }
}
