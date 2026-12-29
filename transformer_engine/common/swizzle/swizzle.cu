/*************************************************************************
 * Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * See LICENSE for license information.
 ************************************************************************/

#include <cuda_runtime.h>
#include <transformer_engine/swizzle.h>

#include <algorithm>
#include <cassert>
#include <mutex>
#include <numeric>
#include <type_traits>
#include <vector>

#include "../common.h"
#include "../util/cuda_runtime.h"
#include "../util/logging.h"
#include "../util/system.h"
#include "transformer_engine/transformer_engine.h"

namespace transformer_engine {
namespace {

// Same convention as the quantize kernels: skip all work when noop[0] == 1.
__device__ __forceinline__ bool swizzle_is_noop(const float* noop) {
  return noop != nullptr && noop[0] == 1.0f;
}

constexpr int MXFP8_BLOCK_SIZE = 32;
constexpr int NVFP4_BLOCK_SIZE = 16;

__device__ __forceinline__ size_t mxfp8_gemm_swizzled_scale_idx(size_t row, size_t col,
                                                                size_t num_tiles_x) {
  constexpr size_t tile_dim_x = 4;
  constexpr size_t tile_dim_y = 128;
  constexpr size_t tile_size = tile_dim_x * tile_dim_y;
  const size_t tile_x = col / tile_dim_x;
  const size_t tile_y = row / tile_dim_y;
  const size_t in_tile_x = col % tile_dim_x;
  const size_t in_tile_y = row % tile_dim_y;
  size_t idx = (tile_y * num_tiles_x + tile_x) * tile_size;
  idx += (in_tile_y % 32) * 16 + (in_tile_y / 32) * 4 + in_tile_x;
  return idx;
}

__global__ void pack_mxfp8_rowwise_scales_for_batched_gemm_kernel(
    const uint8_t* input, uint8_t* output, int64_t rows_per_batch, int64_t batch_count,
    int64_t scale_cols, int64_t input_row_stride, int64_t output_batch_stride, int64_t num_tiles_x,
    bool batch_major, bool batch_in_features) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t numel = batch_count * rows_per_batch * scale_cols;
  if (idx >= numel) return;

  const int64_t col = idx % scale_cols;
  const int64_t row_and_batch = idx / scale_cols;
  const int64_t row = row_and_batch % rows_per_batch;
  const int64_t batch = row_and_batch / rows_per_batch;
  const int64_t input_row =
      batch_in_features ? row
                        : (batch_major ? batch * rows_per_batch + row : row * batch_count + batch);
  const int64_t input_col = batch_in_features ? batch * scale_cols + col : col;
  const size_t output_idx =
      static_cast<size_t>(batch) * output_batch_stride +
      mxfp8_gemm_swizzled_scale_idx(row, col, static_cast<size_t>(num_tiles_x));
  output[output_idx] = input[input_row * input_row_stride + input_col];
}

__global__ void pack_mxfp8_columnwise_scales_for_batched_gemm_kernel(
    const uint8_t* input, uint8_t* output, int64_t scale_rows_per_batch, int64_t batch_count,
    int64_t features, int64_t input_row_stride, int64_t output_batch_stride, int64_t num_tiles_x,
    bool batch_major) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t numel = batch_count * scale_rows_per_batch * features;
  if (idx >= numel) return;

  const int64_t feature = idx % features;
  const int64_t scale_row_and_batch = idx / features;
  const int64_t scale_row = scale_row_and_batch % scale_rows_per_batch;
  const int64_t batch = scale_row_and_batch / scale_rows_per_batch;
  const int64_t input_row = batch_major ? batch * scale_rows_per_batch + scale_row : scale_row;
  const int64_t input_col = batch_major ? feature : batch * features + feature;
  const size_t output_idx =
      static_cast<size_t>(batch) * output_batch_stride +
      mxfp8_gemm_swizzled_scale_idx(feature, scale_row, static_cast<size_t>(num_tiles_x));
  output[output_idx] = input[input_row * input_row_stride + input_col];
}

constexpr __device__ __host__ int TB_DIM = 32;
constexpr __device__ __host__ int NEW_SF_TILE_DIM_K = 16;
constexpr __device__ __host__ int N_SF_PER_TD_PER_TILE = 4;

// output is in ~K-major interleaved blocks
constexpr __device__ __host__ int NEW_SF_TILE_DIM_K_I32 = NEW_SF_TILE_DIM_K / 4;
constexpr __device__ __host__ int NEW_SF_TILE_DIM_M_I32 = 32;

// Shared layout for the optimized rowwise full-width and columnwise chunk kernels. Their local K
// dimension indexes blocks along the quantized axis; local M is the other axis. An M tile spans
// 128 rows in rowwise scales or 128 columns in columnwise scales. Each scale is one byte; a
// uint32_t word packs four scales. One output block holds 128 M positions by four K scale
// positions, or 512 bytes.
constexpr int kSwizzleTileDimM = 128;
constexpr int kScalesPerWord = 4;
constexpr int kBytesPerWord = sizeof(uint32_t);
// One byte per M position makes a 128-position span eight 16-byte vectors.
constexpr int kVectorsPerMSpan = kSwizzleTileDimM / sizeof(int4);
constexpr int kMPositionsPerSwizzleGroup = kSwizzleTileDimM / kScalesPerWord;
constexpr int kSwizzleOutputBlockBytes = kSwizzleTileDimM * kScalesPerWord;

// Both optimized multi-tensor variants store at most this many descriptors per launch.
constexpr int kMaxTensorsPerLaunch = 64;

// Rowwise full-width kernels and their dispatch thresholds. Narrow rows always use this kernel;
// wider rows use it for tiny grids or grids large enough to occupy the GPU.
constexpr int kRowwiseThreadsPerBlock = 128;
constexpr int kRowwiseMaxSharedMemoryBytes = 32 * 1024;
constexpr int kRowwiseNarrowSharedMemoryBytes = 17 * 1024;
constexpr int kRowwiseWideSharedMemoryBytes = 30 * 1024;
constexpr int kRowwiseMaxTinyTiles = 16;
// Largest rowwise grid before several row tiles share a block.
constexpr int kRowwiseMaxBlocks = 1536;

// Columnwise chunk kernels and the dispatch threshold for switching from 32 to 128 scale rows.
constexpr int kColumnwiseSmallChunkRows = 32;
constexpr int kColumnwiseLargeChunkRows = 128;
constexpr int kColumnwiseThreadsPerBlock = 256;
constexpr int kColumnwiseMaxBlocksWith32RowChunks = 1024;

template <typename LType>
__device__ inline void regs_shuffle_with_bit_shifts(LType* regs_vec) {
  // inp, 4-byte chunks [0,1,2,3, 4,5,6,7, 8,9,10,11, 12,13,14,15]
  // out, swapping byte to form new 4-byte chunks [0,4,8,12, 1,5,9,13, 2,6,10,14, 3,7,11,15]

  constexpr int N_TILE_PER_TD = sizeof(LType) / sizeof(int);
  constexpr int kVectorSize = N_SF_PER_TD_PER_TILE * N_TILE_PER_TD;
  int32_t new_regs[kVectorSize];
  int32_t* regs = reinterpret_cast<int32_t*>(regs_vec);

#pragma unroll
  for (int i = 0; i < N_TILE_PER_TD; i++) {
#pragma unroll
    for (int j = 0; j < N_SF_PER_TD_PER_TILE; j++) {
      new_regs[i * N_SF_PER_TD_PER_TILE + j] =
          (((regs[i + 0 * N_TILE_PER_TD] >> 8 * j) & 0xFF)) |
          (((regs[i + 1 * N_TILE_PER_TD] >> 8 * j) & 0xFF) << 8) |
          (((regs[i + 2 * N_TILE_PER_TD] >> 8 * j) & 0xFF) << 16) |
          (((regs[i + 3 * N_TILE_PER_TD] >> 8 * j) & 0xFF) << 24);
    }
  }
#pragma unroll
  for (int i = 0; i < kVectorSize; i++) regs[i] = new_regs[i];
}

template <typename LType>
__device__ inline void regs_unshuffle_with_bit_shifts(LType* regs_vec) {
  // Inverse of regs_shuffle_with_bit_shifts
  // inp, 4-byte chunks [0,4,8,12, 1,5,9,13, 2,6,10,14, 3,7,11,15]
  // out, swapping byte to form new 4-byte chunks [0,1,2,3, 4,5,6,7, 8,9,10,11, 12,13,14,15]

  constexpr int N_TILE_PER_TD = sizeof(LType) / sizeof(int);
  constexpr int kVectorSize = N_SF_PER_TD_PER_TILE * N_TILE_PER_TD;
  int32_t new_regs[kVectorSize];
  int32_t* regs = reinterpret_cast<int32_t*>(regs_vec);

#pragma unroll
  for (int i = 0; i < N_TILE_PER_TD; i++) {
#pragma unroll
    for (int j = 0; j < N_SF_PER_TD_PER_TILE; j++) {
      new_regs[i + j * N_TILE_PER_TD] =
          ((regs[i * N_SF_PER_TD_PER_TILE + 0] >> 8 * j) & 0xFF) |
          (((regs[i * N_SF_PER_TD_PER_TILE + 1] >> 8 * j) & 0xFF) << 8) |
          (((regs[i * N_SF_PER_TD_PER_TILE + 2] >> 8 * j) & 0xFF) << 16) |
          (((regs[i * N_SF_PER_TD_PER_TILE + 3] >> 8 * j) & 0xFF) << 24);
    }
  }
#pragma unroll
  for (int i = 0; i < kVectorSize; i++) regs[i] = new_regs[i];
}

// IS_PADDED_K / IS_PADDED_M select the boundary-block specialization at compile
// time so the inner load loop avoids the per-iteration runtime checks. The
// caller computes the runtime predicates from blockIdx/gridDim once per block
// (uniform across the block) and dispatches to the right specialization.
template <typename LType, int SF_TILE_DIM_M, int SF_TILE_DIM_K, bool IS_PADDED_K, bool IS_PADDED_M>
__device__ void swizzle_col_scaling_kernel_impl(const void* input, void* output, const int M,
                                                const int K, const int original_M,
                                                const int original_K, const int bid_x,
                                                const int bid_y, const int grid_dim_x,
                                                const int grid_dim_y) {
  constexpr int N_TILE_PER_TD = sizeof(LType) / sizeof(int);
  constexpr int N_SF_PER_TD = N_TILE_PER_TD * N_SF_PER_TD_PER_TILE;
  constexpr int SF_TILE_SIZE_I32 = SF_TILE_DIM_M * SF_TILE_DIM_K / 4;

  // input is in M-major
  constexpr int SF_TILE_DIM_M_I32 = SF_TILE_DIM_M / 4;
  constexpr int SF_TILE_DIM_K_I32 = SF_TILE_DIM_K;

  const int M_i32 = M / 4;
  const int K_i32 = K;

  int m_tiles_in_tb = N_TILE_PER_TD;
  int k_tiles_in_tb = TB_DIM;
  if (bid_x == grid_dim_x - 1) {
    k_tiles_in_tb = (K_i32 / SF_TILE_DIM_K_I32 - 1) % k_tiles_in_tb + 1;
  }
  if (bid_y == grid_dim_y - 1) {
    m_tiles_in_tb = (M_i32 / SF_TILE_DIM_M_I32 - 1) % m_tiles_in_tb + 1;
  }

  const int input_offset =
      bid_x * TB_DIM * SF_TILE_DIM_K_I32 * M_i32 + bid_y * N_TILE_PER_TD * SF_TILE_DIM_M_I32;
  const int32_t* input_i32 = reinterpret_cast<const int32_t*>(input) + input_offset;
  int32_t* output_i32[N_TILE_PER_TD];
#pragma unroll
  for (int i = 0; i < m_tiles_in_tb; i++) {
    output_i32[i] = reinterpret_cast<int32_t*>(output) + bid_x * TB_DIM * SF_TILE_SIZE_I32 +
                    (bid_y * N_TILE_PER_TD + i) * SF_TILE_DIM_M_I32 * K_i32;
  }
  extern __shared__ int slm[];

  // load, global -> regs
  // Each register read for a given i is along the M direction at K-coord
  // (bid_x * TB_DIM * SF_TILE_DIM_K + threadIdx.y * SF_TILE_DIM_K + i). When that
  // K-coord is past original_K, the entire register is out of the per-tensor data
  // region (which may be the unpadded compact extent), so we must NOT issue the
  // __ldg there -- it could read past the per-tensor buffer (and, for the last
  // tensor in a grouped allocation, past the end of the allocation entirely).
  LType regs_vec[N_SF_PER_TD_PER_TILE];
  if (threadIdx.x * N_TILE_PER_TD < m_tiles_in_tb * SF_TILE_DIM_M_I32 &&
      threadIdx.y < k_tiles_in_tb) {
    const int k_base = bid_x * TB_DIM * SF_TILE_DIM_K + threadIdx.y * SF_TILE_DIM_K;
#pragma unroll
    for (int i = 0; i < N_SF_PER_TD_PER_TILE; i++) {
      const int thread_offset =
          (threadIdx.y * SF_TILE_DIM_K_I32 + i) * M_i32 + threadIdx.x * N_TILE_PER_TD;
      const int k_coord = k_base + i;
      if constexpr (IS_PADDED_K) {
        if (k_coord >= original_K) {
          // Entire register is past original_K: zero directly without loading.
          uint8_t* zero_bytes = reinterpret_cast<uint8_t*>(regs_vec + i);
#pragma unroll
          for (int j = 0; j < static_cast<int>(sizeof(LType)); j++) zero_bytes[j] = 0;
          continue;
        }
      }
      regs_vec[i] = __ldg(reinterpret_cast<const LType*>(input_i32 + thread_offset));
      // Per-byte M masking is still needed when only part of the register is past
      // original_M (i.e. K-coord is in range but the M position spans the boundary).
      if constexpr (IS_PADDED_M) {
        for (int j = 0; j < N_TILE_PER_TD * sizeof(int); j++) {
          const int index = (input_offset + thread_offset) * sizeof(int) + j;
          if (index % M >= original_M) {
            reinterpret_cast<uint8_t*>(regs_vec + i)[j] = 0;
          }
        }
      }
    }

    // local shuffle
    regs_shuffle_with_bit_shifts(regs_vec);

    // store, regs -> shared
    int tM = threadIdx.x * N_SF_PER_TD;
    int* slm_tile = slm + (threadIdx.y * SF_TILE_SIZE_I32 +
                           tM / SF_TILE_DIM_M * k_tiles_in_tb * SF_TILE_SIZE_I32);
#pragma unroll
    for (int i = 0; i < N_SF_PER_TD; i++) {
      /* TODO rotate_i */
      slm_tile[(tM % SF_TILE_DIM_M) / NEW_SF_TILE_DIM_M_I32 +
               ((tM + i) % NEW_SF_TILE_DIM_M_I32) * NEW_SF_TILE_DIM_K_I32] =
          reinterpret_cast<int*>(regs_vec)[i];
    }
  }
  __syncthreads();

  // store, shared -> global
  int linear_id = threadIdx.y * blockDim.x + threadIdx.x;
#pragma unroll
  for (int i = 0; i < m_tiles_in_tb; i++) {
    __align__(16) int4* output_v4i = reinterpret_cast<int4*>(output_i32[i]);
    __align__(16) int4* slm_v4i =
        reinterpret_cast<int4*>(slm + i * k_tiles_in_tb * SF_TILE_SIZE_I32);
#pragma unroll
    for (int j = linear_id; j < SF_TILE_SIZE_I32 * k_tiles_in_tb / 4;
         j += blockDim.x * blockDim.y) {
      output_v4i[j] = slm_v4i[j];
    }
  }
}

// Dispatch helper: pick the right (IS_PADDED_K, IS_PADDED_M) col-scaling impl
// specialization at runtime based on the per-block padding predicates. The
// branching here is uniform across all threads in the block, so the indirect
// path each block takes still inlines cleanly.
template <typename LType, int SF_TILE_DIM_M, int SF_TILE_DIM_K>
__device__ __forceinline__ void dispatch_swizzle_col_scaling_kernel_impl(
    const void* input, void* output, const int M, const int K, const int original_M,
    const int original_K, const int bid_x, const int bid_y, const int grid_dim_x,
    const int grid_dim_y, const bool padding_k, const bool padding_m) {
  if (padding_k && padding_m) {
    swizzle_col_scaling_kernel_impl<LType, SF_TILE_DIM_M, SF_TILE_DIM_K, /*IS_PADDED_K=*/true,
                                    /*IS_PADDED_M=*/true>(
        input, output, M, K, original_M, original_K, bid_x, bid_y, grid_dim_x, grid_dim_y);
  } else if (padding_k) {
    swizzle_col_scaling_kernel_impl<LType, SF_TILE_DIM_M, SF_TILE_DIM_K, /*IS_PADDED_K=*/true,
                                    /*IS_PADDED_M=*/false>(
        input, output, M, K, original_M, original_K, bid_x, bid_y, grid_dim_x, grid_dim_y);
  } else if (padding_m) {
    swizzle_col_scaling_kernel_impl<LType, SF_TILE_DIM_M, SF_TILE_DIM_K, /*IS_PADDED_K=*/false,
                                    /*IS_PADDED_M=*/true>(
        input, output, M, K, original_M, original_K, bid_x, bid_y, grid_dim_x, grid_dim_y);
  } else {
    swizzle_col_scaling_kernel_impl<LType, SF_TILE_DIM_M, SF_TILE_DIM_K, /*IS_PADDED_K=*/false,
                                    /*IS_PADDED_M=*/false>(
        input, output, M, K, original_M, original_K, bid_x, bid_y, grid_dim_x, grid_dim_y);
  }
}

template <typename LType>
__device__ inline void regs_shuffle(LType* regs_vec) {
  constexpr int N_TILE_PER_TD = sizeof(LType) / sizeof(int);
  if constexpr (N_TILE_PER_TD == 1) return;

  constexpr int kVectorSize = N_SF_PER_TD_PER_TILE * N_TILE_PER_TD;
  int32_t tmp[kVectorSize];
  int32_t* ptr = reinterpret_cast<int32_t*>(regs_vec);
#pragma unroll
  for (int i = 0; i < kVectorSize; i++)
    tmp[i % N_TILE_PER_TD * N_SF_PER_TD_PER_TILE + i / N_TILE_PER_TD] = ptr[i];

#pragma unroll
  for (int i = 0; i < kVectorSize; i++) ptr[i] = tmp[i];
}

// Inverse of regs_shuffle.
template <typename LType>
__device__ inline void regs_unshuffle(LType* regs_vec) {
  constexpr int N_TILE_PER_TD = sizeof(LType) / sizeof(int);
  if constexpr (N_TILE_PER_TD == 1) return;

  constexpr int kVectorSize = N_SF_PER_TD_PER_TILE * N_TILE_PER_TD;
  int32_t tmp[kVectorSize];
  int32_t* ptr = reinterpret_cast<int32_t*>(regs_vec);
#pragma unroll
  for (int i = 0; i < kVectorSize; i++)
    tmp[i % N_SF_PER_TD_PER_TILE * N_TILE_PER_TD + i / N_SF_PER_TD_PER_TILE] = ptr[i];

#pragma unroll
  for (int i = 0; i < kVectorSize; i++) ptr[i] = tmp[i];
}

// IS_PADDED_K / IS_PADDED_M select the boundary-block specialization at compile
// time so the inner load loop avoids the per-iteration runtime checks. The
// caller computes the runtime predicates from blockIdx/gridDim once per block
// (uniform across the block) and dispatches to the right specialization.
template <typename LType, int SF_TILE_DIM_M, int SF_TILE_DIM_K, bool IS_PADDED_K, bool IS_PADDED_M>
__device__ void swizzle_row_scaling_kernel_impl(const void* input, void* output, const int M,
                                                const int K, const int original_M,
                                                const int original_K, const int bid_x,
                                                const int bid_y, const int grid_dim_x,
                                                const int grid_dim_y) {
  constexpr int N_TILE_PER_TD = sizeof(LType) / sizeof(int);
  constexpr int N_TILES_IN_TB = TB_DIM * N_TILE_PER_TD;

  // input is in K-major
  constexpr int SF_TILE_SIZE_I32 = SF_TILE_DIM_M * SF_TILE_DIM_K / 4;
  constexpr int SF_TILE_DIM_M_I32 = SF_TILE_DIM_M;

  int n_tiles_in_tb = N_TILES_IN_TB;
  const int K_i32 = K / 4;
  if (bid_x == grid_dim_x - 1) {
    n_tiles_in_tb = (K_i32 - 1) % N_TILES_IN_TB + 1;
  }

  const int input_offset = bid_y * SF_TILE_DIM_M_I32 * K_i32 + bid_x * N_TILES_IN_TB;
  const int* input_i32 = reinterpret_cast<const int*>(input) + input_offset;
  int* output_i32 = reinterpret_cast<int*>(output) + bid_y * SF_TILE_DIM_M_I32 * K_i32 +
                    bid_x * N_TILES_IN_TB * SF_TILE_SIZE_I32;

  extern __shared__ int4 slm_v4i[];

  // load, global -> regs
  // Each register read for a given i is along the K direction at row
  // (bid_y * SF_TILE_DIM_M + i * TB_DIM + threadIdx.y). When that row is past
  // original_M, the entire register is out of the per-tensor data region (which
  // may be the unpadded compact extent), so we must NOT issue the __ldg there --
  // it could read past the per-tensor buffer (and, for the last tensor in a
  // grouped allocation, past the end of the allocation entirely).
  LType regs_vec[N_SF_PER_TD_PER_TILE];
  if (threadIdx.x * N_TILE_PER_TD < n_tiles_in_tb) {
#pragma unroll
    for (int i = 0; i < N_SF_PER_TD_PER_TILE; i++) {
      const int row = bid_y * SF_TILE_DIM_M + i * TB_DIM + threadIdx.y;
      const int thread_offset = (i * TB_DIM + threadIdx.y) * K_i32 + threadIdx.x * N_TILE_PER_TD;
      if constexpr (IS_PADDED_M) {
        if (row >= original_M) {
          // Entire register is past original_M: zero directly without loading.
          uint8_t* zero_bytes = reinterpret_cast<uint8_t*>(regs_vec + i);
#pragma unroll
          for (int j = 0; j < static_cast<int>(sizeof(LType)); j++) zero_bytes[j] = 0;
          continue;
        }
      }
      regs_vec[i] = __ldg(reinterpret_cast<const LType*>(input_i32 + thread_offset));
      // Per-byte K masking is still needed when only part of the register is past
      // original_K (i.e. row is in range but the K position spans the boundary).
      if constexpr (IS_PADDED_K) {
#pragma unroll
        for (int j = 0; j < N_TILE_PER_TD * sizeof(int); j++) {
          const int index = (input_offset + thread_offset) * sizeof(int) + j;
          if (index % K >= original_K) {
            reinterpret_cast<uint8_t*>(regs_vec + i)[j] = 0;
          }
        }
      }
    }

    // shuffle regs
    regs_shuffle<LType>(regs_vec);

// store, regs -> shared
#pragma unroll
    for (int i = 0; i < N_TILE_PER_TD; i++) {
      /* TODO rotate i */
      slm_v4i[(threadIdx.x * N_TILE_PER_TD + i) * SF_TILE_SIZE_I32 / 4 + threadIdx.y] =
          reinterpret_cast<int4*>(regs_vec)[i];
    }
  }
  __syncthreads();

  // store, shared -> global
  int linear_id = threadIdx.y * blockDim.x + threadIdx.x;
  __align__(16) int4* output_v4i = reinterpret_cast<int4*>(output_i32);
#pragma unroll
  for (int i = linear_id; i < SF_TILE_SIZE_I32 * n_tiles_in_tb / 4; i += blockDim.x * blockDim.y) {
    output_v4i[i] = slm_v4i[i];
  }
}

// Dispatch helper: pick the right (IS_PADDED_K, IS_PADDED_M) row-scaling impl
// specialization at runtime based on the per-block padding predicates. The
// branching here is uniform across all threads in the block, so the indirect
// path each block takes still inlines cleanly.
template <typename LType, int SF_TILE_DIM_M, int SF_TILE_DIM_K>
__device__ __forceinline__ void dispatch_swizzle_row_scaling_kernel_impl(
    const void* input, void* output, const int M, const int K, const int original_M,
    const int original_K, const int bid_x, const int bid_y, const int grid_dim_x,
    const int grid_dim_y, const bool padding_k, const bool padding_m) {
  if (padding_k && padding_m) {
    swizzle_row_scaling_kernel_impl<LType, SF_TILE_DIM_M, SF_TILE_DIM_K, /*IS_PADDED_K=*/true,
                                    /*IS_PADDED_M=*/true>(
        input, output, M, K, original_M, original_K, bid_x, bid_y, grid_dim_x, grid_dim_y);
  } else if (padding_k) {
    swizzle_row_scaling_kernel_impl<LType, SF_TILE_DIM_M, SF_TILE_DIM_K, /*IS_PADDED_K=*/true,
                                    /*IS_PADDED_M=*/false>(
        input, output, M, K, original_M, original_K, bid_x, bid_y, grid_dim_x, grid_dim_y);
  } else if (padding_m) {
    swizzle_row_scaling_kernel_impl<LType, SF_TILE_DIM_M, SF_TILE_DIM_K, /*IS_PADDED_K=*/false,
                                    /*IS_PADDED_M=*/true>(
        input, output, M, K, original_M, original_K, bid_x, bid_y, grid_dim_x, grid_dim_y);
  } else {
    swizzle_row_scaling_kernel_impl<LType, SF_TILE_DIM_M, SF_TILE_DIM_K, /*IS_PADDED_K=*/false,
                                    /*IS_PADDED_M=*/false>(
        input, output, M, K, original_M, original_K, bid_x, bid_y, grid_dim_x, grid_dim_y);
  }
}

template <typename LType, int SF_TILE_DIM_M, int SF_TILE_DIM_K>
__global__ void __launch_bounds__(TB_DIM* TB_DIM)
    swizzle_row_scaling_kernel(const void* input, void* output, const int M, const int K,
                               const int original_M, const int original_K) {
  const bool padding_m = (blockIdx.y == gridDim.y - 1) && (original_M < M);
  const bool padding_k = (blockIdx.x == gridDim.x - 1) && (original_K < K);
  dispatch_swizzle_row_scaling_kernel_impl<LType, SF_TILE_DIM_M, SF_TILE_DIM_K>(
      input, output, M, K, original_M, original_K, blockIdx.x, blockIdx.y, gridDim.x, gridDim.y,
      padding_k, padding_m);
}

template <typename LType, int SF_TILE_DIM_M, int SF_TILE_DIM_K>
__device__ void unswizzle_row_scaling_kernel_impl(const void* input, void* output, const int M,
                                                  const int K, const int bid_x, const int bid_y,
                                                  const int grid_dim_x, const int grid_dim_y) {
  constexpr int N_TILE_PER_TD = sizeof(LType) / sizeof(int);
  constexpr int N_TILES_IN_TB = TB_DIM * N_TILE_PER_TD;

  constexpr int SF_TILE_SIZE_I32 = SF_TILE_DIM_M * SF_TILE_DIM_K / 4;
  constexpr int SF_TILE_DIM_M_I32 = SF_TILE_DIM_M;

  int n_tiles_in_tb = N_TILES_IN_TB;
  const int K_i32 = K / 4;
  if (bid_x == grid_dim_x - 1) {
    n_tiles_in_tb = (K_i32 - 1) % N_TILES_IN_TB + 1;
  }

  const int input_offset =
      bid_y * SF_TILE_DIM_M_I32 * K_i32 + bid_x * N_TILES_IN_TB * SF_TILE_SIZE_I32;
  const int* input_i32 = reinterpret_cast<const int*>(input) + input_offset;
  const int output_offset = bid_y * SF_TILE_DIM_M_I32 * K_i32 + bid_x * N_TILES_IN_TB;
  int* output_i32 = reinterpret_cast<int*>(output) + output_offset;

  extern __shared__ int4 slm_v4i[];

  int linear_id = threadIdx.y * blockDim.x + threadIdx.x;
  const int4* input_v4i = reinterpret_cast<const int4*>(input_i32);
#pragma unroll
  for (int i = linear_id; i < SF_TILE_SIZE_I32 * n_tiles_in_tb / 4; i += blockDim.x * blockDim.y) {
    slm_v4i[i] = input_v4i[i];
  }
  __syncthreads();

  LType regs_vec[N_SF_PER_TD_PER_TILE];
  if (threadIdx.x * N_TILE_PER_TD < n_tiles_in_tb) {
#pragma unroll
    for (int i = 0; i < N_TILE_PER_TD; i++) {
      reinterpret_cast<int4*>(regs_vec)[i] =
          slm_v4i[(threadIdx.x * N_TILE_PER_TD + i) * SF_TILE_SIZE_I32 / 4 + threadIdx.y];
    }

    regs_unshuffle<LType>(regs_vec);

#pragma unroll
    for (int i = 0; i < N_SF_PER_TD_PER_TILE; i++) {
      const int thread_offset = (i * TB_DIM + threadIdx.y) * K_i32 + threadIdx.x * N_TILE_PER_TD;
      reinterpret_cast<LType*>(output_i32 + thread_offset)[0] = regs_vec[i];
    }
  }
}

template <typename LType, int SF_TILE_DIM_M, int SF_TILE_DIM_K>
__device__ void unswizzle_col_scaling_kernel_impl(const void* input, void* output, const int M,
                                                  const int K, const int bid_x, const int bid_y,
                                                  const int grid_dim_x, const int grid_dim_y) {
  constexpr int N_TILE_PER_TD = sizeof(LType) / sizeof(int);
  constexpr int N_SF_PER_TD = N_TILE_PER_TD * N_SF_PER_TD_PER_TILE;
  constexpr int SF_TILE_SIZE_I32 = SF_TILE_DIM_M * SF_TILE_DIM_K / 4;

  constexpr int SF_TILE_DIM_M_I32 = SF_TILE_DIM_M / 4;
  constexpr int SF_TILE_DIM_K_I32 = SF_TILE_DIM_K;

  const int M_i32 = M / 4;
  const int K_i32 = K;

  int m_tiles_in_tb = N_TILE_PER_TD;
  int k_tiles_in_tb = TB_DIM;
  if (bid_x == grid_dim_x - 1) {
    k_tiles_in_tb = (K_i32 / SF_TILE_DIM_K_I32 - 1) % k_tiles_in_tb + 1;
  }
  if (bid_y == grid_dim_y - 1) {
    m_tiles_in_tb = (M_i32 / SF_TILE_DIM_M_I32 - 1) % m_tiles_in_tb + 1;
  }

  const int32_t* input_i32[N_TILE_PER_TD];
#pragma unroll
  for (int i = 0; i < m_tiles_in_tb; i++) {
    input_i32[i] = reinterpret_cast<const int32_t*>(input) + bid_x * TB_DIM * SF_TILE_SIZE_I32 +
                   (bid_y * N_TILE_PER_TD + i) * SF_TILE_DIM_M_I32 * K_i32;
  }
  const int output_offset =
      bid_x * TB_DIM * SF_TILE_DIM_K_I32 * M_i32 + bid_y * N_TILE_PER_TD * SF_TILE_DIM_M_I32;
  int* output_i32 = reinterpret_cast<int*>(output) + output_offset;

  extern __shared__ int slm[];

  int linear_id = threadIdx.y * blockDim.x + threadIdx.x;
#pragma unroll
  for (int i = 0; i < m_tiles_in_tb; i++) {
    __align__(16) const int4* input_v4i = reinterpret_cast<const int4*>(input_i32[i]);
    __align__(16) int4* slm_v4i =
        reinterpret_cast<int4*>(slm + i * k_tiles_in_tb * SF_TILE_SIZE_I32);
#pragma unroll
    for (int j = linear_id; j < SF_TILE_SIZE_I32 * k_tiles_in_tb / 4;
         j += blockDim.x * blockDim.y) {
      slm_v4i[j] = input_v4i[j];
    }
  }
  __syncthreads();

  LType regs_vec[N_SF_PER_TD_PER_TILE];
  if (threadIdx.x * N_TILE_PER_TD < m_tiles_in_tb * SF_TILE_DIM_M_I32 &&
      threadIdx.y < k_tiles_in_tb) {
    int tM = threadIdx.x * N_SF_PER_TD;
    int* slm_tile = slm + (threadIdx.y * SF_TILE_SIZE_I32 +
                           tM / SF_TILE_DIM_M * k_tiles_in_tb * SF_TILE_SIZE_I32);
#pragma unroll
    for (int i = 0; i < N_SF_PER_TD; i++) {
      reinterpret_cast<int*>(regs_vec)[i] =
          slm_tile[(tM % SF_TILE_DIM_M) / NEW_SF_TILE_DIM_M_I32 +
                   ((tM + i) % NEW_SF_TILE_DIM_M_I32) * NEW_SF_TILE_DIM_K_I32];
    }

    regs_unshuffle_with_bit_shifts(regs_vec);

#pragma unroll
    for (int i = 0; i < N_SF_PER_TD_PER_TILE; i++) {
      const int thread_offset =
          (threadIdx.y * SF_TILE_DIM_K_I32 + i) * M_i32 + threadIdx.x * N_TILE_PER_TD;
      reinterpret_cast<LType*>(output_i32 + thread_offset)[0] = regs_vec[i];
    }
  }
}

template <typename LType, int SF_TILE_DIM_M, int SF_TILE_DIM_K>
__global__ void __launch_bounds__(TB_DIM* TB_DIM)
    unswizzle_scaling_kernel(const void* input, void* output, const int M, const int K,
                             const bool row_scaling) {
  const int bid_x = blockIdx.x;
  const int bid_y = blockIdx.y;
  const int grid_dim_x = gridDim.x;
  const int grid_dim_y = gridDim.y;
  if (row_scaling) {
    unswizzle_row_scaling_kernel_impl<LType, SF_TILE_DIM_M, SF_TILE_DIM_K>(
        input, output, M, K, bid_x, bid_y, grid_dim_x, grid_dim_y);
  } else {
    unswizzle_col_scaling_kernel_impl<LType, SF_TILE_DIM_M, SF_TILE_DIM_K>(
        input, output, M, K, bid_x, bid_y, grid_dim_x, grid_dim_y);
  }
}

constexpr int kMaxTensorsPerKernel = 64;  // Args must be <4 KB
struct MultiSwizzleArgs {
  // (input) Data buffers for input scaling factors
  void* input_list[kMaxTensorsPerKernel];
  // (output) Data buffers for swizzled scaling factors
  void* output_list[kMaxTensorsPerKernel];
  // Input scaling factor m
  int m_list[kMaxTensorsPerKernel];
  // Input scaling factor k
  int k_list[kMaxTensorsPerKernel];
  // Input scaling factor m before padding
  int original_m_list[kMaxTensorsPerKernel];
  // Input scaling factor k before padding
  int original_k_list[kMaxTensorsPerKernel];
  // Prefix sum (with leading zero) of CUDA blocks needed for each
  // tensor
  int block_range[kMaxTensorsPerKernel + 1];
  // Number of tensors being processed by kernel
  int num_tensors;
  // Skip all work when noop[0] == 1 (swizzle kernels only)
  const float* noop = nullptr;
};

template <typename LType, int SF_TILE_DIM_M, int SF_TILE_DIM_K>
__global__ void __launch_bounds__(TB_DIM* TB_DIM)
    grouped_swizzle_row_scaling_uniform_shape_kernel(const void* input, void* output, const int M,
                                                     const int K, const int original_M,
                                                     const int original_K,
                                                     const size_t input_stride_bytes,
                                                     const size_t output_stride_bytes,
                                                     const float* noop) {
  if (swizzle_is_noop(noop)) return;
  const int tensor_id = blockIdx.z;
  // Input and output strides may differ: input is in the kernel-produced "compact"
  // layout (per-tensor stride = original_M * padded_k * elem_size) when callers
  // pass the unswizzled grouped scale buffer as-is, while the output is always in
  // the per-tensor padded ("swizzle-ready") layout (padded_m * padded_k * elem_size).
  const uint8_t* input_base =
      reinterpret_cast<const uint8_t*>(input) + tensor_id * input_stride_bytes;
  uint8_t* output_base = reinterpret_cast<uint8_t*>(output) + tensor_id * output_stride_bytes;
  const bool padding_m = (blockIdx.y == gridDim.y - 1) && (original_M < M);
  const bool padding_k = (blockIdx.x == gridDim.x - 1) && (original_K < K);
  dispatch_swizzle_row_scaling_kernel_impl<LType, SF_TILE_DIM_M, SF_TILE_DIM_K>(
      input_base, output_base, M, K, original_M, original_K, blockIdx.x, blockIdx.y, gridDim.x,
      gridDim.y, padding_k, padding_m);
}

template <typename LType, int SF_TILE_DIM_M, int SF_TILE_DIM_K>
__global__ void __launch_bounds__(TB_DIM* TB_DIM)
    grouped_swizzle_col_scaling_uniform_shape_kernel(const void* input, void* output, const int M,
                                                     const int K, const int original_M,
                                                     const int original_K,
                                                     const size_t input_stride_bytes,
                                                     const size_t output_stride_bytes,
                                                     const float* noop) {
  if (swizzle_is_noop(noop)) return;
  const int tensor_id = blockIdx.z;
  // See the rowwise kernel for stride semantics. For columnwise the per-tensor
  // compact stride is DIVUP(original_K, 1) * padded_m * elem_size (i.e. the
  // unpadded scale-row count in the K direction times the padded M extent).
  const uint8_t* input_base =
      reinterpret_cast<const uint8_t*>(input) + tensor_id * input_stride_bytes;
  uint8_t* output_base = reinterpret_cast<uint8_t*>(output) + tensor_id * output_stride_bytes;
  const bool padding_m = (blockIdx.y == gridDim.y - 1) && (original_M < M);
  const bool padding_k = (blockIdx.x == gridDim.x - 1) && (original_K < K);
  dispatch_swizzle_col_scaling_kernel_impl<LType, SF_TILE_DIM_M, SF_TILE_DIM_K>(
      input_base, output_base, M, K, original_M, original_K, blockIdx.x, blockIdx.y, gridDim.x,
      gridDim.y, padding_k, padding_m);
}

template <typename LType, int SF_TILE_DIM_M, int SF_TILE_DIM_K>
__global__ void __launch_bounds__(TB_DIM* TB_DIM)
    grouped_unswizzle_scaling_uniform_shape_kernel(const void* input, void* output, const int M,
                                                   const int K, const size_t scale_stride_bytes,
                                                   const bool row_scaling) {
  const int tensor_id = blockIdx.z;
  const uint8_t* input_base =
      reinterpret_cast<const uint8_t*>(input) + tensor_id * scale_stride_bytes;
  uint8_t* output_base = reinterpret_cast<uint8_t*>(output) + tensor_id * scale_stride_bytes;
  if (row_scaling) {
    unswizzle_row_scaling_kernel_impl<LType, SF_TILE_DIM_M, SF_TILE_DIM_K>(
        input_base, output_base, M, K, blockIdx.x, blockIdx.y, gridDim.x, gridDim.y);
  } else {
    unswizzle_col_scaling_kernel_impl<LType, SF_TILE_DIM_M, SF_TILE_DIM_K>(
        input_base, output_base, M, K, blockIdx.x, blockIdx.y, gridDim.x, gridDim.y);
  }
}

template <typename LType, int SF_TILE_DIM_M, int SF_TILE_DIM_K>
__global__ void __launch_bounds__(TB_DIM* TB_DIM)
    multi_tensor_unswizzle_row_scaling_kernel(MultiSwizzleArgs kernel_args) {
  const int bid = blockIdx.x;
  int tensor_id = 0;
  while (kernel_args.block_range[tensor_id + 1] <= bid) {
    ++tensor_id;
  }
  const void* input = kernel_args.input_list[tensor_id];
  void* output = kernel_args.output_list[tensor_id];
  const int M = kernel_args.m_list[tensor_id];
  const int K = kernel_args.k_list[tensor_id];

  constexpr int N_TILE_PER_TD = sizeof(LType) / sizeof(int);
  constexpr int N_TILES_IN_TB = TB_DIM * N_TILE_PER_TD;

  const int num_tiles_k = K / SF_TILE_DIM_K;
  const int num_tiles_m = M / SF_TILE_DIM_M;
  const int flat_offset = bid - kernel_args.block_range[tensor_id];
  const int grid_dim_x = DIVUP(num_tiles_k, N_TILES_IN_TB);
  const int grid_dim_y = num_tiles_m;
  const int bid_x = flat_offset / grid_dim_y;
  const int bid_y = flat_offset % grid_dim_y;

  unswizzle_row_scaling_kernel_impl<LType, SF_TILE_DIM_M, SF_TILE_DIM_K>(
      input, output, M, K, bid_x, bid_y, grid_dim_x, grid_dim_y);
}

template <typename LType, int SF_TILE_DIM_M, int SF_TILE_DIM_K>
__global__ void __launch_bounds__(TB_DIM* TB_DIM)
    multi_tensor_unswizzle_col_scaling_kernel(MultiSwizzleArgs kernel_args) {
  const int bid = blockIdx.x;
  int tensor_id = 0;
  while (kernel_args.block_range[tensor_id + 1] <= bid) {
    ++tensor_id;
  }
  const void* input = kernel_args.input_list[tensor_id];
  void* output = kernel_args.output_list[tensor_id];
  const int M = kernel_args.m_list[tensor_id];
  const int K = kernel_args.k_list[tensor_id];

  constexpr int N_TILE_PER_TD = sizeof(LType) / sizeof(int);

  const int num_tiles_k = K / SF_TILE_DIM_K;
  const int num_tiles_m = M / SF_TILE_DIM_M;
  const int flat_offset = bid - kernel_args.block_range[tensor_id];
  const int grid_dim_x = DIVUP(num_tiles_k, TB_DIM);
  const int grid_dim_y = DIVUP(num_tiles_m, N_TILE_PER_TD);
  const int bid_x = flat_offset / grid_dim_y;
  const int bid_y = flat_offset % grid_dim_y;

  unswizzle_col_scaling_kernel_impl<LType, SF_TILE_DIM_M, SF_TILE_DIM_K>(
      input, output, M, K, bid_x, bid_y, grid_dim_x, grid_dim_y);
}

template <typename LType, int SF_TILE_DIM_M, int SF_TILE_DIM_K>
__global__ void __launch_bounds__(TB_DIM* TB_DIM)
    multi_tensor_swizzle_row_scaling_kernel(MultiSwizzleArgs kernel_args) {
  if (swizzle_is_noop(kernel_args.noop)) return;
  // Find tensor corresponding to block
  const int bid = blockIdx.x;
  int tensor_id = 0;
  while (kernel_args.block_range[tensor_id + 1] <= bid) {
    ++tensor_id;
  }
  // Get args corresponding to block
  const void* input = kernel_args.input_list[tensor_id];
  void* output = kernel_args.output_list[tensor_id];
  const int M = kernel_args.m_list[tensor_id];
  const int K = kernel_args.k_list[tensor_id];
  const int original_M = kernel_args.original_m_list[tensor_id];
  const int original_K = kernel_args.original_k_list[tensor_id];

  constexpr int N_TILE_PER_TD = sizeof(LType) / sizeof(int);
  constexpr int N_TILES_IN_TB = TB_DIM * N_TILE_PER_TD;

  // Get block index in grid. Emulate 2D grid.
  const int num_tiles_k = K / SF_TILE_DIM_K;
  const int num_tiles_m = M / SF_TILE_DIM_M;
  const int grid_dim_x = DIVUP(num_tiles_k, N_TILES_IN_TB);
  const int grid_dim_y = num_tiles_m;
  const int bid_x = (bid - kernel_args.block_range[tensor_id]) / grid_dim_y;
  const int bid_y = (bid - kernel_args.block_range[tensor_id]) % grid_dim_y;

  const bool padding_m = (bid_y == grid_dim_y - 1) && (original_M < M);
  const bool padding_k = (bid_x == grid_dim_x - 1) && (original_K < K);
  dispatch_swizzle_row_scaling_kernel_impl<LType, SF_TILE_DIM_M, SF_TILE_DIM_K>(
      input, output, M, K, original_M, original_K, bid_x, bid_y, grid_dim_x, grid_dim_y, padding_k,
      padding_m);
}

// True when unswizzled scales omit padding on the outer dimension only. The contiguous dimension
// remains padded so each scale row is 4-byte aligned.
bool has_unpadded_outer_scale_dim(const Tensor& input, bool rowwise) {
  if (input.with_gemm_swizzled_scales) return false;

  const auto& scales = rowwise ? input.scale_inv : input.columnwise_scale_inv;
  if (!scales.has_data()) return false;
  const auto& shape = scales.shape;
  if (shape.size() != 2) return false;

  const auto [rows, cols] = input.flat_2d_dims();
  size_t outer_dim, inner_dim;
  size_t outer_alignment, inner_alignment;
  if (input.scaling_mode == NVTE_MXFP8_1D_SCALING) {
    outer_dim = rowwise ? rows : DIVUP(rows, size_t{MXFP8_BLOCK_SIZE});
    inner_dim = rowwise ? DIVUP(cols, size_t{MXFP8_BLOCK_SIZE}) : cols;
    outer_alignment = rowwise ? kSwizzleTileDimM : kScalesPerWord;
    inner_alignment = rowwise ? kScalesPerWord : kSwizzleTileDimM;
  } else if (input.scaling_mode == NVTE_NVFP4_1D_SCALING) {
    outer_dim = rowwise ? rows : cols;
    inner_dim = DIVUP(rowwise ? cols : rows, size_t{NVFP4_BLOCK_SIZE});
    outer_alignment = kSwizzleTileDimM;
    inner_alignment = kScalesPerWord;
  } else {
    return false;
  }
  return shape[0] == outer_dim && shape[1] == DIVUP_TO_MULTIPLE(inner_dim, inner_alignment) &&
         outer_dim != DIVUP_TO_MULTIPLE(outer_dim, outer_alignment);
}

void check_swizzle_scale_layout(const Tensor& input, const Tensor& output, bool rowwise,
                                bool input_has_unpadded_outer_dim) {
  const auto& in_scales = rowwise ? input.scale_inv : input.columnwise_scale_inv;
  const auto& out_scales = rowwise ? output.scale_inv : output.columnwise_scale_inv;
  NVTE_CHECK(in_scales.shape.size() == 2 && out_scales.shape.size() == 2,
             "Expected two-dimensional input and output scaling factors.");
  NVTE_CHECK(input.numel() == 0 || (in_scales.shape[0] > 0 && in_scales.shape[1] > 0),
             "Nonempty input tensors must have nonempty scaling factors.");
  const bool row_major_scales = rowwise || is_nvfp4_scaling(input.scaling_mode);
  const size_t outer_alignment = row_major_scales ? kSwizzleTileDimM : kScalesPerWord;
  const size_t inner_alignment = row_major_scales ? kScalesPerWord : kSwizzleTileDimM;
  NVTE_CHECK(in_scales.shape[1] % inner_alignment == 0 &&
                 (in_scales.shape[0] % outer_alignment == 0 || input_has_unpadded_outer_dim),
             "Input scaling factors must either use the padded GEMM layout or omit only "
             "outer-dimension padding, got shape=",
             in_scales.shape, ".");
  const size_t padded_outer = DIVUP_TO_MULTIPLE(in_scales.shape[0], outer_alignment);
  NVTE_CHECK(out_scales.shape[0] == padded_outer && out_scales.shape[1] == in_scales.shape[1],
             "Output scaling factors must use the padded input layout (", padded_outer, ", ",
             in_scales.shape[1], "), got shape=", out_scales.shape, ".");
}

// Optimized scale swizzle for narrow scale widths. "Rowwise full width" means that a block stages
// the entire padded K dimension for one or more 128-row tiles. "Columnwise chunk" means that a
// block stages only 32 (or 128 for large grids) K rows for one 128-column M tile. Both paths use
// coalesced 16-byte loads and stores through shared memory, with scalar 4-byte loads for any
// rowwise input tail shorter than 16 bytes.
// The 4 scales packed in `word` (the first one in column first_column), with those in columns
// >= num_columns set to zero.
__device__ __forceinline__ uint32_t zero_padding_columns(uint32_t word, int first_column,
                                                         int num_columns) {
  const int valid_columns = num_columns - first_column;
  if (valid_columns >= kScalesPerWord) return word;
  if (valid_columns <= 0) return 0u;
  return word & ((1u << (8 * valid_columns)) - 1u);
}

// numerator / divisor for numerator, divisor < 2^16, with magic = ceil(2^32 / divisor) (exact in
// that range); a divisor of 1 passes magic 0.
__device__ __forceinline__ uint32_t divide_by_magic(uint32_t numerator, uint32_t magic) {
  return magic == 0u ? numerator : __umulhi(numerator, magic);
}

inline uint32_t division_magic(int divisor) {
  return divisor <= 1
             ? 0u
             : static_cast<uint32_t>(DIVUP(uint64_t{1} << 32, static_cast<uint64_t>(divisor)));
}

// Row-wise: tiles [first_tile, first_tile + num_tiles) of one tensor, a consecutive chunk of the
// input and of the output. Shared-memory rows are padded to an odd number of words, so the column
// gathers are free of bank conflicts. Requires num_tiles * 128 * padded_k / 4 < 2^16 (guaranteed
// by the row-wise shared-memory limit = 30 KB).
template <bool kUnpaddedOuterDim>
__device__ __forceinline__ void swizzle_rowwise_tiles(const uint8_t* __restrict__ input,
                                                      uint8_t* __restrict__ output, int padded_k,
                                                      uint32_t words_per_row_magic, int original_m,
                                                      int original_k, int first_tile, int num_tiles,
                                                      uint32_t* smem) {
  const int words_per_row = padded_k / kScalesPerWord;
  const int smem_row_words = words_per_row | 1;
  const size_t chunk_offset = static_cast<size_t>(first_tile) * kSwizzleTileDimM * padded_k;
  const uint32_t* input_words = reinterpret_cast<const uint32_t*>(input + chunk_offset);
  const int4* input_vectors = reinterpret_cast<const int4*>(input_words);
  const int valid_rows =
      kUnpaddedOuterDim
          ? max(0, min(num_tiles * kSwizzleTileDimM, original_m - first_tile * kSwizzleTileDimM))
          : num_tiles * kSwizzleTileDimM;
  const int valid_words = valid_rows * words_per_row;
  const int num_vectors =
      kUnpaddedOuterDim ? valid_words / kScalesPerWord : num_tiles * kVectorsPerMSpan * padded_k;
  for (int i = threadIdx.x; i < num_vectors; i += kRowwiseThreadsPerBlock) {
    const int4 vector = __ldg(input_vectors + i);
    const uint32_t words[kScalesPerWord] = {
        static_cast<uint32_t>(vector.x), static_cast<uint32_t>(vector.y),
        static_cast<uint32_t>(vector.z), static_cast<uint32_t>(vector.w)};
#pragma unroll
    for (int w = 0; w < kScalesPerWord; w++) {
      const uint32_t word_index = kScalesPerWord * i + w;
      const uint32_t row = divide_by_magic(word_index, words_per_row_magic);
      smem[row * smem_row_words + (word_index - row * words_per_row)] = words[w];
    }
  }
  if constexpr (kUnpaddedOuterDim) {
    for (int word_index = kScalesPerWord * num_vectors + threadIdx.x; word_index < valid_words;
         word_index += kRowwiseThreadsPerBlock) {
      const uint32_t row = divide_by_magic(word_index, words_per_row_magic);
      smem[row * smem_row_words + (word_index - row * words_per_row)] =
          __ldg(input_words + word_index);
    }
  }
  __syncthreads();

  // An output tile holds padded_k / 4 blocks of 512 bytes, i.e. 32 vectors each; vector r of a
  // block packs rows r, r + 32, r + 64 and r + 96 of its 4 scale columns.
  const int vectors_per_tile = kVectorsPerMSpan * padded_k;
  for (int tile = 0; tile < num_tiles; tile++) {
    int4* output_vectors = reinterpret_cast<int4*>(
        output + chunk_offset + static_cast<size_t>(tile) * kSwizzleTileDimM * padded_k);
    const int tile_first_row = tile * kSwizzleTileDimM;
    const int global_first_row = first_tile * kSwizzleTileDimM + tile_first_row;
    for (int v = threadIdx.x; v < vectors_per_tile; v += kRowwiseThreadsPerBlock) {
      const int k_block = v / kMPositionsPerSwizzleGroup;
      const int row_in_group = v % kMPositionsPerSwizzleGroup;
      uint32_t words[kScalesPerWord];
#pragma unroll
      for (int group = 0; group < kScalesPerWord; group++) {
        const int row = row_in_group + kMPositionsPerSwizzleGroup * group;
        uint32_t word;
        if constexpr (kUnpaddedOuterDim) {
          word = global_first_row + row < original_m
                     ? smem[(tile_first_row + row) * smem_row_words + k_block]
                     : 0u;
        } else {
          word = smem[(tile_first_row + row) * smem_row_words + k_block];
          if (global_first_row + row >= original_m) word = 0u;
        }
        words[group] = zero_padding_columns(word, k_block * kScalesPerWord, original_k);
      }
      output_vectors[v] = make_int4(static_cast<int>(words[0]), static_cast<int>(words[1]),
                                    static_cast<int>(words[2]), static_cast<int>(words[3]));
    }
  }
}

// Column-wise: tile m_tile (128 columns), scale rows [first_k, first_k + kChunkRows) clipped to
// padded_k. Each input row segment is 128 contiguous bytes; each output block of 4 scale rows is
// 512 contiguous bytes.
template <int kChunkRows, bool kUnpaddedOuterDim>
__device__ __forceinline__ void swizzle_columnwise_chunk(const uint8_t* __restrict__ input,
                                                         uint8_t* __restrict__ output, int padded_m,
                                                         int padded_k, int original_m,
                                                         int original_k, int m_tile, int first_k,
                                                         int4* smem) {
  const int num_rows = min(kChunkRows, padded_k - first_k);  // multiple of kScalesPerWord
  const int num_input_vectors =
      (kUnpaddedOuterDim ? max(0, min(num_rows, original_k - first_k)) : num_rows) *
      kVectorsPerMSpan;
  for (int i = threadIdx.x; i < num_input_vectors; i += kColumnwiseThreadsPerBlock) {
    const int row = i / kVectorsPerMSpan;
    const int vector_in_row = i % kVectorsPerMSpan;
    smem[i] =
        __ldg(reinterpret_cast<const int4*>(input + static_cast<size_t>(first_k + row) * padded_m +
                                            m_tile * kSwizzleTileDimM) +
              vector_in_row);
  }
  __syncthreads();

  const uint8_t* smem_bytes = reinterpret_cast<const uint8_t*>(smem);
  const size_t first_output_block =
      static_cast<size_t>(m_tile) * (padded_k / kScalesPerWord) + (first_k / kScalesPerWord);
  const int num_vectors = num_rows * kVectorsPerMSpan;
  for (int v = threadIdx.x; v < num_vectors; v += kColumnwiseThreadsPerBlock) {
    const int k_block = v / kMPositionsPerSwizzleGroup;
    const int column_in_group = v % kMPositionsPerSwizzleGroup;
    uint32_t words[kScalesPerWord];
#pragma unroll
    for (int group = 0; group < kScalesPerWord; group++) {
      const int column = column_in_group + kMPositionsPerSwizzleGroup * group;
      uint32_t word = 0u;
      if (m_tile * kSwizzleTileDimM + column < original_m) {
#pragma unroll
        for (int j = 0; j < kScalesPerWord; j++) {
          const int row = k_block * kScalesPerWord + j;
          if (first_k + row < original_k) {
            word |= static_cast<uint32_t>(smem_bytes[row * kSwizzleTileDimM + column]) << (8 * j);
          }
        }
      }
      words[group] = word;
    }
    reinterpret_cast<int4*>(output + (first_output_block + k_block) *
                                         kSwizzleOutputBlockBytes)[column_in_group] =
        make_int4(static_cast<int>(words[0]), static_cast<int>(words[1]),
                  static_cast<int>(words[2]), static_cast<int>(words[3]));
  }
}

template <bool kUnpaddedOuterDim>
__global__ void __launch_bounds__(kRowwiseThreadsPerBlock)
    swizzle_rowwise_full_width_kernel(const uint8_t* __restrict__ input,
                                      uint8_t* __restrict__ output, int padded_k,
                                      uint32_t words_per_row_magic, int original_m,
                                      int original_k) {
  extern __shared__ uint32_t rowwise_smem[];
  swizzle_rowwise_tiles<kUnpaddedOuterDim>(input, output, padded_k, words_per_row_magic, original_m,
                                           original_k, blockIdx.x, 1, rowwise_smem);
}

template <bool kUnpaddedOuterDim>
__global__ void __launch_bounds__(kColumnwiseThreadsPerBlock)
    swizzle_columnwise_chunk_kernel(const uint8_t* __restrict__ input, uint8_t* __restrict__ output,
                                    int padded_m, int padded_k, int original_m, int original_k) {
  __shared__ int4 columnwise_smem[kColumnwiseSmallChunkRows * kVectorsPerMSpan];
  swizzle_columnwise_chunk<kColumnwiseSmallChunkRows, kUnpaddedOuterDim>(
      input, output, padded_m, padded_k, original_m, original_k, blockIdx.x,
      blockIdx.y * kColumnwiseSmallChunkRows, columnwise_smem);
}

// The scales of one tensor: padded_m (a multiple of 128) by padded_k (a multiple of 4) in
// row-wise terms; for column-wise scales, m runs along the columns of the data. Scales at
// m >= original_m or k >= original_k are padding and written as zeros.
struct SwizzleTensorDescriptor {
  const uint8_t* input;
  uint8_t* output;
  int padded_m, padded_k, original_m, original_k;
  bool input_has_unpadded_outer_dim;
};

struct MultiTensorSwizzleArgs {
  SwizzleTensorDescriptor tensors[kMaxTensorsPerLaunch];
  int first_block[kMaxTensorsPerLaunch + 1];
  uint32_t words_per_row_magic[kMaxTensorsPerLaunch];  // row-wise only
  int row_tiles_per_block;                             // row-wise only
  int num_tensors;
  const float* noop = nullptr;  // skip all work when noop[0] == 1
};

__device__ __forceinline__ int tensor_of_block(const MultiTensorSwizzleArgs& args, int block) {
  int tensor = 0;
  while (tensor + 1 < args.num_tensors && args.first_block[tensor + 1] <= block) tensor++;
  return tensor;
}

template <bool kUnpaddedOuterDim>
__global__ void __launch_bounds__(kRowwiseThreadsPerBlock)
    multi_tensor_swizzle_rowwise_full_width_kernel(const MultiTensorSwizzleArgs args) {
  if (swizzle_is_noop(args.noop)) return;
  extern __shared__ uint32_t rowwise_multi_smem[];
  const int t = tensor_of_block(args, blockIdx.x);
  const int row_tiles_per_block = args.row_tiles_per_block;
  const int first_tile = (blockIdx.x - args.first_block[t]) * row_tiles_per_block;
  const int num_tiles =
      min(row_tiles_per_block, args.tensors[t].padded_m / kSwizzleTileDimM - first_tile);
  swizzle_rowwise_tiles<kUnpaddedOuterDim>(args.tensors[t].input, args.tensors[t].output,
                                           args.tensors[t].padded_k, args.words_per_row_magic[t],
                                           args.tensors[t].original_m, args.tensors[t].original_k,
                                           first_tile, num_tiles, rowwise_multi_smem);
}

template <int kChunkRows, bool kUnpaddedOuterDim>
__global__ void __launch_bounds__(kColumnwiseThreadsPerBlock)
    multi_tensor_swizzle_columnwise_chunk_kernel(const MultiTensorSwizzleArgs args) {
  if (swizzle_is_noop(args.noop)) return;
  __shared__ int4 columnwise_multi_smem[kChunkRows * kVectorsPerMSpan];
  const int t = tensor_of_block(args, blockIdx.x);
  const int block_in_tensor = blockIdx.x - args.first_block[t];
  const int num_m_tiles = args.tensors[t].padded_m / kSwizzleTileDimM;
  const int m_tile = block_in_tensor % num_m_tiles;
  const int first_k = (block_in_tensor / num_m_tiles) * kChunkRows;
  swizzle_columnwise_chunk<kChunkRows, kUnpaddedOuterDim>(
      args.tensors[t].input, args.tensors[t].output, args.tensors[t].padded_m,
      args.tensors[t].padded_k, args.tensors[t].original_m, args.tensors[t].original_k, m_tile,
      first_k, columnwise_multi_smem);
}

inline bool is_16_byte_aligned(const void* ptr) {
  return (reinterpret_cast<uintptr_t>(ptr) & 15u) == 0;
}

inline void check_scale_inv_alignment(const Tensor* tensor, const char* name, bool rowwise) {
  const auto& scales = rowwise ? tensor->scale_inv : tensor->columnwise_scale_inv;
  if (scales.has_data()) {
    NVTE_CHECK(is_16_byte_aligned(scales.dptr), name, rowwise ? " row-wise" : " column-wise",
               " scale_inv buffer must be 16-byte aligned.");
  }
}

inline bool should_use_rowwise_full_width_swizzle(int padded_k, int64_t total_row_tiles) {
  const int smem_bytes = kSwizzleTileDimM * ((padded_k / kScalesPerWord) | 1) * kBytesPerWord;
  if (smem_bytes <= kRowwiseNarrowSharedMemoryBytes) return true;
  // The fallback launches one block per row tile at these widths. Switch after its grid
  // exceeds one wave on the current GPU.
  return smem_bytes <= kRowwiseWideSharedMemoryBytes &&
         (total_row_tiles <= kRowwiseMaxTinyTiles || total_row_tiles > cuda::sm_count());
}

// Launches the rowwise full-width kernel, where each block stages the entire padded K dimension,
// for up to kMaxTensorsPerLaunch tensors. The row tiles per block are the smallest power of two
// that keeps the grid within kRowwiseMaxBlocks, subject to the shared-memory limit.
template <bool kUnpaddedOuterDim>
inline void launch_multi_tensor_rowwise_full_width_swizzle(const SwizzleTensorDescriptor* tensors,
                                                           int num_tensors, cudaStream_t stream,
                                                           const float* noop = nullptr) {
  MultiTensorSwizzleArgs args{};
  args.num_tensors = num_tensors;
  args.noop = noop;
  args.first_block[0] = 0;
  int64_t total_row_tiles = 0;
  int max_smem_row_words = 1;
  for (int i = 0; i < num_tensors; i++) {
    args.tensors[i] = tensors[i];
    args.words_per_row_magic[i] = division_magic(tensors[i].padded_k / kScalesPerWord);
    total_row_tiles += tensors[i].padded_m / kSwizzleTileDimM;
    max_smem_row_words = max(max_smem_row_words, (tensors[i].padded_k / kScalesPerWord) | 1);
  }
  int row_tiles_per_block = 1;
  const int max_row_tiles_per_block =
      kRowwiseMaxSharedMemoryBytes / (kSwizzleTileDimM * max_smem_row_words * kBytesPerWord);
  while (total_row_tiles > static_cast<int64_t>(kRowwiseMaxBlocks) * row_tiles_per_block &&
         row_tiles_per_block * 2 <= max_row_tiles_per_block) {
    row_tiles_per_block *= 2;
  }
  args.row_tiles_per_block = row_tiles_per_block;
  for (int i = 0; i < num_tensors; i++) {
    const SwizzleTensorDescriptor& tensor = tensors[i];
    const int blocks = DIVUP(tensor.padded_m / kSwizzleTileDimM, row_tiles_per_block);
    args.first_block[i + 1] = args.first_block[i] + blocks;
  }
  for (int i = num_tensors + 1; i <= kMaxTensorsPerLaunch; i++) {
    args.first_block[i] = args.first_block[num_tensors];
  }
  const int grid = args.first_block[num_tensors];
  if (grid == 0) return;
  multi_tensor_swizzle_rowwise_full_width_kernel<kUnpaddedOuterDim>
      <<<grid, kRowwiseThreadsPerBlock,
         row_tiles_per_block * kSwizzleTileDimM * max_smem_row_words * kBytesPerWord, stream>>>(
          args);
  NVTE_CHECK_CUDA(cudaGetLastError());
}

// Launches the columnwise chunk kernel, where each block stages part of K for one 128-column M
// tile, for up to kMaxTensorsPerLaunch tensors. It uses 128-row K chunks once 32-row chunks would
// exceed kColumnwiseMaxBlocksWith32RowChunks blocks.
template <bool kUnpaddedOuterDim>
inline void launch_multi_tensor_columnwise_chunk_swizzle(const SwizzleTensorDescriptor* tensors,
                                                         int num_tensors, cudaStream_t stream,
                                                         const float* noop = nullptr) {
  MultiTensorSwizzleArgs args{};
  args.num_tensors = num_tensors;
  args.noop = noop;
  args.first_block[0] = 0;
  int64_t total_chunks = 0;
  for (int i = 0; i < num_tensors; i++) {
    args.tensors[i] = tensors[i];
    total_chunks += static_cast<int64_t>(tensors[i].padded_m / kSwizzleTileDimM) *
                    DIVUP(tensors[i].padded_k, kColumnwiseSmallChunkRows);
  }
  const int chunk_rows = total_chunks > kColumnwiseMaxBlocksWith32RowChunks
                             ? kColumnwiseLargeChunkRows
                             : kColumnwiseSmallChunkRows;
  for (int i = 0; i < num_tensors; i++) {
    const SwizzleTensorDescriptor& tensor = tensors[i];
    const int blocks = (tensor.padded_m / kSwizzleTileDimM) * DIVUP(tensor.padded_k, chunk_rows);
    args.first_block[i + 1] = args.first_block[i] + blocks;
  }
  for (int i = num_tensors + 1; i <= kMaxTensorsPerLaunch; i++) {
    args.first_block[i] = args.first_block[num_tensors];
  }
  const int grid = args.first_block[num_tensors];
  if (grid == 0) return;
  if (chunk_rows == kColumnwiseLargeChunkRows) {
    multi_tensor_swizzle_columnwise_chunk_kernel<kColumnwiseLargeChunkRows, kUnpaddedOuterDim>
        <<<grid, kColumnwiseThreadsPerBlock, 0, stream>>>(args);
  } else {
    multi_tensor_swizzle_columnwise_chunk_kernel<kColumnwiseSmallChunkRows, kUnpaddedOuterDim>
        <<<grid, kColumnwiseThreadsPerBlock, 0, stream>>>(args);
  }
  NVTE_CHECK_CUDA(cudaGetLastError());
}

// Each block stages the full padded K dimension for one 128-row tile.
inline void launch_rowwise_full_width_swizzle(const SwizzleTensorDescriptor& tensor,
                                              cudaStream_t stream) {
  const int grid = tensor.padded_m / kSwizzleTileDimM;
  const int smem = kSwizzleTileDimM * ((tensor.padded_k / kScalesPerWord) | 1) * kBytesPerWord;
  if (tensor.input_has_unpadded_outer_dim) {
    swizzle_rowwise_full_width_kernel<true><<<grid, kRowwiseThreadsPerBlock, smem, stream>>>(
        tensor.input, tensor.output, tensor.padded_k,
        division_magic(tensor.padded_k / kScalesPerWord), tensor.original_m, tensor.original_k);
  } else {
    swizzle_rowwise_full_width_kernel<false><<<grid, kRowwiseThreadsPerBlock, smem, stream>>>(
        tensor.input, tensor.output, tensor.padded_k,
        division_magic(tensor.padded_k / kScalesPerWord), tensor.original_m, tensor.original_k);
  }
  NVTE_CHECK_CUDA(cudaGetLastError());
}

// Each block stages a 32-row K chunk for one 128-column M tile.
inline void launch_columnwise_chunk_swizzle(const SwizzleTensorDescriptor& tensor,
                                            cudaStream_t stream) {
  dim3 grid(tensor.padded_m / kSwizzleTileDimM, DIVUP(tensor.padded_k, kColumnwiseSmallChunkRows));
  if (tensor.input_has_unpadded_outer_dim) {
    swizzle_columnwise_chunk_kernel<true><<<grid, kColumnwiseThreadsPerBlock, 0, stream>>>(
        tensor.input, tensor.output, tensor.padded_m, tensor.padded_k, tensor.original_m,
        tensor.original_k);
  } else {
    swizzle_columnwise_chunk_kernel<false><<<grid, kColumnwiseThreadsPerBlock, 0, stream>>>(
        tensor.input, tensor.output, tensor.padded_m, tensor.padded_k, tensor.original_m,
        tensor.original_k);
  }
  NVTE_CHECK_CUDA(cudaGetLastError());
}

}  // namespace

void swizzle_scaling_factors(const Tensor* input, Tensor* output, cudaStream_t stream) {
  // Check scaling mode
  const auto& scaling_mode = input->scaling_mode;
  NVTE_CHECK(is_mxfp_scaling(scaling_mode) || is_nvfp4_scaling(scaling_mode),
             "Input tensor has invalid scaling mode (", to_string(input->scaling_mode), ").");

  const bool has_rowwise_scale_inv = input->scale_inv.has_data();
  const bool has_columnwise_scale_inv = input->columnwise_scale_inv.has_data();
  NVTE_CHECK(!has_rowwise_scale_inv || !has_columnwise_scale_inv,
             "Input tensor has both row-wise and column-wise scaling factors");
  const bool input_has_unpadded_outer_dim =
      has_unpadded_outer_scale_dim(*input, has_rowwise_scale_inv);
  CheckInputTensor(*input, "scaling_factor_input", !input_has_unpadded_outer_dim);
  CheckInputTensor(*output, "scaling_factor_output");
  NVTE_CHECK(
      output->scaling_mode == scaling_mode && output->flat_2d_dims() == input->flat_2d_dims(),
      "Input and output tensor layouts must match.");
  NVTE_CHECK(!input->with_gemm_swizzled_scales,
             "Expected input tensor with scales in compact format.");
  NVTE_CHECK(output->with_gemm_swizzled_scales,
             "Expected output tensor with scales in GEMM swizzled format.");
  switch (scaling_mode) {
    case NVTE_MXFP8_1D_SCALING:
      NVTE_CHECK(is_fp8_dtype(input->dtype()), "Input tensor has invalid dtype (expected FP8, got ",
                 to_string(input->dtype()), ").");
      break;
    case NVTE_MXFP4_1D_SCALING:
    case NVTE_NVFP4_1D_SCALING:
      NVTE_CHECK(is_fp4_dtype(input->dtype()), "Input tensor has invalid dtype (expected FP4, got ",
                 to_string(input->dtype()), ").");
      break;
    default:
      NVTE_ERROR("Invalid scaling mode");
  }

  // Check if scaling factors are non-trivial
  if (!has_rowwise_scale_inv && !has_columnwise_scale_inv) {
    return;
  }

  check_swizzle_scale_layout(*input, *output, has_rowwise_scale_inv, input_has_unpadded_outer_dim);

  // Deduce padded swizzle dimensions from the output. A compact input may omit outer-dimension
  // padding, while the output always has the full GEMM layout.
  int m{0}, k{0};
  switch (scaling_mode) {
    case NVTE_MXFP8_1D_SCALING:
    case NVTE_MXFP4_1D_SCALING: {
      if (has_rowwise_scale_inv) {
        NVTE_CHECK(output->scale_inv.shape.size() == 2,
                   "Expected 2D scaling factors, got shape=", output->scale_inv.shape, ".");
        m = output->scale_inv.shape[0];
        k = output->scale_inv.shape[1];
      } else if (has_columnwise_scale_inv) {
        NVTE_CHECK(output->columnwise_scale_inv.shape.size() == 2,
                   "Expected 2D scaling factors, got shape=", output->columnwise_scale_inv.shape,
                   ".");
        m = output->columnwise_scale_inv.shape[1];
        k = output->columnwise_scale_inv.shape[0];
      }
      break;
    }
    case NVTE_NVFP4_1D_SCALING: {
      if (has_rowwise_scale_inv) {
        NVTE_CHECK(output->scale_inv.shape.size() == 2,
                   "Expected 2D scaling factors, got shape=", output->scale_inv.shape, ".");
        m = output->scale_inv.shape[0];
        k = output->scale_inv.shape[1];
      } else if (has_columnwise_scale_inv) {
        NVTE_CHECK(output->columnwise_scale_inv.shape.size() == 2,
                   "Expected 2D scaling factors, got shape=", output->columnwise_scale_inv.shape,
                   ".");
        m = output->columnwise_scale_inv.shape[0];
        k = output->columnwise_scale_inv.shape[1];
      }
      break;
    }
    default:
      NVTE_ERROR("Invalid scaling mode");
  }

  constexpr int SF_TILE_DIM_M = 128;
  constexpr int SF_TILE_DIM_K = 4;

  // Check dims
  NVTE_CHECK(m % SF_TILE_DIM_M == 0, "Input should be padded in M/N dimension!");
  NVTE_CHECK(k % SF_TILE_DIM_K == 0, "Input should be padded in K dimension!");

  // Check that output tensor matches input tensor
  if (has_rowwise_scale_inv) {
    NVTE_CHECK(output->scale_inv.has_data(),
               "Output tensor does not have row-wise scaling factors.");
    NVTE_CHECK(m * k == output->scale_inv.numel(), "Expected output tensor to have ", m * k,
               " row-wise scaling factors, but got shape=", output->scale_inv.shape, ".");
  }
  if (has_columnwise_scale_inv) {
    NVTE_CHECK(output->columnwise_scale_inv.has_data(),
               "Output tensor does not have column-wise scaling factors.");
    NVTE_CHECK(
        m * k == output->columnwise_scale_inv.numel(), "Expected output tensor to have ", m * k,
        " column-wise scaling factors, but got shape=", output->columnwise_scale_inv.shape, ".");
  }

  // Return early if tensor has no entries
  if (m == 0 || k == 0) {
    return;
  }

  check_scale_inv_alignment(input, "Input", has_rowwise_scale_inv);
  check_scale_inv_alignment(output, "Output", has_rowwise_scale_inv);

  // Choose swizzle implementation
  bool rowwise_swizzle{false}, columnwise_swizzle{false};
  switch (scaling_mode) {
    case NVTE_MXFP8_1D_SCALING:
    case NVTE_MXFP4_1D_SCALING: {
      rowwise_swizzle = has_rowwise_scale_inv;
      columnwise_swizzle = has_columnwise_scale_inv;
      break;
    }
    case NVTE_NVFP4_1D_SCALING: {
      // NVFP4 column-wise data is transposed, so row-wise and
      // column-wise scales have same swizzling format
      rowwise_swizzle = true;
      columnwise_swizzle = false;
      break;
    }
    default:
      NVTE_ERROR("Invalid scaling mode");
  }

  const dim3 block_size(TB_DIM, TB_DIM);
  const int num_tiles_m = m / SF_TILE_DIM_M;
  const int num_tiles_k = k / SF_TILE_DIM_K;

  // Perform row-wise swizzle
  if (rowwise_swizzle) {
    int original_M{0}, original_K{0};
    void *input_scale_inv_ptr{nullptr}, *output_scale_inv_ptr{nullptr};
    switch (scaling_mode) {
      case NVTE_MXFP8_1D_SCALING:
      case NVTE_MXFP4_1D_SCALING: {
        original_M = input->flat_first_dim();
        original_K = DIVUP(input->flat_last_dim(), static_cast<size_t>(MXFP8_BLOCK_SIZE));
        input_scale_inv_ptr = input->scale_inv.dptr;
        output_scale_inv_ptr = output->scale_inv.dptr;
        break;
      }
      case NVTE_NVFP4_1D_SCALING: {
        if (has_rowwise_scale_inv) {
          original_M = input->flat_first_dim();
          original_K = DIVUP(input->flat_last_dim(), static_cast<size_t>(NVFP4_BLOCK_SIZE));
          input_scale_inv_ptr = input->scale_inv.dptr;
          output_scale_inv_ptr = output->scale_inv.dptr;
        } else if (has_columnwise_scale_inv) {
          original_M = input->flat_last_dim();
          original_K = DIVUP(input->flat_first_dim(), static_cast<size_t>(NVFP4_BLOCK_SIZE));
          input_scale_inv_ptr = input->columnwise_scale_inv.dptr;
          output_scale_inv_ptr = output->columnwise_scale_inv.dptr;
        }
        break;
      }
      default:
        NVTE_ERROR("Invalid scaling mode");
    }

    int vec_load_size = (num_tiles_k - 1) % 4 + 1;
    /* there is no int3 and misaligned if using int4/int2 */
    if (vec_load_size == 3) vec_load_size = 1;
    // Shared by the row-wise dispatch heuristic and optimized kernels.
    const SwizzleTensorDescriptor descriptor{static_cast<const uint8_t*>(input_scale_inv_ptr),
                                             static_cast<uint8_t*>(output_scale_inv_ptr),
                                             m,
                                             k,
                                             original_M,
                                             original_K,
                                             input_has_unpadded_outer_dim};
    if (should_use_rowwise_full_width_swizzle(descriptor.padded_k,
                                              descriptor.padded_m / SF_TILE_DIM_M)) {
      if (m / SF_TILE_DIM_M > kRowwiseMaxBlocks) {
        if (input_has_unpadded_outer_dim) {
          launch_multi_tensor_rowwise_full_width_swizzle<true>(&descriptor, 1, stream);
        } else {
          launch_multi_tensor_rowwise_full_width_swizzle<false>(&descriptor, 1, stream);
        }
      } else {
        launch_rowwise_full_width_swizzle(descriptor, stream);
      }
    } else {
      int n_tiles_in_tb = TB_DIM * vec_load_size;
      dim3 num_blocks(DIVUP(num_tiles_k, n_tiles_in_tb), num_tiles_m);
      int slm_size = n_tiles_in_tb * SF_TILE_DIM_M * SF_TILE_DIM_K * sizeof(int8_t);

      switch (vec_load_size) {
        case 4:
          NVTE_CHECK_CUDA(
              cudaFuncSetAttribute(swizzle_row_scaling_kernel<int4, SF_TILE_DIM_M, SF_TILE_DIM_K>,
                                   cudaFuncAttributeMaxDynamicSharedMemorySize, slm_size));
          swizzle_row_scaling_kernel<int4, SF_TILE_DIM_M, SF_TILE_DIM_K>
              <<<num_blocks, block_size, slm_size, stream>>>(
                  input_scale_inv_ptr, output_scale_inv_ptr, m, k, original_M, original_K);
          break;
        case 2:
          NVTE_CHECK_CUDA(
              cudaFuncSetAttribute(swizzle_row_scaling_kernel<int2, SF_TILE_DIM_M, SF_TILE_DIM_K>,
                                   cudaFuncAttributeMaxDynamicSharedMemorySize, slm_size));
          swizzle_row_scaling_kernel<int2, SF_TILE_DIM_M, SF_TILE_DIM_K>
              <<<num_blocks, block_size, slm_size, stream>>>(
                  input_scale_inv_ptr, output_scale_inv_ptr, m, k, original_M, original_K);
          break;
        case 1:
          NVTE_CHECK_CUDA(
              cudaFuncSetAttribute(swizzle_row_scaling_kernel<int, SF_TILE_DIM_M, SF_TILE_DIM_K>,
                                   cudaFuncAttributeMaxDynamicSharedMemorySize, slm_size));
          swizzle_row_scaling_kernel<int, SF_TILE_DIM_M, SF_TILE_DIM_K>
              <<<num_blocks, block_size, slm_size, stream>>>(
                  input_scale_inv_ptr, output_scale_inv_ptr, m, k, original_M, original_K);
          break;
        default:
          NVTE_ERROR("Not valid vec_load_size.");
          break;
      }
    }
    NVTE_CHECK_CUDA(cudaGetLastError());
  }

  // Perform column-wise swizzle
  if (columnwise_swizzle) {
    const int original_M = input->flat_last_dim();
    const int original_K = DIVUP(input->flat_first_dim(), static_cast<size_t>(MXFP8_BLOCK_SIZE));

    const SwizzleTensorDescriptor descriptor{
        static_cast<const uint8_t*>(input->columnwise_scale_inv.dptr),
        static_cast<uint8_t*>(output->columnwise_scale_inv.dptr),
        m,
        k,
        original_M,
        original_K,
        input_has_unpadded_outer_dim};
    const int64_t grid_size =
        static_cast<int64_t>(m / SF_TILE_DIM_M) * DIVUP(k, kColumnwiseSmallChunkRows);
    if (grid_size > kColumnwiseMaxBlocksWith32RowChunks) {
      if (input_has_unpadded_outer_dim) {
        launch_multi_tensor_columnwise_chunk_swizzle<true>(&descriptor, 1, stream);
      } else {
        launch_multi_tensor_columnwise_chunk_swizzle<false>(&descriptor, 1, stream);
      }
    } else {
      launch_columnwise_chunk_swizzle(descriptor, stream);
    }
    NVTE_CHECK_CUDA(cudaGetLastError());
  }
}

template <int SF_TILE_DIM_M, int SF_TILE_DIM_K>
void launch_multi_tensor_row_scaling_swizzle(MultiSwizzleArgs& kernel_args, const int vec_load_size,
                                             cudaStream_t stream) {
  // cudaFuncSetAttribute is a host-synchronous driver call; cache the max shared memory
  // setting per kernel variant so we only pay the cost when slm_size actually increases.
  auto set_smem_if_needed = [](auto kernel_fn, int slm, int& cached) {
    if (cached < slm) {
      NVTE_CHECK_CUDA(
          cudaFuncSetAttribute(kernel_fn, cudaFuncAttributeMaxDynamicSharedMemorySize, slm));
      cached = slm;
    }
  };

  dim3 block_size(TB_DIM, TB_DIM);

  int n_tiles_in_tb = TB_DIM * vec_load_size;
  int slm_size = n_tiles_in_tb * SF_TILE_DIM_M * SF_TILE_DIM_K * sizeof(int8_t);
  for (size_t j = 0; j < kernel_args.num_tensors; j++) {
    const int num_tiles_m = kernel_args.m_list[j] / SF_TILE_DIM_M;
    const int num_tiles_k = kernel_args.k_list[j] / SF_TILE_DIM_K;
    kernel_args.block_range[j + 1] =
        kernel_args.block_range[j] + DIVUP(num_tiles_k, n_tiles_in_tb) * num_tiles_m;
  }
  const int num_blocks = kernel_args.block_range[kernel_args.num_tensors];

  static int cached_row_int4 = -1, cached_row_int2 = -1, cached_row_int1 = -1;
  switch (vec_load_size) {
    case 4:
      set_smem_if_needed(
          multi_tensor_swizzle_row_scaling_kernel<int4, SF_TILE_DIM_M, SF_TILE_DIM_K>, slm_size,
          cached_row_int4);
      multi_tensor_swizzle_row_scaling_kernel<int4, SF_TILE_DIM_M, SF_TILE_DIM_K>
          <<<num_blocks, block_size, slm_size, stream>>>(kernel_args);
      break;
    case 2:
      set_smem_if_needed(
          multi_tensor_swizzle_row_scaling_kernel<int2, SF_TILE_DIM_M, SF_TILE_DIM_K>, slm_size,
          cached_row_int2);
      multi_tensor_swizzle_row_scaling_kernel<int2, SF_TILE_DIM_M, SF_TILE_DIM_K>
          <<<num_blocks, block_size, slm_size, stream>>>(kernel_args);
      break;
    case 1:
      set_smem_if_needed(multi_tensor_swizzle_row_scaling_kernel<int, SF_TILE_DIM_M, SF_TILE_DIM_K>,
                         slm_size, cached_row_int1);
      multi_tensor_swizzle_row_scaling_kernel<int, SF_TILE_DIM_M, SF_TILE_DIM_K>
          <<<num_blocks, block_size, slm_size, stream>>>(kernel_args);
      break;
    default:
      NVTE_ERROR("Not valid vec_load_size.");
  }
  NVTE_CHECK_CUDA(cudaGetLastError());
}

template <int SF_TILE_DIM_M, int SF_TILE_DIM_K>
void launch_multi_tensor_unswizzle_scaling_factors(MultiSwizzleArgs& kernel_args,
                                                   const int vec_load_size, const bool is_rowwise,
                                                   cudaStream_t stream) {
  int n_tiles_in_tb = TB_DIM * vec_load_size;
  int slm_size = n_tiles_in_tb * SF_TILE_DIM_M * SF_TILE_DIM_K * sizeof(int8_t);
  for (size_t j = 0; j < kernel_args.num_tensors; j++) {
    const int m = kernel_args.m_list[j];
    const int k = kernel_args.k_list[j];
    int num_tiles_m = m / SF_TILE_DIM_M;
    int num_tiles_k = k / SF_TILE_DIM_K;
    if (is_rowwise) {
      kernel_args.block_range[j + 1] =
          kernel_args.block_range[j] + DIVUP(num_tiles_k, n_tiles_in_tb) * num_tiles_m;
    } else {
      kernel_args.block_range[j + 1] =
          kernel_args.block_range[j] +
          DIVUP(num_tiles_k, TB_DIM) * DIVUP(num_tiles_m, vec_load_size);
    }
  }

  int num_blocks = kernel_args.block_range[kernel_args.num_tensors];
  if (num_blocks > 0) {
    dim3 block_size(TB_DIM, TB_DIM);
    if (is_rowwise) {
      switch (vec_load_size) {
        case 4:
          NVTE_CHECK_CUDA(cudaFuncSetAttribute(
              multi_tensor_unswizzle_row_scaling_kernel<int4, SF_TILE_DIM_M, SF_TILE_DIM_K>,
              cudaFuncAttributeMaxDynamicSharedMemorySize, slm_size));
          multi_tensor_unswizzle_row_scaling_kernel<int4, SF_TILE_DIM_M, SF_TILE_DIM_K>
              <<<num_blocks, block_size, slm_size, stream>>>(kernel_args);
          break;
        case 2:
          NVTE_CHECK_CUDA(cudaFuncSetAttribute(
              multi_tensor_unswizzle_row_scaling_kernel<int2, SF_TILE_DIM_M, SF_TILE_DIM_K>,
              cudaFuncAttributeMaxDynamicSharedMemorySize, slm_size));
          multi_tensor_unswizzle_row_scaling_kernel<int2, SF_TILE_DIM_M, SF_TILE_DIM_K>
              <<<num_blocks, block_size, slm_size, stream>>>(kernel_args);
          break;
        case 1:
          NVTE_CHECK_CUDA(cudaFuncSetAttribute(
              multi_tensor_unswizzle_row_scaling_kernel<int, SF_TILE_DIM_M, SF_TILE_DIM_K>,
              cudaFuncAttributeMaxDynamicSharedMemorySize, slm_size));
          multi_tensor_unswizzle_row_scaling_kernel<int, SF_TILE_DIM_M, SF_TILE_DIM_K>
              <<<num_blocks, block_size, slm_size, stream>>>(kernel_args);
          break;
        default:
          NVTE_ERROR("Not valid vec_load_size.");
          break;
      }
    } else {
      switch (vec_load_size) {
        case 4:
          NVTE_CHECK_CUDA(cudaFuncSetAttribute(
              multi_tensor_unswizzle_col_scaling_kernel<int4, SF_TILE_DIM_M, SF_TILE_DIM_K>,
              cudaFuncAttributeMaxDynamicSharedMemorySize, slm_size));
          multi_tensor_unswizzle_col_scaling_kernel<int4, SF_TILE_DIM_M, SF_TILE_DIM_K>
              <<<num_blocks, block_size, slm_size, stream>>>(kernel_args);
          break;
        case 2:
          NVTE_CHECK_CUDA(cudaFuncSetAttribute(
              multi_tensor_unswizzle_col_scaling_kernel<int2, SF_TILE_DIM_M, SF_TILE_DIM_K>,
              cudaFuncAttributeMaxDynamicSharedMemorySize, slm_size));
          multi_tensor_unswizzle_col_scaling_kernel<int2, SF_TILE_DIM_M, SF_TILE_DIM_K>
              <<<num_blocks, block_size, slm_size, stream>>>(kernel_args);
          break;
        case 1:
          NVTE_CHECK_CUDA(cudaFuncSetAttribute(
              multi_tensor_unswizzle_col_scaling_kernel<int, SF_TILE_DIM_M, SF_TILE_DIM_K>,
              cudaFuncAttributeMaxDynamicSharedMemorySize, slm_size));
          multi_tensor_unswizzle_col_scaling_kernel<int, SF_TILE_DIM_M, SF_TILE_DIM_K>
              <<<num_blocks, block_size, slm_size, stream>>>(kernel_args);
          break;
        default:
          NVTE_ERROR("Not valid vec_load_size.");
          break;
      }
    }
    NVTE_CHECK_CUDA(cudaGetLastError());
  }
}

namespace {

// Multi-tensor swizzle using rowwise full-width or columnwise chunk kernels with aligned int4
// (16-byte) stores and loads, except for scalar 4-byte loads for a partial rowwise input vector.
void int4_vectorized_multi_tensor_swizzle(const std::vector<Tensor*>& input,
                                          std::vector<Tensor*>& output, bool rowwise,
                                          cudaStream_t stream, const float* noop) {
  const size_t num_tensors = input.size();
  std::vector<SwizzleTensorDescriptor> tensors(num_tensors);
  for (size_t i = 0; i < num_tensors; i++) {
    const bool nvfp4 = is_nvfp4_scaling(input[i]->scaling_mode);
    const bool use_rowwise_buffer = input[i]->scale_inv.has_data();
    const bool selected_rowwise = rowwise && use_rowwise_buffer;
    const auto& in_scales = selected_rowwise ? input[i]->scale_inv : input[i]->columnwise_scale_inv;
    const auto& out_scales =
        selected_rowwise ? output[i]->scale_inv : output[i]->columnwise_scale_inv;
    NVTE_CHECK(in_scales.shape.size() == 2, "Expected two-dimensional scaling factors.");
    NVTE_CHECK(out_scales.shape.size() == 2, "Expected two-dimensional output scaling factors.");
    const int padded_m =
        static_cast<int>((rowwise || nvfp4) ? out_scales.shape[0] : out_scales.shape[1]);
    const int padded_k =
        static_cast<int>((rowwise || nvfp4) ? out_scales.shape[1] : out_scales.shape[0]);
    NVTE_CHECK(padded_m > 0 && padded_k > 0 && padded_m % kSwizzleTileDimM == 0 &&
                   padded_k % kScalesPerWord == 0,
               "Invalid scaling-factor shape (", padded_m, ", ", padded_k, ").");
    NVTE_CHECK(out_scales.numel() == static_cast<size_t>(padded_m) * padded_k,
               "Output scaling factors must use the padded GEMM layout.");
    const auto [first_dim, last_dim] = input[i]->flat_2d_dims();
    const int block_size = nvfp4 ? NVFP4_BLOCK_SIZE : MXFP8_BLOCK_SIZE;
    const int original_m = static_cast<int>(selected_rowwise ? first_dim : last_dim);
    const int original_k = static_cast<int>(
        DIVUP(selected_rowwise ? last_dim : first_dim, static_cast<size_t>(block_size)));
    const bool input_has_unpadded_outer_dim =
        in_scales.numel() != static_cast<size_t>(padded_m) * padded_k;
    NVTE_CHECK(
        !input_has_unpadded_outer_dim || has_unpadded_outer_scale_dim(*input[i], selected_rowwise),
        "Input scaling factors must either use the padded GEMM layout or omit only "
        "outer-dimension padding.");
    tensors[i] = {static_cast<const uint8_t*>(in_scales.dptr),
                  static_cast<uint8_t*>(out_scales.dptr),
                  padded_m,
                  padded_k,
                  original_m,
                  original_k,
                  input_has_unpadded_outer_dim};
  }
  std::partition(tensors.begin(), tensors.end(), [](const SwizzleTensorDescriptor& tensor) {
    return tensor.input_has_unpadded_outer_dim;
  });
  for (size_t first = 0; first < num_tensors;) {
    size_t end = first + 1;
    while (end < num_tensors && end - first < kMaxTensorsPerLaunch &&
           tensors[end].input_has_unpadded_outer_dim ==
               tensors[first].input_has_unpadded_outer_dim) {
      ++end;
    }
    const int count = static_cast<int>(end - first);
    if (rowwise) {
      if (tensors[first].input_has_unpadded_outer_dim) {
        launch_multi_tensor_rowwise_full_width_swizzle<true>(tensors.data() + first, count, stream,
                                                             noop);
      } else {
        launch_multi_tensor_rowwise_full_width_swizzle<false>(tensors.data() + first, count, stream,
                                                              noop);
      }
    } else {
      if (tensors[first].input_has_unpadded_outer_dim) {
        launch_multi_tensor_columnwise_chunk_swizzle<true>(tensors.data() + first, count, stream,
                                                           noop);
      } else {
        launch_multi_tensor_columnwise_chunk_swizzle<false>(tensors.data() + first, count, stream,
                                                            noop);
      }
    }
    first = end;
  }
}

}  // namespace

void multi_tensor_swizzle_scaling_factors(const std::vector<Tensor*>& input,
                                          std::vector<Tensor*>& output, cudaStream_t stream,
                                          bool check_scale_inv_shapes,
                                          const float* noop = nullptr) {
  auto num_tensors = input.size();
  bool all_has_data = true;
  bool all_has_columnwise_data = true;
  bool all_nvfp4 = true;
  for (size_t i = 0; i < num_tensors; i++) {
    auto scaling_mode = input[i]->scaling_mode;
    auto is_fp8 = is_fp8_dtype(input[i]->dtype());
    auto is_fp4 = is_fp4_dtype(input[i]->dtype());
    NVTE_CHECK((is_fp8 && is_mxfp8_scaling(scaling_mode)) ||
                   (is_fp4 && is_mxfp4_scaling(scaling_mode)) ||
                   (is_fp4 && is_nvfp4_scaling(scaling_mode)),
               "Not implemented scaling mode " + to_string(scaling_mode) + ".");
    NVTE_CHECK(!input[i]->with_gemm_swizzled_scales,
               "Expected input tensors with scales in compact format.");
    NVTE_CHECK(output[i]->with_gemm_swizzled_scales,
               "Expected output tensors with scales in GEMM swizzled format.");

    // We don't allow empty tensors. They should be filtered out before calling this function.
    NVTE_CHECK(input[i]->numel() != 0, "Tensor input[", i, "] is empty.");
    NVTE_CHECK(output[i]->scaling_mode == scaling_mode &&
                   output[i]->flat_2d_dims() == input[i]->flat_2d_dims(),
               "Input and output tensor ", i, " layouts must match.");
    all_has_data = all_has_data && input[i]->scale_inv.has_data();
    all_has_columnwise_data =
        (all_has_columnwise_data && input[i]->columnwise_scale_inv.has_data());
    all_nvfp4 = all_nvfp4 && is_nvfp4_scaling(scaling_mode);
  }
  NVTE_CHECK(all_has_data || all_has_columnwise_data,
             "All tensors should have data or columnwise data.");
  NVTE_CHECK(!all_has_data || !all_has_columnwise_data,
             "All tensors have both data and columnwise data.");

  const bool rowwise_swizzle = all_has_data || all_nvfp4;
  const bool columnwise_swizzle = all_has_columnwise_data && !all_nvfp4;
  int max_rowwise_padded_k = 0;
  int64_t total_rowwise_tiles = 0;
  for (size_t i = 0; i < num_tensors; i++) {
    const bool use_rowwise_buffer = input[i]->scale_inv.has_data();
    const bool selected_rowwise = rowwise_swizzle && use_rowwise_buffer;
    const bool input_has_unpadded_outer_dim =
        has_unpadded_outer_scale_dim(*input[i], selected_rowwise);
    CheckInputTensor(*input[i], "scaling_factor_input",
                     check_scale_inv_shapes && !input_has_unpadded_outer_dim);
    CheckInputTensor(*output[i], "scaling_factor_output", check_scale_inv_shapes);
    check_swizzle_scale_layout(*input[i], *output[i], selected_rowwise,
                               input_has_unpadded_outer_dim);
    const auto& out_scales =
        selected_rowwise ? output[i]->scale_inv : output[i]->columnwise_scale_inv;
    check_scale_inv_alignment(input[i], "Input", selected_rowwise);
    check_scale_inv_alignment(output[i], "Output", selected_rowwise);
    if (rowwise_swizzle) {
      max_rowwise_padded_k = std::max(max_rowwise_padded_k, static_cast<int>(out_scales.shape[1]));
      total_rowwise_tiles += static_cast<int64_t>(out_scales.shape[0]) / kSwizzleTileDimM;
    }
  }
  if (rowwise_swizzle) {
    if (should_use_rowwise_full_width_swizzle(max_rowwise_padded_k, total_rowwise_tiles)) {
      int4_vectorized_multi_tensor_swizzle(input, output, true, stream, noop);
      return;
    }
  } else if (columnwise_swizzle) {
    int4_vectorized_multi_tensor_swizzle(input, output, false, stream, noop);
    return;
  }
  // Fallback to the generic rowwise swizzle kernel.
  constexpr int SF_TILE_DIM_M = 128;
  constexpr int SF_TILE_DIM_K = 4;
  if (rowwise_swizzle) {
    MultiSwizzleArgs kernel_args;
    kernel_args.num_tensors = 0;
    kernel_args.noop = noop;
    kernel_args.block_range[0] = 0;
    int vec_load_size = 4;
    for (size_t i = 0; i < num_tensors; i++) {
      //Launch kernel if argument struct is full
      if (kernel_args.num_tensors == kMaxTensorsPerKernel) {
        launch_multi_tensor_row_scaling_swizzle<SF_TILE_DIM_M, SF_TILE_DIM_K>(
            kernel_args, vec_load_size, stream);
        // Reset the argument struct and vec_load_size
        kernel_args.num_tensors = 0;
        vec_load_size = 4;
      }

      int m, k;

      if (all_has_data) {
        m = output[i]->scale_inv.shape[0];
        k = output[i]->scale_inv.shape[1];
      } else {
        NVTE_CHECK(all_nvfp4, "When doing rowwise swizzle with rowwise data, it has to be NVFP4");
        m = output[i]->columnwise_scale_inv.shape[0];
        k = output[i]->columnwise_scale_inv.shape[1];
      }

      NVTE_CHECK(m % SF_TILE_DIM_M == 0, "Input should be padded in M/N dimension!");
      NVTE_CHECK(k % SF_TILE_DIM_K == 0, "Input should be padded in K dimension!");
      NVTE_CHECK(k > 0, "Input scale inverse should be 2D!");

      if (all_has_data) {
        NVTE_CHECK(output[i]->scale_inv.has_data(), "Output tensor ", i,
                   " does not have row-wise scaling factors.");
        NVTE_CHECK(m * k == output[i]->scale_inv.numel(), "Expected output tensor ", i, " to have ",
                   m * k, " row-wise scaling factors, but got shape=", output[i]->scale_inv.shape,
                   ".");
      }
      if (all_has_columnwise_data) {
        NVTE_CHECK(output[i]->columnwise_scale_inv.has_data(), "Output tensor ", i,
                   " does not have column-wise scaling factors.");
        NVTE_CHECK(m * k == output[i]->columnwise_scale_inv.numel(), "Expected output tensor ", i,
                   " to have ", m * k, " column-wise scaling factors, but got shape=",
                   output[i]->columnwise_scale_inv.shape, ".");
      }

      const int num_tiles_k = k / SF_TILE_DIM_K;
      // TODO(zhongbo): fix vec_load_size for NVFP4
      // Larger loads caused misaligned-address errors in MoE training.
      if (all_nvfp4) vec_load_size = 1;
      while (num_tiles_k % vec_load_size != 0) {
        vec_load_size /= 2;
      }

      const int pos = kernel_args.num_tensors;
      kernel_args.m_list[pos] = m;
      kernel_args.k_list[pos] = k;
      const auto [first_dim, last_dim] = input[i]->flat_2d_dims();
      if (!all_nvfp4 || all_has_data) {
        int block_scale_size = all_nvfp4 ? NVFP4_BLOCK_SIZE : MXFP8_BLOCK_SIZE;
        kernel_args.input_list[pos] = const_cast<void*>(input[i]->scale_inv.dptr);
        kernel_args.output_list[pos] = output[i]->scale_inv.dptr;
        kernel_args.original_m_list[pos] = first_dim;
        kernel_args.original_k_list[pos] = DIVUP(last_dim, static_cast<size_t>(block_scale_size));
      } else {
        kernel_args.input_list[pos] = const_cast<void*>(input[i]->columnwise_scale_inv.dptr);
        kernel_args.output_list[pos] = output[i]->columnwise_scale_inv.dptr;
        kernel_args.original_m_list[pos] = last_dim;
        kernel_args.original_k_list[pos] = DIVUP(first_dim, static_cast<size_t>(NVFP4_BLOCK_SIZE));
      }
      kernel_args.num_tensors++;
    }
    // Launch the remaining tensors
    launch_multi_tensor_row_scaling_swizzle<SF_TILE_DIM_M, SF_TILE_DIM_K>(kernel_args,
                                                                          vec_load_size, stream);
  }
}

void unswizzle_scaling_factors(const Tensor* input, Tensor* output, cudaStream_t stream) {
  const auto& scaling_mode = output->scaling_mode;
  NVTE_CHECK(is_mxfp_scaling(scaling_mode) || is_nvfp4_scaling(scaling_mode),
             "Output tensor has invalid scaling mode (", to_string(output->scaling_mode), ").");

  CheckInputTensor(*input, "scaling_factor_input");
  CheckInputTensor(*output, "scaling_factor_output");
  NVTE_CHECK(input->with_gemm_swizzled_scales, "Expected input tensor with swizzled scales.");
  NVTE_CHECK(!output->with_gemm_swizzled_scales,
             "Expected output tensor in row-major compact format.");
  NVTE_CHECK(input->scaling_mode == scaling_mode,
             "Input and output tensors must have matching scaling modes, but got ",
             to_string(input->scaling_mode), " and ", to_string(output->scaling_mode), ".");

  const bool has_rowwise_scale_inv = output->scale_inv.has_data();
  const bool has_columnwise_scale_inv = output->columnwise_scale_inv.has_data();
  NVTE_CHECK(!has_rowwise_scale_inv || !has_columnwise_scale_inv,
             "Output tensor has both row-wise and column-wise scaling factors");
  if (!has_rowwise_scale_inv && !has_columnwise_scale_inv) {
    return;
  }
  if (has_rowwise_scale_inv) {
    NVTE_CHECK(input->scale_inv.has_data(),
               "Output tensor requests row-wise scaling factors, but input tensor does not "
               "provide them.");
  } else if (has_columnwise_scale_inv) {
    NVTE_CHECK(input->columnwise_scale_inv.has_data(),
               "Output tensor requests column-wise scaling factors, but input tensor does not "
               "provide them.");
  }

  constexpr int SF_TILE_DIM_M = 128;
  constexpr int SF_TILE_DIM_K = 4;
  const dim3 block_size(TB_DIM, TB_DIM);

  int m{0}, k{0};
  void* input_ptr{nullptr};
  void* output_ptr{nullptr};
  bool rowwise{false};

  switch (scaling_mode) {
    case NVTE_MXFP8_1D_SCALING:
    case NVTE_MXFP4_1D_SCALING: {
      NVTE_CHECK(is_mxfp4_scaling(scaling_mode) ? is_fp4_dtype(input->dtype())
                                                : is_fp8_dtype(input->dtype()),
                 "Input tensor has invalid dtype (expected FP8 or FP4, got ",
                 to_string(input->dtype()), ").");
      if (has_rowwise_scale_inv) {
        NVTE_CHECK(output->scale_inv.shape.size() == 2,
                   "Expected 2D scaling factors, got shape=", output->scale_inv.shape, ".");
        m = output->scale_inv.shape[0];
        k = output->scale_inv.shape[1];
        NVTE_CHECK(static_cast<size_t>(m) * k == input->scale_inv.numel(),
                   "Expected input tensor to have ", static_cast<size_t>(m) * k,
                   " row-wise scaling factors, but got shape=", input->scale_inv.shape, ".");
        NVTE_CHECK(static_cast<size_t>(m) * k == output->scale_inv.numel(),
                   "Expected output tensor to have ", static_cast<size_t>(m) * k,
                   " row-wise scaling factors, but got shape=", output->scale_inv.shape, ".");
        input_ptr = input->scale_inv.dptr;
        output_ptr = output->scale_inv.dptr;
        rowwise = true;
      } else if (has_columnwise_scale_inv) {
        NVTE_CHECK(output->columnwise_scale_inv.shape.size() == 2,
                   "Expected 2D scaling factors, got shape=", output->columnwise_scale_inv.shape,
                   ".");
        m = output->columnwise_scale_inv.shape[1];
        k = output->columnwise_scale_inv.shape[0];
        NVTE_CHECK(
            static_cast<size_t>(m) * k == input->columnwise_scale_inv.numel(),
            "Expected input tensor to have ", static_cast<size_t>(m) * k,
            " column-wise scaling factors, but got shape=", input->columnwise_scale_inv.shape, ".");
        NVTE_CHECK(static_cast<size_t>(m) * k == output->columnwise_scale_inv.numel(),
                   "Expected output tensor to have ", static_cast<size_t>(m) * k,
                   " column-wise scaling factors, but got shape=",
                   output->columnwise_scale_inv.shape, ".");
        input_ptr = input->columnwise_scale_inv.dptr;
        output_ptr = output->columnwise_scale_inv.dptr;
        rowwise = false;
      }
      break;
    }
    case NVTE_NVFP4_1D_SCALING: {
      NVTE_CHECK(is_fp4_dtype(input->dtype()), "Input tensor has invalid dtype (expected FP4, got ",
                 to_string(input->dtype()), ").");
      // NVFP4: always unswizzle rowwise regardless of which scale buffer holds the data
      if (has_rowwise_scale_inv) {
        NVTE_CHECK(output->scale_inv.shape.size() == 2,
                   "Expected 2D scaling factors, got shape=", output->scale_inv.shape, ".");
        m = output->scale_inv.shape[0];
        k = output->scale_inv.shape[1];
        // Example for NVFP4 rowwise path:
        NVTE_CHECK(static_cast<size_t>(m) * k == input->scale_inv.numel(),
                   "Expected input tensor to have ", static_cast<size_t>(m) * k,
                   " row-wise scaling factors, but got shape=", input->scale_inv.shape, ".");
        NVTE_CHECK(static_cast<size_t>(m) * k == output->scale_inv.numel(),
                   "Expected output tensor to have ", static_cast<size_t>(m) * k,
                   " row-wise scaling factors, but got shape=", output->scale_inv.shape, ".");
        input_ptr = input->scale_inv.dptr;
        output_ptr = output->scale_inv.dptr;
      } else if (has_columnwise_scale_inv) {
        NVTE_CHECK(output->columnwise_scale_inv.shape.size() == 2,
                   "Expected 2D scaling factors, got shape=", output->columnwise_scale_inv.shape,
                   ".");
        m = output->columnwise_scale_inv.shape[0];
        k = output->columnwise_scale_inv.shape[1];
        NVTE_CHECK(
            static_cast<size_t>(m) * k == input->columnwise_scale_inv.numel(),
            "Expected input tensor to have ", static_cast<size_t>(m) * k,
            " column-wise scaling factors, but got shape=", input->columnwise_scale_inv.shape, ".");
        NVTE_CHECK(static_cast<size_t>(m) * k == output->columnwise_scale_inv.numel(),
                   "Expected output tensor to have ", static_cast<size_t>(m) * k,
                   " column-wise scaling factors, but got shape=",
                   output->columnwise_scale_inv.shape, ".");
        input_ptr = input->columnwise_scale_inv.dptr;
        output_ptr = output->columnwise_scale_inv.dptr;
      }
      rowwise = true;
      break;
    }
    default:
      NVTE_ERROR("Invalid scaling mode");
  }

  NVTE_CHECK(m % SF_TILE_DIM_M == 0, "Output should be padded in M/N dimension!");
  NVTE_CHECK(k % SF_TILE_DIM_K == 0, "Output should be padded in K dimension!");

  const int num_tiles_m = m / SF_TILE_DIM_M;
  const int num_tiles_k = k / SF_TILE_DIM_K;

  auto launch_unswizzle = [&](int vec_load_size, const dim3& num_blocks, int slm_size) {
    switch (vec_load_size) {
      case 4:
        NVTE_CHECK_CUDA(
            cudaFuncSetAttribute(unswizzle_scaling_kernel<int4, SF_TILE_DIM_M, SF_TILE_DIM_K>,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize, slm_size));
        unswizzle_scaling_kernel<int4, SF_TILE_DIM_M, SF_TILE_DIM_K>
            <<<num_blocks, block_size, slm_size, stream>>>(input_ptr, output_ptr, m, k, rowwise);
        break;
      case 2:
        NVTE_CHECK_CUDA(
            cudaFuncSetAttribute(unswizzle_scaling_kernel<int2, SF_TILE_DIM_M, SF_TILE_DIM_K>,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize, slm_size));
        unswizzle_scaling_kernel<int2, SF_TILE_DIM_M, SF_TILE_DIM_K>
            <<<num_blocks, block_size, slm_size, stream>>>(input_ptr, output_ptr, m, k, rowwise);
        break;
      case 1:
        NVTE_CHECK_CUDA(
            cudaFuncSetAttribute(unswizzle_scaling_kernel<int, SF_TILE_DIM_M, SF_TILE_DIM_K>,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize, slm_size));
        unswizzle_scaling_kernel<int, SF_TILE_DIM_M, SF_TILE_DIM_K>
            <<<num_blocks, block_size, slm_size, stream>>>(input_ptr, output_ptr, m, k, rowwise);
        break;
      default:
        NVTE_ERROR("Not valid vec_load_size.");
    }
    NVTE_CHECK_CUDA(cudaGetLastError());
  };

  int vec_load_size = rowwise ? (num_tiles_k - 1) % 4 + 1 : (num_tiles_m - 1) % 4 + 1;
  if (vec_load_size == 3) vec_load_size = 1;
  int n_tiles_in_tb = TB_DIM * vec_load_size;
  dim3 num_blocks = rowwise ? dim3(DIVUP(num_tiles_k, n_tiles_in_tb), num_tiles_m)
                            : dim3(DIVUP(num_tiles_k, TB_DIM), DIVUP(num_tiles_m, vec_load_size));
  int slm_size = n_tiles_in_tb * SF_TILE_DIM_M * SF_TILE_DIM_K * sizeof(int8_t);
  launch_unswizzle(vec_load_size, num_blocks, slm_size);
}

void multi_tensor_unswizzle_scaling_factors(const std::vector<Tensor*>& input,
                                            std::vector<Tensor*>& output, cudaStream_t stream) {
  size_t num_tensors = output.size();
  const auto& first_scaling_mode = output[0]->scaling_mode;

  constexpr int SF_TILE_DIM_M = 128;
  constexpr int SF_TILE_DIM_K = 4;

  bool all_has_data = true;
  bool all_has_columnwise_data = true;
  bool all_nvfp4 = true;
  for (size_t i = 0; i < num_tensors; i++) {
    const auto scaling_mode = output[i]->scaling_mode;
    const auto is_fp8 = is_fp8_dtype(input[i]->dtype());
    const auto is_fp4 = is_fp4_dtype(input[i]->dtype());

    NVTE_CHECK(scaling_mode == first_scaling_mode,
               "All tensors should have the same scaling mode in multi-tensor unswizzle.");
    NVTE_CHECK((is_fp8 && is_mxfp8_scaling(scaling_mode)) ||
                   (is_fp4 && is_mxfp4_scaling(scaling_mode)) ||
                   (is_fp4 && is_nvfp4_scaling(scaling_mode)),
               "Not implemented scaling mode " + to_string(scaling_mode) + ".");
    NVTE_CHECK(input[i]->with_gemm_swizzled_scales,
               "Expected input tensors with scales in GEMM swizzled format.");
    NVTE_CHECK(!output[i]->with_gemm_swizzled_scales,
               "Expected output tensors with scales in compact format.");
    NVTE_CHECK(input[i]->numel() != 0, "Tensor input[", i, "] is empty.");
    CheckInputTensor(*input[i], "scaling_factor_input[" + std::to_string(i) + "]");
    CheckInputTensor(*output[i], "scaling_factor_output[" + std::to_string(i) + "]");

    all_has_data = all_has_data && output[i]->scale_inv.has_data();
    all_has_columnwise_data =
        (all_has_columnwise_data && output[i]->columnwise_scale_inv.has_data());
    all_nvfp4 = all_nvfp4 && is_nvfp4_scaling(scaling_mode);
  }
  NVTE_CHECK(all_has_data || all_has_columnwise_data,
             "All tensors should have data or columnwise data.");
  NVTE_CHECK(!all_has_data || !all_has_columnwise_data,
             "All tensors have both data and columnwise data.");

  const bool rowwise_unswizzle = all_has_data || all_nvfp4;
  const bool columnwise_unswizzle = all_has_columnwise_data && !all_nvfp4;

  if (rowwise_unswizzle) {
    MultiSwizzleArgs kernel_args;
    kernel_args.num_tensors = 0;
    kernel_args.block_range[0] = 0;
    int vec_load_size = 4;
    for (size_t i = 0; i < num_tensors; i++) {
      if (kernel_args.num_tensors == kMaxTensorsPerKernel) {
        if (vec_load_size == 3) vec_load_size = 1;
        launch_multi_tensor_unswizzle_scaling_factors<SF_TILE_DIM_M, SF_TILE_DIM_K>(
            kernel_args, vec_load_size, true, stream);
        kernel_args.num_tensors = 0;
        vec_load_size = 4;
      }
      int m, k;
      if (all_has_data) {
        NVTE_CHECK(input[i]->scale_inv.has_data(), "Input tensor ", i,
                   " does not have row-wise scaling factors.");
        NVTE_CHECK(output[i]->scale_inv.shape.size() == 2, "Expected output tensor ", i,
                   " to have ", "2D scaling factors, got shape=", output[i]->scale_inv.shape, ".");
        m = output[i]->scale_inv.shape[0];
        k = output[i]->scale_inv.shape[1];
        NVTE_CHECK(m * k == input[i]->scale_inv.numel(), "Expected input tensor ", i, " to have ",
                   m * k, " row-wise scaling factors, but got shape=", input[i]->scale_inv.shape,
                   ".");
      }

      if (all_has_columnwise_data) {
        NVTE_CHECK(all_nvfp4,
                   "When doing rowwise unswizzle with columnwise data, it has to be NVFP4");
        NVTE_CHECK(input[i]->columnwise_scale_inv.has_data(), "Input tensor ", i,
                   " does not have column-wise scaling factors.");
        NVTE_CHECK(output[i]->columnwise_scale_inv.shape.size() == 2, "Expected output tensor ", i,
                   " to have ",
                   "2D scaling factors, got shape=", output[i]->columnwise_scale_inv.shape, ".");
        m = output[i]->columnwise_scale_inv.shape[0];
        k = output[i]->columnwise_scale_inv.shape[1];
        NVTE_CHECK(m * k == input[i]->columnwise_scale_inv.numel(), "Expected input tensor ", i,
                   " to have ", m * k, " column-wise scaling factors, but got shape=",
                   input[i]->columnwise_scale_inv.shape, ".");
      }

      NVTE_CHECK(m % SF_TILE_DIM_M == 0, "Output should be padded in M/N dimension!");
      NVTE_CHECK(k % SF_TILE_DIM_K == 0, "Output should be padded in K dimension!");
      NVTE_CHECK(k > 0, "Output scale inverse should be 2D!");

      int num_tiles_k = k / SF_TILE_DIM_K;
      int vec_load_size_i = (num_tiles_k - 1) % 4 + 1;
      vec_load_size = all_nvfp4 ? 1 : std::min(vec_load_size, vec_load_size_i);

      const int pos = kernel_args.num_tensors;
      kernel_args.m_list[pos] = m;
      kernel_args.k_list[pos] = k;
      if (!all_nvfp4 || all_has_data) {
        kernel_args.input_list[pos] = const_cast<void*>(input[i]->scale_inv.dptr);
        kernel_args.output_list[pos] = output[i]->scale_inv.dptr;
      } else {
        kernel_args.input_list[pos] = const_cast<void*>(input[i]->columnwise_scale_inv.dptr);
        kernel_args.output_list[pos] = output[i]->columnwise_scale_inv.dptr;
      }
      kernel_args.num_tensors++;
    }
    if (vec_load_size == 3) vec_load_size = 1;
    launch_multi_tensor_unswizzle_scaling_factors<SF_TILE_DIM_M, SF_TILE_DIM_K>(
        kernel_args, vec_load_size, true, stream);
  }

  if (columnwise_unswizzle) {
    NVTE_CHECK(!all_nvfp4, "NVFP4 shouldn't end up here because it only needs rowwise unswizzle");

    MultiSwizzleArgs kernel_args;
    kernel_args.num_tensors = 0;
    kernel_args.block_range[0] = 0;
    int vec_load_size = 4;
    for (size_t i = 0; i < num_tensors; i++) {
      if (kernel_args.num_tensors == kMaxTensorsPerKernel) {
        if (vec_load_size == 3) vec_load_size = 1;
        launch_multi_tensor_unswizzle_scaling_factors<SF_TILE_DIM_M, SF_TILE_DIM_K>(
            kernel_args, vec_load_size, false, stream);
        kernel_args.num_tensors = 0;
        vec_load_size = 4;
      }
      NVTE_CHECK(output[i]->columnwise_scale_inv.shape.size() == 2, "Expected output tensor ", i,
                 " to have ",
                 "2D scaling factors, got shape=", output[i]->columnwise_scale_inv.shape, ".");
      const int m = output[i]->columnwise_scale_inv.shape[1];
      const int k = output[i]->columnwise_scale_inv.shape[0];

      NVTE_CHECK(m % SF_TILE_DIM_M == 0, "Output should be padded in M/N dimension!");
      NVTE_CHECK(k % SF_TILE_DIM_K == 0, "Output should be padded in K dimension!");
      NVTE_CHECK(k > 0, "Output scale inverse should be 2D!");
      NVTE_CHECK(m * k == std::accumulate(input[i]->columnwise_scale_inv.shape.begin(),
                                          input[i]->columnwise_scale_inv.shape.end(), 1,
                                          std::multiplies<int>()),
                 "Input.columnwise_scale_inv size is not equal to "
                 "Output.columnwise_scale_inv size!");

      int num_tiles_k = k / SF_TILE_DIM_K;
      int vec_load_size_i = (num_tiles_k - 1) % 4 + 1;
      vec_load_size = std::min(vec_load_size, vec_load_size_i);

      const int pos = kernel_args.num_tensors;
      kernel_args.input_list[pos] = const_cast<void*>(input[i]->columnwise_scale_inv.dptr);
      kernel_args.output_list[pos] = output[i]->columnwise_scale_inv.dptr;
      kernel_args.m_list[pos] = m;
      kernel_args.k_list[pos] = k;
      kernel_args.num_tensors++;
    }
    if (vec_load_size == 3) vec_load_size = 1;
    launch_multi_tensor_unswizzle_scaling_factors<SF_TILE_DIM_M, SF_TILE_DIM_K>(
        kernel_args, vec_load_size, false, stream);
  }
}

void pack_mxfp8_scales_for_batched_gemm(const Tensor* input, Tensor* output, int64_t batch_dim,
                                        bool batch_in_features, cudaStream_t stream) {
  NVTE_CHECK(input->scaling_mode == NVTE_MXFP8_1D_SCALING,
             "Batched scale packing supports only MXFP8 tensors.");
  NVTE_CHECK(input->has_data(), "Batched scale packing requires row-wise input data.");
  NVTE_CHECK(input->scale_inv.has_data(),
             "Batched scale packing requires row-wise input scaling factors.");
  NVTE_CHECK(output->data.has_data(), "Batched scale packing requires an output buffer.");
  NVTE_CHECK(!input->with_gemm_swizzled_scales,
             "Batched scale packing expects compact input scaling factors.");
  NVTE_CHECK(is_fp8_dtype(input->data.dtype), "Batched scale packing expects FP8 input data.");
  NVTE_CHECK(
      input->scale_inv.dtype == DType::kFloat8E8M0 && output->data.dtype == DType::kFloat8E8M0,
      "Batched scale packing expects E8M0 scaling factors.");

  const auto& data_shape = input->data.shape;
  const int64_t ndim = static_cast<int64_t>(data_shape.size());
  NVTE_CHECK(ndim >= 2, "Batched scale packing expects input with at least two dimensions.");
  if (batch_dim < 0) batch_dim += ndim;
  NVTE_CHECK(batch_dim == 0 || batch_dim == ndim - 2,
             "Batched scale packing supports only batch_dim=0 or batch_dim=-2.");
  NVTE_CHECK(!batch_in_features || batch_dim == ndim - 2,
             "Feature-batched compact scales require batch_dim=-2.");

  const int64_t batch_count = static_cast<int64_t>(data_shape[batch_dim]);
  const int64_t features = static_cast<int64_t>(data_shape.back());
  NVTE_CHECK(batch_count > 0 && features > 0,
             "Batched scale packing requires non-empty batch and feature dimensions.");
  NVTE_CHECK(features % MXFP8_BLOCK_SIZE == 0, "MXFP8 feature dimension must be divisible by ",
             MXFP8_BLOCK_SIZE, ".");
  const int64_t total_rows = static_cast<int64_t>(input->data.numel()) / features;
  NVTE_CHECK(total_rows > 0, "Batched scale packing does not support empty matrices.");
  NVTE_CHECK(total_rows % batch_count == 0,
             "Input rows must be divisible by the GEMM batch count.");
  const int64_t rows_per_batch = total_rows / batch_count;
  const int64_t scale_cols = features / MXFP8_BLOCK_SIZE;
  const int64_t padded_rows = static_cast<int64_t>(DIVUP_TO_MULTIPLE(rows_per_batch, 128));
  const int64_t padded_scale_cols = static_cast<int64_t>(DIVUP_TO_MULTIPLE(scale_cols, 4));
  const int64_t output_batch_stride = padded_rows * padded_scale_cols;
  const int64_t output_numel = batch_count * output_batch_stride;

  NVTE_CHECK(input->scale_inv.shape.size() == 2,
             "Batched scale packing expects 2D compact scaling factors.");
  const int64_t input_scale_rows = static_cast<int64_t>(input->scale_inv.shape[0]);
  const int64_t input_row_stride = static_cast<int64_t>(input->scale_inv.shape[1]);
  if (batch_in_features) {
    NVTE_CHECK(input_scale_rows >= rows_per_batch && input_row_stride >= batch_count * scale_cols,
               "Compact scaling factor buffer is too small for feature-batched scales.");
  } else {
    NVTE_CHECK(input_scale_rows >= total_rows && input_row_stride >= scale_cols,
               "Compact scaling factor buffer is too small for the input tensor.");
  }
  NVTE_CHECK(static_cast<int64_t>(output->data.numel()) == output_numel,
             "Packed scaling factor buffer has invalid size (expected ", output_numel, ", got ",
             output->data.numel(), ").");

  auto* output_ptr = static_cast<uint8_t*>(output->data.dptr);
  NVTE_CHECK_CUDA(cudaMemsetAsync(output_ptr, 0, output_numel, stream));
  const int64_t numel = batch_count * rows_per_batch * scale_cols;
  constexpr int threads = 256;
  const int blocks = static_cast<int>((numel + threads - 1) / threads);
  pack_mxfp8_rowwise_scales_for_batched_gemm_kernel<<<blocks, threads, 0, stream>>>(
      static_cast<const uint8_t*>(input->scale_inv.dptr), output_ptr, rows_per_batch, batch_count,
      scale_cols, input_row_stride, output_batch_stride, padded_scale_cols / 4, batch_dim == 0,
      batch_in_features);
  NVTE_CHECK_CUDA(cudaGetLastError());
}

void pack_mxfp8_columnwise_scales_for_batched_gemm(const Tensor* input, Tensor* output,
                                                   int64_t batch_dim, cudaStream_t stream) {
  NVTE_CHECK(input->scaling_mode == NVTE_MXFP8_1D_SCALING,
             "Batched scale packing supports only MXFP8 tensors.");
  NVTE_CHECK(input->has_columnwise_data(),
             "Batched scale packing requires column-wise input data.");
  NVTE_CHECK(input->columnwise_scale_inv.has_data(),
             "Batched scale packing requires column-wise input scaling factors.");
  NVTE_CHECK(output->data.has_data(), "Batched scale packing requires an output buffer.");
  NVTE_CHECK(!input->with_gemm_swizzled_scales,
             "Batched scale packing expects compact input scaling factors.");
  NVTE_CHECK(is_fp8_dtype(input->columnwise_data.dtype),
             "Batched scale packing expects FP8 input data.");
  NVTE_CHECK(input->columnwise_scale_inv.dtype == DType::kFloat8E8M0 &&
                 output->data.dtype == DType::kFloat8E8M0,
             "Batched scale packing expects E8M0 scaling factors.");

  const auto& data_shape = input->columnwise_data.shape;
  const int64_t ndim = static_cast<int64_t>(data_shape.size());
  NVTE_CHECK(ndim >= 2, "Batched scale packing expects input with at least two dimensions.");
  if (batch_dim < 0) batch_dim += ndim;
  NVTE_CHECK(batch_dim == 0 || batch_dim == ndim - 2,
             "Batched scale packing supports only batch_dim=0 or batch_dim=-2.");

  const int64_t batch_count = static_cast<int64_t>(data_shape[batch_dim]);
  const int64_t features = static_cast<int64_t>(data_shape.back());
  NVTE_CHECK(batch_count > 0 && features > 0,
             "Batched scale packing requires non-empty batch and feature dimensions.");
  const int64_t total_rows = static_cast<int64_t>(input->columnwise_data.numel()) / features;
  NVTE_CHECK(total_rows > 0, "Batched scale packing does not support empty matrices.");
  NVTE_CHECK(total_rows % batch_count == 0,
             "Input rows must be divisible by the GEMM batch count.");
  const int64_t rows_per_batch = total_rows / batch_count;
  NVTE_CHECK(rows_per_batch % MXFP8_BLOCK_SIZE == 0, "MXFP8 rows per GEMM must be divisible by ",
             MXFP8_BLOCK_SIZE, ".");
  const int64_t scale_rows_per_batch = rows_per_batch / MXFP8_BLOCK_SIZE;
  const int64_t padded_scale_rows =
      static_cast<int64_t>(DIVUP_TO_MULTIPLE(scale_rows_per_batch, 4));
  const int64_t padded_features = static_cast<int64_t>(DIVUP_TO_MULTIPLE(features, 128));
  const int64_t output_batch_stride = padded_scale_rows * padded_features;
  const int64_t output_numel = batch_count * output_batch_stride;

  NVTE_CHECK(input->columnwise_scale_inv.shape.size() == 2,
             "Batched scale packing expects 2D compact scaling factors.");
  const int64_t input_scale_rows = static_cast<int64_t>(input->columnwise_scale_inv.shape[0]);
  const int64_t input_row_stride = static_cast<int64_t>(input->columnwise_scale_inv.shape[1]);
  if (batch_dim == 0) {
    NVTE_CHECK(
        input_scale_rows >= batch_count * scale_rows_per_batch && input_row_stride >= features,
        "Compact scaling factor buffer is too small for the batch-major input tensor.");
  } else {
    NVTE_CHECK(
        input_scale_rows >= scale_rows_per_batch && input_row_stride >= batch_count * features,
        "Compact scaling factor buffer is too small for the interleaved input tensor.");
  }
  NVTE_CHECK(static_cast<int64_t>(output->data.numel()) == output_numel,
             "Packed scaling factor buffer has invalid size (expected ", output_numel, ", got ",
             output->data.numel(), ").");

  auto* output_ptr = static_cast<uint8_t*>(output->data.dptr);
  NVTE_CHECK_CUDA(cudaMemsetAsync(output_ptr, 0, output_numel, stream));
  const int64_t numel = batch_count * scale_rows_per_batch * features;
  constexpr int threads = 256;
  const int blocks = static_cast<int>((numel + threads - 1) / threads);
  pack_mxfp8_columnwise_scales_for_batched_gemm_kernel<<<blocks, threads, 0, stream>>>(
      static_cast<const uint8_t*>(input->columnwise_scale_inv.dptr), output_ptr,
      scale_rows_per_batch, batch_count, features, input_row_stride, output_batch_stride,
      padded_scale_rows / 4, batch_dim == 0);
  NVTE_CHECK_CUDA(cudaGetLastError());
}
}  // namespace transformer_engine

/*
* WIP (Phuong):
*   - Opt for bank conflicts
*   - Adding swizzle for 2d-block scaling.
*/
void nvte_swizzle_scaling_factors(const NVTETensor input, NVTETensor output, cudaStream_t stream) {
  NVTE_API_CALL(nvte_swizzle_scaling_factors);
  using namespace transformer_engine;
  swizzle_scaling_factors(convertNVTETensorCheck(input), convertNVTETensorCheck(output), stream);
}

void nvte_pack_mxfp8_scales_for_batched_gemm(const NVTETensor input, NVTETensor output,
                                             int64_t batch_dim, int batch_in_features,
                                             cudaStream_t stream) {
  NVTE_API_CALL(nvte_pack_mxfp8_scales_for_batched_gemm);
  using namespace transformer_engine;
  pack_mxfp8_scales_for_batched_gemm(convertNVTETensorCheck(input), convertNVTETensorCheck(output),
                                     batch_dim, static_cast<bool>(batch_in_features), stream);
}

void nvte_pack_mxfp8_columnwise_scales_for_batched_gemm(const NVTETensor input, NVTETensor output,
                                                        int64_t batch_dim, cudaStream_t stream) {
  NVTE_API_CALL(nvte_pack_mxfp8_columnwise_scales_for_batched_gemm);
  using namespace transformer_engine;
  pack_mxfp8_columnwise_scales_for_batched_gemm(convertNVTETensorCheck(input),
                                                convertNVTETensorCheck(output), batch_dim, stream);
}

namespace {

// Device pointer of an optional single-FP32 noop tensor, or nullptr if it is null or empty.
const float* swizzle_noop_ptr(const NVTETensor noop) {
  const transformer_engine::Tensor* noop_tensor = transformer_engine::convertNVTETensor(noop);
  if (noop_tensor == nullptr || !noop_tensor->data.has_data()) {
    return nullptr;
  }
  transformer_engine::CheckNoopTensor(*noop_tensor, "swizzle");
  return reinterpret_cast<const float*>(noop_tensor->data.dptr);
}

}  // namespace

void nvte_multi_tensor_swizzle_scaling_factors(const NVTETensor* inputs, NVTETensor* outputs,
                                               const size_t num_tensors, cudaStream_t stream) {
  NVTE_API_CALL(nvte_multi_tensor_swizzle_scaling_factors);
  using namespace transformer_engine;
  NVTE_CHECK(num_tensors > 0, "Number of tensors should be greater than 0.");
  std::vector<Tensor*> input_list, output_list;
  input_list.reserve(num_tensors);
  output_list.reserve(num_tensors);
  for (size_t i = 0; i < num_tensors; i++) {
    input_list.push_back(convertNVTETensorCheck(inputs[i]));
    output_list.push_back(convertNVTETensorCheck(outputs[i]));
  }
  multi_tensor_swizzle_scaling_factors(input_list, output_list, stream,
                                       /*check_scale_inv_shapes=*/true);
}

void nvte_multi_tensor_swizzle_scaling_factors_noop(const NVTETensor* inputs, NVTETensor* outputs,
                                                    const size_t num_tensors, const NVTETensor noop,
                                                    cudaStream_t stream) {
  NVTE_API_CALL(nvte_multi_tensor_swizzle_scaling_factors_noop);
  using namespace transformer_engine;
  NVTE_CHECK(num_tensors > 0, "Number of tensors should be greater than 0.");
  std::vector<Tensor*> input_list, output_list;
  input_list.reserve(num_tensors);
  output_list.reserve(num_tensors);
  for (size_t i = 0; i < num_tensors; i++) {
    input_list.push_back(convertNVTETensorCheck(inputs[i]));
    output_list.push_back(convertNVTETensorCheck(outputs[i]));
  }
  multi_tensor_swizzle_scaling_factors(input_list, output_list, stream,
                                       /*check_scale_inv_shapes=*/true, swizzle_noop_ptr(noop));
}

void nvte_multi_tensor_swizzle_scaling_factors_unchecked(const NVTETensor* inputs,
                                                         NVTETensor* outputs,
                                                         const size_t num_tensors,
                                                         cudaStream_t stream) {
  NVTE_API_CALL(nvte_multi_tensor_swizzle_scaling_factors_unchecked);
  using namespace transformer_engine;
  NVTE_CHECK(num_tensors > 0, "Number of tensors should be greater than 0.");
  std::vector<Tensor*> input_list, output_list;
  for (size_t i = 0; i < num_tensors; i++) {
    input_list.push_back(convertNVTETensorCheck(inputs[i]));
    output_list.push_back(convertNVTETensorCheck(outputs[i]));
  }
  multi_tensor_swizzle_scaling_factors(input_list, output_list, stream,
                                       /*check_scale_inv_shapes=*/false);
}

void nvte_unswizzle_scaling_factors(const NVTETensor input, NVTETensor output,
                                    cudaStream_t stream) {
  NVTE_API_CALL(nvte_unswizzle_scaling_factors);
  using namespace transformer_engine;
  unswizzle_scaling_factors(convertNVTETensorCheck(input), convertNVTETensorCheck(output), stream);
}

void nvte_multi_tensor_unswizzle_scaling_factors(const NVTETensor* inputs, NVTETensor* outputs,
                                                 const size_t num_tensors, cudaStream_t stream) {
  NVTE_API_CALL(nvte_multi_tensor_unswizzle_scaling_factors);
  using namespace transformer_engine;
  NVTE_CHECK(num_tensors > 0, "Number of tensors should be greater than 0.");
  std::vector<Tensor*> input_list, output_list;
  for (size_t i = 0; i < num_tensors; i++) {
    input_list.push_back(convertNVTETensorCheck(inputs[i]));
    output_list.push_back(convertNVTETensorCheck(outputs[i]));
  }
  multi_tensor_unswizzle_scaling_factors(input_list, output_list, stream);
}

namespace transformer_engine {

template <int SF_TILE_DIM_M, int SF_TILE_DIM_K>
__global__ void __launch_bounds__(TB_DIM* TB_DIM)
    grouped_swizzle_scaling_variable_shape_kernel(const void* input, void* output,
                                                  const int64_t* m_array, const int64_t* k_array,
                                                  int num_tensors, bool rowwise, bool row_layout,
                                                  size_t block_size, size_t scale_elem_size,
                                                  size_t common_m, size_t common_k,
                                                  const float* noop) {
  if (swizzle_is_noop(noop)) return;
  extern __shared__ int s_metadata[];
  int* s_total_blocks = &s_metadata[0];

  // Warp reduction to compute total workload
  if (threadIdx.x < 32 && threadIdx.y == 0) {
    int local_blocks = 0;
    for (int i = threadIdx.x; i < num_tensors; i += 32) {
      size_t m = rowwise ? (m_array ? m_array[i] : common_m) : (k_array ? k_array[i] : common_k);
      size_t k = rowwise ? (k_array ? k_array[i] : common_k) : (m_array ? m_array[i] : common_m);
      if (m == 0 || k == 0) continue;

      size_t padded_m = DIVUP_TO_MULTIPLE(m, 128);
      size_t padded_k = DIVUP_TO_MULTIPLE(DIVUP(k, block_size), 4);

      int num_tiles_m = padded_m / SF_TILE_DIM_M;
      int num_tiles_k = padded_k / SF_TILE_DIM_K;

      int vec_load_size = (row_layout ? ((num_tiles_k - 1) % 4 + 1) : ((num_tiles_m - 1) % 4 + 1));
      if (vec_load_size == 3) vec_load_size = 1;
      int n_tiles_in_tb = TB_DIM * vec_load_size;

      int grid_dim_x = row_layout ? DIVUP(num_tiles_k, n_tiles_in_tb) : DIVUP(num_tiles_k, TB_DIM);
      int grid_dim_y = row_layout ? num_tiles_m : DIVUP(num_tiles_m, vec_load_size);
      local_blocks += grid_dim_x * grid_dim_y;
    }

    for (int offset = 16; offset > 0; offset /= 2) {
      local_blocks += __shfl_down_sync(0xffffffff, local_blocks, offset);
    }
    if (threadIdx.x == 0) *s_total_blocks = local_blocks;
  }
  __syncthreads();

  const int total_blocks = *s_total_blocks;

  // Persistent-grid loop
  for (int linear_block_id = blockIdx.x; linear_block_id < total_blocks;
       linear_block_id += gridDim.x) {
    // Discover tensor_id and local_block_id via linear scan
    int tensor_id = 0;
    int current_block_base = 0;
    size_t current_scale_base = 0;
    int grid_dim_x = 0;
    int grid_dim_y = 0;
    size_t M = 0, K = 0;
    int vec_load_size = 0;

    for (int i = 0; i < num_tensors; ++i) {
      M = rowwise ? (m_array ? m_array[i] : common_m) : (k_array ? k_array[i] : common_k);
      K = rowwise ? (k_array ? k_array[i] : common_k) : (m_array ? m_array[i] : common_m);
      if (M == 0 || K == 0) continue;

      size_t padded_m = DIVUP_TO_MULTIPLE(M, 128);
      size_t padded_k = DIVUP_TO_MULTIPLE(DIVUP(K, block_size), 4);

      int num_tiles_m = padded_m / SF_TILE_DIM_M;
      int num_tiles_k = padded_k / SF_TILE_DIM_K;

      vec_load_size = (row_layout ? ((num_tiles_k - 1) % 4 + 1) : ((num_tiles_m - 1) % 4 + 1));
      if (vec_load_size == 3) vec_load_size = 1;
      int n_tiles_in_tb = TB_DIM * vec_load_size;

      grid_dim_x = row_layout ? DIVUP(num_tiles_k, n_tiles_in_tb) : DIVUP(num_tiles_k, TB_DIM);
      grid_dim_y = row_layout ? num_tiles_m : DIVUP(num_tiles_m, vec_load_size);
      int blocks_i = grid_dim_x * grid_dim_y;

      if (linear_block_id < current_block_base + blocks_i) {
        tensor_id = i;
        break;
      }
      current_block_base += blocks_i;
      current_scale_base += padded_m * padded_k * scale_elem_size;
    }

    int local_block_id = linear_block_id - current_block_base;
    int block_x = local_block_id % grid_dim_x;
    int block_y = local_block_id / grid_dim_x;

    const uint8_t* input_base = reinterpret_cast<const uint8_t*>(input) + current_scale_base;
    uint8_t* output_base = reinterpret_cast<uint8_t*>(output) + current_scale_base;

    const int padded_m = static_cast<int>(DIVUP_TO_MULTIPLE(M, 128));
    const int padded_k = static_cast<int>(DIVUP_TO_MULTIPLE(DIVUP(K, block_size), 4));
    const int original_M = static_cast<int>(M);
    const int original_K = static_cast<int>(DIVUP(K, block_size));
    const bool padding_m = (block_y == grid_dim_y - 1) && (original_M < padded_m);
    const bool padding_k = (block_x == grid_dim_x - 1) && (original_K < padded_k);

    if (row_layout) {
      if (vec_load_size == 4) {
        dispatch_swizzle_row_scaling_kernel_impl<int4, SF_TILE_DIM_M, SF_TILE_DIM_K>(
            input_base, output_base, padded_m, padded_k, original_M, original_K, block_x, block_y,
            grid_dim_x, grid_dim_y, padding_k, padding_m);
      } else if (vec_load_size == 2) {
        dispatch_swizzle_row_scaling_kernel_impl<int2, SF_TILE_DIM_M, SF_TILE_DIM_K>(
            input_base, output_base, padded_m, padded_k, original_M, original_K, block_x, block_y,
            grid_dim_x, grid_dim_y, padding_k, padding_m);
      } else {
        dispatch_swizzle_row_scaling_kernel_impl<int, SF_TILE_DIM_M, SF_TILE_DIM_K>(
            input_base, output_base, padded_m, padded_k, original_M, original_K, block_x, block_y,
            grid_dim_x, grid_dim_y, padding_k, padding_m);
      }
    } else {
      if (vec_load_size == 4) {
        dispatch_swizzle_col_scaling_kernel_impl<int4, SF_TILE_DIM_M, SF_TILE_DIM_K>(
            input_base, output_base, padded_m, padded_k, original_M, original_K, block_x, block_y,
            grid_dim_x, grid_dim_y, padding_k, padding_m);
      } else if (vec_load_size == 2) {
        dispatch_swizzle_col_scaling_kernel_impl<int2, SF_TILE_DIM_M, SF_TILE_DIM_K>(
            input_base, output_base, padded_m, padded_k, original_M, original_K, block_x, block_y,
            grid_dim_x, grid_dim_y, padding_k, padding_m);
      } else {
        dispatch_swizzle_col_scaling_kernel_impl<int, SF_TILE_DIM_M, SF_TILE_DIM_K>(
            input_base, output_base, padded_m, padded_k, original_M, original_K, block_x, block_y,
            grid_dim_x, grid_dim_y, padding_k, padding_m);
      }
    }
  }
}

template <int SF_TILE_DIM_M, int SF_TILE_DIM_K>
int grouped_swizzle_variable_max_active_blocks_per_sm(int device_id) {
  static std::vector<int> cache(cuda::num_devices(), -1);
  static std::vector<std::once_flag> flags(cuda::num_devices());
  NVTE_CHECK(0 <= device_id && device_id < cuda::num_devices(), "invalid CUDA device ID");

  auto init = [&]() {
    constexpr int metadata_shmem = sizeof(int);  // s_total_blocks
    constexpr int dynamic_smem_size =
        TB_DIM * 4 * SF_TILE_DIM_M * SF_TILE_DIM_K * sizeof(int8_t) + metadata_shmem;
    int max_active_blocks_per_sm;
    NVTE_CHECK_CUDA(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &max_active_blocks_per_sm,
        grouped_swizzle_scaling_variable_shape_kernel<SF_TILE_DIM_M, SF_TILE_DIM_K>,
        TB_DIM * TB_DIM, dynamic_smem_size));
    NVTE_CHECK(max_active_blocks_per_sm > 0, "Occupancy query returned 0 blocks per SM.");
    cache[device_id] = max_active_blocks_per_sm;
  };
  std::call_once(flags[device_id], init);
  return cache[device_id];
}

void swizzle_grouped_scaling_factors(const GroupedTensor* input, GroupedTensor* output,
                                     cudaStream_t stream, const float* noop = nullptr) {
  // Check scaling mode
  const bool nvfp4 = input->scaling_mode == NVTE_NVFP4_1D_SCALING;
  NVTE_CHECK(input->scaling_mode == NVTE_MXFP8_1D_SCALING || nvfp4,
             "Grouped swizzle supports only MXFP8 and NVFP4 scaling.");
  NVTE_CHECK(output->scaling_mode == input->scaling_mode,
             "Grouped swizzle input and output scaling modes must match.");
  // NVFP4 column-wise data is transposed, so both scale directions use the row-wise layout.
  const size_t scale_block_size = nvfp4 ? NVFP4_BLOCK_SIZE : MXFP8_BLOCK_SIZE;

  // Check tensors
  CheckInputGroupedTensor(*input, "input");
  CheckOutputGroupedTensor(*output, "output", false);
  NVTE_CHECK(!input->with_gemm_swizzled_scales,
             "Expected input grouped tensor with scales in compact format.");
  NVTE_CHECK(output->with_gemm_swizzled_scales,
             "Expected output grouped tensor with scales in GEMM swizzled format.");

  // Check scaling factors availability
  const bool has_rowwise_scale_inv = input->scale_inv.has_data();
  const bool has_columnwise_scale_inv = input->columnwise_scale_inv.has_data();
  if (!has_rowwise_scale_inv && !has_columnwise_scale_inv) {
    return;
  }

  const int64_t* m_array = reinterpret_cast<const int64_t*>(input->first_dims.dptr);
  const int64_t* k_array = reinterpret_cast<const int64_t*>(input->last_dims.dptr);
  const bool is_variable_shape = !input->all_same_shape();

  if (!is_variable_shape) {
    // Fallback to uniform shape implementation
    // Assumption is that all the tensors share the same shapes and are contgiuous.
    // And so we dont need to pass array of input/output pointers(due to conttiguity)
    // as well as array of shapes(due to uniform shapes).
    const size_t first_dim = input->get_common_first_dim();
    const size_t last_dim = input->get_common_last_dim();

    constexpr int SF_TILE_DIM_M = 128;
    constexpr int SF_TILE_DIM_K = 4;
    const dim3 block_size(TB_DIM, TB_DIM);

    auto launch_grouped_swizzle = [&](bool rowwise) {
      const bool row_layout = rowwise || nvfp4;
      const size_t m = rowwise ? first_dim : last_dim;
      const size_t k = rowwise ? last_dim : first_dim;
      const size_t padded_m = DIVUP_TO_MULTIPLE(m, 128);
      const size_t scale_k = DIVUP(k, scale_block_size);
      const size_t padded_k = DIVUP_TO_MULTIPLE(scale_k, 4);
      // Per-tensor scale-element counts:
      //  - "padded" layout: each tensor occupies padded_m * padded_k elements
      //    (total buffer = num_tensors * padded_m * padded_k).
      //  - "compact" layout (what the grouped MXFP8 quantize kernel actually writes):
      //      per-tensor stride is m * padded_k (rowwise) or DIVUP(k,32) * padded_m
      //      (columnwise) and the total buffer the C++ allocator hands out has its
      //      grouped first dim padded up to a multiple of 128 (rowwise) or 4
      //      (columnwise) -- so the buffer may be slightly larger than
      //      num_tensors * compact_scale_elems, with trailing alignment slack at
      //      the very end (never read because of the per-tensor row/k guard in the
      //      kernel impl).
      // The output is always written in the padded layout. The input may be in
      // either layout; the kernel handles the compact case safely by using
      // different per-tensor strides for input vs output and skipping loads past
      // the per-tensor extent.
      // Each tensor's scales are row-major [outer, inner]: [m, padded_k] for the row-wise
      // layout, [scale_k, padded_m] otherwise. Quantizers allocate compact NVFP4 column-wise
      // scales from the transposed grouped shape, i.e. [padded_m, num_tensors * scale_k].
      const size_t outer = row_layout ? m : scale_k;
      const size_t inner = row_layout ? padded_k : padded_m;
      const size_t padded_scale_elems = padded_m * padded_k;
      const size_t compact_scale_elems = outer * inner;
      const size_t compact_total_scale_elems =
          (nvfp4 && !rowwise)
              ? padded_m * DIVUP_TO_MULTIPLE(input->num_tensors * scale_k, 4)
              : DIVUP_TO_MULTIPLE(input->num_tensors * outer, row_layout ? 128 : 4) * inner;

      const size_t scale_elem_size = rowwise ? typeToSize(input->scale_inv.dtype)
                                             : typeToSize(input->columnwise_scale_inv.dtype);

      const size_t input_scale_numel =
          rowwise ? input->scale_inv.numel() : input->columnwise_scale_inv.numel();
      const size_t output_scale_numel =
          rowwise ? output->scale_inv.numel() : output->columnwise_scale_inv.numel();

      bool input_is_compact;
      if (input_scale_numel == input->num_tensors * padded_scale_elems) {
        input_is_compact = false;
      } else if (input_scale_numel == compact_total_scale_elems) {
        input_is_compact = true;
        NVTE_CHECK(rowwise || !nvfp4 || scale_k == padded_k,
                   "Grouped NVFP4 swizzle of compact column-wise scales requires the first "
                   "dimension of each tensor (",
                   first_dim, ") to be a multiple of ", 4 * NVFP4_BLOCK_SIZE, ".");
      } else {
        NVTE_ERROR("Grouped input ", (rowwise ? "scale_inv" : "columnwise_scale_inv"),
                   " size does not match expected packed size (got ", input_scale_numel,
                   ", expected either ", input->num_tensors * padded_scale_elems,
                   " (per-tensor padded) or ", compact_total_scale_elems, " (compact)).");
      }
      NVTE_CHECK(output_scale_numel == input->num_tensors * padded_scale_elems, "Grouped output ",
                 (rowwise ? "scale_inv" : "columnwise_scale_inv"),
                 " size does not match expected per-tensor padded size.");

      const size_t input_stride_bytes =
          (input_is_compact ? compact_scale_elems : padded_scale_elems) * scale_elem_size;
      const size_t output_stride_bytes = padded_scale_elems * scale_elem_size;

      const int num_tiles_m = padded_m / SF_TILE_DIM_M;
      const int num_tiles_k = padded_k / SF_TILE_DIM_K;
      int vec_load_size = (row_layout ? ((num_tiles_k - 1) % 4 + 1) : ((num_tiles_m - 1) % 4 + 1));
      if (vec_load_size == 3) vec_load_size = 1;
      const int n_tiles_in_tb = TB_DIM * vec_load_size;

      dim3 num_blocks;
      if (row_layout) {
        num_blocks = dim3(DIVUP(num_tiles_k, n_tiles_in_tb), num_tiles_m, input->num_tensors);
      } else {
        num_blocks =
            dim3(DIVUP(num_tiles_k, TB_DIM), DIVUP(num_tiles_m, vec_load_size), input->num_tensors);
      }
      const int slm_size = n_tiles_in_tb * SF_TILE_DIM_M * SF_TILE_DIM_K * sizeof(int8_t);

      const int original_M = static_cast<int>(m);
      const int original_K = static_cast<int>(scale_k);
      const void* input_ptr = rowwise ? input->scale_inv.dptr : input->columnwise_scale_inv.dptr;
      void* output_ptr = rowwise ? output->scale_inv.dptr : output->columnwise_scale_inv.dptr;

      if (row_layout) {
        TRANSFORMER_ENGINE_VECTORIZED_LOAD_INTEGER_TYPE_SWITCH(vec_load_size, LType, {
          NVTE_CHECK_CUDA(cudaFuncSetAttribute(
              grouped_swizzle_row_scaling_uniform_shape_kernel<LType, SF_TILE_DIM_M, SF_TILE_DIM_K>,
              cudaFuncAttributeMaxDynamicSharedMemorySize, slm_size));
          grouped_swizzle_row_scaling_uniform_shape_kernel<LType, SF_TILE_DIM_M, SF_TILE_DIM_K>
              <<<num_blocks, block_size, slm_size, stream>>>(
                  input_ptr, output_ptr, padded_m, padded_k, original_M, original_K,
                  input_stride_bytes, output_stride_bytes, noop);
        });
      } else {
        TRANSFORMER_ENGINE_VECTORIZED_LOAD_INTEGER_TYPE_SWITCH(vec_load_size, LType, {
          NVTE_CHECK_CUDA(cudaFuncSetAttribute(
              grouped_swizzle_col_scaling_uniform_shape_kernel<LType, SF_TILE_DIM_M, SF_TILE_DIM_K>,
              cudaFuncAttributeMaxDynamicSharedMemorySize, slm_size));
          grouped_swizzle_col_scaling_uniform_shape_kernel<LType, SF_TILE_DIM_M, SF_TILE_DIM_K>
              <<<num_blocks, block_size, slm_size, stream>>>(
                  input_ptr, output_ptr, padded_m, padded_k, original_M, original_K,
                  input_stride_bytes, output_stride_bytes, noop);
        });
      }
      NVTE_CHECK_CUDA(cudaGetLastError());
    };

    if (has_rowwise_scale_inv) {
      launch_grouped_swizzle(true);
    }
    if (has_columnwise_scale_inv) {
      launch_grouped_swizzle(false);
    }
  } else {
    // Variable shape implementation using Device-Side Block Scheduler
    size_t num_tensors = input->num_tensors;

    constexpr int SF_TILE_DIM_M = 128;
    constexpr int SF_TILE_DIM_K = 4;
    const dim3 block_size(TB_DIM, TB_DIM);
    const int max_slm_size = TB_DIM * 4 * SF_TILE_DIM_M * SF_TILE_DIM_K * sizeof(int8_t);
    const int metadata_shmem = sizeof(int);  // s_total_blocks
    const int dynamic_smem_size = max_slm_size + metadata_shmem;

    size_t common_m = input->all_same_first_dim() ? input->get_common_first_dim() : 0;
    size_t common_k = input->all_same_last_dim() ? input->get_common_last_dim() : 0;

    NVTE_CHECK_CUDA(cudaFuncSetAttribute(
        grouped_swizzle_scaling_variable_shape_kernel<SF_TILE_DIM_M, SF_TILE_DIM_K>,
        cudaFuncAttributeMaxDynamicSharedMemorySize, dynamic_smem_size));

    const int device_id = cuda::current_device();
    const int num_SMs = cuda::sm_count(device_id);
    const int max_active_blocks_per_sm =
        grouped_swizzle_variable_max_active_blocks_per_sm<SF_TILE_DIM_M, SF_TILE_DIM_K>(device_id);
    const int persistent_blocks = num_SMs * max_active_blocks_per_sm;
    const dim3 num_blocks(persistent_blocks);

    auto launch_grouped_swizzle_variable = [&](bool rowwise) {
      const size_t scale_elem_size = rowwise ? typeToSize(input->scale_inv.dtype)
                                             : typeToSize(input->columnwise_scale_inv.dtype);

      const void* input_ptr = rowwise ? input->scale_inv.dptr : input->columnwise_scale_inv.dptr;
      void* output_ptr = rowwise ? output->scale_inv.dptr : output->columnwise_scale_inv.dptr;

      grouped_swizzle_scaling_variable_shape_kernel<SF_TILE_DIM_M, SF_TILE_DIM_K>
          <<<num_blocks, block_size, dynamic_smem_size, stream>>>(
              input_ptr, output_ptr, m_array, k_array, num_tensors, rowwise, rowwise || nvfp4,
              scale_block_size, scale_elem_size, common_m, common_k, noop);

      NVTE_CHECK_CUDA(cudaGetLastError());
    };

    if (has_rowwise_scale_inv) {
      launch_grouped_swizzle_variable(true);
    }
    if (has_columnwise_scale_inv) {
      launch_grouped_swizzle_variable(false);
    }
  }
}

void unswizzle_grouped_scaling_factors(const GroupedTensor* input, GroupedTensor* output,
                                       cudaStream_t stream) {
  NVTE_CHECK(output->scaling_mode == NVTE_MXFP8_1D_SCALING,
             "Grouped unswizzle supports only MXFP8 scaling.");

  CheckInputGroupedTensor(*input, "input");
  CheckOutputGroupedTensor(*output, "output", false);
  NVTE_CHECK(input->with_gemm_swizzled_scales,
             "Expected input grouped tensor with scales in GEMM swizzled format.");
  NVTE_CHECK(!output->with_gemm_swizzled_scales,
             "Expected output grouped tensor with scales in compact format.");
  NVTE_CHECK(input->scaling_mode == output->scaling_mode,
             "Input and output grouped tensors must have matching scaling modes.");
  NVTE_CHECK(input->num_tensors == output->num_tensors,
             "Input and output grouped tensors must have the same number of tensors.");

  const bool has_rowwise_scale_inv = output->scale_inv.has_data();
  const bool has_columnwise_scale_inv = output->columnwise_scale_inv.has_data();
  if (!has_rowwise_scale_inv && !has_columnwise_scale_inv) {
    return;
  }

  NVTE_CHECK(input->all_same_shape() && output->all_same_shape(),
             "Grouped unswizzle requires uniform tensor shapes.");

  const size_t first_dim = output->get_common_first_dim();
  const size_t last_dim = output->get_common_last_dim();

  constexpr int SF_TILE_DIM_M = 128;
  constexpr int SF_TILE_DIM_K = 4;
  const dim3 block_size(TB_DIM, TB_DIM);

  auto launch_grouped_unswizzle = [&](bool rowwise) {
    const size_t m = rowwise ? first_dim : last_dim;
    const size_t k = rowwise ? last_dim : first_dim;
    const size_t padded_m = DIVUP_TO_MULTIPLE(m, 128);
    const size_t padded_k = DIVUP_TO_MULTIPLE(DIVUP(k, static_cast<size_t>(MXFP8_BLOCK_SIZE)), 4);
    const size_t scale_elems = padded_m * padded_k;

    const size_t scale_elem_size = rowwise ? typeToSize(output->scale_inv.dtype)
                                           : typeToSize(output->columnwise_scale_inv.dtype);
    const size_t scale_stride_bytes = scale_elems * scale_elem_size;

    if (rowwise) {
      NVTE_CHECK(input->scale_inv.numel() == input->num_tensors * scale_elems,
                 "Grouped input scale_inv size does not match expected packed size.");
      NVTE_CHECK(output->scale_inv.numel() == output->num_tensors * scale_elems,
                 "Grouped output scale_inv size does not match expected packed size.");
    } else {
      NVTE_CHECK(input->columnwise_scale_inv.numel() == input->num_tensors * scale_elems,
                 "Grouped input columnwise_scale_inv size does not match expected packed size.");
      NVTE_CHECK(output->columnwise_scale_inv.numel() == output->num_tensors * scale_elems,
                 "Grouped output columnwise_scale_inv size does not match expected packed size.");
    }

    const int num_tiles_m = padded_m / SF_TILE_DIM_M;
    const int num_tiles_k = padded_k / SF_TILE_DIM_K;
    int vec_load_size = (rowwise ? ((num_tiles_k - 1) % 4 + 1) : ((num_tiles_m - 1) % 4 + 1));
    if (vec_load_size == 3) vec_load_size = 1;
    const int n_tiles_in_tb = TB_DIM * vec_load_size;

    dim3 num_blocks;
    if (rowwise) {
      num_blocks = dim3(DIVUP(num_tiles_k, n_tiles_in_tb), num_tiles_m, output->num_tensors);
    } else {
      num_blocks =
          dim3(DIVUP(num_tiles_k, TB_DIM), DIVUP(num_tiles_m, vec_load_size), output->num_tensors);
    }
    const int slm_size = n_tiles_in_tb * SF_TILE_DIM_M * SF_TILE_DIM_K * sizeof(int8_t);

    const void* input_ptr = rowwise ? input->scale_inv.dptr : input->columnwise_scale_inv.dptr;
    void* output_ptr = rowwise ? output->scale_inv.dptr : output->columnwise_scale_inv.dptr;

    using kernel_t = void (*)(const void*, void*, const int, const int, const size_t, const bool);
    kernel_t kernel_fn = nullptr;
    switch (vec_load_size) {
      case 4:
        kernel_fn =
            grouped_unswizzle_scaling_uniform_shape_kernel<int4, SF_TILE_DIM_M, SF_TILE_DIM_K>;
        break;
      case 2:
        kernel_fn =
            grouped_unswizzle_scaling_uniform_shape_kernel<int2, SF_TILE_DIM_M, SF_TILE_DIM_K>;
        break;
      case 1:
        kernel_fn =
            grouped_unswizzle_scaling_uniform_shape_kernel<int, SF_TILE_DIM_M, SF_TILE_DIM_K>;
        break;
      default:
        NVTE_ERROR("Not valid vec_load_size.");
    }
    NVTE_CHECK_CUDA(
        cudaFuncSetAttribute(kernel_fn, cudaFuncAttributeMaxDynamicSharedMemorySize, slm_size));
    kernel_fn<<<num_blocks, block_size, slm_size, stream>>>(input_ptr, output_ptr, padded_m,
                                                            padded_k, scale_stride_bytes, rowwise);
    NVTE_CHECK_CUDA(cudaGetLastError());
  };

  if (has_rowwise_scale_inv) {
    launch_grouped_unswizzle(true);
  }
  if (has_columnwise_scale_inv) {
    launch_grouped_unswizzle(false);
  }
}

}  // namespace transformer_engine

void nvte_swizzle_grouped_scaling_factors(const NVTEGroupedTensor input, NVTEGroupedTensor output,
                                          cudaStream_t stream) {
  NVTE_API_CALL(nvte_swizzle_grouped_scaling_factors);
  using namespace transformer_engine;
  swizzle_grouped_scaling_factors(convertNVTEGroupedTensorCheck(input),
                                  convertNVTEGroupedTensorCheck(output), stream);
}

void nvte_swizzle_grouped_scaling_factors_noop(const NVTEGroupedTensor input,
                                               NVTEGroupedTensor output, const NVTETensor noop,
                                               cudaStream_t stream) {
  NVTE_API_CALL(nvte_swizzle_grouped_scaling_factors_noop);
  using namespace transformer_engine;
  swizzle_grouped_scaling_factors(convertNVTEGroupedTensorCheck(input),
                                  convertNVTEGroupedTensorCheck(output), stream,
                                  swizzle_noop_ptr(noop));
}

void nvte_unswizzle_grouped_scaling_factors(const NVTEGroupedTensor input, NVTEGroupedTensor output,
                                            cudaStream_t stream) {
  NVTE_API_CALL(nvte_unswizzle_grouped_scaling_factors);
  using namespace transformer_engine;
  unswizzle_grouped_scaling_factors(convertNVTEGroupedTensorCheck(input),
                                    convertNVTEGroupedTensorCheck(output), stream);
}
