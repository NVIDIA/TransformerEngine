/*************************************************************************
 * Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * See LICENSE for license information.
 ************************************************************************/

#include <transformer_engine/recipe.h>

#include <cassert>

#include "../common.h"
#include "../util/cuda_runtime.h"
#include "../utils.cuh"
#include "partial_cast.h"

namespace transformer_engine {
namespace fp8_block_scaling_recipe {

constexpr int kTileDim = 128;
constexpr int kThreadsPerBlock = 256;
constexpr int kCastVectorSize = 4;

template <typename IType>
__global__ void __launch_bounds__(kThreadsPerBlock)
    fp8_block_scaling_compute_partial_amax_kernel(const IType *input, float *amax_ptr,
                                                  const size_t amax_stride_h,
                                                  const size_t amax_stride_w, const size_t h,
                                                  const size_t w, const size_t start_offset,
                                                  const size_t len) {
  constexpr int kThreadsPerWarp = 32;
  constexpr int kLoopsPerRow = kTileDim / kThreadsPerWarp;
  constexpr int kNumWarps = kThreadsPerBlock / kThreadsPerWarp;
  constexpr int kLoopsPerCol = kTileDim / kNumWarps;

  const int tile_col = blockIdx.x;
  const int tile_row = blockIdx.y;
  const size_t end_offset = start_offset + len;
  const IType *input_minus_offset = input - start_offset;

  __shared__ float smem[kNumWarps];
  float amax = 0.0f;

  for (int loop_col = 0; loop_col < kLoopsPerCol; ++loop_col) {
    size_t r = tile_row * kTileDim + loop_col * kNumWarps + threadIdx.x / kThreadsPerWarp;
    for (int loop_row = 0; loop_row < kLoopsPerRow; ++loop_row) {
      size_t c = tile_col * kTileDim + loop_row * kThreadsPerWarp + (threadIdx.x % kThreadsPerWarp);
      size_t idx = r * w + c;
      if (r < h && c < w && idx >= start_offset && idx < end_offset) {
        float other_amax = fabs(static_cast<float>(input_minus_offset[idx]));
        __builtin_assume(amax >= 0);
        __builtin_assume(other_amax >= 0);
        amax = fmaxf(amax, other_amax);
      }
    }
  }

  for (int delta = kThreadsPerWarp / 2; delta > 0; delta /= 2) {
    float other_amax = __shfl_down_sync(0xFFFFFFFF, amax, delta);
    __builtin_assume(amax >= 0);
    __builtin_assume(other_amax >= 0);
    amax = fmaxf(amax, other_amax);
  }

  if (threadIdx.x % kThreadsPerWarp == 0) {
    smem[threadIdx.x / kThreadsPerWarp] = amax;
  }

  __syncthreads();

  if (threadIdx.x == 0) {
    for (int i = 0; i < kNumWarps; ++i) {
      float other_amax = smem[i];
      __builtin_assume(amax >= 0);
      __builtin_assume(other_amax >= 0);
      amax = fmaxf(amax, other_amax);
    }
    amax_ptr[tile_row * amax_stride_h + tile_col * amax_stride_w] = amax;
  }
}

template <typename IType, typename OType, bool kVectorized>
__global__ void __launch_bounds__(kThreadsPerBlock)
    fp8_block_scaling_partial_cast_kernel(const IType *input, OType *output, const float *scale_ptr,
                                          const size_t scale_stride_h, const size_t w,
                                          const size_t first_row, const size_t last_row,
                                          const size_t start_offset, const size_t len,
                                          const size_t first_block_row,
                                          const size_t rows_per_block) {
  static_assert(sizeof(OType) == 1);
  constexpr int kElementsPerThread = kVectorized ? kCastVectorSize : 1;
  constexpr int kThreadsPerRow = kTileDim / kElementsPerThread;
  constexpr int kRowsPerIteration = kThreadsPerBlock / kThreadsPerRow;

  const size_t block_row = first_block_row + blockIdx.y * rows_per_block;
  const size_t tile_row = block_row / kTileDim;
  const size_t tile_col = blockIdx.x;
  const size_t row_start = max(first_row, block_row);
  const size_t row_end = min(last_row + 1, block_row + rows_per_block);
  const size_t col = tile_col * kTileDim + (threadIdx.x % kThreadsPerRow) * kElementsPerThread;
  if (col >= w) {
    return;
  }

  const float scale = scale_ptr[tile_row * scale_stride_h + tile_col];
  for (size_t row = row_start + threadIdx.x / kThreadsPerRow; row < row_end;
       row += kRowsPerIteration) {
    // Unsigned subtraction makes positions before the shard fail the length check.
    const size_t offset = row * w + col - start_offset;
    if constexpr (kVectorized) {
      // The launch guarantees row and vector alignment. Scalar stores cover the shard ends.
      if (offset <= len - kElementsPerThread) {
        Vec<IType, kElementsPerThread> input_vec;
        Vec<OType, kElementsPerThread> output_vec;
        input_vec.load_from(input + offset);
#pragma unroll
        for (int i = 0; i < kElementsPerThread; ++i) {
          output_vec.data.elt[i] =
              static_cast<OType>(static_cast<float>(input_vec.data.elt[i]) * scale);
        }
        output_vec.store_to(output + offset);
      } else {
#pragma unroll
        for (int i = 0; i < kElementsPerThread; ++i) {
          if (offset + i < len) {
            output[offset + i] = static_cast<OType>(static_cast<float>(input[offset + i]) * scale);
          }
        }
      }
    } else if (offset < len) {
      output[offset] = static_cast<OType>(static_cast<float>(input[offset]) * scale);
    }
  }
}

void fp8_block_scaling_compute_partial_amax(const Tensor inp, Tensor amax, size_t h, size_t w,
                                            size_t amax_stride_h, size_t amax_stride_w,
                                            size_t start_offset, size_t block_len,
                                            cudaStream_t stream) {
  NVTE_CHECK(block_len == 128, "Currently only block_len = 128 is supported");

  size_t len = inp.numel();

  assert(h > 0 && w > 0);
  assert(start_offset < h * w);
  assert(start_offset + len <= h * w);

  size_t blocks_x = (w + kTileDim - 1) / kTileDim;
  size_t blocks_y = (h + kTileDim - 1) / kTileDim;
  assert(blocks_x <= std::numeric_limits<unsigned int>::max());
  assert(blocks_y <= std::numeric_limits<unsigned int>::max());
  dim3 grid(blocks_x, blocks_y);

  TRANSFORMER_ENGINE_TYPE_SWITCH_NON_FP8ONLY(
      inp.dtype(), inp_dtype,
      fp8_block_scaling_compute_partial_amax_kernel<inp_dtype>
      <<<grid, kThreadsPerBlock, 0, stream>>>(reinterpret_cast<const inp_dtype *>(inp.data.dptr),
                                              reinterpret_cast<float *>(amax.data.dptr),
                                              amax_stride_h, amax_stride_w, h, w, start_offset,
                                              len);)
  NVTE_CHECK_CUDA(cudaGetLastError());
}

void partial_cast(const Tensor &inp, const Tensor &out, const Tensor &full, size_t h, size_t w,
                  size_t start_offset, cudaStream_t stream) {
  const auto &scale = full.scale;
  NVTE_CHECK(out.data.dtype == DType::kFloat8E4M3 || out.data.dtype == DType::kFloat8E5M2,
             "Block FP8 output must be E4M3 or E5M2");
  NVTE_CHECK(scale.dptr != nullptr && scale.dtype == DType::kFloat32,
             "Block FP8 encoding scales must be float32");
  NVTE_CHECK(scale.shape.size() == 2 && scale.shape[0] >= DIVUP<size_t>(h, kTileDim) &&
                 scale.shape[1] >= DIVUP<size_t>(w, kTileDim),
             "Invalid block FP8 scale shape");
  const size_t scale_stride_h = scale.shape[1];

  size_t len = inp.numel();

  assert(h > 0 && w > 0);
  assert(start_offset < h * w);
  assert(start_offset + len <= h * w);

  const size_t first_row = start_offset / w;
  const size_t last_row = (start_offset + len - 1) / w;
  const size_t blocks_x = DIVUP<size_t>(w, kTileDim);
  // Smaller row blocks expose more parallelism when there are few column tiles.
  // Hopper also benefits from smaller blocks at nine column tiles.
  constexpr size_t kNarrowRowsPerBlock = 32;
  constexpr size_t kHopperNineTileRowsPerBlock = 16;
  constexpr size_t kMaxGridDimY = 65535;
  static_assert(kTileDim % kNarrowRowsPerBlock == 0 && kTileDim % kHopperNineTileRowsPerBlock == 0);
  size_t rows_per_block = kTileDim;
  if (blocks_x <= 8) {
    rows_per_block = kNarrowRowsPerBlock;
  } else if (blocks_x == 9 && cuda::sm_arch() == 90) {
    rows_per_block = kHopperNineTileRowsPerBlock;
  }
  if (last_row / rows_per_block - first_row / rows_per_block + 1 > kMaxGridDimY) {
    rows_per_block = kTileDim;
  }
  const size_t first_block_row = (first_row / rows_per_block) * rows_per_block;
  const size_t blocks_y = (last_row - first_block_row) / rows_per_block + 1;
  assert(blocks_x <= std::numeric_limits<unsigned int>::max());
  assert(blocks_y <= std::numeric_limits<unsigned int>::max());
  const dim3 grid(blocks_x, blocks_y);

  TRANSFORMER_ENGINE_TYPE_SWITCH_NON_FP8ONLY(
      inp.dtype(), inp_dtype,
      const auto *input = reinterpret_cast<const inp_dtype *>(inp.data.dptr);
      const auto input_alignment =
          reinterpret_cast<uintptr_t>(input) / sizeof(inp_dtype) % kCastVectorSize;
      const auto output_alignment = reinterpret_cast<uintptr_t>(out.data.dptr) % kCastVectorSize;
      const auto shard_alignment = start_offset % kCastVectorSize;
      const bool vectorized = w % kCastVectorSize == 0 && len >= kCastVectorSize &&
                              input_alignment == shard_alignment &&
                              output_alignment == shard_alignment;
      TRANSFORMER_ENGINE_TYPE_SWITCH_FP8ONLY(
          out.data.dtype, fp8_type,
          TRANSFORMER_ENGINE_SWITCH_CONDITION(
              vectorized, kVectorized,
              fp8_block_scaling_partial_cast_kernel<inp_dtype, fp8_type, kVectorized>
              <<<grid, kThreadsPerBlock, 0, stream>>>(
                  input, reinterpret_cast<fp8_type *>(out.data.dptr),
                  reinterpret_cast<const float *>(scale.dptr), scale_stride_h, w, first_row,
                  last_row, start_offset, len, first_block_row, rows_per_block);)))
  NVTE_CHECK_CUDA(cudaGetLastError());
}

}  // namespace fp8_block_scaling_recipe
}  // namespace transformer_engine

void nvte_fp8_block_scaling_compute_partial_amax(const NVTETensor inp, NVTETensor amax, size_t h,
                                                 size_t w, size_t amax_stride_h,
                                                 size_t amax_stride_w, size_t start_offset,
                                                 size_t block_len, cudaStream_t stream) {
  NVTE_API_CALL(nvte_fp8_block_scaling_compute_partial_amax);
  using namespace transformer_engine;
  fp8_block_scaling_recipe::fp8_block_scaling_compute_partial_amax(
      *convertNVTETensorCheck(inp), *convertNVTETensorCheck(amax), h, w, amax_stride_h,
      amax_stride_w, start_offset, block_len, stream);
}
