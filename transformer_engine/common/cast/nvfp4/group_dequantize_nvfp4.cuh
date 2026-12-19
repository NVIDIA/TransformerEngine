/*************************************************************************
 * Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * See LICENSE for license information.
 ************************************************************************/

/*! \file group_dequantize_nvfp4.cuh
 *  \brief CUDA kernel to dequantize grouped NVFP4 tensors.
 */

#ifndef TRANSFORMER_ENGINE_GROUP_DEQUANTIZE_NVFP4_CUH_
#define TRANSFORMER_ENGINE_GROUP_DEQUANTIZE_NVFP4_CUH_

#include <cuda_runtime.h>

#include <cstdint>
#include <limits>
#include <type_traits>

#include "../../common.h"
#include "../../utils.cuh"
#include "../core/grouped_layout.cuh"
#include "core_nvfp4.cuh"
#include "swizzle.cuh"

#if FP4_TYPE_SUPPORTED
#include <cuda_fp4.h>
#endif  // FP4_TYPE_SUPPORTED

namespace transformer_engine {
namespace dispatch {
namespace nvfp4 {
namespace group_dequantize_kernel {

constexpr size_t SCALE_TILE_ROWS = 128;

enum class GroupedAmaxMode { kNone = 0, kShared = 1, kPerTensor = 2, kPerRow = 3 };

#if FP4_TYPE_SUPPORTED
template <typename OType, typename ScaleType, bool WITH_GEMM_SWIZZLED_SCALES,
          GroupedAmaxMode AMAX_MODE, int SCALE_TYPE_MAX, bool SAME_BOTH_DIMS>
__global__ void __launch_bounds__(512)
    group_dequantize_fp4_kernel(const void *input, OType *output, const ScaleType *scales,
                                const float *amax_ptr, const int64_t *offsets_ptr, size_t N,
                                size_t M, size_t Mread, size_t scale_stride, size_t scale_numel,
                                size_t num_tensors, size_t rows_per_tensor,
                                size_t tensor_scale_stride_rows) {
  const size_t thread_idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t x = thread_idx % Mread;
  const size_t y = thread_idx / Mread;
  if (y >= N) {
    return;
  }
  if constexpr (!SAME_BOTH_DIMS) {
    if (offsets_ptr != nullptr && y * M >= static_cast<size_t>(offsets_ptr[num_tensors])) {
      return;
    }
  }

  size_t tensor_id;
  size_t local_row;
  size_t tensor_scale_row_base;
  if constexpr (SAME_BOTH_DIMS) {
    tensor_id = y / rows_per_tensor;
    local_row = y % rows_per_tensor;
    tensor_scale_row_base = tensor_id * tensor_scale_stride_rows;
  } else {
    tensor_id = dispatch::common::find_tensor_from_offsets(offsets_ptr, num_tensors, y * M);
    const size_t row_start = static_cast<size_t>(offsets_ptr[tensor_id]) / M;
    local_row = y - row_start;
    tensor_scale_row_base = 0;
    for (size_t i = 0; i < tensor_id; ++i) {
      const size_t rows_i = static_cast<size_t>(offsets_ptr[i + 1] - offsets_ptr[i]) / M;
      tensor_scale_row_base += DIVUP_TO_MULTIPLE(rows_i, size_t{SCALE_TILE_ROWS});
    }
  }

  size_t scale_index;
  if constexpr (WITH_GEMM_SWIZZLED_SCALES) {
    scale_index = tensor_scale_row_base * scale_stride +
                  swizzle::gemm_swizzled_scale_idx(local_row, x, scale_stride);
  } else {
    scale_index = (tensor_scale_row_base + local_row) * scale_stride + x;
  }
  if constexpr (!SAME_BOTH_DIMS) {
    if (scale_index >= scale_numel) {
      NVTE_DEVICE_ERROR("Rowwise scale_inv is too small for the grouped layout.");
      __trap();
    }
  }

  constexpr float fp4_max = detail::TypeExtrema<fp4e2m1>::max;
  constexpr float unit_global_scale_amax = fp4_max * static_cast<float>(SCALE_TYPE_MAX);
  float amax = unit_global_scale_amax;
  if constexpr (AMAX_MODE == GroupedAmaxMode::kShared) {
    amax = amax_ptr[0];
  } else if constexpr (AMAX_MODE == GroupedAmaxMode::kPerTensor) {
    amax = amax_ptr[tensor_id];
  } else if constexpr (AMAX_MODE == GroupedAmaxMode::kPerRow) {
    amax = amax_ptr[y];
  }
  constexpr float factor_inv = 1.0f / unit_global_scale_amax;
  const float final_scale = static_cast<float>(scales[scale_index]) * amax * factor_inv;

  union fp4vec {
    uint64_t vec;
    fp4e2m1x4 small_vec[4];
  };
  using OVec = Vec<OType, 4>;
  const size_t data_index = y * Mread + x;
  fp4vec value;
  value.vec = reinterpret_cast<const uint64_t *>(input)[data_index];
  OVec *output_vec = reinterpret_cast<OVec *>(output);
#pragma unroll
  for (int i = 0; i < 4; i++) {
    float4 current = static_cast<float4>(value.small_vec[i]);
    OVec out;
    out.data.elt[0] = static_cast<OType>(current.x * final_scale);
    out.data.elt[1] = static_cast<OType>(current.y * final_scale);
    out.data.elt[2] = static_cast<OType>(current.z * final_scale);
    out.data.elt[3] = static_cast<OType>(current.w * final_scale);
    output_vec[data_index * 4 + i] = out;
  }
}
#endif  // FP4_TYPE_SUPPORTED

}  // namespace group_dequantize_kernel

inline void group_dequantize(const GroupedTensor *input, GroupedTensor *output,
                             cudaStream_t stream) {
#if FP4_TYPE_SUPPORTED
  using namespace group_dequantize_kernel;
  NVTE_CHECK(input->has_data(), "Input must have rowwise data.");
  NVTE_CHECK(input->data.dtype == DType::kFloat4E2M1, "Input must have FP4 type.");
  NVTE_CHECK(output->has_data(), "Output must have rowwise data.");
  NVTE_CHECK(is_high_precision_dtype(output->data.dtype), "Output must be in higher precision.");
  NVTE_CHECK(input->logical_shape.ndim == 2 && output->logical_shape.ndim == 2,
             "Input and output logical shapes must be 2D.");
  NVTE_CHECK(Shape(input->logical_shape) == Shape(output->logical_shape),
             "Input and output logical shapes must match.");
  const size_t num_tensors = input->num_tensors;
  NVTE_CHECK(num_tensors == output->num_tensors, "Input and output tensor counts must match.");
  NVTE_CHECK(input->all_same_last_dim(), "Grouped NVFP4 requires a common last dimension.");

  const size_t N = input->logical_shape.data[0];
  const size_t M = input->logical_shape.data[1];
  if (num_tensors == 0 || N == 0 || M == 0) {
    return;
  }

  constexpr size_t FP4_BLOCK_SIZE = 16;
  constexpr size_t SCALE_TILE_COLS = 4;
  NVTE_CHECK(M % FP4_BLOCK_SIZE == 0, "Last dimension must be divisible by ", FP4_BLOCK_SIZE, ".");
  NVTE_CHECK(input->scale_inv.has_data(), "Input must have rowwise scale_inv.");
  const size_t Mread = M / FP4_BLOCK_SIZE;
  const bool with_gemm_swizzled_scales = input->with_gemm_swizzled_scales;
  const size_t padded_scale_cols = DIVUP_TO_MULTIPLE(Mread, SCALE_TILE_COLS);
  const size_t scale_numel = input->scale_inv.numel();
  const size_t scale_stride =
      input->scale_inv.shape.size() >= 2 ? input->scale_inv.shape.back() : padded_scale_cols;
  NVTE_CHECK(scale_stride >= padded_scale_cols,
             "Rowwise scale stride must cover the 4-column aligned scale tiles.");
  NVTE_CHECK(!with_gemm_swizzled_scales || scale_stride % SCALE_TILE_COLS == 0,
             "GEMM-swizzled scale stride must be divisible by ", SCALE_TILE_COLS, ".");

  const bool same_both_dims = input->all_same_first_dim();
  size_t rows_per_tensor = 0;
  size_t tensor_scale_stride_rows = 0;
  size_t required_scale_rows = DIVUP_TO_MULTIPLE(N, SCALE_TILE_ROWS);
  if (same_both_dims) {
    NVTE_CHECK(N % num_tensors == 0, "Row count must be divisible by the number of tensors.");
    rows_per_tensor = N / num_tensors;
    tensor_scale_stride_rows = DIVUP_TO_MULTIPLE(rows_per_tensor, SCALE_TILE_ROWS);
    required_scale_rows = num_tensors * tensor_scale_stride_rows;
  } else {
    NVTE_CHECK(input->tensor_offsets.has_data() && input->tensor_offsets.dtype == DType::kInt64 &&
                   input->tensor_offsets.numel() == num_tensors + 1,
               "Varying row counts require one Int64 offset per tensor and a terminal offset.");
  }
  NVTE_CHECK(scale_numel >= required_scale_rows * scale_stride,
             "Rowwise scale_inv is too small for the grouped layout.");

  GroupedAmaxMode amax_mode = GroupedAmaxMode::kNone;
  if (input->row_scaled_nvfp4) {
    NVTE_CHECK(
        input->amax.has_data() && input->amax.dtype == DType::kFloat32 && input->amax.numel() == N,
        "Row-scaled NVFP4 requires one FP32 amax per row.");
    amax_mode = GroupedAmaxMode::kPerRow;
  } else if (input->amax.has_data()) {
    NVTE_CHECK(input->amax.dtype == DType::kFloat32, "NVFP4 amax must be FP32.");
    const size_t amax_numel = input->amax.numel();
    NVTE_CHECK(amax_numel == 1 || amax_numel == num_tensors,
               "NVFP4 requires one shared amax or one amax per tensor.");
    amax_mode = amax_numel == 1 ? GroupedAmaxMode::kShared : GroupedAmaxMode::kPerTensor;
  }

  NVTE_CHECK(reinterpret_cast<uintptr_t>(input->data.dptr) % alignof(uint64_t) == 0,
             "Grouped NVFP4 input data pointer must be 8-byte aligned.");
  constexpr size_t threads = 512;
  const size_t blocks = DIVUP(N * Mread, threads);
  NVTE_CHECK(blocks <= static_cast<size_t>(std::numeric_limits<unsigned int>::max()),
             "Grouped NVFP4 launch grid exceeds CUDA gridDim.x limit.");
  const auto *offsets_ptr = static_cast<const int64_t *>(input->tensor_offsets.dptr);
  const auto *amax_ptr = static_cast<const float *>(input->amax.dptr);
  TRANSFORMER_ENGINE_NVFP4_SCALE_TYPE_SWITCH(input->scale_inv.dtype, ScaleType, {
    constexpr int SCALE_TYPE_MAX = static_cast<int>(TypeInfo<ScaleType>::max_finite_value);
    TRANSFORMER_ENGINE_TYPE_SWITCH_NON_FP8ONLY(output->data.dtype, OType, {
      NVTE_CHECK(reinterpret_cast<uintptr_t>(output->data.dptr) % alignof(Vec<OType, 4>) == 0,
                 "Grouped NVFP4 output data pointer must be aligned for vectorized stores.");
      const auto launch = [&](auto mode) {
        constexpr GroupedAmaxMode AMAX_MODE = decltype(mode)::value;
        TRANSFORMER_ENGINE_SWITCH_CONDITION(with_gemm_swizzled_scales, WITH_GEMM_SWIZZLED_SCALES, {
          TRANSFORMER_ENGINE_SWITCH_CONDITION(same_both_dims, SAME_BOTH_DIMS, {
            group_dequantize_fp4_kernel<OType, ScaleType, WITH_GEMM_SWIZZLED_SCALES, AMAX_MODE,
                                        SCALE_TYPE_MAX, SAME_BOTH_DIMS>
                <<<blocks, threads, 0, stream>>>(
                    input->data.dptr, static_cast<OType *>(output->data.dptr),
                    static_cast<const ScaleType *>(input->scale_inv.dptr), amax_ptr, offsets_ptr, N,
                    M, Mread, scale_stride, scale_numel, num_tensors, rows_per_tensor,
                    tensor_scale_stride_rows);
          });
        });
      };
      switch (amax_mode) {
        case GroupedAmaxMode::kNone:
          launch(std::integral_constant<GroupedAmaxMode, GroupedAmaxMode::kNone>{});
          break;
        case GroupedAmaxMode::kShared:
          launch(std::integral_constant<GroupedAmaxMode, GroupedAmaxMode::kShared>{});
          break;
        case GroupedAmaxMode::kPerTensor:
          launch(std::integral_constant<GroupedAmaxMode, GroupedAmaxMode::kPerTensor>{});
          break;
        case GroupedAmaxMode::kPerRow:
          launch(std::integral_constant<GroupedAmaxMode, GroupedAmaxMode::kPerRow>{});
          break;
      }
    });
  })
  NVTE_CHECK_CUDA(cudaGetLastError());
#else
  NVTE_ERROR("CUDA 12.8 or higher is needed for FP4 calculation!");
#endif  // FP4_TYPE_SUPPORTED
}

}  // namespace nvfp4
}  // namespace dispatch
}  // namespace transformer_engine

#endif  // TRANSFORMER_ENGINE_GROUP_DEQUANTIZE_NVFP4_CUH_
