/*************************************************************************
 * Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * See LICENSE for license information.
 ************************************************************************/

#include <transformer_engine/activation.h>

#include "../util/math.h"
#include "./activation_template.h"
#include "./scaled_swiglu_grouped.h"

void nvte_group_scaled_swiglu(const NVTEGroupedTensor input, const NVTETensor prob,
                              NVTEGroupedTensor output, cudaStream_t stream) {
  NVTE_API_CALL(nvte_group_scaled_swiglu);
  using namespace transformer_engine;
  if (nvte_grouped_tensor_scaling_mode(output) == NVTE_BLOCK_SCALING_1D) {
    dispatch::fp8_blockwise::group_scaled_swiglu_blockwise_1d(
        convertNVTEGroupedTensorCheck(input), convertNVTETensorCheck(prob),
        convertNVTEGroupedTensorCheck(output), /*epsilon=*/0.0f, /*pow_2_scales=*/true, stream);
    return;
  }

  // MXFP8 halves prob in the kernel, so use the doubled approximate SiLU.
  Empty e = {};
  dispatch::group_scaled_swiglu_fwd_helper<Empty, silu_approx_x2<fp32, fp32>>(input, prob, output,
                                                                              e, nullptr, stream);
}

namespace transformer_engine::detail {
namespace {

// Each thread reduces one token's partials across hidden tiles.
__global__ void grouped_swiglu_scale_grad_finalize(const float* __restrict__ partials,
                                                   float* __restrict__ scale_grad, size_t rows,
                                                   size_t hidden_tiles) {
  const size_t row = blockIdx.x * blockDim.x + threadIdx.x;
  if (row < rows) {
    float sum = 0.0f;
    for (size_t tile = 0; tile < hidden_tiles; ++tile) {
      sum += partials[tile * rows + row];
    }
    scale_grad[row] = sum;
  }
}

}  // namespace

void launch_group_scaled_dswiglu_blockwise(const NVTETensor grad, const NVTEGroupedTensor input,
                                           const NVTETensor prob, NVTEGroupedTensor output,
                                           float epsilon, bool pow_2_scales, cudaStream_t stream,
                                           float* scale_grad_partials, float* scale_grad) {
  NVTE_API_CALL(launch_group_scaled_dswiglu_blockwise);
  NVTE_CHECK(nvte_grouped_tensor_scaling_mode(output) == NVTE_BLOCK_SCALING_1D,
             "Grouped scaled SwiGLU backward requires FP8 1D block scaling.");
  const auto* grad_tensor = convertNVTETensorCheck(grad);
  NVTE_CHECK(grad_tensor != nullptr, "Grouped scaled SwiGLU backward requires dY.");
  NVTE_CHECK(scale_grad != nullptr,
             "Grouped SwiGLU backward requires routing-weight gradient output.");
  dispatch::fp8_blockwise::group_scaled_swiglu_blockwise_1d(
      convertNVTEGroupedTensorCheck(input), convertNVTETensorCheck(prob),
      convertNVTEGroupedTensorCheck(output), epsilon, pow_2_scales, stream, grad_tensor,
      scale_grad_partials);

  const size_t rows = grad_tensor->data.shape[0];
  const size_t hidden_size = grad_tensor->data.shape[1];
  if (rows == 0 || hidden_size == 0) return;
  const size_t hidden_tiles = hidden_size / dispatch::fp8_blockwise::kTileDim;
  constexpr size_t kFinalizeThreads = 256;
  grouped_swiglu_scale_grad_finalize<<<DIVUP(rows, kFinalizeThreads), kFinalizeThreads, 0,
                                       stream>>>(scale_grad_partials, scale_grad, rows,
                                                 hidden_tiles);
  NVTE_CHECK_CUDA(cudaGetLastError());
}

}  // namespace transformer_engine::detail
