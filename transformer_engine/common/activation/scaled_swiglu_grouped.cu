/*************************************************************************
 * Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * See LICENSE for license information.
 ************************************************************************/

#include <transformer_engine/activation.h>

#include "../util/math.h"
#include "./activation_template.h"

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
