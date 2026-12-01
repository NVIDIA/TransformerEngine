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
  // Scaled SwiGLU recompute: (silu(act) * gate) * prob -> columnwise MXFP8.
  // The kernel halves prob, so the activation is the doubled approximate SiLU.
  Empty e = {};
  dispatch::group_scaled_swiglu_fwd_helper<Empty, silu_approx_x2<fp32, fp32>>(input, prob, output,
                                                                              e, nullptr, stream);
}

void nvte_group_scaled_swiglu_v2(const NVTEGroupedTensor input, const NVTETensor prob,
                                NVTEGroupedTensor output, const NVTEQuantizationConfig config,
                                cudaStream_t stream) {
  NVTE_API_CALL(nvte_group_scaled_swiglu_v2);
  using namespace transformer_engine;
  if (nvte_grouped_tensor_scaling_mode(output) == NVTE_BLOCK_SCALING_1D) {
    const auto* input_tensor = transformer_engine::convertNVTEGroupedTensorCheck(input);
    const auto* prob_tensor = transformer_engine::convertNVTETensorCheck(prob);
    auto* output_tensor = transformer_engine::convertNVTEGroupedTensorCheck(output);
    QuantizationConfig quant_config;
    if (config != nullptr) {
      quant_config = *reinterpret_cast<const QuantizationConfig*>(config);
    }
    NVTE_CHECK(quant_config.noop_tensor == nullptr,
               "Hopper grouped blockwise SwiGLU does not support a noop tensor.");
    dispatch::fp8_blockwise::group_scaled_swiglu_blockwise_1d(
        input_tensor, prob_tensor, output_tensor, quant_config.amax_epsilon,
        quant_config.force_pow_2_scales, stream);
    return;
  }
  Empty e = {};
  dispatch::group_scaled_swiglu_fwd_helper<Empty, silu_approx_x2<fp32, fp32>>(
      input, prob, output, e, config, stream);
}
