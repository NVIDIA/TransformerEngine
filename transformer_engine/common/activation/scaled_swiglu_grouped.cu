/*************************************************************************
 * Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * See LICENSE for license information.
 ************************************************************************/

#include "../util/math.h"
#include "./activation_template.h"
#include "./scaled_activation.h"

namespace {

bool is_unquantized(const NVTEGroupedTensor tensor) {
  using namespace transformer_engine;
  const GroupedTensor *t = convertNVTEGroupedTensorCheck(tensor);
  return t->scaling_mode == NVTE_DELAYED_TENSOR_SCALING && !is_fp8_dtype(t->dtype());
}

}  // namespace

void nvte_group_scaled_swiglu(const NVTEGroupedTensor input, const NVTETensor prob,
                              NVTEGroupedTensor output, cudaStream_t stream) {
  NVTE_API_CALL(nvte_group_scaled_swiglu);
  using namespace transformer_engine;
  Empty e = {};
  if (is_unquantized(output)) {
    launch_group_scaled_gated_forward<Empty, silu<fp32, fp32>>(input, prob, output, e, stream,
                                                               "nvte_group_scaled_swiglu");
    return;
  }
  // Scaled SwiGLU recompute: (silu(act) * gate) * prob -> columnwise MXFP8.
  // The kernel halves prob, so the activation is the doubled approximate SiLU.
  dispatch::group_scaled_swiglu_fwd_helper<Empty, silu_approx_x2<fp32, fp32>>(input, prob, output,
                                                                              e, nullptr, stream);
}

void nvte_group_scaled_dswiglu(const NVTEGroupedTensor grad, const NVTEGroupedTensor input,
                               const NVTETensor prob, NVTEGroupedTensor grad_input,
                               NVTETensor grad_prob, cudaStream_t stream) {
  NVTE_API_CALL(nvte_group_scaled_dswiglu);
  using namespace transformer_engine;
  Empty e = {};
  launch_group_scaled_gated_backward<Empty, silu<fp32, fp32>, dsilu<fp32, fp32>>(
      grad, input, prob, grad_input, grad_prob, e, stream, "nvte_group_scaled_dswiglu");
}
