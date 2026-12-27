/*************************************************************************
 * Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * See LICENSE for license information.
 ************************************************************************/

#ifndef TRANSFORMER_ENGINE_COMMON_ACTIVATION_SCALED_SWIGLU_GROUPED_H_
#define TRANSFORMER_ENGINE_COMMON_ACTIVATION_SCALED_SWIGLU_GROUPED_H_

#include <transformer_engine/transformer_engine.h>

namespace transformer_engine::detail {

// Internal entry point for the PyTorch grouped blockwise SwiGLU backward.
void launch_group_scaled_dswiglu_blockwise(const NVTETensor grad, const NVTEGroupedTensor input,
                                           const NVTETensor prob, NVTEGroupedTensor output,
                                           float epsilon, bool pow_2_scales, cudaStream_t stream,
                                           float* scale_grad_partials, float* scale_grad);

}  // namespace transformer_engine::detail

#endif  // TRANSFORMER_ENGINE_COMMON_ACTIVATION_SCALED_SWIGLU_GROUPED_H_
