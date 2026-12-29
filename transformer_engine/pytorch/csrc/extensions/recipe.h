/*************************************************************************
 * Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * See LICENSE for license information.
 ************************************************************************/

#ifndef TRANSFORMER_ENGINE_PYTORCH_CSRC_EXTENSIONS_RECIPE_H_
#define TRANSFORMER_ENGINE_PYTORCH_CSRC_EXTENSIONS_RECIPE_H_

#include <transformer_engine/transformer_engine.h>

#include <string>
#include <vector>

#include "../torch_stable.h"

namespace transformer_engine::pytorch {

void compute_amax(const torch_stable::Tensor &tensor, torch_stable::Tensor &amax);

void fused_amax_and_scale_update_after_reduction(const torch_stable::Tensor &amax_reduction_buffer,
                                                 std::vector<torch_stable::Tensor> amax_histories,
                                                 std::vector<torch_stable::Tensor> scales,
                                                 const std::string &amax_compute_algo,
                                                 DType fp8_dtype, float margin);

}  // namespace transformer_engine::pytorch

#endif  // TRANSFORMER_ENGINE_PYTORCH_CSRC_EXTENSIONS_RECIPE_H_
