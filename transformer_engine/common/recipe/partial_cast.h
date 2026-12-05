/*************************************************************************
 * Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * See LICENSE for license information.
 ************************************************************************/

#ifndef TRANSFORMER_ENGINE_RECIPE_PARTIAL_CAST_H_
#define TRANSFORMER_ENGINE_RECIPE_PARTIAL_CAST_H_

#include "common/common.h"

namespace transformer_engine {
namespace fp8_block_scaling_recipe {
void partial_cast(const Tensor &inp, Tensor &out, size_t h, size_t w, size_t start_offset,
                  cudaStream_t stream);
}  // namespace fp8_block_scaling_recipe
namespace mxfp8_scaling_recipe {
void partial_cast(const Tensor &inp, Tensor &out, size_t h, size_t w, size_t start_offset,
                  cudaStream_t stream);
}  // namespace mxfp8_scaling_recipe
namespace nvfp4_recipe {
void partial_cast(const Tensor &inp, Tensor &out, size_t h, size_t w, size_t start_offset,
                  cudaStream_t stream);
namespace multi_tensor {
void partial_cast(const Tensor *const *inp, Tensor *const *out, const size_t *h, const size_t *w,
                  const size_t *start_offset, size_t num_tensors, DType cast_dtype,
                  cudaStream_t stream);
}  // namespace multi_tensor
}  // namespace nvfp4_recipe
}  // namespace transformer_engine

#endif  // TRANSFORMER_ENGINE_RECIPE_PARTIAL_CAST_H_
