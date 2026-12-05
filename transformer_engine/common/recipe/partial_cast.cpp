/*************************************************************************
 * Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * See LICENSE for license information.
 ************************************************************************/

#include "partial_cast.h"

#include <transformer_engine/recipe.h>

#include <limits>
#include <vector>

namespace {
using namespace transformer_engine;

void check_partial_cast(const Tensor &input, const Tensor &output, size_t h, size_t w,
                        size_t start_offset) {
  NVTE_CHECK(h > 0 && w > 0 && h <= std::numeric_limits<size_t>::max() / w,
             "Invalid logical matrix dimensions");
  NVTE_CHECK(start_offset <= h * w && input.numel() <= h * w - start_offset,
             "Input shard exceeds the logical matrix");
  NVTE_CHECK(is_high_precision_dtype(input.dtype()),
             "Partial cast requires float32, bfloat16, or float16 input");
  NVTE_CHECK(output.numel() == input.numel(),
             "Input and rowwise output must have the same logical size");
  NVTE_CHECK(!output.with_gemm_swizzled_scales, "Partial cast requires unswizzled scales");
  NVTE_CHECK(input.numel() == 0 || (input.data.dptr != nullptr && output.data.dptr != nullptr),
             "Partial cast requires input and output data buffers");
  NVTE_CHECK(output.scaling_mode == NVTE_BLOCK_SCALING_2D ||
                 output.scaling_mode == NVTE_MXFP8_1D_SCALING ||
                 output.scaling_mode == NVTE_NVFP4_1D_SCALING,
             "Unsupported scaling mode for partial cast: ", to_string(output.scaling_mode));
}
}  // namespace

void nvte_partial_cast(const NVTETensor inp, NVTETensor out, size_t h, size_t w,
                       size_t start_offset, cudaStream_t stream) {
  NVTE_API_CALL(nvte_partial_cast);
  using namespace transformer_engine;
  const auto &input = *convertNVTETensorCheck(inp);
  auto &output = *convertNVTETensorCheck(out);
  check_partial_cast(input, output, h, w, start_offset);
  if (input.numel() == 0) return;

  switch (output.scaling_mode) {
    case NVTE_BLOCK_SCALING_2D:
      fp8_block_scaling_recipe::partial_cast(input, output, h, w, start_offset, stream);
      break;
    case NVTE_MXFP8_1D_SCALING:
      mxfp8_scaling_recipe::partial_cast(input, output, h, w, start_offset, stream);
      break;
    case NVTE_NVFP4_1D_SCALING:
      nvfp4_recipe::partial_cast(input, output, h, w, start_offset, stream);
      break;
    default:
      NVTE_ERROR("Unsupported scaling mode for partial cast: ", to_string(output.scaling_mode));
  }
}

void nvte_multi_tensor_partial_cast(const NVTETensor *inp, NVTETensor *out, const size_t *h,
                                    const size_t *w, const size_t *start_offset, size_t num_tensors,
                                    NVTEDType cast_dtype, cudaStream_t stream) {
  NVTE_API_CALL(nvte_multi_tensor_partial_cast);
  using namespace transformer_engine;
  if (num_tensors == 0) return;
  NVTE_CHECK(
      inp != nullptr && out != nullptr && h != nullptr && w != nullptr && start_offset != nullptr,
      "Partial cast requires tensor and shard metadata arrays");
  const auto dtype = static_cast<DType>(cast_dtype);
  NVTE_CHECK(dtype == DType::kNumTypes || is_high_precision_dtype(dtype),
             "Partial cast requires a high-precision intermediate dtype");
  std::vector<const Tensor *> inputs(num_tensors);
  std::vector<Tensor *> outputs(num_tensors);
  for (size_t i = 0; i < num_tensors; ++i) {
    inputs[i] = convertNVTETensorCheck(inp[i]);
    outputs[i] = convertNVTETensorCheck(out[i]);
    check_partial_cast(*inputs[i], *outputs[i], h[i], w[i], start_offset[i]);
    NVTE_CHECK(outputs[i]->scaling_mode == NVTE_NVFP4_1D_SCALING || dtype == DType::kNumTypes ||
                   dtype == inputs[i]->dtype(),
               "Intermediate dtype conversion is only supported for NVFP4 partial cast");
  }
  for (size_t begin = 0; begin < num_tensors;) {
    if (inputs[begin]->numel() == 0) {
      ++begin;
      continue;
    }
    if (outputs[begin]->scaling_mode != NVTE_NVFP4_1D_SCALING) {
      nvte_partial_cast(inp[begin], out[begin], h[begin], w[begin], start_offset[begin], stream);
      ++begin;
      continue;
    }
    size_t end = begin + 1;
    while (end < num_tensors && inputs[end]->numel() != 0 &&
           outputs[end]->scaling_mode == NVTE_NVFP4_1D_SCALING &&
           inputs[end]->dtype() == inputs[begin]->dtype() &&
           outputs[end]->scale_inv.dtype == outputs[begin]->scale_inv.dtype) {
      ++end;
    }
    nvfp4_recipe::multi_tensor::partial_cast(
        inputs.data() + begin, outputs.data() + begin, h + begin, w + begin, start_offset + begin,
        end - begin, dtype == DType::kNumTypes ? inputs[begin]->dtype() : dtype, stream);
    begin = end;
  }
}
