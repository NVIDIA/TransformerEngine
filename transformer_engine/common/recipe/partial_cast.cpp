/*************************************************************************
 * Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * See LICENSE for license information.
 ************************************************************************/

#include "partial_cast.h"

#include <transformer_engine/recipe.h>

#include <vector>

namespace {
using namespace transformer_engine;

void check_partial_cast(const Tensor &input, const Tensor &output, const Tensor &full,
                        size_t start_offset) {
  const auto &shape = full.data.shape;
  NVTE_CHECK(shape.size() == 2, "Full output shape must be a matrix");
  const size_t h = shape[0], w = shape[1];
  NVTE_CHECK(h > 0 && w > 0, "Invalid logical matrix dimensions");
  NVTE_CHECK(start_offset <= h * w && input.numel() <= h * w - start_offset,
             "Input shard exceeds the logical matrix");
  NVTE_CHECK(is_high_precision_dtype(input.dtype()),
             "Partial cast requires float32, bfloat16, or float16 input");
  NVTE_CHECK(output.data.numel() == input.numel(),
             "Input and rowwise output must have the same logical size");
  NVTE_CHECK(!full.with_gemm_swizzled_scales, "Partial cast requires unswizzled scales");
  NVTE_CHECK(input.numel() == 0 || (input.data.dptr != nullptr && output.data.dptr != nullptr),
             "Partial cast requires input and output data buffers");
  NVTE_CHECK(full.scaling_mode == NVTE_BLOCK_SCALING_2D ||
                 full.scaling_mode == NVTE_MXFP8_1D_SCALING ||
                 full.scaling_mode == NVTE_NVFP4_1D_SCALING,
             "Unsupported scaling mode for partial cast: ", to_string(full.scaling_mode));
  // NVFP4 kernels write two adjacent elements as one byte, which must not span two rows.
  NVTE_CHECK(full.scaling_mode != NVTE_NVFP4_1D_SCALING || w % 2 == 0,
             "NVFP4 partial cast requires an even number of columns, got ", w, ".");
}

void dispatch_partial_cast(const Tensor &input, const Tensor &output, const Tensor &full,
                           size_t start_offset, cudaStream_t stream) {
  const size_t h = full.data.shape[0], w = full.data.shape[1];
  switch (full.scaling_mode) {
    case NVTE_BLOCK_SCALING_2D:
      fp8_block_scaling_recipe::partial_cast(input, output, full, h, w, start_offset, stream);
      break;
    case NVTE_MXFP8_1D_SCALING:
      mxfp8_scaling_recipe::partial_cast(input, output, full, h, w, start_offset, stream);
      break;
    case NVTE_NVFP4_1D_SCALING:
      nvfp4_recipe::partial_cast(input, output, full, h, w, start_offset, stream);
      break;
    default:
      NVTE_ERROR("Unsupported scaling mode for partial cast: ", to_string(full.scaling_mode));
  }
}

}  // namespace

void nvte_partial_cast(const NVTETensor inp_shard, NVTETensor out_shard, const NVTETensor out_full,
                       size_t start_offset, cudaStream_t stream) {
  NVTE_API_CALL(nvte_partial_cast);
  using namespace transformer_engine;
  const auto &input = *convertNVTETensorCheck(inp_shard);
  const auto &output = *convertNVTETensorCheck(out_shard);
  const auto &full = *convertNVTETensorCheck(out_full);
  check_partial_cast(input, output, full, start_offset);
  if (input.numel() == 0) return;
  dispatch_partial_cast(input, output, full, start_offset, stream);
}

void nvte_multi_tensor_partial_cast(const NVTETensor *inp_shards, NVTETensor *out_shards,
                                    const NVTETensor *out_full, const size_t *start_offset,
                                    size_t num_tensors, NVTEDType cast_dtype, cudaStream_t stream) {
  NVTE_API_CALL(nvte_multi_tensor_partial_cast);
  using namespace transformer_engine;
  if (num_tensors == 0) return;
  NVTE_CHECK(inp_shards != nullptr && out_shards != nullptr && out_full != nullptr &&
                 start_offset != nullptr,
             "Partial cast requires tensor and shard metadata arrays");
  const auto dtype = static_cast<DType>(cast_dtype);
  NVTE_CHECK(dtype == DType::kNumTypes || is_high_precision_dtype(dtype),
             "Partial cast requires a high-precision intermediate dtype");
  std::vector<const Tensor *> inputs(num_tensors);
  std::vector<const Tensor *> outputs(num_tensors);
  std::vector<const Tensor *> full(num_tensors);
  for (size_t i = 0; i < num_tensors; ++i) {
    inputs[i] = convertNVTETensorCheck(inp_shards[i]);
    outputs[i] = convertNVTETensorCheck(out_shards[i]);
    full[i] = convertNVTETensorCheck(out_full[i]);
    check_partial_cast(*inputs[i], *outputs[i], *full[i], start_offset[i]);
    NVTE_CHECK(full[i]->scaling_mode == NVTE_NVFP4_1D_SCALING || dtype == DType::kNumTypes ||
                   dtype == inputs[i]->dtype(),
               "Intermediate dtype conversion is only supported for NVFP4 partial cast");
  }
  for (size_t begin = 0; begin < num_tensors;) {
    if (inputs[begin]->numel() == 0) {
      ++begin;
      continue;
    }
    if (full[begin]->scaling_mode != NVTE_NVFP4_1D_SCALING) {
      dispatch_partial_cast(*inputs[begin], *outputs[begin], *full[begin], start_offset[begin],
                            stream);
      ++begin;
      continue;
    }
    size_t end = begin + 1;
    while (end < num_tensors && inputs[end]->numel() != 0 &&
           full[end]->scaling_mode == NVTE_NVFP4_1D_SCALING &&
           inputs[end]->dtype() == inputs[begin]->dtype() &&
           full[end]->scale_inv.dtype == full[begin]->scale_inv.dtype) {
      ++end;
    }
    nvfp4_recipe::multi_tensor::partial_cast(
        inputs.data() + begin, outputs.data() + begin, full.data() + begin, start_offset + begin,
        end - begin, dtype == DType::kNumTypes ? inputs[begin]->dtype() : dtype, stream);
    begin = end;
  }
}
