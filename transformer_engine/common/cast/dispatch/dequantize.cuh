/*************************************************************************
 * Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * See LICENSE for license information.
 ************************************************************************/

/*! \file dequantize.cuh
 *  \brief Dequantize dispatcher.
 */

#ifndef TRANSFORMER_ENGINE_DISPATCH_DEQUANTIZE_CUH_
#define TRANSFORMER_ENGINE_DISPATCH_DEQUANTIZE_CUH_

#include <transformer_engine/transformer_engine.h>

#include "../../common.h"
#include "../../util/workspace.h"
#include "../core/grouped_tma_workspace.h"
#include "../fp8/dequantize_fp8.cuh"
#include "../fp8_blockwise/group_dequantize_fp8_blockwise.cuh"
#include "../mxfp4/dequantize_mxfp4.cuh"
#include "../mxfp8/dequantize_mxfp8.cuh"
#include "../mxfp8/dequantize_mxfp8_cutedsl.cuh"
#include "../mxfp8/group_dequantize_mxfp8.cuh"
#include "../nvfp4/dequantize_nvfp4.cuh"
#include "../nvfp4/group_dequantize_nvfp4.cuh"

namespace transformer_engine {
namespace dispatch {

inline void dequantize_helper(const Tensor &input, Tensor *output, cudaStream_t stream) {
  CheckInputTensor(input, "cast_input");
  CheckOutputTensor(*output, "cast_output");

  if (input.numel() == 0) {
    return;
  }

  switch (input.scaling_mode) {
    case NVTE_DELAYED_TENSOR_SCALING: {
      NVTE_CHECK(is_fp8_dtype(input.dtype()), "Input must have FP8 type.");
      NVTE_CHECK(!is_fp8_dtype(output->dtype()), "Output must be in higher precision.");
      NVTE_CHECK(output->shape() == input.shape(), "Input and output shapes need to match.");
      fp8::dequantize(input, output, stream);
      break;
    }
    case NVTE_MXFP4_1D_SCALING: {
      mxfp4::dequantize(input, output, stream);
      break;
    }
    case NVTE_MXFP8_1D_SCALING: {
      if (is_supported_by_CC_100()) {
        const bool dequantized_with_cutedsl =
            cutedsl_backend::mxfp8_dequantize_cutedsl(input, output, stream);
        if (!dequantized_with_cutedsl) {
          mxfp8::dequantize(input, output, stream);
        }
      } else {
        NVTE_ERROR("MXFP8 Dequantization is NOT supported by architectures < 10.0");
      }
      break;
    }
    case NVTE_NVFP4_1D_SCALING: {
      nvfp4::dequantize(input, output, stream);
      break;
    }
    default:
      NVTE_ERROR("Not implemented scaling mode: " + to_string(input.scaling_mode) + ".");
  }
}

inline void group_dequantize_helper(const GroupedTensor &input, GroupedTensor *output,
                                    cudaStream_t stream, NVTETensor workspace = nullptr) {
  CheckInputGroupedTensor(input, "group_dequantize_input");
  CheckOutputGroupedTensor(*output, "group_dequantize_output");

  switch (input.scaling_mode) {
    case NVTE_MXFP8_1D_SCALING: {
      if (is_supported_by_CC_100()) {
        const size_t bytes = common::grouped_tma_workspace_bytes(input);
        query_workspace_or_launch_kernel(
            convertNVTETensor(workspace), bytes,
            bytes == 0 ? 1 : common::kGroupedTmaWorkspaceAlignment,
            [&](Tensor *scratch) { mxfp8::group_dequantize(&input, output, stream, scratch); });
      } else {
        NVTE_ERROR("MXFP8 Grouped Dequantization is NOT supported by architectures < 10.0");
      }
      break;
    }
    case NVTE_BLOCK_SCALING_1D:
    case NVTE_BLOCK_SCALING_2D: {
      query_workspace_or_launch_kernel(convertNVTETensor(workspace), 0, 1, [&](Tensor *) {
        fp8_blockwise::group_dequantize(&input, output, stream);
      });
      break;
    }
    case NVTE_NVFP4_1D_SCALING: {
      query_workspace_or_launch_kernel(convertNVTETensor(workspace), 0, 1, [&](Tensor *) {
        nvfp4::group_dequantize(&input, output, stream);
      });
      break;
    }
    default:
      NVTE_ERROR("Grouped dequantize not implemented for scaling mode: " +
                 to_string(input.scaling_mode) + ".");
  }
}

}  // namespace dispatch
}  // namespace transformer_engine

#endif  // TRANSFORMER_ENGINE_DISPATCH_DEQUANTIZE_CUH_
