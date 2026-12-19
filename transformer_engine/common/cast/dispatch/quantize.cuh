/*************************************************************************
 * Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * See LICENSE for license information.
 ************************************************************************/

/*! \file quantize.cuh
 *  \brief Quantize dispatcher.
 */

#ifndef TRANSFORMER_ENGINE_DISPATCH_QUANTIZE_CUH_
#define TRANSFORMER_ENGINE_DISPATCH_QUANTIZE_CUH_

#include <transformer_engine/fused_attn.h>
#include <transformer_engine/transformer_engine.h>

#include <optional>
#include <string>

#include "../../common.h"
#include "../../transpose/cast_transpose.h"
#include "../../util/cuda_runtime.h"
#include "../../util/vectorized_pointwise.h"
#include "../../util/workspace.h"
#include "../core/common.cuh"
#include "../core/grouped_tma_workspace.h"
#include "../fp8/group_quantize_fp8.cuh"
#include "../fp8/quantize_fp8.cuh"
#include "../fp8_blockwise/group_quantize_fp8_blockwise.cuh"
#include "../mxfp4/quantize_mxfp4.cuh"
#include "../mxfp8/group_quantize_mxfp8.cuh"
#include "../mxfp8/group_quantize_mxfp8_cutedsl.cuh"
#include "../mxfp8/group_scaled_swiglu_mxfp8.cuh"
#include "../mxfp8/quantize_mxfp8.cuh"
#include "../mxfp8/quantize_mxfp8_cutedsl.cuh"
#include "../nvfp4/group_quantize_transpose_nvfp4.cuh"
#include "../nvfp4/quantize_4over6_nvfp4.cuh"
#include "../nvfp4/quantize_transpose_nvfp4.cuh"
#include "../nvfp4/quantize_transpose_nvfp4_cutedsl.cuh"

namespace transformer_engine {
namespace dispatch {

// The activation table to read for OP, if any. Tables apply to BF16 inputs of the activations
// that have one, when NVTE_ACTIVATION_TABLE=1. The first call per device builds the table.
template <typename ParamOP, float (*OP)(float, const ParamOP &)>
activation_table::TableRef activation_lut_for(const DType input_dtype) {
  if constexpr (activation_table::kHasTable<ParamOP, OP>) {
    if (input_dtype == DType::kBFloat16 && activation_table::tables_enabled()) {
      return activation_table::device_table(activation_table::kKindOf<ParamOP, OP>);
    }
  }
  return {};
}

// Fill the RNG state tensor from the Philox state, if one is given, for a stochastic rounding
// kernel that reads it.
inline void unpack_philox_state(const QuantizationConfig &quant_config, cudaStream_t stream) {
  if (!quant_config.stochastic_rounding || !quant_config.philox_state.has_value()) {
    return;
  }
  NVTE_CHECK(quant_config.rng_state != nullptr,
             "A Philox state needs an RNG state tensor to be unpacked into.");
  const Tensor &rng_state = *convertNVTETensorCheck(quant_config.rng_state);
  NVTE_CHECK(rng_state.dtype() == DType::kInt64 && rng_state.data.shape == Shape{2},
             "RNG state should contain 2 64-bit values.");
  const NVTEPhiloxState &philox_state = *quant_config.philox_state;
  nvte_extract_seed_and_offset(static_cast<int64_t *>(rng_state.data.dptr), philox_state.captured,
                               philox_state.seed_ptr, philox_state.seed_val,
                               philox_state.offset_ptr, philox_state.offset_val,
                               philox_state.offset_intragraph, stream);
}

template <bool IS_ACT, typename ParamOP, float (*OP)(float, const ParamOP &)>
void quantize_fwd_helper(const NVTETensor input, NVTETensor output,
                         const NVTEQuantizationConfig quant_config, cudaStream_t stream) {
  using namespace detail;

  const Tensor *input_tensor = convertNVTETensorCheck(input);
  Tensor *output_tensor = convertNVTETensorCheck(output);

  // Quantization config
  QuantizationConfig quant_config_cpp;
  if (quant_config != nullptr) {
    quant_config_cpp = *reinterpret_cast<QuantizationConfig *>(quant_config);
  }

  // Noop flag
  Tensor dummy_tensor;
  Tensor *noop_tensor = &dummy_tensor;
  if (quant_config_cpp.noop_tensor != nullptr) {
    noop_tensor = convertNVTETensorCheck(quant_config_cpp.noop_tensor);
  }

  // Check for unsupported options
  if (quant_config_cpp.stochastic_rounding) {
    NVTE_CHECK(output_tensor->scaling_mode == NVTE_NVFP4_1D_SCALING,
               "Stochastic rounding is only supported for NVFP4 quantization.");
  }

  NVTE_CHECK(output_tensor->has_data() || output_tensor->has_columnwise_data(),
             "Either rowwise or columnwise output data need to be allocated.");

  // Dispatch to quantization kernel depending on data format
  switch (output_tensor->scaling_mode) {
    case NVTE_DELAYED_TENSOR_SCALING: {
      const Tensor *dummy_input_tensor = nullptr;
      Tensor *dummy_dbias_tensor = nullptr;
      Tensor *dummy_workspace_tensor = nullptr;
      if (output_tensor->has_columnwise_data()) {
        NVTE_CHECK(output_tensor->has_data(),
                   "Quantizing in only the columnwise direction not supported yet!");
        if constexpr (!IS_ACT) {
          cast_transpose(*input_tensor, *noop_tensor, output_tensor, stream);
        } else {
          cast_transpose_fused</*IS_DBIAS=*/false, /*IS_DACT=*/false, IS_ACT, float, ParamOP, OP>(
              *input_tensor, dummy_input_tensor, output_tensor, dummy_dbias_tensor,
              dummy_workspace_tensor, stream);
        }
      } else if (output_tensor->has_data()) {
        fp8::quantize</*IS_DBIAS=*/false, /*IS_DACT=*/false, IS_ACT, ParamOP, OP>(
            *input_tensor, dummy_input_tensor, noop_tensor, output_tensor, dummy_dbias_tensor,
            dummy_workspace_tensor, stream);
      }
      break;
    }
    case NVTE_MXFP4_1D_SCALING: {
      NVTE_CHECK(!IS_ACT, "Fused activation is not supported for MXFP4 quantization.");
      NVTE_CHECK(!quant_config_cpp.mxfp8_2d_quantization,
                 "2D quantization is not supported for MXFP4.");
      mxfp4::quantize(*input_tensor, noop_tensor, output_tensor, stream);
      break;
    }
    case NVTE_MXFP8_1D_SCALING: {
      const Tensor *dummy_input_tensor = nullptr;
      Tensor *dummy_dbias_tensor = nullptr;
      Tensor *dummy_workspace_tensor = nullptr;
      const activation_table::TableRef activation_lut =
          IS_ACT ? activation_lut_for<ParamOP, OP>(input_tensor->dtype())
                 : activation_table::TableRef{};
      const bool quantized_with_cutedsl =
          cutedsl_backend::mxfp8_quantize_cutedsl</*IS_DBIAS=*/false, /*IS_DACT=*/false, IS_ACT,
                                                  ParamOP, OP>(
              input_tensor, dummy_input_tensor, noop_tensor, output_tensor, dummy_dbias_tensor,
              dummy_workspace_tensor, quant_config_cpp.mxfp8_2d_quantization, activation_lut,
              stream);
      if (!quantized_with_cutedsl) {
        mxfp8::quantize</*IS_DBIAS=*/false, /*IS_DACT=*/false, IS_ACT, ParamOP, OP>(
            *input_tensor, dummy_input_tensor, noop_tensor, output_tensor, dummy_dbias_tensor,
            dummy_workspace_tensor, quant_config_cpp.mxfp8_2d_quantization, activation_lut, stream);
      }
      break;
    }
    case NVTE_NVFP4_1D_SCALING: {
      NVTE_CHECK(!IS_ACT, "IS_ACT is not supported by FWD NVTE_NVFP4_1D_SCALING");

      // Check tensors
      CheckNoopTensor(*noop_tensor, "cast_noop");
      CheckInputTensor(*input_tensor, "input");
      CheckOutputTensor(*output_tensor, "output", false);

      // Choose kernel
      const auto [rows, cols] = input_tensor->flat_2d_dims();
      auto dtype = input_tensor->dtype();
      const bool row_scaled_nvfp4 = output_tensor->row_scaled_nvfp4;
      const bool nvfp4_use_4over6 = quant_config_cpp.nvfp4_4over6_mode != kNVTENVFP44Over6Disabled;
      const DType scale_dtype = output_tensor->scale_inv.has_data()
                                    ? output_tensor->scale_inv.dtype
                                    : output_tensor->columnwise_scale_inv.dtype;
      NVTE_CHECK(nvfp4_use_4over6 || static_cast<float>(output_tensor->get_nvfp4_scale_max()) ==
                                         typeToMax(scale_dtype),
                 "NVFP4 quantization with non-default scale max is only supported with 4over6.");
      NVTE_CHECK(!nvfp4_use_4over6 || !quant_config_cpp.stochastic_rounding,
                 "NVFP4 4over6 quantization does not support stochastic rounding.");
      if (row_scaled_nvfp4) {
        NVTE_CHECK(!quant_config_cpp.nvfp4_2d_quantization,
                   "Row-scaled NVFP4 quantization does not support 2D quantization.");
        NVTE_CHECK(!output_tensor->has_data() || output_tensor->amax.dptr != nullptr,
                   "Row-scaled NVFP4 does not support disabling second-level scaling.");
        NVTE_CHECK(
            !output_tensor->has_columnwise_data() || output_tensor->columnwise_amax.dptr != nullptr,
            "Row-scaled NVFP4 does not support disabling second-level scaling.");
        NVTE_CHECK(
            !(nvfp4_use_4over6 && output_tensor->has_columnwise_data()),
            "Row-scaled NVFP4 transpose quantization is not supported with 4over6 mode. The 4over6 "
            "kernel does not consume the per-row/per-column amaxes, so the columnwise output would "
            "be incorrect.");
        NVTE_CHECK(
            !output_tensor->has_columnwise_data() ||
                (dtype == DType::kBFloat16 && rows % 32 == 0 && cols % 32 == 0),
            "Row-scaled NVFP4 transpose quantization requires BF16 input and dimensions that are "
            "multiples of 32.");
        nvfp4::row_scaled::compute_amaxes(*input_tensor, noop_tensor, output_tensor, stream);
      }
      // Columnwise-only is supported on the optimized path only for 2D scaling and row-scaled 1D;
      // rowwise-only and both-directions keep their existing routing. Other columnwise-only 1D
      // and non-bf16 fall back to quantize_transpose_vector_blockwise_fp4.
      bool use_optimized_kernel = (dtype == DType::kBFloat16) && (rows % 32 == 0) &&
                                  (cols % 32 == 0) &&
                                  (output_tensor->has_data() ||
                                   (output_tensor->has_columnwise_data() &&
                                    (quant_config_cpp.nvfp4_2d_quantization || row_scaled_nvfp4)));

      // The tuned 1D kernel writes compact scales only, so a 1D output with GEMM-swizzled scales
      // that the CuTeDSL backend declines takes the vector-blockwise kernel, which writes them.
      bool use_vector_blockwise_kernel = !nvfp4_use_4over6 && !use_optimized_kernel;

      // Launch NVFP4 quantize kernel
      if (nvfp4_use_4over6) {
        if (quant_config_cpp.nvfp4_2d_quantization) {
          nvfp4::quantize_4over6</*use_2d_quantization=*/true>(
              *input_tensor, noop_tensor, output_tensor, &quant_config_cpp, stream);
        } else {
          nvfp4::quantize_4over6</*use_2d_quantization=*/false>(
              *input_tensor, noop_tensor, output_tensor, &quant_config_cpp, stream);
        }
      } else if (use_optimized_kernel) {
        if (quant_config_cpp.nvfp4_2d_quantization) {
          const bool quantized_with_cutedsl =
              cutedsl_backend::nvfp4_quantize_transpose_cutedsl</*use_2d_quantization=*/true>(
                  *input_tensor, noop_tensor, output_tensor, &quant_config_cpp, stream);
          if (!quantized_with_cutedsl) {
            unpack_philox_state(quant_config_cpp, stream);
            nvfp4::quantize_transpose</*use_2d_quantization=*/true>(
                *input_tensor, noop_tensor, output_tensor, &quant_config_cpp, stream);
          }
        } else {
          const bool quantized_with_cutedsl =
              cutedsl_backend::nvfp4_quantize_transpose_cutedsl</*use_2d_quantization=*/false>(
                  *input_tensor, noop_tensor, output_tensor, &quant_config_cpp, stream);
          if (!quantized_with_cutedsl && output_tensor->with_gemm_swizzled_scales) {
            use_vector_blockwise_kernel = true;
          } else if (!quantized_with_cutedsl) {
            unpack_philox_state(quant_config_cpp, stream);
            nvfp4::quantize_transpose</*use_2d_quantization*/ false>(
                *input_tensor, noop_tensor, output_tensor, &quant_config_cpp, stream);
          }
        }
      }
      if (use_vector_blockwise_kernel) {
        auto &global_amax = (output_tensor->amax.dptr != nullptr) ? output_tensor->amax
                                                                  : output_tensor->columnwise_amax;
        unpack_philox_state(quant_config_cpp, stream);
        quantize_transpose_vector_blockwise_fp4(
            /*input=*/input_tensor->data, /*global_amax=*/global_amax,
            /*scale_inv=*/output_tensor->scale_inv,
            /*scale_inv_t=*/output_tensor->columnwise_scale_inv,
            /*output=*/output_tensor->data, /*output_t=*/output_tensor->columnwise_data,
            /*epsilon=*/0.0f, /*return_identity=*/output_tensor->has_data(),
            /*return_transpose=*/output_tensor->has_columnwise_data(), /*pow2_scale=*/false,
            /*swizzled_scale=*/output_tensor->with_gemm_swizzled_scales,
            /*use_stochastic_rounding=*/quant_config_cpp.stochastic_rounding,
            /*rng_state=*/quant_config_cpp.rng_state,
            /*use_2d_quantization=*/quant_config_cpp.nvfp4_2d_quantization,
            /*row_scaled_nvfp4=*/row_scaled_nvfp4,
            /*noop_tensor=*/noop_tensor->data,
            /*stream=*/stream);
      }
      break;
    }
    case NVTE_BLOCK_SCALING_2D: {
      // TODO(kwyss): IS_ACT, ParamOP, OP parameters support.
      NVTE_CHECK(!IS_ACT, "IS_ACT is not implemented for FWD NVTE_BLOCK_SCALING_2D");
      bool force_pow_2_scales = quant_config_cpp.force_pow_2_scales;
      float epsilon = quant_config_cpp.amax_epsilon;
      quantize_transpose_square_blockwise(
          input_tensor->data, output_tensor->scale_inv, output_tensor->columnwise_scale_inv,
          output_tensor->data, output_tensor->columnwise_data, epsilon,
          /*return_transpose=*/output_tensor->has_columnwise_data(), force_pow_2_scales,
          /*noop_tensor=*/noop_tensor->data, stream);
      break;
    }
    case NVTE_BLOCK_SCALING_1D: {
      // TODO(kwyss): IS_ACT, ParamOP, OP parameters support.
      NVTE_CHECK(!IS_ACT, "IS_ACT is not implemented for FWD NVTE_BLOCK_SCALING_1D");
      bool force_pow_2_scales = quant_config_cpp.force_pow_2_scales;
      float epsilon = quant_config_cpp.amax_epsilon;
      quantize_transpose_vector_blockwise(
          input_tensor->data, output_tensor->scale_inv, output_tensor->columnwise_scale_inv,
          output_tensor->data, output_tensor->columnwise_data, epsilon,
          /*return_rowwise=*/output_tensor->has_data(),
          /*return_columnwise=*/output_tensor->has_columnwise_data(), force_pow_2_scales,
          noop_tensor->data, stream);
      break;
    }
    default:
      NVTE_ERROR("Not implemented scaling mode: " + to_string(output_tensor->scaling_mode) + ".");
  }
}

template <bool IS_DBIAS, bool IS_DACT, typename ParamOP, float (*OP)(float, const ParamOP &)>
void quantize_bwd_helper(const NVTETensor grad, const NVTETensor input, NVTETensor output,
                         NVTETensor dbias, NVTETensor workspace,
                         const NVTEQuantizationConfig quant_config, cudaStream_t stream) {
  using namespace detail;

  const Tensor *grad_tensor = convertNVTETensorCheck(grad);
  const Tensor *input_tensor = convertNVTETensor(input);

  Tensor *output_tensor = convertNVTETensorCheck(output);
  Tensor *dbias_tensor = convertNVTETensor(dbias);
  Tensor *workspace_tensor = convertNVTETensor(workspace);

  // Quantization config
  QuantizationConfig quant_config_cpp;
  if (quant_config != nullptr) {
    quant_config_cpp = *reinterpret_cast<QuantizationConfig *>(quant_config);
  }

  // Noop flag
  Tensor dummy_tensor;
  Tensor *noop_tensor = &dummy_tensor;
  if (quant_config_cpp.noop_tensor != nullptr) {
    noop_tensor = convertNVTETensorCheck(quant_config_cpp.noop_tensor);
  }

  // Check for unsupported options
  if (quant_config_cpp.stochastic_rounding) {
    NVTE_CHECK(output_tensor->scaling_mode == NVTE_NVFP4_1D_SCALING,
               "Stochastic rounding is only supported for NVFP4 quantization.");
  }

  NVTE_CHECK(output_tensor->has_data() || output_tensor->has_columnwise_data(),
             "Either rowwise or columnwise output data need to be allocated.");

  // Dispatch to quantization kernel depending on data format
  switch (output_tensor->scaling_mode) {
    case NVTE_DELAYED_TENSOR_SCALING: {
      if (output_tensor->has_columnwise_data()) {
        NVTE_CHECK(output_tensor->has_data(),
                   "Quantizing in only the columnwise direction not supported yet!");
        if constexpr (!IS_DBIAS && !IS_DACT) {
          cast_transpose(*grad_tensor, *noop_tensor, output_tensor, stream);
        } else {
          cast_transpose_fused<IS_DBIAS, IS_DACT, /*IS_ACT=*/false, float, ParamOP, OP>(
              *grad_tensor, input_tensor, output_tensor, dbias_tensor, workspace_tensor, stream);
        }
      } else if (output_tensor->has_data()) {
        fp8::quantize<IS_DBIAS, IS_DACT, /*IS_ACT=*/false, ParamOP, OP>(
            *grad_tensor, input_tensor, noop_tensor, output_tensor, dbias_tensor, workspace_tensor,
            stream);
      }
      break;
    }
    case NVTE_MXFP8_1D_SCALING: {
      activation_table::TableRef activation_lut;
      if constexpr (IS_DACT) {
        activation_lut = activation_lut_for<ParamOP, OP>(input_tensor->dtype());
      }
      const bool quantized_with_cutedsl =
          cutedsl_backend::mxfp8_quantize_cutedsl<IS_DBIAS, IS_DACT, /*IS_ACT=*/false, ParamOP, OP>(
              grad_tensor, input_tensor, noop_tensor, output_tensor, dbias_tensor, workspace_tensor,
              quant_config_cpp.mxfp8_2d_quantization, activation_lut, stream);
      if (!quantized_with_cutedsl) {
        mxfp8::quantize<IS_DBIAS, IS_DACT, /*IS_ACT=*/false, ParamOP, OP>(
            *grad_tensor, input_tensor, noop_tensor, output_tensor, dbias_tensor, workspace_tensor,
            quant_config_cpp.mxfp8_2d_quantization, activation_lut, stream);
      }
      break;
    }
    case NVTE_NVFP4_1D_SCALING: {
      NVTE_CHECK((!IS_DBIAS && !IS_DACT),
                 "IS_DBIAS and IS_DACT are not supported by BWD NVTE_NVFP4_1D_SCALING");

      // Check tensors
      CheckNoopTensor(*noop_tensor, "cast_noop");
      CheckInputTensor(*grad_tensor, "input");
      CheckOutputTensor(*output_tensor, "output", false);

      // Choose kernel
      const auto [rows, cols] = grad_tensor->flat_2d_dims();
      auto dtype = grad_tensor->dtype();
      const bool row_scaled_nvfp4 = output_tensor->row_scaled_nvfp4;
      const bool nvfp4_use_4over6 = quant_config_cpp.nvfp4_4over6_mode != kNVTENVFP44Over6Disabled;
      const DType scale_dtype = output_tensor->scale_inv.has_data()
                                    ? output_tensor->scale_inv.dtype
                                    : output_tensor->columnwise_scale_inv.dtype;
      NVTE_CHECK(nvfp4_use_4over6 || static_cast<float>(output_tensor->get_nvfp4_scale_max()) ==
                                         typeToMax(scale_dtype),
                 "NVFP4 quantization with non-default scale max is only supported with 4over6.");
      NVTE_CHECK(!nvfp4_use_4over6 || !quant_config_cpp.stochastic_rounding,
                 "NVFP4 4over6 quantization does not support stochastic rounding.");
      if (row_scaled_nvfp4) {
        NVTE_CHECK(!quant_config_cpp.nvfp4_2d_quantization,
                   "Row-scaled NVFP4 quantization does not support 2D quantization.");
        NVTE_CHECK(!output_tensor->has_data() || output_tensor->amax.dptr != nullptr,
                   "Row-scaled NVFP4 does not support disabling second-level scaling.");
        NVTE_CHECK(
            !output_tensor->has_columnwise_data() || output_tensor->columnwise_amax.dptr != nullptr,
            "Row-scaled NVFP4 does not support disabling second-level scaling.");
        NVTE_CHECK(
            !(nvfp4_use_4over6 && output_tensor->has_columnwise_data()),
            "Row-scaled NVFP4 transpose quantization is not supported with 4over6 mode. The 4over6 "
            "kernel does not consume the per-row/per-column amaxes, so the columnwise output would "
            "be incorrect.");
        NVTE_CHECK(
            !output_tensor->has_columnwise_data() ||
                (dtype == DType::kBFloat16 && rows % 32 == 0 && cols % 32 == 0),
            "Row-scaled NVFP4 transpose quantization requires BF16 input and dimensions that are "
            "multiples of 32.");
        nvfp4::row_scaled::compute_amaxes(*grad_tensor, noop_tensor, output_tensor, stream);
      }
      // Columnwise-only is supported on the optimized path only for 2D scaling and row-scaled 1D;
      // rowwise-only and both-directions keep their existing routing. Other columnwise-only 1D
      // and non-bf16 fall back to quantize_transpose_vector_blockwise_fp4.
      bool use_optimized_kernel = (dtype == DType::kBFloat16) && (rows % 32 == 0) &&
                                  (cols % 32 == 0) &&
                                  (output_tensor->has_data() ||
                                   (output_tensor->has_columnwise_data() &&
                                    (quant_config_cpp.nvfp4_2d_quantization || row_scaled_nvfp4)));

      // The tuned 1D kernel writes compact scales only, so a 1D output with GEMM-swizzled scales
      // that the CuTeDSL backend declines takes the vector-blockwise kernel, which writes them.
      bool use_vector_blockwise_kernel = !nvfp4_use_4over6 && !use_optimized_kernel;

      // Launch NVFP4 quantize kernel
      if (nvfp4_use_4over6) {
        if (quant_config_cpp.nvfp4_2d_quantization) {
          nvfp4::quantize_4over6</*use_2d_quantization=*/true>(
              *grad_tensor, noop_tensor, output_tensor, &quant_config_cpp, stream);
        } else {
          nvfp4::quantize_4over6</*use_2d_quantization=*/false>(
              *grad_tensor, noop_tensor, output_tensor, &quant_config_cpp, stream);
        }
      } else if (use_optimized_kernel) {
        if (quant_config_cpp.nvfp4_2d_quantization) {
          const bool quantized_with_cutedsl =
              cutedsl_backend::nvfp4_quantize_transpose_cutedsl</*use_2d_quantization=*/true>(
                  *grad_tensor, noop_tensor, output_tensor, &quant_config_cpp, stream);
          if (!quantized_with_cutedsl) {
            nvfp4::quantize_transpose</*use_2d_quantization=*/true>(
                *grad_tensor, noop_tensor, output_tensor, &quant_config_cpp, stream);
          }
        } else {
          const bool quantized_with_cutedsl =
              cutedsl_backend::nvfp4_quantize_transpose_cutedsl</*use_2d_quantization=*/false>(
                  *grad_tensor, noop_tensor, output_tensor, &quant_config_cpp, stream);
          if (!quantized_with_cutedsl && output_tensor->with_gemm_swizzled_scales) {
            use_vector_blockwise_kernel = true;
          } else if (!quantized_with_cutedsl) {
            nvfp4::quantize_transpose</*use_2d_quantization*/ false>(
                *grad_tensor, noop_tensor, output_tensor, &quant_config_cpp, stream);
          }
        }
      }
      if (use_vector_blockwise_kernel) {
        auto &global_amax = (output_tensor->amax.dptr != nullptr) ? output_tensor->amax
                                                                  : output_tensor->columnwise_amax;
        quantize_transpose_vector_blockwise_fp4(
            /*input=*/grad_tensor->data, /*global_amax=*/global_amax,
            /*scale_inv=*/output_tensor->scale_inv,
            /*scale_inv_t=*/output_tensor->columnwise_scale_inv,
            /*output=*/output_tensor->data, /*output_t=*/output_tensor->columnwise_data,
            /*epsilon=*/0.0f, /*return_identity=*/output_tensor->has_data(),
            /*return_transpose=*/output_tensor->has_columnwise_data(), /*pow2_scale=*/false,
            /*swizzled_scale=*/output_tensor->with_gemm_swizzled_scales,
            /*use_stochastic_rounding=*/quant_config_cpp.stochastic_rounding,
            /*rng_state=*/quant_config_cpp.rng_state,
            /*use_2d_quantization=*/quant_config_cpp.nvfp4_2d_quantization,
            /*row_scaled_nvfp4=*/row_scaled_nvfp4,
            /*noop_tensor=*/noop_tensor->data,
            /*stream=*/stream);
      }
      break;
    }
    case NVTE_BLOCK_SCALING_2D: {
      // TODO(kwyss): IS_BIAS, IS_DACT, ParamOP, OP parameters support.
      NVTE_CHECK((!IS_DBIAS && !IS_DACT),
                 "IS_DBIAS and IS_DACT are not implemented for BWD NVTE_BLOCK_SCALING_2D");
      bool force_pow_2_scales = quant_config_cpp.force_pow_2_scales;
      float epsilon = quant_config_cpp.amax_epsilon;
      quantize_transpose_square_blockwise(
          grad_tensor->data, output_tensor->scale_inv, output_tensor->columnwise_scale_inv,
          output_tensor->data, output_tensor->columnwise_data, epsilon,
          /*return_transpose=*/output_tensor->has_columnwise_data(), force_pow_2_scales,
          /*noop_tensor=*/noop_tensor->data, stream);
      break;
    }
    case NVTE_BLOCK_SCALING_1D: {
      // TODO(kwyss): IS_BIAS, IS_DACT, ParamOP, OP parameters support.
      NVTE_CHECK((!IS_DBIAS && !IS_DACT),
                 "IS_DBIAS and IS_DACT are not implemented for BWD NVTE_BLOCK_SCALING_1D");
      bool force_pow_2_scales = quant_config_cpp.force_pow_2_scales;
      float epsilon = quant_config_cpp.amax_epsilon;
      quantize_transpose_vector_blockwise(
          grad_tensor->data, output_tensor->scale_inv, output_tensor->columnwise_scale_inv,
          output_tensor->data, output_tensor->columnwise_data, epsilon,
          /*return_rowwise=*/output_tensor->has_data(),
          /*return_columnwise=*/output_tensor->has_columnwise_data(), force_pow_2_scales,
          noop_tensor->data, stream);
      break;
    }
    default:
      NVTE_ERROR("Not implemented scaling mode: " + to_string(output_tensor->scaling_mode) + ".");
  }
}

// Host-aware and not graph-safe: group quantization with split section info from the host.
template <bool IS_ACT, typename ParamOP, float (*OP)(float, const ParamOP &)>
void group_quantize_fwd_host_aware_helper(const NVTETensor input, NVTETensor *outputs,
                                          const size_t *split_sections, const size_t num_tensors,
                                          const NVTEQuantizationConfig quant_config,
                                          cudaStream_t stream) {
  using namespace detail;

  const Tensor *input_tensor = convertNVTETensorCheck(input);
  std::vector<Tensor *> output_tensors;
  for (size_t i = 0; i < num_tensors; ++i) {
    output_tensors.push_back(convertNVTETensorCheck(outputs[i]));
  }

  // Quantization config
  QuantizationConfig quant_config_cpp;
  if (quant_config != nullptr) {
    quant_config_cpp = *reinterpret_cast<QuantizationConfig *>(quant_config);
  }

  // Noop flag
  Tensor dummy_tensor;
  Tensor *noop_tensor = &dummy_tensor;
  if (quant_config_cpp.noop_tensor != nullptr) {
    noop_tensor = convertNVTETensorCheck(quant_config_cpp.noop_tensor);
  }

  // Check for unsupported options
  if (quant_config_cpp.stochastic_rounding) {
    NVTE_CHECK(output_tensors[0]->scaling_mode == NVTE_NVFP4_1D_SCALING,
               "Stochastic rounding is only supported for NVFP4 quantization.");
  }

  // Take the scaling mode of the first output tensor
  auto scaling_mode = output_tensors[0]->scaling_mode;

  // Dispatch to quantization kernel depending on data format
  switch (scaling_mode) {
    case NVTE_NVFP4_1D_SCALING: {
      NVTE_CHECK(!IS_ACT, "IS_ACT is not supported by FWD NVTE_NVFP4_1D_SCALING");

      // Check tensors
      CheckNoopTensor(*noop_tensor, "cast_noop");
      CheckInputTensor(*input_tensor, "input");
      // Skip checking output tensor list
      // output list here is allowed to have empty tensor

      // Choose kernel
      const auto [rows, cols] = input_tensor->flat_2d_dims();
      auto dtype = input_tensor->dtype();

      const bool nvfp4_use_4over6 = quant_config_cpp.nvfp4_4over6_mode != kNVTENVFP44Over6Disabled;
      if (!nvfp4_use_4over6) {
        for (const auto *output_tensor : output_tensors) {
          DType scale_dtype = DType::kFloat8E4M3;
          if (output_tensor->scale_inv.has_data()) {
            scale_dtype = output_tensor->scale_inv.dtype;
          } else if (output_tensor->columnwise_scale_inv.has_data()) {
            scale_dtype = output_tensor->columnwise_scale_inv.dtype;
          }
          NVTE_CHECK(
              static_cast<float>(output_tensor->get_nvfp4_scale_max()) == typeToMax(scale_dtype),
              "NVFP4 quantization with non-default scale max is only supported with 4over6 "
              "(expected ",
              typeToMax(scale_dtype), ", found ", output_tensor->get_nvfp4_scale_max(), ").");
        }
      }
      NVTE_CHECK(!quant_config_cpp.nvfp4_2d_quantization,
                 "2D quantization is not supported for group quantize.");
      NVTE_CHECK(!nvfp4_use_4over6,
                 "NVFP4 4over6 quantization is not supported for group quantize.");

      // Launch NVFP4 group quantize kernel
      nvfp4::group_quantize_transpose</*use_2d_quantization*/ false>(
          *input_tensor, noop_tensor, output_tensors, split_sections, num_tensors,
          &quant_config_cpp, stream);
      break;
    }
    default:
      NVTE_ERROR("Not implemented scaling mode: " + to_string(scaling_mode) + ".");
  }
}

template <bool IS_DBIAS, bool IS_DACT, bool IS_ACT, typename ParamOP,
          float (*OP)(float, const ParamOP &)>
void dispatch_group_quantize_mxfp8(const GroupedTensor *input, const GroupedTensor *activations,
                                   const Tensor *noop, GroupedTensor *output, GroupedTensor *dbias,
                                   Tensor *workspace, const QuantizationConfig *quant_config,
                                   cudaStream_t stream) {
  // For an empty workspace, the CUDA path validates tensor maps and reports the size
  // without JIT compilation or kernel launches.
  if ((workspace == nullptr || workspace->data.dptr != nullptr) &&
      cutedsl_backend::mxfp8_group_quantize_cutedsl<IS_DBIAS, IS_DACT, IS_ACT, ParamOP, OP>(
          input, activations, noop, output, dbias, workspace, quant_config, stream)) {
    return;
  }
  mxfp8::group_quantize<IS_DBIAS, IS_DACT, IS_ACT, ParamOP, OP>(
      input, activations, noop, output, dbias, workspace, quant_config, stream);
}

template <bool IS_ACT, typename ParamOP, float (*OP)(float, const ParamOP &)>
void group_quantize_fwd_helper(const NVTEGroupedTensor input, NVTEGroupedTensor output,
                               const NVTEQuantizationConfig quant_config, cudaStream_t stream,
                               NVTETensor workspace = nullptr) {
  using namespace detail;

  NVTEScalingMode scaling_mode = nvte_grouped_tensor_scaling_mode(output);

  const NVTEGroupedTensor activation = nullptr;
  NVTEGroupedTensor dbias = nullptr;

  const GroupedTensor *input_tensor = convertNVTEGroupedTensorCheck(input);
  GroupedTensor *output_tensor = convertNVTEGroupedTensorCheck(output);
  const GroupedTensor *activations_tensor = convertNVTEGroupedTensor(activation);
  GroupedTensor *dbias_tensor = convertNVTEGroupedTensor(dbias);

  // Quantization config
  QuantizationConfig quant_config_cpp;
  if (quant_config != nullptr) {
    quant_config_cpp = *reinterpret_cast<QuantizationConfig *>(quant_config);
  }

  // Noop flag
  Tensor dummy_tensor;
  Tensor *noop_tensor = &dummy_tensor;
  if (quant_config_cpp.noop_tensor != nullptr) {
    noop_tensor = convertNVTETensorCheck(quant_config_cpp.noop_tensor);
  }

  const size_t bytes = scaling_mode == NVTE_MXFP8_1D_SCALING
                           ? common::grouped_tma_workspace_bytes(*output_tensor)
                           : 0;
  query_workspace_or_launch_kernel(
      convertNVTETensor(workspace), bytes, bytes == 0 ? 1 : common::kGroupedTmaWorkspaceAlignment,
      [&](Tensor *scratch) {
        switch (scaling_mode) {
          case NVTE_DELAYED_TENSOR_SCALING: {
            fp8::group_quantize<IS_ACT, ParamOP, OP>(input_tensor, noop_tensor, output_tensor,
                                                     &quant_config_cpp, stream);
            break;
          }
          case NVTE_MXFP8_1D_SCALING: {
            dispatch_group_quantize_mxfp8</*IS_DBIAS=*/false, /*IS_DACT=*/false, IS_ACT, ParamOP,
                                          OP>(input_tensor, activations_tensor, noop_tensor,
                                              output_tensor, dbias_tensor, scratch,
                                              &quant_config_cpp, stream);
            break;
          }
          case NVTE_BLOCK_SCALING_1D: {
            NVTE_CHECK(!IS_ACT, "IS_ACT is not implemented for grouped NVTE_BLOCK_SCALING_1D.");
            fp8_blockwise::group_quantize_blockwise_1d(input_tensor, output_tensor, noop_tensor,
                                                       quant_config_cpp.amax_epsilon,
                                                       quant_config_cpp.force_pow_2_scales, stream);
            break;
          }
          case NVTE_BLOCK_SCALING_2D: {
            NVTE_CHECK(!IS_ACT, "IS_ACT is not implemented for grouped NVTE_BLOCK_SCALING_2D.");
            fp8_blockwise::group_quantize_blockwise_2d(input_tensor, output_tensor, noop_tensor,
                                                       quant_config_cpp.amax_epsilon,
                                                       quant_config_cpp.force_pow_2_scales, stream);
            break;
          }
          case NVTE_NVFP4_1D_SCALING: {
            NVTE_CHECK(!IS_ACT, "IS_ACT is not implemented for grouped NVTE_NVFP4_1D_SCALING.");
            NVTE_CHECK(output_tensor->row_scaled_nvfp4,
                       "Grouped NVFP4 quantization is only implemented for row-scaled NVFP4.");
            NVTE_CHECK(!quant_config_cpp.nvfp4_2d_quantization,
                       "Grouped row-scaled NVFP4 quantization does not support 2D quantization.");
            NVTE_CHECK(quant_config_cpp.nvfp4_4over6_mode == kNVTENVFP44Over6Disabled,
                       "Grouped row-scaled NVFP4 quantization does not support 4over6.");
            if (input_tensor->num_tensors == 0) break;
            nvfp4::group_row_amax_graph_safe(input_tensor, noop_tensor, output_tensor, stream);
            const DType scale_dtype = output_tensor->scale_inv.has_data()
                                          ? output_tensor->scale_inv.dtype
                                          : output_tensor->columnwise_scale_inv.dtype;
            TRANSFORMER_ENGINE_NVFP4_SCALE_TYPE_SWITCH(
                scale_dtype, ScaleType,
                nvfp4::group_row_scaled_cast_graph_safe<ScaleType>(
                    input_tensor, noop_tensor, output_tensor, &quant_config_cpp, stream););
            break;
          }
          default:
            NVTE_ERROR("Not implemented scaling mode: " + to_string(scaling_mode) + ".");
        }
      });
}

// Grouped scaled SwiGLU recompute: input [N, 2H] ([act|gate]) + prob [N]
// -> columnwise MXFP8 of (silu(act) * gate) * prob.
template <typename ParamOP, float (*OP)(float, const ParamOP &)>
void group_scaled_swiglu_fwd_helper(const NVTEGroupedTensor input, const NVTETensor prob,
                                    NVTEGroupedTensor output, const ParamOP &p,
                                    const NVTEQuantizationConfig quant_config,
                                    cudaStream_t stream) {
  using namespace detail;

  NVTEScalingMode scaling_mode = nvte_grouped_tensor_scaling_mode(output);

  const GroupedTensor *input_tensor = convertNVTEGroupedTensorCheck(input);
  GroupedTensor *output_tensor = convertNVTEGroupedTensorCheck(output);
  const Tensor *prob_tensor = convertNVTETensorCheck(prob);

  // Quantization config
  QuantizationConfig quant_config_cpp;
  if (quant_config != nullptr) {
    quant_config_cpp = *reinterpret_cast<QuantizationConfig *>(quant_config);
  }

  // Noop flag (graph-safe skip)
  Tensor dummy_tensor;
  Tensor *noop_tensor = &dummy_tensor;
  if (quant_config_cpp.noop_tensor != nullptr) {
    noop_tensor = convertNVTETensorCheck(quant_config_cpp.noop_tensor);
  }

  switch (scaling_mode) {
    case NVTE_MXFP8_1D_SCALING: {
      mxfp8::group_scaled_swiglu<ParamOP, OP>(input_tensor, prob_tensor, noop_tensor, output_tensor,
                                              p, &quant_config_cpp, stream);
      break;
    }
    default:
      NVTE_ERROR("group_scaled_swiglu only supports NVTE_MXFP8_1D_SCALING, got: " +
                 to_string(scaling_mode) + ".");
  }
}

template <bool IS_DBIAS, bool IS_DACT, typename ParamOP, float (*OP)(float, const ParamOP &)>
void group_quantize_bwd_helper(const NVTEGroupedTensor grad, const NVTEGroupedTensor input,
                               NVTEGroupedTensor output, NVTEGroupedTensor dbias,
                               NVTETensor workspace, const NVTEQuantizationConfig quant_config,
                               cudaStream_t stream) {
  using namespace detail;

  NVTEScalingMode scaling_mode = nvte_grouped_tensor_scaling_mode(output);

  const GroupedTensor *grad_tensor = convertNVTEGroupedTensorCheck(grad);
  const GroupedTensor *input_tensor = convertNVTEGroupedTensor(input);
  GroupedTensor *output_tensor = convertNVTEGroupedTensorCheck(output);
  GroupedTensor *dbias_tensor = convertNVTEGroupedTensor(dbias);
  Tensor *workspace_tensor = convertNVTETensor(workspace);

  // Quantization config
  QuantizationConfig quant_config_cpp;
  if (quant_config != nullptr) {
    quant_config_cpp = *reinterpret_cast<QuantizationConfig *>(quant_config);
  }

  // Noop flag
  Tensor dummy_tensor;
  Tensor *noop_tensor = &dummy_tensor;
  if (quant_config_cpp.noop_tensor != nullptr) {
    noop_tensor = convertNVTETensorCheck(quant_config_cpp.noop_tensor);
  }

  // Dispatch to quantization kernel depending on data format
  switch (scaling_mode) {
    case NVTE_MXFP8_1D_SCALING: {
      if constexpr (!IS_DBIAS) {
        const size_t bytes = common::grouped_tma_workspace_bytes(*output_tensor);
        validate_workspace(workspace_tensor, bytes,
                           bytes == 0 ? 1 : common::kGroupedTmaWorkspaceAlignment);
      }
      dispatch_group_quantize_mxfp8<IS_DBIAS, IS_DACT, /*IS_ACT=*/false, ParamOP, OP>(
          grad_tensor, input_tensor, noop_tensor, output_tensor, dbias_tensor, workspace_tensor,
          &quant_config_cpp, stream);
      break;
    }
    case NVTE_BLOCK_SCALING_1D:
    case NVTE_BLOCK_SCALING_2D: {
      NVTE_CHECK(!IS_DACT, "IS_DACT is not implemented for grouped FP8 block scaling.");
      // dbias is computed in-kernel and reduced per-expert inside group_quantize_blockwise_{1d,2d}
      // (mirrors MXFP8); those also handle the two-call workspace sizing protocol.
      GroupedTensor *dbias_arg = IS_DBIAS ? dbias_tensor : nullptr;
      Tensor *workspace_arg = IS_DBIAS ? workspace_tensor : nullptr;
      if (scaling_mode == NVTE_BLOCK_SCALING_1D) {
        fp8_blockwise::group_quantize_blockwise_1d(
            grad_tensor, output_tensor, noop_tensor, quant_config_cpp.amax_epsilon,
            quant_config_cpp.force_pow_2_scales, stream, dbias_arg, workspace_arg);
      } else {
        fp8_blockwise::group_quantize_blockwise_2d(
            grad_tensor, output_tensor, noop_tensor, quant_config_cpp.amax_epsilon,
            quant_config_cpp.force_pow_2_scales, stream, dbias_arg, workspace_arg);
      }
      break;
    }
    default:
      NVTE_ERROR("Not implemented scaling mode: " + to_string(scaling_mode) + ".");
  }
}

}  // namespace dispatch
}  // namespace transformer_engine

#endif  // TRANSFORMER_ENGINE_DISPATCH_QUANTIZE_CUH_
