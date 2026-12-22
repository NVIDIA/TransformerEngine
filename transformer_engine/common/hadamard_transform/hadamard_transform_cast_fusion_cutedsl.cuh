/*************************************************************************
 * Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * See LICENSE for license information.
 ************************************************************************/

#ifndef TRANSFORMER_ENGINE_COMMON_HADAMARD_TRANSFORM_HADAMARD_TRANSFORM_CAST_FUSION_CUTEDSL_CUH_
#define TRANSFORMER_ENGINE_COMMON_HADAMARD_TRANSFORM_HADAMARD_TRANSFORM_CAST_FUSION_CUTEDSL_CUH_

#include <cstdint>
#include <optional>

#include "../cast/nvfp4/quantize_transpose_nvfp4_cutedsl.cuh"
#include "../common.h"

namespace transformer_engine {
namespace cutedsl_backend {

// CuTeDSL counterpart of the NVFP4 RHT cast fusion (row_col_rht_gemm_device): rowwise quantization
// of the input and columnwise quantization of RHT(input^T). The caller has checked the input and
// the Hadamard matrix. Returns false to fall back to the CUDA kernel.
inline bool nvfp4_quantize_with_rht_cutedsl(const Tensor &input, Tensor *output,
                                            const Tensor &hadamard_matrix,
                                            const QuantizationConfig &quant_config,
                                            cudaStream_t stream) {
#if FP4_TYPE_SUPPORTED
  if (!TVMFFICentral::getInstance().get_cutedsl_backend_enabled()) {
    return false;
  }
  // TODO(tdophung): implement each config below that returns false without a report. Until then
  // they fall back to CUDA silently, since CI turns every report into an error.
  const bool return_rowwise = output->data.dptr != nullptr;
  const bool return_transpose = output->columnwise_data.dptr != nullptr;
  // The kernel targets SM 10.x (its stochastic rounding uses cvt.rs) and BF16 input, and does not
  // implement fast math, row scaling, or stochastic rounding with fewer than three Philox rounds.
  if (cuda::sm_arch() / 10 != 10 || input.dtype() != DType::kBFloat16 ||
      quant_config.use_fast_math || output->row_scaled_nvfp4 ||
      (quant_config.stochastic_rounding && NVTE_BUILD_NUM_PHILOX_ROUNDS < 3)) {
    return false;
  }
  if ((return_rowwise && output->scale_inv.dtype != DType::kFloat8E4M3) ||
      (return_transpose && output->columnwise_scale_inv.dtype != DType::kFloat8E4M3)) {
    return false;
  }
  // The compiled ABI takes the amaxes and the RNG state as tensors; the CUDA kernel has defaults.
  if ((return_rowwise && output->amax.dptr == nullptr) ||
      (return_transpose && output->columnwise_amax.dptr == nullptr) ||
      (quant_config.stochastic_rounding && quant_config.rng_state == nullptr)) {
    return false;
  }
  const auto [rows, cols] = input.flat_2d_dims();
  // A round-to-nearest call with both outputs streams faster through the CUDA kernel once that
  // kernel's grid of 128x1024 tiles covers the SMs more times than the threshold for its scales,
  // so it keeps those calls. Each threshold is the lowest crossover measured: with compact scales,
  // whose stores scatter one or two words per row of each tile, on SM 10.0 and 10.3, and on
  // SM 10.7, where it is lower; with GEMM-swizzled scales on SM 10.0 and 10.3 (SM 10.7 stays
  // ahead at the sizes measured).
  // TODO(tdophung): make the CuTeDSL kernel as fast on these calls, and drop this routing.
  constexpr double kCompactScalesMinWaves = 2.5;
  constexpr double kCompactScalesMinWavesSm107 = 1.45;
  constexpr double kSwizzledScalesMinWaves = 10.5;
  const bool swizzled_scales = output->with_gemm_swizzled_scales;
  const double cuda_kernel_min_waves = swizzled_scales          ? kSwizzledScalesMinWaves
                                       : cuda::sm_arch() == 107 ? kCompactScalesMinWavesSm107
                                                                : kCompactScalesMinWaves;
  if (!quant_config.stochastic_rounding && return_rowwise && return_transpose &&
      (!swizzled_scales || cuda::sm_arch() == 100 || cuda::sm_arch() == 103) &&
      static_cast<double>(DIVUP(cols, size_t{128}) * DIVUP(rows, size_t{1024})) >
          cuda_kernel_min_waves * cuda::sm_count()) {
    return false;
  }
  if (rows % 64 != 0 || cols % 128 != 0) {
    report_cutedsl_not_chosen(
        "the NVFP4 RHT cast fusion needs rows divisible by 64 and columns divisible by 128.");
    return false;
  }
  const auto aligned = [](const void *ptr) { return reinterpret_cast<uintptr_t>(ptr) % 16 == 0; };
  if (!aligned(input.data.dptr) || !aligned(hadamard_matrix.data.dptr) ||
      (return_rowwise && !(aligned(output->data.dptr) && aligned(output->scale_inv.dptr))) ||
      (return_transpose &&
       !(aligned(output->columnwise_data.dptr) && aligned(output->columnwise_scale_inv.dptr)))) {
    report_cutedsl_not_chosen("the NVFP4 RHT cast fusion needs 16-byte aligned tensors.");
    return false;
  }

  const NVFP4QuantConfig config{
      quant_config.stochastic_rounding,
      /*use_fast_math=*/false,
      /*row_scaled_nvfp4=*/false,
      return_transpose,
      /*with_rht=*/true,
      return_rowwise,
      swizzled_scales,
  };
  std::optional<tvm::ffi::Function> func = config.get_kernel();
  if (!func.has_value()) {
    return false;
  }

  // Absent outputs pass as null wrappers (TVM-FFI None).
  const int32_t device_index = transformer_engine::cuda::current_device();
  DLTensorWrapper mX(input.data, true, device_index);
  DLTensorWrapper mO_row, mS_row, mAmaxRow, mO_col, mS_col, mAmaxCol, mRngState;
  if (return_rowwise) {
    mO_row = DLTensorWrapper(output->data, true, device_index);
    mS_row = DLTensorWrapper(output->scale_inv, true, device_index);
    mAmaxRow = DLTensorWrapper(output->amax, false, device_index);
  }
  if (return_transpose) {
    // The transposed output of a rank > 2 input is shaped {cols, d0, d1, ...}: view it as
    // (cols, rows).
    const SimpleTensor col_data(output->columnwise_data.dptr, {cols, rows},
                                output->columnwise_data.dtype);
    mO_col = DLTensorWrapper(col_data, false, device_index);
    mS_col = DLTensorWrapper(output->columnwise_scale_inv, true, device_index);
    mAmaxCol = DLTensorWrapper(output->columnwise_amax, false, device_index);
  }
  DLTensorWrapper mRHT(hadamard_matrix.data, true, device_index);
  if (quant_config.stochastic_rounding) {
    mRngState =
        DLTensorWrapper(convertNVTETensor(quant_config.rng_state)->data, false, device_index);
  }
  (*func)(&mX, &mO_row, &mS_row, &mO_col, &mS_col, &mAmaxRow, &mAmaxCol, &mRHT, &mRngState,
          static_cast<void *>(stream));
  return true;
#else
  return false;
#endif  // FP4_TYPE_SUPPORTED
}

}  // namespace cutedsl_backend
}  // namespace transformer_engine

#endif  // TRANSFORMER_ENGINE_COMMON_HADAMARD_TRANSFORM_HADAMARD_TRANSFORM_CAST_FUSION_CUTEDSL_CUH_
