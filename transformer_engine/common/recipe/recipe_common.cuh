/*************************************************************************
 * Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * See LICENSE for license information.
 ************************************************************************/

#ifndef TRANSFORMER_ENGINE_RECIPE_RECIPE_COMMON_CUH_
#define TRANSFORMER_ENGINE_RECIPE_RECIPE_COMMON_CUH_

#include "common/common.h"

namespace transformer_engine {

__device__ __forceinline__ float compute_scale_from_amax(float amax, float max_fp8,
                                                         bool force_pow_2_scales, float epsilon,
                                                         float value_for_inf) {
  // NOTE: NAN amax evaluates false for <, handled further down.
  if (amax < epsilon) {
    amax = epsilon;
  }

  float scale = 1.f;

  if (isinf(amax) || amax == 0.f || isnan(amax)) {
    return scale;
  }

  // Here we don't use "scale = max_fp8 / amax" because it has different results with/without
  // "--use_fast_math".
  // "__fdiv_rn" has the same behavior with "max_fp8 / amax" when not using fast math.
  scale = __fdiv_rn(max_fp8, amax);

  // The amax is too small that the scale becoming infinite in FP32. In other word,
  // the scale is not representable in FP32.
  if (isinf(scale)) {
    // use fp32 max to represent the scale
    scale = value_for_inf;
  }
  if (force_pow_2_scales) {
    uint32_t scale_bits = *reinterpret_cast<uint32_t *>(&scale);
    scale_bits &= 0xFF800000;
    // If the exponent was zero, we have a logic error.
    __builtin_assume(scale_bits != 0 || scale == 0.0);
    __builtin_assume(scale_bits != 0x80000000);
    scale = *reinterpret_cast<float *>(&scale_bits);
  }

  return scale;
}

// Calculate the dequantization scale (scale_inv) first from amax / max_fp8
// for blockwise FP8 quantization, then derive quantization scale = 1 / scale_inv.
//
// Computing scale_inv first matches the blockwise FP8 convention used by
// inference and kernel libraries: when force_pow_2_scales is true, scale_inv is
// rounded up to a power of two (>= amax / max_fp8); when force_pow_2_scales is
// false, scale_inv = __fdiv_rn(amax, max_fp8) directly without double-reciprocal
// rounding drift. Positive scale_inv is floored at FLT_MIN (2^-126) so both
// scale_inv and its reciprocal stay normal in FP32.
__device__ __forceinline__ float compute_decoding_scaling_factor_blockwise(float amax,
                                                                           float max_fp8,
                                                                           bool force_pow_2_scales,
                                                                           float epsilon) {
  // Use IEEE-754 bit operations for NaN/zero/epsilon handling so subnormal
  // amax/epsilon values are preserved even in translation units compiled with
  // --use_fast_math (-ftz=true).
  uint32_t amax_bits = __float_as_uint(amax);
  if ((amax_bits & 0x7FFFFFFFu) > 0x7F800000u) {
    return 1.f;
  }

  const uint32_t eps_bits = __float_as_uint(epsilon);
  if ((eps_bits & 0x7FFFFFFFu) <= 0x7F800000u) {
    const bool amax_neg = (amax_bits & 0x80000000u) != 0u;
    const bool eps_neg = (eps_bits & 0x80000000u) != 0u;
    const uint32_t amax_mag = amax_bits & 0x7FFFFFFFu;
    const uint32_t eps_mag = eps_bits & 0x7FFFFFFFu;
    bool less_than_eps = false;
    if (amax_mag == 0u && eps_mag == 0u) {
      less_than_eps = false;
    } else if (amax_neg != eps_neg) {
      less_than_eps = amax_neg;
    } else if (amax_neg) {
      less_than_eps = amax_mag > eps_mag;
    } else {
      less_than_eps = amax_mag < eps_mag;
    }
    if (less_than_eps) {
      amax_bits = eps_bits;
    }
  }

  // Zero (+0.0 / -0.0), negative amax, or +-inf -> unit scale.
  if ((amax_bits & 0x7FFFFFFFu) == 0u || (amax_bits & 0x80000000u) != 0u ||
      amax_bits >= 0x7F800000u) {
    return 1.f;
  }

  constexpr uint32_t kMinNormalFp32Bits = 0x00800000u;  // 2^-126 (FLT_MIN)
  const float raw_scale_inv = __fdiv_rn(__uint_as_float(amax_bits), max_fp8);
  uint32_t scale_inv_bits = max(__float_as_uint(raw_scale_inv), kMinNormalFp32Bits);

  if (force_pow_2_scales) {
    constexpr uint32_t kMaxPow2Bits = 0x7F000000u;  // 2^127
    scale_inv_bits = ((min(scale_inv_bits, kMaxPow2Bits) + 0x7FFFFFu) & 0xFF800000u);
  }

  __builtin_assume(scale_inv_bits != 0u);
  __builtin_assume(scale_inv_bits != 0x80000000u);
  return __uint_as_float(scale_inv_bits);
}

template <typename OType>
__device__ __forceinline__ void compute_blockwise_scale_and_scale_inv(const float amax,
                                                                      const float eps,
                                                                      const bool pow_2_scaling,
                                                                      float *scale_out,
                                                                      float *scale_inv_out) {
  constexpr float fp8_max = TypeInfo<OType>::max_finite_value;
  const float scale_inv =
      compute_decoding_scaling_factor_blockwise(amax, fp8_max, pow_2_scaling, eps);
  *scale_inv_out = scale_inv;
  *scale_out = __frcp_rn(scale_inv);
}

}  // namespace transformer_engine

#endif  // TRANSFORMER_ENGINE_RECIPE_RECIPE_COMMON_CUH_
