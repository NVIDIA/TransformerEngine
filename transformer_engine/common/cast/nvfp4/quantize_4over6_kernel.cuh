/*************************************************************************
 * Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * See LICENSE for license information.
 ************************************************************************/

/*! \file quantize_4over6_kernel.cuh
 *  \brief Dedicated kernels for NVFP4 4over6 quantization.
 *
 *  Four Over Six evaluates two TE-style NVFP4 encodings for every 1x16
 *  quantization group. The map-to-6 candidate uses the normal scale. The
 *  map-to-4 candidate expands the E4M3 block scale by 1.5x so FP4 value 4
 *  reaches the same range that FP4 value 6 reaches in the normal encoding.
 *  The selected candidate is the one with lower configured dequantization
 *  error; ties select map-to-6. The quantized candidates, dequantized values,
 *  and errors are kept in registers, matching the structure of the official
 *  Four Over Six implementation.
 */

#ifndef TRANSFORMER_ENGINE_QUANTIZE_4OVER6_KERNEL_CUH_
#define TRANSFORMER_ENGINE_QUANTIZE_4OVER6_KERNEL_CUH_

#if !defined(__CUDACC_RTC__)
#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "../../common.h"
#include "../../util/math.h"
#include "../../utils.cuh"
#else
// NVRTC build: the host-only headers above are unavailable.
#include <transformer_engine/nvfp4/4over6.h>
#endif  // __CUDACC_RTC__

#include "core_nvfp4.cuh"

namespace transformer_engine {
namespace dispatch {
namespace nvfp4 {

#if FP4_TYPE_SUPPORTED

namespace quantize_4over6_kernel {

using nvfp4_scale_t = fp8e4m3;

constexpr int kThreads = 128;
constexpr int kWarpThreads = 32;
constexpr int kGroupSize = 16;
constexpr int kTileRows = 128;
constexpr int kTileCols = 64;
constexpr int kTileColGroups = kTileCols / kGroupSize;
constexpr int kTileRowGroups = kTileRows / kGroupSize;
constexpr int kPipelineStages = 2;
constexpr int kStageRows = kTileRows / kPipelineStages;
constexpr int kStageRowGroups = kStageRows / kGroupSize;
constexpr int kElementsPerHalfGroup = 8;
constexpr int kPackedWordsPerGroup = 2;
static_assert(kTileRows == kPipelineStages * kStageRows);
static_assert(kStageRows % kGroupSize == 0);

template <NVTENVFP44Over6Mode kMode, bool kErrUseFastMath>
struct Config {
  static constexpr NVTENVFP44Over6Mode mode = kMode;
  static constexpr bool err_use_fast_math = kErrUseFastMath;
  // Fast-math MAE scores candidates in FP16 (see accumulate_fp16_abs_error_pair).
  static constexpr bool fp16_mae = kErrUseFastMath && kMode == kNVTENVFP44Over6MinMAE;
};

struct Candidate {
  uint32_t packed[kPackedWordsPerGroup];
  float err;
};

struct CandidatePair {
  Candidate map4;
  Candidate map6;
};

struct ScalePair {
  nvfp4_scale_t map4;
  nvfp4_scale_t map6;
  float inv_map4;
  float inv_map6;
  float global_encode_scale;
};

struct FP16ErrorScalePair {
  uint32_t map4;
  uint32_t map6;
};

template <NVTENVFP44Over6Mode kMode>
__device__ __forceinline__ float compute_error_rn(const float diff) {
  if constexpr (kMode == kNVTENVFP44Over6MinMSE) {
    return __fmul_rn(diff, diff);
  } else if constexpr (kMode == kNVTENVFP44Over6MinMAE) {
    return fabsf(diff);
  } else {
    NVTE_DEVICE_ERROR("Unsupported NVFP4 4over6 mode.");
    return fabsf(diff);
  }
}

// Global encode scale S_enc and its inverse S_dec. They depend only on the tensor amax (the row
// amax for row-scaled NVFP4), so they are computed once and shared by all blocks it covers.
struct GlobalScales {
  float S_enc;
  float S_dec;
};

template <int E4M3_MAX>
__device__ __forceinline__ GlobalScales compute_global_scales(const float global_amax) {
  static_assert(E4M3_MAX == 448 || E4M3_MAX == 256, "Unsupported NVFP4 E4M3 max.");
  GlobalScales g;
  g.S_enc = core::compute_global_encode_scaling_factor_FP4<nvfp4_scale_t, E4M3_MAX>(global_amax);
  g.S_dec = 1.0f / g.S_enc;
  return g;
}

__device__ __forceinline__ ScalePair compute_scale_pair(const float block_amax,
                                                        const GlobalScales &global) {
  constexpr float fp4_max = detail::TypeExtrema<fp4e2m1>::max;  // 6.0f
  constexpr float fp8_max = detail::TypeExtrema<fp8e4m3>::max;  // 448.0f
  constexpr float expand_to_map4 = 1.5f;
  const float S_enc = global.S_enc;
  const float base = block_amax / fp4_max * S_enc;

  ScalePair scales;
  scales.map4 = static_cast<nvfp4_scale_t>(fminf(base * expand_to_map4, fp8_max));
  scales.map6 = static_cast<nvfp4_scale_t>(fminf(base, fp8_max));

  const float S_dec = global.S_dec;
  scales.inv_map4 =
      fminf(1.0f / (static_cast<float>(scales.map4) * S_dec), detail::TypeExtrema<float>::max);
  scales.inv_map6 =
      fminf(1.0f / (static_cast<float>(scales.map6) * S_dec), detail::TypeExtrema<float>::max);
  scales.global_encode_scale = S_enc;
  return scales;
}

template <typename IType>
__device__ __forceinline__ float load_input(const IType *ptr, const size_t idx) {
  return static_cast<float>(ptr[idx]);
}

template <typename IType>
__device__ __forceinline__ void load_row_group(const IType *tile, const int row,
                                               const int col_start, float (&x0)[8], float (&x1)[8],
                                               float *amax) {
  Vec<IType, kElementsPerHalfGroup> x0_vec;
  Vec<IType, kElementsPerHalfGroup> x1_vec;
  x0_vec.load_from(&tile[row * kTileCols + col_start]);
  x1_vec.load_from(&tile[row * kTileCols + col_start + kElementsPerHalfGroup]);

  *amax = 0.0f;
#pragma unroll
  for (int i = 0; i < kElementsPerHalfGroup; ++i) {
    const float v0 = static_cast<float>(x0_vec.data.elt[i]);
    const float v1 = static_cast<float>(x1_vec.data.elt[i]);
    x0[i] = v0;
    x1[i] = v1;
    *amax = fmaxf(*amax, fabsf(v0));
    *amax = fmaxf(*amax, fabsf(v1));
  }
}

template <typename IType>
__device__ __forceinline__ void load_col_group(const IType *tile, const int row_start,
                                               const int col, float (&x0)[8], float (&x1)[8],
                                               float *amax) {
  *amax = 0.0f;
#pragma unroll
  for (int i = 0; i < kElementsPerHalfGroup; ++i) {
    const float v0 = load_input(tile, (row_start + i) * kTileCols + col);
    const float v1 = load_input(tile, (row_start + i + kElementsPerHalfGroup) * kTileCols + col);
    x0[i] = v0;
    x1[i] = v1;
    *amax = fmaxf(*amax, fabsf(v0));
    *amax = fmaxf(*amax, fabsf(v1));
  }
}

template <typename Cfg, int E4M3_MAX, int SHIFT>
__device__ __forceinline__ void accumulate_dequant_error(const uint32_t dequant_bits, const float x,
                                                         const float sf, const float global_amax,
                                                         float *err) {
  constexpr float fp4_max = detail::TypeExtrema<fp4e2m1>::max;  // 6.0f
  constexpr float fp8_max = static_cast<float>(E4M3_MAX);
  constexpr float err_denom = fp4_max * fp8_max;
  const uint16_t half_bits = (dequant_bits >> SHIFT) & 0xFFFF;
  const float dequant = __half2float(__ushort_as_half(half_bits));
  const float val = __fdiv_rn(__fmul_rn(__fmul_rn(dequant, sf), global_amax), err_denom);
  const float diff = __fsub_rn(val, x);
  *err = __fadd_rn(*err, compute_error_rn<Cfg::mode>(diff));
}

__device__ __forceinline__ uint8_t fp8_bits(const nvfp4_scale_t sf) {
  return *reinterpret_cast<const uint8_t *>(&sf);
}

__device__ __forceinline__ FP16ErrorScalePair compute_fp16_error_scales(const ScalePair &scales) {
  FP16ErrorScalePair result;
  const uint32_t packed_scales = static_cast<uint32_t>(fp8_bits(scales.map4)) |
                                 (static_cast<uint32_t>(fp8_bits(scales.map6)) << 8);
  asm volatile(
      "{\n"
      ".reg .b16 fp8_pair;\n"
      ".reg .b16 map4_h, map6_h;\n"
      ".reg .b32 scale_h2;\n"
      "cvt.u16.u32 fp8_pair, %2;\n"
      "cvt.rn.f16x2.e4m3x2 scale_h2, fp8_pair;\n"
      "mov.b32 {map4_h, map6_h}, scale_h2;\n"
      "mov.b32 %0, {map4_h, map4_h};\n"
      "mov.b32 %1, {map6_h, map6_h};\n"
      "}"
      : "=r"(result.map4), "=r"(result.map6)
      : "r"(packed_scales));
  return result;
}

__device__ __forceinline__ float2 f16x2_scaled_to_float2(const uint32_t q_h2,
                                                         const uint32_t scale_h2) {
  float2 result;
  asm volatile(
      "{\n"
      ".reg .b16 lo, hi;\n"
      ".reg .b32 prod_h2;\n"
      "mul.rn.f16x2 prod_h2, %2, %3;\n"
      "mov.b32 {lo, hi}, prod_h2;\n"
      "cvt.f32.f16 %0, lo;\n"
      "cvt.f32.f16 %1, hi;\n"
      "}"
      : "=f"(result.x), "=f"(result.y)
      : "r"(q_h2), "r"(scale_h2));
  return result;
}

template <typename Cfg>
__device__ __forceinline__ void accumulate_fp16_scaled_error_pair(const uint32_t q_h2,
                                                                  const float x0, const float x1,
                                                                  const uint32_t scale_h2,
                                                                  const float global_encode_scale,
                                                                  float *err) {
  const float2 candidate = f16x2_scaled_to_float2(q_h2, scale_h2);
  const float original0 = __fmul_rn(x0, global_encode_scale);
  const float original1 = __fmul_rn(x1, global_encode_scale);
  const float diff0 = __fsub_rn(candidate.x, original0);
  const float diff1 = __fsub_rn(candidate.y, original1);
  *err = __fadd_rn(*err, compute_error_rn<Cfg::mode>(diff0));
  *err = __fadd_rn(*err, compute_error_rn<Cfg::mode>(diff1));
}

// Fast-math MAE. Each candidate is scored on y = x * block_scale_inverse, the value its E2M1
// conversion rounds: |y - q| is computed and accumulated in FP16x2, even elements in the low half
// and odd elements in the high half. fp16_abs_error_to_float adds the halves and multiplies the
// sum by sf, so candidates still compare in the E4M3-scaled domain. MSE keeps the FP16 product
// path above: squares of y - q overflow FP16 when a saturated block scale leaves y far outside
// the E2M1 range.
__device__ __forceinline__ void accumulate_fp16_abs_error_pair(const uint32_t q_h2, const float x0,
                                                               const float x1,
                                                               const float block_scale_inverse,
                                                               uint32_t *err_h2) {
  asm("{\n"
      ".reg .b32 y_h2, diff_h2;\n"
      "cvt.rn.f16x2.f32 y_h2, %1, %2;\n"
      "sub.rn.f16x2 diff_h2, y_h2, %3;\n"
      "abs.f16x2 diff_h2, diff_h2;\n"
      "add.rn.f16x2 %0, %0, diff_h2;\n"
      "}"
      : "+r"(*err_h2)
      : "f"(__fmul_rn(x1, block_scale_inverse)), "f"(__fmul_rn(x0, block_scale_inverse)),
        "r"(q_h2));
}

__device__ __forceinline__ float fp16_abs_error_to_float(const uint32_t err_h2,
                                                         const nvfp4_scale_t sf) {
  const float sf_float = static_cast<float>(sf);
  // A zero block scale dequantizes the whole group to zero and leaves y unbounded, so such a
  // candidate is ranked last.
  if (sf_float == 0.0f) {
    return __int_as_float(0x7f800000);  // +inf
  }
  const float even = __half2float(__ushort_as_half(static_cast<uint16_t>(err_h2 & 0xFFFFu)));
  const float odd = __half2float(__ushort_as_half(static_cast<uint16_t>(err_h2 >> 16)));
  return __fmul_rn(__fadd_rn(even, odd), sf_float);
}

// Strict candidate error terms are RN(RN(RN(q * sf) * amax) / denom) - x. Nonzero E2M1
// magnitudes are 2^k * u with u in {1, 1.5}, and q * sf is exact. Scaling by 2^k commutes with
// rounding while values stay normal and finite, so the dequantized value is 2^k * D_u with
// D_u = RN(RN(u * sf * amax) / denom). Precomputing D_1 and D_1.5 takes two divisions per
// candidate rather than one per element. `exact` records whether the range condition holds;
// when it does not, the formula is evaluated per element.
struct StrictErrorBases {
  float d1;
  float d15;
  bool exact;
};

template <int E4M3_MAX>
__device__ __forceinline__ StrictErrorBases compute_strict_error_bases(const float sf,
                                                                       const float global_amax) {
  constexpr float fp4_max = detail::TypeExtrema<fp4e2m1>::max;  // 6.0f
  constexpr float err_denom = fp4_max * static_cast<float>(E4M3_MAX);
  // u for E2M1 magnitudes with the mantissa bit set (1.5, 3, 6).
  constexpr float e2m1_mantissa_factor = 1.5f;
  // The 2^k factors of nonzero E2M1 magnitudes range from 2^-1 (0.5) to 2^2 (4 and 6).
  // Scaling by 2^-1 keeps every result normal when D_1 >= 2^-125 (FP32 normal min is 2^-126).
  constexpr float min_exact_d1 = 0x1p-125f;
  // Scaling by 2^2 keeps every product below 2^127, well under the FP32 max of ~2^128.
  constexpr float max_exact_p15 = 0x1p125f;
  const float p1 = __fmul_rn(sf, global_amax);
  const float p15 = __fmul_rn(__fmul_rn(e2m1_mantissa_factor, sf), global_amax);
  StrictErrorBases bases;
  bases.d1 = __fdiv_rn(p1, err_denom);
  bases.d15 = __fdiv_rn(p15, err_denom);
  bases.exact = bases.d1 >= min_exact_d1 && p15 < max_exact_p15;
  return bases;
}

template <typename Cfg>
__device__ __forceinline__ void accumulate_dequant_error_pair_pow2(const uint32_t dequant_bits,
                                                                   const float x0, const float x1,
                                                                   const StrictErrorBases &bases,
                                                                   float *err) {
  // dequant_bits packs two FP16 values (1 sign, 5 exponent, 10 mantissa bits): x0's in the low
  // half, x1's in the high half.
  constexpr int fp16_bits = 16;
  constexpr uint32_t fp16_low_half_mask = 0xFFFFu;
  constexpr int fp16_mantissa_bits = 10;
  // Top FP16 mantissa bit. Among E2M1 magnitudes it is set exactly for 1.5 * 2^k (1.5, 3, 6),
  // and clearing it maps 1.5 * 2^k to 2^k.
  constexpr uint32_t mantissa_msb_lo = 1u << (fp16_mantissa_bits - 1);
  constexpr uint32_t mantissa_msb_hi = mantissa_msb_lo << fp16_bits;
  // That bit selects D_1.5 over D_1; clearing it in both halves leaves the 2^k factors.
  const uint32_t pow2_bits = dequant_bits & ~(mantissa_msb_lo | mantissa_msb_hi);
  const float q0 =
      __half2float(__ushort_as_half(static_cast<uint16_t>(pow2_bits & fp16_low_half_mask)));
  const float q1 = __half2float(__ushort_as_half(static_cast<uint16_t>(pow2_bits >> fp16_bits)));
  const float base0 = (dequant_bits & mantissa_msb_lo) ? bases.d15 : bases.d1;
  const float base1 = (dequant_bits & mantissa_msb_hi) ? bases.d15 : bases.d1;
  // q * base is exact, so the FMA's single rounding is that of the difference from x.
  *err = __fadd_rn(*err, compute_error_rn<Cfg::mode>(__fmaf_rn(q0, base0, -x0)));
  *err = __fadd_rn(*err, compute_error_rn<Cfg::mode>(__fmaf_rn(q1, base1, -x1)));
}

template <typename Cfg, int E4M3_MAX>
__device__ __forceinline__ uint32_t cvt_fp32_to_fp4_8x_with_error(
    const float (&x)[8], const float block_scale_inverse, const nvfp4_scale_t sf,
    const uint32_t fp16_error_scale, const float global_amax, const float global_encode_scale,
    const StrictErrorBases &strict_bases, uint32_t *fp16_abs_err, float *err) {
  uint32_t out = 0;
  uint32_t out_dequant_1 = 0;
  uint32_t out_dequant_2 = 0;
  uint32_t out_dequant_3 = 0;
  uint32_t out_dequant_4 = 0;

  constexpr bool is_blackwell = ARCH_BLACKWELL_FAMILY;
  if constexpr (is_blackwell) {
    asm volatile(
        "{\n"
        ".reg .b8 byte0, byte1, byte2, byte3;\n"
        "cvt.rn.satfinite.e2m1x2.f32   byte0, %6, %5;\n"
        "cvt.rn.satfinite.e2m1x2.f32   byte1, %8, %7;\n"
        "cvt.rn.satfinite.e2m1x2.f32   byte2, %10, %9;\n"
        "cvt.rn.satfinite.e2m1x2.f32   byte3, %12, %11;\n"
        "mov.b32 %0, {byte0, byte1, byte2, byte3};\n"
        "cvt.rn.f16x2.e2m1x2 %1, byte0;\n"
        "cvt.rn.f16x2.e2m1x2 %2, byte1;\n"
        "cvt.rn.f16x2.e2m1x2 %3, byte2;\n"
        "cvt.rn.f16x2.e2m1x2 %4, byte3;\n"
        "}"
        : "=r"(out), "=r"(out_dequant_1), "=r"(out_dequant_2), "=r"(out_dequant_3),
          "=r"(out_dequant_4)
        : "f"(__fmul_rn(x[0], block_scale_inverse)), "f"(__fmul_rn(x[1], block_scale_inverse)),
          "f"(__fmul_rn(x[2], block_scale_inverse)), "f"(__fmul_rn(x[3], block_scale_inverse)),
          "f"(__fmul_rn(x[4], block_scale_inverse)), "f"(__fmul_rn(x[5], block_scale_inverse)),
          "f"(__fmul_rn(x[6], block_scale_inverse)), "f"(__fmul_rn(x[7], block_scale_inverse)));
  } else {
    NVTE_DEVICE_ERROR(
        "FP4 cvt PTX instructions are architecture-specific. "
        "Try recompiling with sm_XXXa instead of sm_XXX.");
  }

  if constexpr (Cfg::fp16_mae) {
    accumulate_fp16_abs_error_pair(out_dequant_1, x[0], x[1], block_scale_inverse, fp16_abs_err);
    accumulate_fp16_abs_error_pair(out_dequant_2, x[2], x[3], block_scale_inverse, fp16_abs_err);
    accumulate_fp16_abs_error_pair(out_dequant_3, x[4], x[5], block_scale_inverse, fp16_abs_err);
    accumulate_fp16_abs_error_pair(out_dequant_4, x[6], x[7], block_scale_inverse, fp16_abs_err);
  } else if constexpr (Cfg::err_use_fast_math) {
    accumulate_fp16_scaled_error_pair<Cfg>(out_dequant_1, x[0], x[1], fp16_error_scale,
                                           global_encode_scale, err);
    accumulate_fp16_scaled_error_pair<Cfg>(out_dequant_2, x[2], x[3], fp16_error_scale,
                                           global_encode_scale, err);
    accumulate_fp16_scaled_error_pair<Cfg>(out_dequant_3, x[4], x[5], fp16_error_scale,
                                           global_encode_scale, err);
    accumulate_fp16_scaled_error_pair<Cfg>(out_dequant_4, x[6], x[7], fp16_error_scale,
                                           global_encode_scale, err);
  } else if (strict_bases.exact) {
    accumulate_dequant_error_pair_pow2<Cfg>(out_dequant_1, x[0], x[1], strict_bases, err);
    accumulate_dequant_error_pair_pow2<Cfg>(out_dequant_2, x[2], x[3], strict_bases, err);
    accumulate_dequant_error_pair_pow2<Cfg>(out_dequant_3, x[4], x[5], strict_bases, err);
    accumulate_dequant_error_pair_pow2<Cfg>(out_dequant_4, x[6], x[7], strict_bases, err);
  } else {
    const float sf_float = static_cast<float>(sf);
    accumulate_dequant_error<Cfg, E4M3_MAX, 0>(out_dequant_1, x[0], sf_float, global_amax, err);
    accumulate_dequant_error<Cfg, E4M3_MAX, 16>(out_dequant_1, x[1], sf_float, global_amax, err);
    accumulate_dequant_error<Cfg, E4M3_MAX, 0>(out_dequant_2, x[2], sf_float, global_amax, err);
    accumulate_dequant_error<Cfg, E4M3_MAX, 16>(out_dequant_2, x[3], sf_float, global_amax, err);
    accumulate_dequant_error<Cfg, E4M3_MAX, 0>(out_dequant_3, x[4], sf_float, global_amax, err);
    accumulate_dequant_error<Cfg, E4M3_MAX, 16>(out_dequant_3, x[5], sf_float, global_amax, err);
    accumulate_dequant_error<Cfg, E4M3_MAX, 0>(out_dequant_4, x[6], sf_float, global_amax, err);
    accumulate_dequant_error<Cfg, E4M3_MAX, 16>(out_dequant_4, x[7], sf_float, global_amax, err);
  }
  return out;
}

template <typename Cfg, int E4M3_MAX>
__device__ __forceinline__ CandidatePair make_candidates(const float (&x0)[8], const float (&x1)[8],
                                                         const ScalePair &scales,
                                                         const float global_amax) {
  CandidatePair candidates;
  candidates.map4.err = 0.0f;
  candidates.map6.err = 0.0f;
  FP16ErrorScalePair fp16_error_scales{};
  uint32_t fp16_abs_err4 = 0;
  uint32_t fp16_abs_err6 = 0;
  StrictErrorBases strict_bases4{};
  StrictErrorBases strict_bases6{};
  if constexpr (Cfg::err_use_fast_math) {
    if constexpr (!Cfg::fp16_mae) {
      fp16_error_scales = compute_fp16_error_scales(scales);
    }
  } else {
    strict_bases4 =
        compute_strict_error_bases<E4M3_MAX>(static_cast<float>(scales.map4), global_amax);
    strict_bases6 =
        compute_strict_error_bases<E4M3_MAX>(static_cast<float>(scales.map6), global_amax);
  }
  candidates.map4.packed[0] = cvt_fp32_to_fp4_8x_with_error<Cfg, E4M3_MAX>(
      x0, scales.inv_map4, scales.map4, fp16_error_scales.map4, global_amax,
      scales.global_encode_scale, strict_bases4, &fp16_abs_err4, &candidates.map4.err);
  candidates.map6.packed[0] = cvt_fp32_to_fp4_8x_with_error<Cfg, E4M3_MAX>(
      x0, scales.inv_map6, scales.map6, fp16_error_scales.map6, global_amax,
      scales.global_encode_scale, strict_bases6, &fp16_abs_err6, &candidates.map6.err);
  candidates.map4.packed[1] = cvt_fp32_to_fp4_8x_with_error<Cfg, E4M3_MAX>(
      x1, scales.inv_map4, scales.map4, fp16_error_scales.map4, global_amax,
      scales.global_encode_scale, strict_bases4, &fp16_abs_err4, &candidates.map4.err);
  candidates.map6.packed[1] = cvt_fp32_to_fp4_8x_with_error<Cfg, E4M3_MAX>(
      x1, scales.inv_map6, scales.map6, fp16_error_scales.map6, global_amax,
      scales.global_encode_scale, strict_bases6, &fp16_abs_err6, &candidates.map6.err);
  if constexpr (Cfg::fp16_mae) {
    candidates.map4.err = fp16_abs_error_to_float(fp16_abs_err4, scales.map4);
    candidates.map6.err = fp16_abs_error_to_float(fp16_abs_err6, scales.map6);
  }
  return candidates;
}

__device__ __forceinline__ float reduce_group_sum_16(float value) {
  const int lane = threadIdx.x & (kWarpThreads - 1);
  const int group_base = lane & ~(kGroupSize - 1);
  const unsigned mask = 0xffffu << group_base;
#pragma unroll
  for (int offset = kGroupSize / 2; offset > 0; offset /= 2) {
    value += __shfl_down_sync(mask, value, offset, kGroupSize);
  }
  return __shfl_sync(mask, value, group_base, kWarpThreads);
}

__device__ __forceinline__ float reduce_group_max_16(float value) {
  const int lane = threadIdx.x & (kWarpThreads - 1);
  const int group_base = lane & ~(kGroupSize - 1);
  const unsigned mask = 0xffffu << group_base;
#pragma unroll
  for (int offset = kGroupSize / 2; offset > 0; offset /= 2) {
    value = fmaxf(value, __shfl_down_sync(mask, value, offset, kGroupSize));
  }
  return __shfl_sync(mask, value, group_base, kWarpThreads);
}

__device__ __forceinline__ void store_packed_group(const uint32_t *packed, fp4e2m1x2 *dst) {
  const uint64_t packed64 =
      static_cast<uint64_t>(packed[0]) | (static_cast<uint64_t>(packed[1]) << 32);
  *reinterpret_cast<uint64_t *>(dst) = packed64;
}

__device__ __forceinline__ const uint32_t *select_packed(const CandidatePair &candidates,
                                                         const bool pick_map4) {
  if (pick_map4) {
    return candidates.map4.packed;
  }
  return candidates.map6.packed;
}

__device__ __forceinline__ nvfp4_scale_t select_scale(const ScalePair &scales,
                                                      const bool pick_map4) {
  if (pick_map4) {
    return scales.map4;
  }
  return scales.map6;
}

__device__ __forceinline__ void cp_async_cg_16(void *dst, const void *src) {
#if (defined __CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  const uint32_t dst_smem_ptr = __cvta_generic_to_shared(dst);
  const uint64_t src_gmem_ptr = reinterpret_cast<uint64_t>(src);
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(dst_smem_ptr),
               "l"(src_gmem_ptr));
#else
  NVTE_DEVICE_ERROR("cp.async is only supported on SM 8.0+.");
#endif
}

__device__ __forceinline__ void cp_async_commit_group() {
#if (defined __CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm volatile("cp.async.commit_group;\n" ::);
#else
  NVTE_DEVICE_ERROR("cp.async is only supported on SM 8.0+.");
#endif
}

template <int N>
__device__ __forceinline__ void cp_async_wait_group() {
#if (defined __CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
#else
  NVTE_DEVICE_ERROR("cp.async is only supported on SM 8.0+.");
#endif
}

template <typename IType>
__device__ void load_stage_to_shared_async(const IType *input, IType *tile, const size_t rows,
                                           const size_t cols, const size_t stage_row,
                                           const size_t tile_col) {
  constexpr int vec_elems = 16 / sizeof(IType);
  constexpr int vecs_per_row = kTileCols / vec_elems;
  constexpr int vecs = kStageRows * vecs_per_row;
  using TileVec = Vec<IType, vec_elems>;

  for (int idx = threadIdx.x; idx < vecs; idx += blockDim.x) {
    const int local_row = idx / vecs_per_row;
    const int local_vec_col = idx - local_row * vecs_per_row;
    const int local_col = local_vec_col * vec_elems;
    const size_t global_row = stage_row + local_row;
    const size_t global_col = tile_col + local_col;
    IType *stage_ptr = &tile[local_row * kTileCols + local_col];

    if (global_row < rows && global_col + vec_elems <= cols) {
      cp_async_cg_16(stage_ptr, &input[global_row * cols + global_col]);
    } else {
      TileVec vec;
      vec.clear();
#pragma unroll
      for (int i = 0; i < vec_elems; ++i) {
        if (global_row < rows && global_col + i < cols) {
          vec.data.elt[i] = input[global_row * cols + global_col + i];
        }
      }
      vec.store_to(stage_ptr);
    }
  }
}

template <bool USE_2D_QUANTIZATION, bool ROW_SCALED_NVFP4, typename Cfg, int E4M3_MAX,
          typename IType>
__device__ void quantize_stage_rowwise(const IType *tile, fp4e2m1x2 *output, nvfp4_scale_t *scales,
                                       const float *amax, const size_t rows, const size_t cols,
                                       const size_t stage_row, const size_t tile_col,
                                       const size_t scale_stride) {
  constexpr int groups = kStageRows * kTileColGroups;
  // Without an amax, the global amax defaults to E4M3_MAX * fp4_max (encode scale 1).
  float tensor_amax = static_cast<float>(E4M3_MAX * detail::TypeExtrema<fp4e2m1>::max);
  GlobalScales tensor_scales{};
  if constexpr (!ROW_SCALED_NVFP4) {
    if (amax != nullptr) {
      tensor_amax = amax[0];
    }
    tensor_scales = compute_global_scales<E4M3_MAX>(tensor_amax);
  }
  for (int group = threadIdx.x; group < groups; group += blockDim.x) {
    // 1D: consecutive lanes take consecutive groups of a row, so each warp stores whole 32 B
    // output sectors and its shared memory reads are at most 2-way conflicted for 16-bit inputs.
    // 2D: the 16x16 block reductions shuffle across 16 consecutive lanes, which must therefore
    // hold 16 consecutive rows of the same column group.
    const int local_row = USE_2D_QUANTIZATION ? group % kStageRows : group / kTileColGroups;
    const int local_col_group = USE_2D_QUANTIZATION ? group / kStageRows : group % kTileColGroups;
    const int local_col = local_col_group * kGroupSize;
    const size_t global_row = stage_row + local_row;
    const size_t global_col = tile_col + local_col;
    if (global_row >= rows || global_col >= cols) {
      continue;
    }

    float x0[8];
    float x1[8];
    float group_amax = 0.0f;
    load_row_group(tile, local_row, local_col, x0, x1, &group_amax);

    float block_amax = group_amax;
    if constexpr (USE_2D_QUANTIZATION) {
      block_amax = reduce_group_max_16(group_amax);
    }

    float global_amax = tensor_amax;
    GlobalScales global_scales = tensor_scales;
    if constexpr (ROW_SCALED_NVFP4) {
      if (amax != nullptr) {
        global_amax = amax[global_row];
      }
      global_scales = compute_global_scales<E4M3_MAX>(global_amax);
    }

    const ScalePair scale_pair = compute_scale_pair(block_amax, global_scales);
    CandidatePair candidates = make_candidates<Cfg, E4M3_MAX>(x0, x1, scale_pair, global_amax);

    float err_map4 = candidates.map4.err;
    float err_map6 = candidates.map6.err;
    if constexpr (USE_2D_QUANTIZATION) {
      err_map4 = reduce_group_sum_16(err_map4);
      err_map6 = reduce_group_sum_16(err_map6);
    }

    const bool pick_map4 = err_map4 < err_map6;
    const nvfp4_scale_t selected_scale = select_scale(scale_pair, pick_map4);
    const uint32_t *selected = select_packed(candidates, pick_map4);

    const size_t global_col_group = global_col / kGroupSize;
    scales[global_row * scale_stride + global_col_group] = selected_scale;
    store_packed_group(selected, &output[(global_row * cols + global_col) / 2]);
  }
}

template <bool USE_2D_QUANTIZATION, typename Cfg, int E4M3_MAX, typename IType>
__device__ void quantize_stage_colwise(const IType *tile, fp4e2m1x2 *output_t,
                                       nvfp4_scale_t *scales_t, const float *amax,
                                       const size_t rows, const size_t cols, const size_t stage_row,
                                       const size_t tile_col, const size_t scale_stride_t) {
  constexpr int groups = kStageRowGroups * kTileCols;
  // Without an amax, the global amax defaults to E4M3_MAX * fp4_max (encode scale 1).
  float global_amax = static_cast<float>(E4M3_MAX * detail::TypeExtrema<fp4e2m1>::max);
  if (amax != nullptr) {
    global_amax = amax[0];
  }
  const GlobalScales global_scales = compute_global_scales<E4M3_MAX>(global_amax);
  for (int group = threadIdx.x; group < groups; group += blockDim.x) {
    const int local_row_group = group / kTileCols;
    const int local_col = group - local_row_group * kTileCols;
    const int local_row = local_row_group * kGroupSize;
    const size_t global_row = stage_row + local_row;
    const size_t global_col = tile_col + local_col;
    if (global_row >= rows || global_col >= cols) {
      continue;
    }

    float x0[8];
    float x1[8];
    float group_amax = 0.0f;
    load_col_group(tile, local_row, local_col, x0, x1, &group_amax);

    float block_amax = group_amax;
    if constexpr (USE_2D_QUANTIZATION) {
      block_amax = reduce_group_max_16(group_amax);
    }

    const ScalePair scale_pair = compute_scale_pair(block_amax, global_scales);
    CandidatePair candidates = make_candidates<Cfg, E4M3_MAX>(x0, x1, scale_pair, global_amax);

    float err_map4 = candidates.map4.err;
    float err_map6 = candidates.map6.err;
    if constexpr (USE_2D_QUANTIZATION) {
      err_map4 = reduce_group_sum_16(err_map4);
      err_map6 = reduce_group_sum_16(err_map6);
    }

    const bool pick_map4 = err_map4 < err_map6;
    const nvfp4_scale_t selected_scale = select_scale(scale_pair, pick_map4);
    const uint32_t *selected = select_packed(candidates, pick_map4);

    const size_t global_row_group = global_row / kGroupSize;
    scales_t[global_col * scale_stride_t + global_row_group] = selected_scale;
    store_packed_group(selected, &output_t[(global_col * rows + global_row) / 2]);
  }
}

// Shared kernel body reused by both the statically-instantiated __global__
// (quantize_4over6_kernel below) and the NVRTC entry point
// (rtc/quantize_4over6.cu).
template <bool USE_2D_QUANTIZATION, bool RETURN_IDENTITY, bool RETURN_TRANSPOSE,
          bool ROW_SCALED_NVFP4, typename Cfg, int E4M3_MAX, typename IType>
__device__ __forceinline__ void quantize_4over6_body(
    const IType *input, fp4e2m1x2 *output, fp4e2m1x2 *output_t, nvfp4_scale_t *scales,
    nvfp4_scale_t *scales_t, const float *amax_rowwise, const float *amax_colwise,
    const size_t rows, const size_t cols, const size_t scale_stride, const size_t scale_stride_t,
    const float *noop) {
#if (defined __CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
  if (noop != nullptr && noop[0] == 1.0f) {
    return;
  }

  extern __shared__ char dynamic_shmem[];
  auto *tiles = reinterpret_cast<IType *>(dynamic_shmem);
  const size_t tile_col = blockIdx.x * kTileCols;
  const size_t tile_row = blockIdx.y * kTileRows;

  IType *stage_tiles[kPipelineStages];
#pragma unroll
  for (int stage = 0; stage < kPipelineStages; ++stage) {
    stage_tiles[stage] = &tiles[stage * kStageRows * kTileCols];
  }

  load_stage_to_shared_async(input, stage_tiles[0], rows, cols, tile_row, tile_col);
  cp_async_commit_group();
  cp_async_wait_group<0>();
  __syncthreads();

  for (int stage = 0; stage < kPipelineStages; ++stage) {
    const int next_stage = stage + 1;
    if (next_stage < kPipelineStages) {
      const size_t next_stage_row = tile_row + next_stage * kStageRows;
      load_stage_to_shared_async(input, stage_tiles[next_stage], rows, cols, next_stage_row,
                                 tile_col);
      cp_async_commit_group();
    }

    const size_t stage_row = tile_row + stage * kStageRows;
    IType *stage_tile = stage_tiles[stage];

    if constexpr (RETURN_IDENTITY) {
      quantize_stage_rowwise<USE_2D_QUANTIZATION, ROW_SCALED_NVFP4, Cfg, E4M3_MAX>(
          stage_tile, output, scales, amax_rowwise, rows, cols, stage_row, tile_col, scale_stride);
    }

    if constexpr (RETURN_TRANSPOSE) {
      const float *columnwise_amax = amax_colwise;
      if (columnwise_amax == nullptr) {
        columnwise_amax = amax_rowwise;
      }
      quantize_stage_colwise<USE_2D_QUANTIZATION, Cfg, E4M3_MAX>(
          stage_tile, output_t, scales_t, columnwise_amax, rows, cols, stage_row, tile_col,
          scale_stride_t);
    }

    if (next_stage < kPipelineStages) {
      cp_async_wait_group<0>();
      __syncthreads();
    }
  }
#else
  NVTE_DEVICE_ERROR("sm_100 or higher is required.");
#endif
}

// Statically-instantiated entry point (NVTE_BUILD_LEGACY_STATIC_NVFP4 fallback).
template <bool USE_2D_QUANTIZATION, bool RETURN_IDENTITY, bool RETURN_TRANSPOSE,
          bool ROW_SCALED_NVFP4, typename Cfg, int E4M3_MAX, typename IType>
__global__ void __launch_bounds__(kThreads)
    quantize_4over6_kernel(const IType *input, fp4e2m1x2 *output, fp4e2m1x2 *output_t,
                           nvfp4_scale_t *scales, nvfp4_scale_t *scales_t,
                           const float *amax_rowwise, const float *amax_colwise, const size_t rows,
                           const size_t cols, const size_t scale_stride,
                           const size_t scale_stride_t, const float *noop) {
  quantize_4over6_body<USE_2D_QUANTIZATION, RETURN_IDENTITY, RETURN_TRANSPOSE, ROW_SCALED_NVFP4,
                       Cfg, E4M3_MAX, IType>(input, output, output_t, scales, scales_t,
                                             amax_rowwise, amax_colwise, rows, cols, scale_stride,
                                             scale_stride_t, noop);
}

}  // namespace quantize_4over6_kernel

#endif  // FP4_TYPE_SUPPORTED

}  // namespace nvfp4
}  // namespace dispatch
}  // namespace transformer_engine

#endif  // TRANSFORMER_ENGINE_QUANTIZE_4OVER6_KERNEL_CUH_
