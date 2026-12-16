/*************************************************************************
 * Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * See LICENSE for license information.
 ************************************************************************/

/*! \file stochastic_rounding.cuh
 *  \brief Shared Philox4x32 RNG state helpers and FP32 -> 16-bit (BF16/FP16) stochastic
 *         rounding primitives following TE's satfinite convention.
 */

#ifndef TRANSFORMER_ENGINE_COMMON_UTIL_STOCHASTIC_ROUNDING_CUH_
#define TRANSFORMER_ENGINE_COMMON_UTIL_STOCHASTIC_ROUNDING_CUH_

#include <cuda_runtime.h>

#include <cstdint>
#include <type_traits>

#include "../common.h"
#include "../utils.cuh"
#include "curanddx.hpp"

namespace transformer_engine {
namespace stochastic_rounding {

using PhiloxRng =
    transformer_engine::curanddx::detail::philox4x32_native_state<NVTE_BUILD_NUM_PHILOX_ROUNDS>;

// RNG state passed by value to SR CUDA kernels.
// When device_ptr != nullptr (CUDA graph capture or device NVTETensor), (seed, offset) are read
// from device memory on every launch/replay. When device_ptr == nullptr (eager launches with a
// host NVTETensor), (seed, offset) are passed directly as kernel arguments, avoiding device
// allocation, nvte_extract_seed_and_offset<<<1, 1>>>, and per-block global RNG loads.
struct PhiloxRngState {
  const uint64_t *device_ptr = nullptr;
  uint64_t seed = 0;
  uint64_t offset = 0;
};

// Validate a 2-element INT64 NVTETensor [seed, offset] and resolve whether it resides in device
// memory (CUDA graph / device C API) or host memory (eager zero-allocation fast path).
inline PhiloxRngState resolve_philox_rng_state(const Tensor *rng_state) {
  NVTE_CHECK(rng_state->dtype() == DType::kInt64,
             "RNG state tensor must have dtype Int64, but got ", to_string(rng_state->dtype()));
  NVTE_CHECK(rng_state->data.shape == Shape{2}, "RNG state tensor must have shape [2], but got ",
             rng_state->data.shape);
  NVTE_CHECK(rng_state->data.dptr != nullptr, "RNG state tensor has null data pointer.");
  cudaPointerAttributes attr;
  const cudaError_t err = cudaPointerGetAttributes(&attr, rng_state->data.dptr);
  if (err == cudaSuccess &&
      (attr.type == cudaMemoryTypeDevice || attr.type == cudaMemoryTypeManaged)) {
    return PhiloxRngState{reinterpret_cast<const uint64_t *>(rng_state->data.dptr), 0u, 0u};
  }
  if (err != cudaSuccess) {
    // Clear sticky error if an unregistered host pointer triggered an error on older runtimes.
    cudaGetLastError();
  }
  if (err == cudaSuccess &&
      (attr.type == cudaMemoryTypeHost || attr.type == cudaMemoryTypeUnregistered)) {
    const auto *host_ptr = reinterpret_cast<const uint64_t *>(rng_state->data.dptr);
    return PhiloxRngState{nullptr, host_ptr[0], host_ptr[1]};
  }
  NVTE_ERROR("Unsupported memory type for RNG state tensor.");
}

// Initialize per-thread Philox4x32 state for the given subsequence.
__device__ __forceinline__ void init_philox_rng(PhiloxRng &rng, const PhiloxRngState &rng_state,
                                                const uint64_t subsequence) {
  const size_t rng_seed = static_cast<size_t>(
      rng_state.device_ptr != nullptr ? rng_state.device_ptr[0] : rng_state.seed);
  const size_t rng_offset = static_cast<size_t>(
      rng_state.device_ptr != nullptr ? rng_state.device_ptr[1] : rng_state.offset);
  rng.init(rng_seed, static_cast<size_t>(subsequence), rng_offset);
}

// Unpack two 32-bit Philox words into four independent 16-bit random values.
__device__ __forceinline__ void unpack_pair_to_4x16(const uint32_t w0, const uint32_t w1,
                                                    uint32_t (&out)[4]) {
  out[0] = w0 & 0xFFFFu;
  out[1] = w0 >> 16;
  out[2] = w1 & 0xFFFFu;
  out[3] = w1 >> 16;
}

// Half-rate 16-bit Philox stream: calls Philox4x32 generate4() once per 8 elements (two 4-element
// draws), caching the upper 64 bits in two uint32 registers. Strictly preserves TE's
// NVTE_BUILD_NUM_PHILOX_ROUNDS Philox4x32 convention while halving RNG ALU cost and keeping
// register pressure low.
struct PhiloxStream16 {
  uint2 cached_zw{0u, 0u};
  bool has_cached = false;

  __device__ __forceinline__ void next4(PhiloxRng &rng, uint32_t (&out)[4]) {
    if (!has_cached) {
      const uint4 rand4 = rng.generate4();
      unpack_pair_to_4x16(rand4.x, rand4.y, out);
      cached_zw.x = rand4.z;
      cached_zw.y = rand4.w;
      has_cached = true;
    } else {
      unpack_pair_to_4x16(cached_zw.x, cached_zw.y, out);
      has_cached = false;
    }
  }
};

// Unbiased FP32 -> BF16 stochastic rounding using 16 random bits (in lower 16 bits of rand16).
// Follows TE's satfinite SR convention: unbiased across [-BF16_MAX, BF16_MAX], saturates finite
// values strictly above BF16_MAX to +/-BF16_MAX, and preserves +/-Inf and quiet NaNs.
__device__ __forceinline__ bf16 stochastic_round_fp32_to_bf16(const float x,
                                                              const uint32_t rand16) {
  const uint32_t u32 = __float_as_uint(x);
  const uint32_t abs_u32 = u32 & 0x7FFFFFFFu;
  // Adding rand16 when abs_u32 < 0x7F7F0000 (|x| < BF16_MAX) cannot overflow into +/-Inf or
  // touch the sign bit; for finite |x| >= BF16_MAX, +/-Inf, and NaN, rounded == u32.
  const uint32_t rounded = (abs_u32 < 0x7F7F0000u) ? (u32 + (rand16 & 0xFFFFu)) : u32;
  uint16_t hi = static_cast<uint16_t>(rounded >> 16);
  if (abs_u32 > 0x7F800000u) {
    hi |= 0x0040u;  // Ensure quiet NaN if payload lived only in lower 16 bits.
  }
  return __ushort_as_bfloat16(hi);
}

// Unbiased FP32 -> FP16 stochastic rounding using 16 random bits (in lower 16 bits of rand16).
// Follows TE's satfinite SR convention: unbiased across [-FP16_MAX, FP16_MAX] (normal, subnormal,
// and underflow-to-zero), saturates finite values with |x| >= 65504 to +/-FP16_MAX, and preserves
// -0.0, +/-Inf, and quiet NaNs.
__device__ __forceinline__ fp16 stochastic_round_fp32_to_fp16(const float x,
                                                              const uint32_t rand16) {
  const uint32_t u32 = __float_as_uint(x);
  const uint16_t sign16 = static_cast<uint16_t>((u32 >> 16) & 0x8000u);
  const uint32_t abs_u32 = u32 & 0x7FFFFFFFu;
  // Fast path: normal FP16 range [2^-14 (0x38800000), 65504.0f (0x477FE000)).
  if (__builtin_expect(abs_u32 >= 0x38800000u && abs_u32 < 0x477FE000u, 1)) {
    const uint32_t rounded = abs_u32 + (rand16 & 0x1FFFu);
    const uint16_t mag16 = static_cast<uint16_t>((rounded >> 13) - (112u << 10));
    return __ushort_as_half(sign16 | mag16);
  }
  if (abs_u32 >= 0x7F800000u) {
    return __ushort_as_half(sign16 | ((abs_u32 > 0x7F800000u) ? 0x7E00u : 0x7C00u));
  }
  if (abs_u32 >= 0x477FE000u) {
    // 0x477FE000 == 65504.0f (FP16_MAX); saturate finite magnitudes >= FP16_MAX to +/-FP16_MAX.
    return __ushort_as_half(sign16 | 0x7BFFu);
  }
  // Subnormal & underflow range [0, 2^-14): uniform grid with step 2^-24.
  const float scaled = fabsf(x) * 16777216.0f;  // [0, 1024)
  const float base = floorf(scaled);            // exact integer in [0, 1023]
  const float frac = scaled - base;             // exact in [0, 1)
  const float u = (static_cast<float>(rand16 & 0xFFFFu) + 0.5f) * (1.0f / 65536.0f);
  const uint16_t bits16 = static_cast<uint16_t>(base) + static_cast<uint16_t>(u < frac);
  return __ushort_as_half(sign16 | bits16);
}

template <typename PARAM_T>
__device__ __forceinline__ PARAM_T stochastic_round_fp32_to_16bit(const float x,
                                                                  const uint32_t rand16) {
  if constexpr (std::is_same_v<PARAM_T, bf16>) {
    return stochastic_round_fp32_to_bf16(x, rand16);
  } else if constexpr (std::is_same_v<PARAM_T, fp16>) {
    return stochastic_round_fp32_to_fp16(x, rand16);
  } else {
    static_assert(std::is_same_v<PARAM_T, bf16> || std::is_same_v<PARAM_T, fp16>,
                  "Stochastic rounding is only supported for BF16 and FP16 parameters.");
  }
}

// Stochastically round 4 FP32 values to 16-bit (BF16/FP16) and pack into a 64-bit uint2.
template <typename PARAM_T>
__device__ __forceinline__ uint2 stochastic_round_fp32_to_16bit_x4(const float (&in)[4],
                                                                   const uint32_t (&r16)[4]) {
  uint16_t h[4];
#pragma unroll
  for (int ii = 0; ii < 4; ii++) {
    const PARAM_T v = stochastic_round_fp32_to_16bit<PARAM_T>(in[ii], r16[ii]);
    if constexpr (std::is_same_v<PARAM_T, bf16>) {
      h[ii] = __bfloat16_as_ushort(v);
    } else if constexpr (std::is_same_v<PARAM_T, fp16>) {
      h[ii] = __half_as_ushort(v);
    } else {
      static_assert(std::is_same_v<PARAM_T, bf16> || std::is_same_v<PARAM_T, fp16>,
                    "Stochastic rounding is only supported for BF16 and FP16 parameters.");
    }
  }
  uint2 raw;
  raw.x = (static_cast<uint32_t>(h[1]) << 16) | static_cast<uint32_t>(h[0]);
  raw.y = (static_cast<uint32_t>(h[3]) << 16) | static_cast<uint32_t>(h[2]);
  return raw;
}

// Reconstruct a 31-bit FP32 value from the self-contained SR remainder layout:
//   p_rem[15]   = stochastic-rounding carry bit added to truncated BF16 bits
//   p_rem[14:0] = upper 15 bits (lo15) of the 16-bit FP32 remainder
__device__ __forceinline__ float reconstruct_bf16_remainder_sr(const int16_t p_bf16,
                                                               const int16_t p_rem) {
  const uint32_t raw = static_cast<uint16_t>(p_rem);
  const uint32_t carry = raw >> 15;
  const uint32_t lo15 = raw & 0x7FFFu;
  const uint32_t hi = (static_cast<uint32_t>(static_cast<uint16_t>(p_bf16)) - carry) & 0xFFFFu;
  return __uint_as_float((hi << 16) | (lo15 << 1));
}

// Two-stage unbiased stochastic rounding into the self-contained 31-bit remainder format:
//   1. Stochastically round bit 0 to obtain an unbiased 31-bit float (22-bit mantissa),
//      guarding max finite FP32 (0x7F7FFFFF) against overflowing to Inf.
//   2. Independently stochastically round the upper 15 remainder bits (lo15) to BF16 with
//      P(carry = 1 | u32_even) = lo15 / 32768 for all values in [-BF16_MAX, BF16_MAX].
//      By iterated expectation, E[bf16(hi + carry)] == E[u32_even] == x.
//   3. Mirroring TE's satfinite SR convention, finite values with |x| >= BF16_MAX clamp carry = 0
//      so the model-visible BF16 value saturates to +/-BF16_MAX instead of +/-Inf while (p, rem)
//      preserves the finite 31-bit master.
__device__ __forceinline__ void split_bf16_remainder_sr(const float x, const uint32_t rand16,
                                                        int16_t &out_p, int16_t &out_rem) {
  const uint32_t u32 = __float_as_uint(x);
  const uint32_t abs_u32 = u32 & 0x7FFFFFFFu;
  const bool is_finite = abs_u32 < 0x7F800000u;
  const uint32_t add_bit0 = (abs_u32 < 0x7F7FFFFFu) ? (rand16 & 1u) : 0u;
  const uint32_t u32_even = is_finite ? ((u32 + add_bit0) & ~1u) : u32;
  uint32_t hi = u32_even >> 16;
  const uint32_t lo15 = is_finite ? ((u32_even >> 1) & 0x7FFFu) : 0u;
  const uint32_t rand15 = (rand16 >> 1) & 0x7FFFu;
  // When abs_u32 == 0x7F7EFFFF and add_bit0 == 1, u32_even == 0x7F7F0000 has lo15 == 0,
  // so (lo15 + rand15) >> 15 == 0; thus abs_u32 < 0x7F7F0000 is bit-identical to
  // (hi & 0x7FFF) < 0x7F7F without a serial dependency on u32_even.
  const uint32_t carry = (abs_u32 < 0x7F7F0000u) ? ((lo15 + rand15) >> 15) : 0u;
  if (abs_u32 > 0x7F800000u) {
    hi |= 0x0040u;  // Ensure quiet NaN if payload lived only in lower 16 bits.
  }
  out_p = static_cast<int16_t>(hi + carry);
  out_rem = static_cast<int16_t>((carry << 15) | lo15);
}

}  // namespace stochastic_rounding
}  // namespace transformer_engine

#endif  // TRANSFORMER_ENGINE_COMMON_UTIL_STOCHASTIC_ROUNDING_CUH_
