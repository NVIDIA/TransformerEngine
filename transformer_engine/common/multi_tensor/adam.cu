/*************************************************************************
 * Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * See LICENSE for license information.
 ************************************************************************/

#include <assert.h>
#include <cuda_fp8.h>
#include <transformer_engine/multi_tensor.h>
#include <transformer_engine/transformer_engine.h>

#include <algorithm>
#include <cstdint>

#include "../util/curanddx.hpp"
#include "../utils.cuh"
#include "multi_tensor_apply.cuh"

namespace transformer_engine {
namespace multi_tensor_adam {

#define BLOCK_SIZE 512
#define ILP 4
#define THREADS_PER_WARP 32

typedef enum {
  ADAM_MODE_0 = 0,  // L2 regularization mode
  ADAM_MODE_1 = 1   // Decoupled weight decay mode(AdamW)
} adamMode_t;

using MATH_T = float;
using fp8e4m3 = __nv_fp8_e4m3;
using fp8e5m2 = __nv_fp8_e5m2;
using PhiloxRng =
    transformer_engine::curanddx::detail::philox4x32_native_state<NVTE_BUILD_NUM_PHILOX_ROUNDS>;

// RNG state passed by value to Adam kernels.
// When device_ptr != nullptr (CUDA graph capture or device NVTETensor), (seed, offset) are read
// from device memory on every launch/replay. When device_ptr == nullptr (eager launches with a
// host NVTETensor), (seed, offset) are passed directly as kernel arguments, avoiding device
// allocation, nvte_extract_seed_and_offset<<<1, 1>>>, and global-memory RNG loads.
struct AdamRngState {
  const uint64_t *device_ptr = nullptr;
  uint64_t seed = 0;
  uint64_t offset = 0;
};

// Initialize per-thread Philox4x32 state with a subsequence unique across both multi-tensor
// launches (start_tensor_this_launch + tensor_loc) and threads within a tensor.
__device__ __forceinline__ void init_adam_philox(PhiloxRng &rng, const AdamRngState &rng_state,
                                                 const int start_tensor_this_launch,
                                                 const int64_t tensor_loc,
                                                 const int64_t chunk_idx) {
  const uint64_t global_tensor_idx = static_cast<uint64_t>(start_tensor_this_launch + tensor_loc);
  const uint64_t thread_in_tensor =
      static_cast<uint64_t>(chunk_idx) * static_cast<uint64_t>(blockDim.x) +
      static_cast<uint64_t>(threadIdx.x);
  const size_t rng_sequence = (global_tensor_idx << 32) ^ thread_in_tensor;
  const size_t rng_seed = static_cast<size_t>(
      rng_state.device_ptr != nullptr ? rng_state.device_ptr[0] : rng_state.seed);
  const size_t rng_offset = static_cast<size_t>(
      rng_state.device_ptr != nullptr ? rng_state.device_ptr[1] : rng_state.offset);
  rng.init(rng_seed, rng_sequence, rng_offset);
}

// Unpack two 32-bit Philox words into four independent 16-bit random values.
__device__ __forceinline__ void unpack_pair_to_4x16(const uint32_t w0, const uint32_t w1,
                                                    uint32_t (&out)[4]) {
  out[0] = w0 & 0xFFFFu;
  out[1] = w0 >> 16;
  out[2] = w1 & 0xFFFFu;
  out[3] = w1 >> 16;
}

// Half-rate 16-bit Philox stream: calls Philox4x32 generate4() once per 8 elements (two ILP=4
// iterations), caching the upper 64 bits in two uint32 registers. Strictly preserves TE's
// NVTE_BUILD_NUM_PHILOX_ROUNDS Philox4x32 convention while halving RNG ALU cost and keeping
// register pressure within the 3-blocks/SM (<=40 regs/thread) occupancy tier.
struct AdamPhilox16 {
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
// +/-Inf and quiet NaNs.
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

// Two-stage unbiased stochastic rounding into the self-contained 31-bit remainder format:
//   1. Stochastically round bit 0 to obtain an unbiased 31-bit float (22-bit mantissa),
//      guarding max finite FP32 (0x7F7FFFFF) against overflowing to Inf.
//   2. Independently stochastically round the upper 15 remainder bits (lo15) to BF16
//      with P(carry = 1 | u32_even) = lo15 / 32768 for all values in [-BF16_MAX, BF16_MAX].
//      By iterated expectation, E[bf16(hi + carry)] == E[u32_even] == x.
//   3. Mirroring TE's satfinite SR convention, finite masters with |x| > BF16_MAX
//      ((hi & 0x7FFF) == 0x7F7F) clamp carry = 0 so the model-visible BF16 parameter
//      saturates to +/-BF16_MAX instead of becoming +/-Inf, while (p, rem) still preserves
//      the finite 31-bit master.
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

template <typename T>
__device__ __forceinline__ bool is_vec4_aligned(const T *ptr) {
  constexpr uintptr_t kAlignMask = sizeof(T) * ILP - 1;
  return (reinterpret_cast<uintptr_t>(ptr) & kAlignMask) == 0;
}

template <typename T>
__device__ __forceinline__ void load_vec4_as_float(const T *ptr, float (&out)[ILP]) {
  static_assert(ILP == 4, "Vectorized Adam helpers require ILP == 4.");
  if constexpr (std::is_same_v<T, float>) {
    const float4 v = *reinterpret_cast<const float4 *>(ptr);
    out[0] = v.x;
    out[1] = v.y;
    out[2] = v.z;
    out[3] = v.w;
  } else if constexpr (std::is_same_v<T, bf16>) {
    const uint2 raw = *reinterpret_cast<const uint2 *>(ptr);
    const float2 f01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&raw.x));
    const float2 f23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&raw.y));
    out[0] = f01.x;
    out[1] = f01.y;
    out[2] = f23.x;
    out[3] = f23.y;
  } else if constexpr (std::is_same_v<T, fp16>) {
    const uint2 raw = *reinterpret_cast<const uint2 *>(ptr);
    const float2 f01 = __half22float2(*reinterpret_cast<const __half2 *>(&raw.x));
    const float2 f23 = __half22float2(*reinterpret_cast<const __half2 *>(&raw.y));
    out[0] = f01.x;
    out[1] = f01.y;
    out[2] = f23.x;
    out[3] = f23.y;
  } else {
    static_assert(std::is_same_v<T, float> || std::is_same_v<T, bf16> || std::is_same_v<T, fp16>,
                  "load_vec4_as_float only supports float, bf16, and fp16.");
  }
}

template <typename T>
__device__ __forceinline__ void store_vec4_from_float(T *ptr, const float (&in)[ILP]) {
  static_assert(ILP == 4, "Vectorized Adam helpers require ILP == 4.");
  if constexpr (std::is_same_v<T, float>) {
    *reinterpret_cast<float4 *>(ptr) = make_float4(in[0], in[1], in[2], in[3]);
  } else if constexpr (std::is_same_v<T, bf16>) {
    const __nv_bfloat162 b01 = __float22bfloat162_rn(make_float2(in[0], in[1]));
    const __nv_bfloat162 b23 = __float22bfloat162_rn(make_float2(in[2], in[3]));
    uint2 raw;
    raw.x = *reinterpret_cast<const uint32_t *>(&b01);
    raw.y = *reinterpret_cast<const uint32_t *>(&b23);
    *reinterpret_cast<uint2 *>(ptr) = raw;
  } else if constexpr (std::is_same_v<T, fp16>) {
    const __half2 h01 = __float22half2_rn(make_float2(in[0], in[1]));
    const __half2 h23 = __float22half2_rn(make_float2(in[2], in[3]));
    uint2 raw;
    raw.x = *reinterpret_cast<const uint32_t *>(&h01);
    raw.y = *reinterpret_cast<const uint32_t *>(&h23);
    *reinterpret_cast<uint2 *>(ptr) = raw;
  } else {
    static_assert(std::is_same_v<T, float> || std::is_same_v<T, bf16> || std::is_same_v<T, fp16>,
                  "store_vec4_from_float only supports float, bf16, and fp16.");
  }
}

__device__ __forceinline__ void load_vec4_i16(const int16_t *ptr, int16_t (&out)[ILP]) {
  static_assert(ILP == 4, "Vectorized Adam helpers require ILP == 4.");
  const uint2 raw = *reinterpret_cast<const uint2 *>(ptr);
  out[0] = static_cast<int16_t>(raw.x & 0xFFFFu);
  out[1] = static_cast<int16_t>(raw.x >> 16);
  out[2] = static_cast<int16_t>(raw.y & 0xFFFFu);
  out[3] = static_cast<int16_t>(raw.y >> 16);
}

__device__ __forceinline__ void store_vec4_i16(int16_t *ptr, const int16_t (&in)[ILP]) {
  static_assert(ILP == 4, "Vectorized Adam helpers require ILP == 4.");
  uint2 raw;
  raw.x = (static_cast<uint32_t>(static_cast<uint16_t>(in[1])) << 16) |
          static_cast<uint32_t>(static_cast<uint16_t>(in[0]));
  raw.y = (static_cast<uint32_t>(static_cast<uint16_t>(in[3])) << 16) |
          static_cast<uint32_t>(static_cast<uint16_t>(in[2]));
  *reinterpret_cast<uint2 *>(ptr) = raw;
}

template <typename PARAM_T>
__device__ __forceinline__ void store_vec4_sr_16bit(PARAM_T *ptr, const float (&in)[ILP],
                                                    const uint32_t (&r16)[ILP]) {
  static_assert(ILP == 4, "Vectorized Adam helpers require ILP == 4.");
  uint16_t h[ILP];
#pragma unroll
  for (int ii = 0; ii < ILP; ii++) {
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
  *reinterpret_cast<uint2 *>(ptr) = raw;
}

__device__ __forceinline__ void adam_update_vec4(MATH_T (&r_g)[ILP], MATH_T (&r_p)[ILP],
                                                 MATH_T (&r_m)[ILP], MATH_T (&r_v)[ILP],
                                                 const float beta1, const float beta2,
                                                 const float beta1_correction,
                                                 const float beta2_correction, const float epsilon,
                                                 const float lr, const adamMode_t mode,
                                                 const float decay) {
  if (mode == ADAM_MODE_0) {  // L2 regularization
#pragma unroll
    for (int ii = 0; ii < ILP; ii++) {
      r_g[ii] = r_g[ii] + (decay * r_p[ii]);
      r_m[ii] = beta1 * r_m[ii] + (1 - beta1) * r_g[ii];
      r_v[ii] = beta2 * r_v[ii] + (1 - beta2) * r_g[ii] * r_g[ii];
      const MATH_T next_m_unbiased = r_m[ii] / beta1_correction;
      const MATH_T next_v_unbiased = r_v[ii] / beta2_correction;
      const MATH_T denom = sqrtf(next_v_unbiased) + epsilon;
      const MATH_T update = next_m_unbiased / denom;
      r_p[ii] = r_p[ii] - (lr * update);
    }
  } else {  // ADAM_MODE_1: decoupled weight decay (AdamW)
#pragma unroll
    for (int ii = 0; ii < ILP; ii++) {
      r_m[ii] = beta1 * r_m[ii] + (1 - beta1) * r_g[ii];
      r_v[ii] = beta2 * r_v[ii] + (1 - beta2) * r_g[ii] * r_g[ii];
      const MATH_T next_m_unbiased = r_m[ii] / beta1_correction;
      const MATH_T next_v_unbiased = r_v[ii] / beta2_correction;
      const MATH_T denom = sqrtf(next_v_unbiased) + epsilon;
      const MATH_T update = (next_m_unbiased / denom) + (decay * r_p[ii]);
      r_p[ii] = r_p[ii] - (lr * update);
    }
  }
}

inline AdamRngState resolve_adam_rng_state(const Tensor *rng_state) {
  NVTE_CHECK(rng_state->dtype() == DType::kInt64,
             "RNG state tensor must have dtype Int64, but got ", to_string(rng_state->dtype()));
  NVTE_CHECK(rng_state->data.shape == Shape{2}, "RNG state tensor must have shape [2], but got ",
             rng_state->data.shape);
  NVTE_CHECK(rng_state->data.dptr != nullptr, "RNG state tensor has null data pointer.");
  cudaPointerAttributes attr;
  const cudaError_t err = cudaPointerGetAttributes(&attr, rng_state->data.dptr);
  if (err == cudaSuccess &&
      (attr.type == cudaMemoryTypeDevice || attr.type == cudaMemoryTypeManaged)) {
    return AdamRngState{reinterpret_cast<const uint64_t *>(rng_state->data.dptr), 0u, 0u};
  }
  if (err != cudaSuccess) {
    // Clear sticky error if an unregistered host pointer triggered an error on older runtimes.
    cudaGetLastError();
  }
  if (err == cudaSuccess &&
      (attr.type == cudaMemoryTypeHost || attr.type == cudaMemoryTypeUnregistered)) {
    const auto *host_ptr = reinterpret_cast<const uint64_t *>(rng_state->data.dptr);
    return AdamRngState{nullptr, host_ptr[0], host_ptr[1]};
  }
  NVTE_ERROR("Unsupported memory type for RNG state tensor.");
}

template <typename T>
struct is_fp8 : std::false_type {};

template <>
struct is_fp8<fp8e4m3> : std::true_type {};

template <>
struct is_fp8<fp8e5m2> : std::true_type {};

template <bool is_fp8>
struct FP8Data {
  float scale;
  float *amax_ptr;
  float *scale_inv_ptr;
  float max;
  int warp_id;
};

template <>
struct FP8Data<false> {};

template <typename PARAM_T, typename GRAD_T, typename FULL_T, typename MOMENT_T, typename index_t,
          bool STOCHASTIC_ROUNDING = false>
struct AdamFunctorMaster {
  static constexpr bool is_fp8_type = is_fp8<PARAM_T>::value;
  static_assert(!STOCHASTIC_ROUNDING || std::is_same_v<PARAM_T, bf16> ||
                    std::is_same_v<PARAM_T, fp16>,
                "Stochastic rounding is only supported for BF16 and FP16 parameters.");

  __device__ __forceinline__ void operator()(index_t chunk_size, volatile int *noop_gmem,
                                             TensorListPrefixMetadata<5, is_fp8_type> &tl,
                                             const float beta1, const float beta2,
                                             const float beta1_correction,
                                             const float beta2_correction, const float epsilon,
                                             const float lr, adamMode_t mode, const float decay,
                                             const AdamRngState rng_state = {}) {
    // I'd like this kernel to propagate infs/nans.
    // if(*noop_gmem == 1)
    //   return;

    FP8Data<is_fp8_type> fp8_data;

    index_t tensor_loc;
    index_t chunk_idx;
    tl.resolve_block(blockIdx.x, tensor_loc, chunk_idx);
    index_t n = tl.sizes[tensor_loc];

    GRAD_T *g = reinterpret_cast<GRAD_T *>(tl.addresses[0][tensor_loc]);
    g += chunk_idx * chunk_size;

    PARAM_T *p = reinterpret_cast<PARAM_T *>(tl.addresses[1][tensor_loc]);
    p += chunk_idx * chunk_size;

    MOMENT_T *m = reinterpret_cast<MOMENT_T *>(tl.addresses[2][tensor_loc]);
    m += chunk_idx * chunk_size;

    MOMENT_T *v = reinterpret_cast<MOMENT_T *>(tl.addresses[3][tensor_loc]);
    v += chunk_idx * chunk_size;

    FULL_T *p_master = reinterpret_cast<FULL_T *>(tl.addresses[4][tensor_loc]);
    p_master += chunk_idx * chunk_size;

    n -= chunk_idx * chunk_size;
    const index_t limit = (n < chunk_size) ? n : chunk_size;

    if constexpr (is_fp8_type) {
      float *scale_ptr = reinterpret_cast<float *>(tl.fp8_meta_addresses[0][tensor_loc]);
      fp8_data.scale = scale_ptr != nullptr ? *scale_ptr : 1;
      fp8_data.amax_ptr = reinterpret_cast<float *>(tl.fp8_meta_addresses[1][tensor_loc]);
      fp8_data.scale_inv_ptr = reinterpret_cast<float *>(tl.fp8_meta_addresses[2][tensor_loc]);
      fp8_data.warp_id = threadIdx.x / THREADS_PER_WARP;
      fp8_data.max = 0;
    }

    PhiloxRng rng;
    AdamPhilox16 philox16;
    if constexpr (STOCHASTIC_ROUNDING) {
      init_adam_philox(rng, rng_state, tl.start_tensor_this_launch, tensor_loc, chunk_idx);
    }

    index_t i_start = 0;
    const index_t tile_stride = static_cast<index_t>(blockDim.x) * ILP;

    if constexpr (!is_fp8_type) {
      const bool vec_aligned = is_vec4_aligned(g) && is_vec4_aligned(p) && is_vec4_aligned(m) &&
                               is_vec4_aligned(v) && is_vec4_aligned(p_master);
      if (vec_aligned) {
        for (; i_start + tile_stride <= limit; i_start += tile_stride) {
          const index_t i_base = i_start + static_cast<index_t>(threadIdx.x) * ILP;
          MATH_T r_g[ILP];
          MATH_T r_p[ILP];
          MATH_T r_m[ILP];
          MATH_T r_v[ILP];
          load_vec4_as_float(g + i_base, r_g);
          load_vec4_as_float(p_master + i_base, r_p);
          load_vec4_as_float(m + i_base, r_m);
          load_vec4_as_float(v + i_base, r_v);
          adam_update_vec4(r_g, r_p, r_m, r_v, beta1, beta2, beta1_correction, beta2_correction,
                           epsilon, lr, mode, decay);
          store_vec4_from_float(p_master + i_base, r_p);
          store_vec4_from_float(m + i_base, r_m);
          store_vec4_from_float(v + i_base, r_v);
          if constexpr (STOCHASTIC_ROUNDING) {
            uint32_t r16[ILP];
            philox16.next4(rng, r16);
            store_vec4_sr_16bit(p + i_base, r_p, r16);
          } else {
            store_vec4_from_float(p + i_base, r_p);
          }
        }
      }
    }

    for (; i_start < limit; i_start += tile_stride) {
      MATH_T r_g[ILP];
      MATH_T r_p[ILP];
      MATH_T r_m[ILP];
      MATH_T r_v[ILP];
#pragma unroll
      for (int ii = 0; ii < ILP; ii++) {
        const index_t i = i_start + static_cast<index_t>(threadIdx.x + ii * blockDim.x);
        if (i < limit) {
          r_g[ii] = static_cast<MATH_T>(g[i]);
          r_p[ii] = static_cast<MATH_T>(p_master[i]);
          r_m[ii] = static_cast<MATH_T>(m[i]);
          r_v[ii] = static_cast<MATH_T>(v[i]);
        } else {
          r_g[ii] = MATH_T(0);
          r_p[ii] = MATH_T(0);
          r_m[ii] = MATH_T(0);
          r_v[ii] = MATH_T(0);
        }
      }
      adam_update_vec4(r_g, r_p, r_m, r_v, beta1, beta2, beta1_correction, beta2_correction,
                       epsilon, lr, mode, decay);

      uint32_t r16[ILP] = {0, 0, 0, 0};
      if constexpr (STOCHASTIC_ROUNDING) {
        philox16.next4(rng, r16);
      }

#pragma unroll
      for (int ii = 0; ii < ILP; ii++) {
        const index_t i = i_start + static_cast<index_t>(threadIdx.x + ii * blockDim.x);
        if (i < limit) {
          p_master[i] = static_cast<FULL_T>(r_p[ii]);
          m[i] = static_cast<MOMENT_T>(r_m[ii]);
          v[i] = static_cast<MOMENT_T>(r_v[ii]);
          if constexpr (is_fp8_type) {
            __builtin_assume(fp8_data.max >= 0);
            fp8_data.max = fmaxf(fabsf(r_p[ii]), fp8_data.max);
            p[i] = static_cast<PARAM_T>(r_p[ii] * fp8_data.scale);
          } else if constexpr (STOCHASTIC_ROUNDING) {
            p[i] = stochastic_round_fp32_to_16bit<PARAM_T>(r_p[ii], r16[ii]);
          } else {
            p[i] = static_cast<PARAM_T>(r_p[ii]);
          }
        }
      }
    }

    if constexpr (is_fp8_type) {
      fp8_data.max = transformer_engine::reduce_max<BLOCK_SIZE / THREADS_PER_WARP>(
          fp8_data.max, fp8_data.warp_id);
      if (threadIdx.x == 0) {
        if (fp8_data.amax_ptr != nullptr) {
          transformer_engine::atomicMaxFloat(fp8_data.amax_ptr, fp8_data.max);
        }
        if (fp8_data.scale_inv_ptr != nullptr) {
          *fp8_data.scale_inv_ptr = __frcp_rn(fp8_data.scale);
        }
      }
    }
  }
};

template <typename GRAD_T, typename FULL_T, typename MOMENT_T, typename index_t,
          bool STOCHASTIC_ROUNDING = false>
struct AdamFunctorMasterParamRemainder {
  __device__ __forceinline__ void operator()(index_t chunk_size, volatile int *noop_gmem,
                                             TensorListPrefixMetadata<5> &tl, const float beta1,
                                             const float beta2, const float beta1_correction,
                                             const float beta2_correction, const float epsilon,
                                             const float lr, adamMode_t mode, const float decay,
                                             const AdamRngState rng_state = {}) {
    index_t tensor_loc;
    index_t chunk_idx;
    tl.resolve_block(blockIdx.x, tensor_loc, chunk_idx);
    index_t n = tl.sizes[tensor_loc];

    GRAD_T *g = reinterpret_cast<GRAD_T *>(tl.addresses[0][tensor_loc]);
    g += chunk_idx * chunk_size;

    int16_t *p = reinterpret_cast<int16_t *>(tl.addresses[1][tensor_loc]);
    p += chunk_idx * chunk_size;

    MOMENT_T *m = reinterpret_cast<MOMENT_T *>(tl.addresses[2][tensor_loc]);
    m += chunk_idx * chunk_size;

    MOMENT_T *v = reinterpret_cast<MOMENT_T *>(tl.addresses[3][tensor_loc]);
    v += chunk_idx * chunk_size;

    int16_t *p_remainder = reinterpret_cast<int16_t *>(tl.addresses[4][tensor_loc]);
    p_remainder += chunk_idx * chunk_size;

    n -= chunk_idx * chunk_size;
    const index_t limit = (n < chunk_size) ? n : chunk_size;

    PhiloxRng rng;
    AdamPhilox16 philox16;
    if constexpr (STOCHASTIC_ROUNDING) {
      init_adam_philox(rng, rng_state, tl.start_tensor_this_launch, tensor_loc, chunk_idx);
    }

    auto reconstruct_and_update = [&](MATH_T(&r_g)[ILP], MATH_T(&r_m)[ILP], MATH_T(&r_v)[ILP],
                                      int16_t(&local_p)[ILP], int16_t(&local_p_rem)[ILP]) {
      MATH_T r_p[ILP];
#pragma unroll
      for (int ii = 0; ii < ILP; ii++) {
        if constexpr (STOCHASTIC_ROUNDING) {
          const uint32_t raw = static_cast<uint16_t>(local_p_rem[ii]);
          const uint32_t carry = raw >> 15;
          const uint32_t lo15 = raw & 0x7FFFu;
          const uint32_t hi =
              (static_cast<uint32_t>(static_cast<uint16_t>(local_p[ii])) - carry) & 0xFFFFu;
          r_p[ii] = __uint_as_float((hi << 16) | (lo15 << 1));
        } else {
          int16_t hi = local_p[ii];
          if (local_p_rem[ii] < 0) hi--;  // Undo rounding
          const uint32_t u32 = (static_cast<uint32_t>(static_cast<uint16_t>(hi)) << 16) |
                               static_cast<uint32_t>(static_cast<uint16_t>(local_p_rem[ii]));
          r_p[ii] = __uint_as_float(u32);
        }
      }

      adam_update_vec4(r_g, r_p, r_m, r_v, beta1, beta2, beta1_correction, beta2_correction,
                       epsilon, lr, mode, decay);

      if constexpr (STOCHASTIC_ROUNDING) {
        uint32_t r16[ILP];
        philox16.next4(rng, r16);
#pragma unroll
        for (int ii = 0; ii < ILP; ii++) {
          split_bf16_remainder_sr(r_p[ii], r16[ii], local_p[ii], local_p_rem[ii]);
        }
      } else {
#pragma unroll
        for (int ii = 0; ii < ILP; ii++) {
          const uint32_t u32 = __float_as_uint(r_p[ii]);
          int16_t hi = static_cast<int16_t>(u32 >> 16);
          const int16_t rem = static_cast<int16_t>(u32 & 0xFFFFu);
          if (rem < 0) hi++;  // Round up
          local_p[ii] = hi;
          local_p_rem[ii] = rem;
        }
      }
    };

    index_t i_start = 0;
    const index_t tile_stride = static_cast<index_t>(blockDim.x) * ILP;
    const bool vec_aligned = is_vec4_aligned(g) && is_vec4_aligned(p) && is_vec4_aligned(m) &&
                             is_vec4_aligned(v) && is_vec4_aligned(p_remainder);

    if (vec_aligned) {
      for (; i_start + tile_stride <= limit; i_start += tile_stride) {
        const index_t i_base = i_start + static_cast<index_t>(threadIdx.x) * ILP;
        MATH_T r_g[ILP];
        MATH_T r_m[ILP];
        MATH_T r_v[ILP];
        int16_t local_p[ILP];
        int16_t local_p_rem[ILP];
        load_vec4_as_float(g + i_base, r_g);
        load_vec4_as_float(m + i_base, r_m);
        load_vec4_as_float(v + i_base, r_v);
        load_vec4_i16(p + i_base, local_p);
        load_vec4_i16(p_remainder + i_base, local_p_rem);

        reconstruct_and_update(r_g, r_m, r_v, local_p, local_p_rem);

        store_vec4_i16(p_remainder + i_base, local_p_rem);
        store_vec4_i16(p + i_base, local_p);
        store_vec4_from_float(m + i_base, r_m);
        store_vec4_from_float(v + i_base, r_v);
      }
    }

    for (; i_start < limit; i_start += tile_stride) {
      int16_t local_p[ILP];
      int16_t local_p_rem[ILP];
      MATH_T r_g[ILP];
      MATH_T r_m[ILP];
      MATH_T r_v[ILP];
#pragma unroll
      for (int ii = 0; ii < ILP; ii++) {
        const index_t i = i_start + static_cast<index_t>(threadIdx.x + ii * blockDim.x);
        if (i < limit) {
          r_g[ii] = static_cast<MATH_T>(g[i]);
          r_m[ii] = static_cast<MATH_T>(m[i]);
          r_v[ii] = static_cast<MATH_T>(v[i]);
          local_p[ii] = p[i];
          local_p_rem[ii] = p_remainder[i];
        } else {
          r_g[ii] = MATH_T(0);
          r_m[ii] = MATH_T(0);
          r_v[ii] = MATH_T(0);
          local_p[ii] = int16_t(0);
          local_p_rem[ii] = int16_t(0);
        }
      }

      reconstruct_and_update(r_g, r_m, r_v, local_p, local_p_rem);

#pragma unroll
      for (int ii = 0; ii < ILP; ii++) {
        const index_t i = i_start + static_cast<index_t>(threadIdx.x + ii * blockDim.x);
        if (i < limit) {
          p_remainder[i] = local_p_rem[ii];
          p[i] = local_p[ii];
          m[i] = static_cast<MOMENT_T>(r_m[ii]);
          v[i] = static_cast<MOMENT_T>(r_v[ii]);
        }
      }
    }
  }
};

template <typename PARAM_T, typename GRAD_T, typename FULL_T, typename MOMENT_T, typename index_t,
          bool STOCHASTIC_ROUNDING = false>
struct AdamFunctor {
  static_assert(!STOCHASTIC_ROUNDING || std::is_same_v<PARAM_T, bf16> ||
                    std::is_same_v<PARAM_T, fp16>,
                "Stochastic rounding is only supported for BF16 and FP16 parameters.");

  __device__ __forceinline__ void operator()(index_t chunk_size, volatile int *noop_gmem,
                                             TensorListPrefixMetadata<4> &tl, const float beta1,
                                             const float beta2, const float beta1_correction,
                                             const float beta2_correction, const float epsilon,
                                             const float lr, adamMode_t mode, const float decay,
                                             const AdamRngState rng_state = {}) {
    // I'd like this kernel to propagate infs/nans.
    // if(*noop_gmem == 1)
    //   return;

    index_t tensor_loc;
    index_t chunk_idx;
    tl.resolve_block(blockIdx.x, tensor_loc, chunk_idx);
    index_t n = tl.sizes[tensor_loc];

    GRAD_T *g = reinterpret_cast<GRAD_T *>(tl.addresses[0][tensor_loc]);
    g += chunk_idx * chunk_size;

    PARAM_T *p = reinterpret_cast<PARAM_T *>(tl.addresses[1][tensor_loc]);
    p += chunk_idx * chunk_size;

    MOMENT_T *m = reinterpret_cast<MOMENT_T *>(tl.addresses[2][tensor_loc]);
    m += chunk_idx * chunk_size;

    MOMENT_T *v = reinterpret_cast<MOMENT_T *>(tl.addresses[3][tensor_loc]);
    v += chunk_idx * chunk_size;

    n -= chunk_idx * chunk_size;
    const index_t limit = (n < chunk_size) ? n : chunk_size;

    PhiloxRng rng;
    AdamPhilox16 philox16;
    if constexpr (STOCHASTIC_ROUNDING) {
      init_adam_philox(rng, rng_state, tl.start_tensor_this_launch, tensor_loc, chunk_idx);
    }

    index_t i_start = 0;
    const index_t tile_stride = static_cast<index_t>(blockDim.x) * ILP;
    const bool vec_aligned =
        is_vec4_aligned(g) && is_vec4_aligned(p) && is_vec4_aligned(m) && is_vec4_aligned(v);

    if (vec_aligned) {
      for (; i_start + tile_stride <= limit; i_start += tile_stride) {
        const index_t i_base = i_start + static_cast<index_t>(threadIdx.x) * ILP;
        MATH_T r_g[ILP];
        MATH_T r_p[ILP];
        MATH_T r_m[ILP];
        MATH_T r_v[ILP];
        load_vec4_as_float(g + i_base, r_g);
        load_vec4_as_float(p + i_base, r_p);
        load_vec4_as_float(m + i_base, r_m);
        load_vec4_as_float(v + i_base, r_v);
        adam_update_vec4(r_g, r_p, r_m, r_v, beta1, beta2, beta1_correction, beta2_correction,
                         epsilon, lr, mode, decay);
        if constexpr (STOCHASTIC_ROUNDING) {
          uint32_t r16[ILP];
          philox16.next4(rng, r16);
          store_vec4_sr_16bit(p + i_base, r_p, r16);
        } else {
          store_vec4_from_float(p + i_base, r_p);
        }
        store_vec4_from_float(m + i_base, r_m);
        store_vec4_from_float(v + i_base, r_v);
      }
    }

    for (; i_start < limit; i_start += tile_stride) {
      MATH_T r_g[ILP];
      MATH_T r_p[ILP];
      MATH_T r_m[ILP];
      MATH_T r_v[ILP];
#pragma unroll
      for (int ii = 0; ii < ILP; ii++) {
        const index_t i = i_start + static_cast<index_t>(threadIdx.x + ii * blockDim.x);
        if (i < limit) {
          r_g[ii] = static_cast<MATH_T>(g[i]);
          r_p[ii] = static_cast<MATH_T>(p[i]);
          r_m[ii] = static_cast<MATH_T>(m[i]);
          r_v[ii] = static_cast<MATH_T>(v[i]);
        } else {
          r_g[ii] = MATH_T(0);
          r_p[ii] = MATH_T(0);
          r_m[ii] = MATH_T(0);
          r_v[ii] = MATH_T(0);
        }
      }
      adam_update_vec4(r_g, r_p, r_m, r_v, beta1, beta2, beta1_correction, beta2_correction,
                       epsilon, lr, mode, decay);
      uint32_t r16[ILP] = {0, 0, 0, 0};
      if constexpr (STOCHASTIC_ROUNDING) {
        philox16.next4(rng, r16);
      }
#pragma unroll
      for (int ii = 0; ii < ILP; ii++) {
        const index_t i = i_start + static_cast<index_t>(threadIdx.x + ii * blockDim.x);
        if (i < limit) {
          if constexpr (STOCHASTIC_ROUNDING) {
            p[i] = stochastic_round_fp32_to_16bit<PARAM_T>(r_p[ii], r16[ii]);
          } else {
            p[i] = static_cast<PARAM_T>(r_p[ii]);
          }
          m[i] = static_cast<MOMENT_T>(r_m[ii]);
          v[i] = static_cast<MOMENT_T>(r_v[ii]);
        }
      }
    }
  }
};

template <typename PARAM_T, typename GRAD_T, typename MOMENT_T, typename index_t,
          bool STOCHASTIC_ROUNDING = false>
struct AdamCapturableFunctor {
  static_assert(!STOCHASTIC_ROUNDING || std::is_same_v<PARAM_T, bf16> ||
                    std::is_same_v<PARAM_T, fp16>,
                "Stochastic rounding is only supported for BF16 and FP16 parameters.");

  __device__ __forceinline__ void operator()(index_t chunk_size, volatile int *noop_gmem,
                                             TensorListPrefixMetadata<4> &tl, const float beta1,
                                             const float beta2, const int *step,
                                             const int bias_correction, const float epsilon,
                                             const float *lr_ptr, adamMode_t mode,
                                             const float decay, const float *inv_scale_ptr,
                                             const AdamRngState rng_state = {}) {
    // Compute bias corrections on thread 0
    __shared__ float bias_corrections[2];
    if (threadIdx.x == 0) {
      bias_corrections[0] = 1.0f;
      bias_corrections[1] = 1.0f;
      if (bias_correction == 1) {
        bias_corrections[0] = 1 - pow(beta1, *step);
        bias_corrections[1] = 1 - pow(beta2, *step);
      }
    }
    __syncthreads();
    const float beta1_correction = bias_corrections[0];
    const float beta2_correction = bias_corrections[1];

    // Exit early if noop flag is set
    // Note: Check after __syncthreads to ensure all threads enter sync
    if (*noop_gmem == 1) return;

    const float lr = *lr_ptr;
    const float inv_scale = *inv_scale_ptr;
    const bool write_unscaled_grads = inv_scale != 1.0f;

    index_t tensor_loc;
    index_t chunk_idx;
    tl.resolve_block(blockIdx.x, tensor_loc, chunk_idx);
    index_t n = tl.sizes[tensor_loc];

    GRAD_T *g = reinterpret_cast<GRAD_T *>(tl.addresses[0][tensor_loc]);
    g += chunk_idx * chunk_size;

    PARAM_T *p = reinterpret_cast<PARAM_T *>(tl.addresses[1][tensor_loc]);
    p += chunk_idx * chunk_size;

    MOMENT_T *m = reinterpret_cast<MOMENT_T *>(tl.addresses[2][tensor_loc]);
    m += chunk_idx * chunk_size;

    MOMENT_T *v = reinterpret_cast<MOMENT_T *>(tl.addresses[3][tensor_loc]);
    v += chunk_idx * chunk_size;

    n -= chunk_idx * chunk_size;
    const index_t limit = (n < chunk_size) ? n : chunk_size;

    PhiloxRng rng;
    AdamPhilox16 philox16;
    if constexpr (STOCHASTIC_ROUNDING) {
      init_adam_philox(rng, rng_state, tl.start_tensor_this_launch, tensor_loc, chunk_idx);
    }

    index_t i_start = 0;
    const index_t tile_stride = static_cast<index_t>(blockDim.x) * ILP;
    const bool vec_aligned =
        is_vec4_aligned(g) && is_vec4_aligned(p) && is_vec4_aligned(m) && is_vec4_aligned(v);

    if (vec_aligned) {
      for (; i_start + tile_stride <= limit; i_start += tile_stride) {
        const index_t i_base = i_start + static_cast<index_t>(threadIdx.x) * ILP;
        MATH_T r_g[ILP];
        MATH_T r_p[ILP];
        MATH_T r_m[ILP];
        MATH_T r_v[ILP];
        load_vec4_as_float(g + i_base, r_g);
        if (write_unscaled_grads) {
#pragma unroll
          for (int ii = 0; ii < ILP; ii++) {
            r_g[ii] *= inv_scale;
          }
          store_vec4_from_float(g + i_base, r_g);
        }
        load_vec4_as_float(p + i_base, r_p);
        load_vec4_as_float(m + i_base, r_m);
        load_vec4_as_float(v + i_base, r_v);
        adam_update_vec4(r_g, r_p, r_m, r_v, beta1, beta2, beta1_correction, beta2_correction,
                         epsilon, lr, mode, decay);
        if constexpr (STOCHASTIC_ROUNDING) {
          uint32_t r16[ILP];
          philox16.next4(rng, r16);
          store_vec4_sr_16bit(p + i_base, r_p, r16);
        } else {
          store_vec4_from_float(p + i_base, r_p);
        }
        store_vec4_from_float(m + i_base, r_m);
        store_vec4_from_float(v + i_base, r_v);
      }
    }

    for (; i_start < limit; i_start += tile_stride) {
      MATH_T r_g[ILP];
      MATH_T r_p[ILP];
      MATH_T r_m[ILP];
      MATH_T r_v[ILP];
#pragma unroll
      for (int ii = 0; ii < ILP; ii++) {
        const index_t i = i_start + static_cast<index_t>(threadIdx.x + ii * blockDim.x);
        if (i < limit) {
          r_g[ii] = static_cast<MATH_T>(g[i]) * inv_scale;
          r_p[ii] = static_cast<MATH_T>(p[i]);
          r_m[ii] = static_cast<MATH_T>(m[i]);
          r_v[ii] = static_cast<MATH_T>(v[i]);
        } else {
          r_g[ii] = MATH_T(0);
          r_p[ii] = MATH_T(0);
          r_m[ii] = MATH_T(0);
          r_v[ii] = MATH_T(0);
        }
      }
      if (write_unscaled_grads) {
#pragma unroll
        for (int ii = 0; ii < ILP; ii++) {
          const index_t i = i_start + static_cast<index_t>(threadIdx.x + ii * blockDim.x);
          if (i < limit) {
            g[i] = static_cast<GRAD_T>(r_g[ii]);
          }
        }
      }
      adam_update_vec4(r_g, r_p, r_m, r_v, beta1, beta2, beta1_correction, beta2_correction,
                       epsilon, lr, mode, decay);
      uint32_t r16[ILP] = {0, 0, 0, 0};
      if constexpr (STOCHASTIC_ROUNDING) {
        philox16.next4(rng, r16);
      }
#pragma unroll
      for (int ii = 0; ii < ILP; ii++) {
        const index_t i = i_start + static_cast<index_t>(threadIdx.x + ii * blockDim.x);
        if (i < limit) {
          if constexpr (STOCHASTIC_ROUNDING) {
            p[i] = stochastic_round_fp32_to_16bit<PARAM_T>(r_p[ii], r16[ii]);
          } else {
            p[i] = static_cast<PARAM_T>(r_p[ii]);
          }
          m[i] = static_cast<MOMENT_T>(r_m[ii]);
          v[i] = static_cast<MOMENT_T>(r_v[ii]);
        }
      }
    }
  }
};

template <typename PARAM_T, typename GRAD_T, typename FULL_T, typename MOMENT_T, typename index_t,
          bool STOCHASTIC_ROUNDING = false>
struct AdamCapturableMasterFunctor {
  static_assert(!STOCHASTIC_ROUNDING || std::is_same_v<PARAM_T, bf16> ||
                    std::is_same_v<PARAM_T, fp16>,
                "Stochastic rounding is only supported for BF16 and FP16 parameters.");

  __device__ __forceinline__ void operator()(index_t chunk_size, volatile int *noop_gmem,
                                             TensorListPrefixMetadata<5> &tl, const float beta1,
                                             const float beta2, const int *step,
                                             const int bias_correction, const float epsilon,
                                             const float *lr_ptr, adamMode_t mode,
                                             const float decay, const float *inv_scale_ptr,
                                             const AdamRngState rng_state = {}) {
    // Compute bias corrections on thread 0
    __shared__ float bias_corrections[2];
    if (threadIdx.x == 0) {
      bias_corrections[0] = 1.0f;
      bias_corrections[1] = 1.0f;
      if (bias_correction == 1) {
        bias_corrections[0] = 1 - pow(beta1, *step);
        bias_corrections[1] = 1 - pow(beta2, *step);
      }
    }
    __syncthreads();
    const float beta1_correction = bias_corrections[0];
    const float beta2_correction = bias_corrections[1];

    // Exit early if noop flag is set
    // Note: Check after __syncthreads to ensure all threads enter sync
    if (*noop_gmem == 1) return;

    const float lr = *lr_ptr;
    const float inv_scale = *inv_scale_ptr;
    const bool write_unscaled_grads = inv_scale != 1.0f;

    index_t tensor_loc;
    index_t chunk_idx;
    tl.resolve_block(blockIdx.x, tensor_loc, chunk_idx);
    index_t n = tl.sizes[tensor_loc];

    GRAD_T *g = reinterpret_cast<GRAD_T *>(tl.addresses[0][tensor_loc]);
    g += chunk_idx * chunk_size;

    PARAM_T *p = reinterpret_cast<PARAM_T *>(tl.addresses[1][tensor_loc]);
    p += chunk_idx * chunk_size;

    MOMENT_T *m = reinterpret_cast<MOMENT_T *>(tl.addresses[2][tensor_loc]);
    m += chunk_idx * chunk_size;

    MOMENT_T *v = reinterpret_cast<MOMENT_T *>(tl.addresses[3][tensor_loc]);
    v += chunk_idx * chunk_size;

    FULL_T *p_master = reinterpret_cast<FULL_T *>(tl.addresses[4][tensor_loc]);
    p_master += chunk_idx * chunk_size;

    n -= chunk_idx * chunk_size;
    const index_t limit = (n < chunk_size) ? n : chunk_size;

    PhiloxRng rng;
    AdamPhilox16 philox16;
    if constexpr (STOCHASTIC_ROUNDING) {
      init_adam_philox(rng, rng_state, tl.start_tensor_this_launch, tensor_loc, chunk_idx);
    }

    index_t i_start = 0;
    const index_t tile_stride = static_cast<index_t>(blockDim.x) * ILP;
    const bool vec_aligned = is_vec4_aligned(g) && is_vec4_aligned(p) && is_vec4_aligned(m) &&
                             is_vec4_aligned(v) && is_vec4_aligned(p_master);

    if (vec_aligned) {
      for (; i_start + tile_stride <= limit; i_start += tile_stride) {
        const index_t i_base = i_start + static_cast<index_t>(threadIdx.x) * ILP;
        MATH_T r_g[ILP];
        MATH_T r_p[ILP];
        MATH_T r_m[ILP];
        MATH_T r_v[ILP];
        load_vec4_as_float(g + i_base, r_g);
        if (write_unscaled_grads) {
#pragma unroll
          for (int ii = 0; ii < ILP; ii++) {
            r_g[ii] *= inv_scale;
          }
          store_vec4_from_float(g + i_base, r_g);
        }
        load_vec4_as_float(p_master + i_base, r_p);
        load_vec4_as_float(m + i_base, r_m);
        load_vec4_as_float(v + i_base, r_v);
        adam_update_vec4(r_g, r_p, r_m, r_v, beta1, beta2, beta1_correction, beta2_correction,
                         epsilon, lr, mode, decay);
        if constexpr (STOCHASTIC_ROUNDING) {
          uint32_t r16[ILP];
          philox16.next4(rng, r16);
          store_vec4_sr_16bit(p + i_base, r_p, r16);
        } else {
          store_vec4_from_float(p + i_base, r_p);
        }
        store_vec4_from_float(p_master + i_base, r_p);
        store_vec4_from_float(m + i_base, r_m);
        store_vec4_from_float(v + i_base, r_v);
      }
    }

    for (; i_start < limit; i_start += tile_stride) {
      MATH_T r_g[ILP];
      MATH_T r_p[ILP];
      MATH_T r_m[ILP];
      MATH_T r_v[ILP];
#pragma unroll
      for (int ii = 0; ii < ILP; ii++) {
        const index_t i = i_start + static_cast<index_t>(threadIdx.x + ii * blockDim.x);
        if (i < limit) {
          r_g[ii] = static_cast<MATH_T>(g[i]) * inv_scale;
          r_p[ii] = static_cast<MATH_T>(p_master[i]);
          r_m[ii] = static_cast<MATH_T>(m[i]);
          r_v[ii] = static_cast<MATH_T>(v[i]);
        } else {
          r_g[ii] = MATH_T(0);
          r_p[ii] = MATH_T(0);
          r_m[ii] = MATH_T(0);
          r_v[ii] = MATH_T(0);
        }
      }
      if (write_unscaled_grads) {
#pragma unroll
        for (int ii = 0; ii < ILP; ii++) {
          const index_t i = i_start + static_cast<index_t>(threadIdx.x + ii * blockDim.x);
          if (i < limit) {
            g[i] = static_cast<GRAD_T>(r_g[ii]);
          }
        }
      }
      adam_update_vec4(r_g, r_p, r_m, r_v, beta1, beta2, beta1_correction, beta2_correction,
                       epsilon, lr, mode, decay);
      uint32_t r16[ILP] = {0, 0, 0, 0};
      if constexpr (STOCHASTIC_ROUNDING) {
        philox16.next4(rng, r16);
      }
#pragma unroll
      for (int ii = 0; ii < ILP; ii++) {
        const index_t i = i_start + static_cast<index_t>(threadIdx.x + ii * blockDim.x);
        if (i < limit) {
          if constexpr (STOCHASTIC_ROUNDING) {
            p[i] = stochastic_round_fp32_to_16bit<PARAM_T>(r_p[ii], r16[ii]);
          } else {
            p[i] = static_cast<PARAM_T>(r_p[ii]);
          }
          p_master[i] = static_cast<FULL_T>(r_p[ii]);
          m[i] = static_cast<MOMENT_T>(r_m[ii]);
          v[i] = static_cast<MOMENT_T>(r_v[ii]);
        }
      }
    }
  }
};

// Whether any tensor is too large to index with 32-bit integers
bool requires_64bit_indexing(const std::vector<std::vector<Tensor *>> &tensor_lists) {
  for (const auto &tensor_list : tensor_lists) {
    for (const Tensor *tensor : tensor_list) {
      if (tensor->numel() >= INT_MAX) {
        return true;
      }
    }
  }
  return false;
}

void multi_tensor_adam_cuda(int chunk_size, Tensor noop_flag,
                            std::vector<std::vector<Tensor *>> tensor_lists, const float lr,
                            const float beta1, const float beta2, const float epsilon,
                            const int step, const int mode, const int bias_correction,
                            const float weight_decay, cudaStream_t stream,
                            const Tensor *rng_state = nullptr) {
  // Handle bias correction mode
  float bias_correction1 = 1.0f, bias_correction2 = 1.0f;
  if (bias_correction == 1) {
    bias_correction1 = 1 - std::pow(beta1, step);
    bias_correction2 = 1 - std::pow(beta2, step);
  }

  // Check tensor list sizes
  // 4 tensor lists: g, p, m, v
  // 5 tensor lists: g, p, m, v, p_master
  const size_t num_tensor_lists = tensor_lists.size();
  NVTE_CHECK(num_tensor_lists == 4 || num_tensor_lists == 5,
             "Expected 4 or 5 tensor lists, but found ", num_tensor_lists);
  const size_t num_tensors_per_list = tensor_lists[0].size();
  for (size_t i = 1; i < num_tensor_lists; i++) {
    NVTE_CHECK(tensor_lists[i].size() == num_tensors_per_list, "Tensor list ", i,
               " has size=", tensor_lists[i].size(), ", but expected size=", num_tensors_per_list);
  }

  // Check tensor dtypes
  const auto g_in_type_te = tensor_lists[0][0]->dtype();
  const auto p_in_type_te = tensor_lists[1][0]->dtype();
  for (size_t j = 0; j < num_tensors_per_list; j++) {
    NVTE_CHECK(tensor_lists[0][j]->dtype() == g_in_type_te, "Grad tensor ", j,
               " has dtype=", to_string(tensor_lists[0][j]->dtype()),
               ", but expected dtype=", to_string(g_in_type_te));
    NVTE_CHECK(tensor_lists[1][j]->dtype() == p_in_type_te, "Param tensor ", j,
               " has dtype=", to_string(tensor_lists[1][j]->dtype()),
               ", but expected dtype=", to_string(p_in_type_te));
    {
      const bool m_is_fp32 = tensor_lists[2][j]->dtype() == DType::kFloat32;
      const bool m_is_bf16 = tensor_lists[2][j]->dtype() == DType::kBFloat16;
      const bool v_is_fp32 = tensor_lists[3][j]->dtype() == DType::kFloat32;
      const bool v_is_bf16 = tensor_lists[3][j]->dtype() == DType::kBFloat16;
      NVTE_CHECK((m_is_fp32 && v_is_fp32) || (m_is_bf16 && v_is_bf16),
                 "First and second moment tensors must both be Float32 or both be BFloat16, but "
                 "tensor ",
                 j, " has first moment dtype=", to_string(tensor_lists[2][j]->dtype()),
                 " and second moment dtype=", to_string(tensor_lists[3][j]->dtype()));
    }
    if (num_tensor_lists == 5) {
      NVTE_CHECK(tensor_lists[4][j]->dtype() == DType::kFloat32, "Master param tensor ", j,
                 " has dtype=", to_string(tensor_lists[4][j]->dtype()),
                 ", but expected dtype=", to_string(DType::kFloat32));
    }
  }

  // Get moment dtype (m and v have the same dtype, already validated above)
  const auto moment_type_te = tensor_lists[2][0]->dtype();

  // Launch kernel
  const bool use_64bit_indexing = requires_64bit_indexing(tensor_lists);
  if (rng_state != nullptr) {
    NVTE_CHECK(p_in_type_te == DType::kBFloat16 || p_in_type_te == DType::kFloat16,
               "Stochastic rounding requires BFloat16 or Float16 parameters, but got ",
               to_string(p_in_type_te));
    const AdamRngState adam_rng = resolve_adam_rng_state(rng_state);
    if (use_64bit_indexing) {
      if (num_tensor_lists == 4) {
        TRANSFORMER_ENGINE_TYPE_SWITCH_16BIT(
            p_in_type_te, p_in_type,
            TRANSFORMER_ENGINE_TYPE_SWITCH_NON_FP8ONLY(
                g_in_type_te, g_in_type,
                TRANSFORMER_ENGINE_TYPE_SWITCH_FP32_BF16(
                    moment_type_te, moment_type,
                    multi_tensor_apply_prefix<4>(
                        (int64_t)BLOCK_SIZE, (int64_t)chunk_size, noop_flag, tensor_lists,
                        AdamFunctor<p_in_type, g_in_type, float, moment_type, int64_t, true>(),
                        stream, beta1, beta2, bias_correction1, bias_correction2, epsilon, lr,
                        (adamMode_t)mode, weight_decay, adam_rng);)));
      } else if (num_tensor_lists == 5) {
        TRANSFORMER_ENGINE_TYPE_SWITCH_16BIT(
            p_in_type_te, p_in_type,
            TRANSFORMER_ENGINE_TYPE_SWITCH_NON_FP8ONLY(
                g_in_type_te, g_in_type,
                TRANSFORMER_ENGINE_TYPE_SWITCH_FP32_BF16(
                    moment_type_te, moment_type,
                    multi_tensor_apply_prefix<5>(
                        (int64_t)BLOCK_SIZE, (int64_t)chunk_size, noop_flag, tensor_lists,
                        AdamFunctorMaster<p_in_type, g_in_type, float, moment_type, int64_t,
                                          true>(),
                        stream, beta1, beta2, bias_correction1, bias_correction2, epsilon, lr,
                        (adamMode_t)mode, weight_decay, adam_rng);)));
      } else {
        NVTE_ERROR("Expected 4 or 5 tensor lists, but found ", num_tensor_lists);
      }
    } else {
      if (num_tensor_lists == 4) {
        TRANSFORMER_ENGINE_TYPE_SWITCH_16BIT(
            p_in_type_te, p_in_type,
            TRANSFORMER_ENGINE_TYPE_SWITCH_NON_FP8ONLY(
                g_in_type_te, g_in_type,
                TRANSFORMER_ENGINE_TYPE_SWITCH_FP32_BF16(
                    moment_type_te, moment_type,
                    multi_tensor_apply_prefix<4>(
                        BLOCK_SIZE, chunk_size, noop_flag, tensor_lists,
                        AdamFunctor<p_in_type, g_in_type, float, moment_type, int32_t, true>(),
                        stream, beta1, beta2, bias_correction1, bias_correction2, epsilon, lr,
                        (adamMode_t)mode, weight_decay, adam_rng);)));
      } else if (num_tensor_lists == 5) {
        TRANSFORMER_ENGINE_TYPE_SWITCH_16BIT(
            p_in_type_te, p_in_type,
            TRANSFORMER_ENGINE_TYPE_SWITCH_NON_FP8ONLY(
                g_in_type_te, g_in_type,
                TRANSFORMER_ENGINE_TYPE_SWITCH_FP32_BF16(
                    moment_type_te, moment_type,
                    multi_tensor_apply_prefix<5>(BLOCK_SIZE, chunk_size, noop_flag, tensor_lists,
                                                 AdamFunctorMaster<p_in_type, g_in_type, float,
                                                                   moment_type, int32_t, true>(),
                                                 stream, beta1, beta2, bias_correction1,
                                                 bias_correction2, epsilon, lr, (adamMode_t)mode,
                                                 weight_decay, adam_rng);)));
      } else {
        NVTE_ERROR("Expected 4 or 5 tensor lists, but found ", num_tensor_lists);
      }
    }
  } else if (use_64bit_indexing) {
    if (num_tensor_lists == 4) {
      TRANSFORMER_ENGINE_TYPE_SWITCH_NON_FP8ONLY(
          p_in_type_te, p_in_type,
          TRANSFORMER_ENGINE_TYPE_SWITCH_NON_FP8ONLY(
              g_in_type_te, g_in_type,
              TRANSFORMER_ENGINE_TYPE_SWITCH_FP32_BF16(
                  moment_type_te, moment_type,
                  multi_tensor_apply_prefix<4>(
                      (int64_t)BLOCK_SIZE, (int64_t)chunk_size, noop_flag, tensor_lists,
                      AdamFunctor<p_in_type, g_in_type, float, moment_type, int64_t>(), stream,
                      beta1, beta2, bias_correction1, bias_correction2, epsilon, lr,
                      (adamMode_t)mode, weight_decay);)));
    } else if (num_tensor_lists == 5) {
      TRANSFORMER_ENGINE_TYPE_SWITCH_NON_FP8ONLY(
          p_in_type_te, p_in_type,
          TRANSFORMER_ENGINE_TYPE_SWITCH_NON_FP8ONLY(
              g_in_type_te, g_in_type,
              TRANSFORMER_ENGINE_TYPE_SWITCH_FP32_BF16(
                  moment_type_te, moment_type,
                  multi_tensor_apply_prefix<5>(
                      (int64_t)BLOCK_SIZE, (int64_t)chunk_size, noop_flag, tensor_lists,
                      AdamFunctorMaster<p_in_type, g_in_type, float, moment_type, int64_t>(),
                      stream, beta1, beta2, bias_correction1, bias_correction2, epsilon, lr,
                      (adamMode_t)mode, weight_decay);)));
    } else {
      NVTE_ERROR("Expected 4 or 5 tensor lists, but found ", num_tensor_lists);
    }
  } else {
    if (num_tensor_lists == 4) {
      TRANSFORMER_ENGINE_TYPE_SWITCH_NON_FP8ONLY(
          p_in_type_te, p_in_type,
          TRANSFORMER_ENGINE_TYPE_SWITCH_NON_FP8ONLY(
              g_in_type_te, g_in_type,
              TRANSFORMER_ENGINE_TYPE_SWITCH_FP32_BF16(
                  moment_type_te, moment_type,
                  multi_tensor_apply_prefix<4>(
                      BLOCK_SIZE, chunk_size, noop_flag, tensor_lists,
                      AdamFunctor<p_in_type, g_in_type, float, moment_type, int32_t>(), stream,
                      beta1, beta2, bias_correction1, bias_correction2, epsilon, lr,
                      (adamMode_t)mode, weight_decay);)));
    } else if (num_tensor_lists == 5) {
      TRANSFORMER_ENGINE_TYPE_SWITCH_NON_FP8ONLY(
          p_in_type_te, p_in_type,
          TRANSFORMER_ENGINE_TYPE_SWITCH_NON_FP8ONLY(
              g_in_type_te, g_in_type,
              TRANSFORMER_ENGINE_TYPE_SWITCH_FP32_BF16(
                  moment_type_te, moment_type,
                  multi_tensor_apply_prefix<5>(
                      BLOCK_SIZE, chunk_size, noop_flag, tensor_lists,
                      AdamFunctorMaster<p_in_type, g_in_type, float, moment_type, int32_t>(),
                      stream, beta1, beta2, bias_correction1, bias_correction2, epsilon, lr,
                      (adamMode_t)mode, weight_decay);)));
    } else {
      NVTE_ERROR("Expected 4 or 5 tensor lists, but found ", num_tensor_lists);
    }
  }
  NVTE_CHECK_CUDA(cudaGetLastError());
}

void multi_tensor_adam_param_remainder_cuda(int chunk_size, Tensor noop_flag,
                                            std::vector<std::vector<Tensor *>> tensor_lists,
                                            const float lr, const float beta1, const float beta2,
                                            const float epsilon, const int step, const int mode,
                                            const int bias_correction, const float weight_decay,
                                            cudaStream_t stream,
                                            const Tensor *rng_state = nullptr) {
  // Handle bias correction mode
  float bias_correction1 = 1.0f, bias_correction2 = 1.0f;
  if (bias_correction == 1) {
    bias_correction1 = 1 - std::pow(beta1, step);
    bias_correction2 = 1 - std::pow(beta2, step);
  }

  // Check tensor list sizes
  // 5 tensor lists: g, p, m, v, p_remainder
  const size_t num_tensor_lists = tensor_lists.size();
  NVTE_CHECK(num_tensor_lists == 5, "Expected 5 tensor lists, but found ", num_tensor_lists);
  const size_t num_tensors_per_list = tensor_lists[0].size();
  for (size_t i = 1; i < num_tensor_lists; i++) {
    NVTE_CHECK(tensor_lists[i].size() == num_tensors_per_list, "Tensor list ", i,
               " has size=", tensor_lists[i].size(), ", but expected size=", num_tensors_per_list);
  }

  // Check tensor dtypes
  const auto g_in_type_te = tensor_lists[0][0]->dtype();
  for (size_t j = 0; j < num_tensors_per_list; j++) {
    NVTE_CHECK(tensor_lists[0][j]->dtype() == g_in_type_te, "Grad tensor ", j,
               " has dtype=", to_string(tensor_lists[0][j]->dtype()),
               ", but expected dtype=", to_string(g_in_type_te));
    NVTE_CHECK(tensor_lists[1][j]->dtype() == DType::kBFloat16, "Param tensor ", j,
               " has dtype=", to_string(tensor_lists[1][j]->dtype()),
               ", but expected dtype=", to_string(DType::kBFloat16));
    {
      const bool m_is_fp32 = tensor_lists[2][j]->dtype() == DType::kFloat32;
      const bool m_is_bf16 = tensor_lists[2][j]->dtype() == DType::kBFloat16;
      const bool v_is_fp32 = tensor_lists[3][j]->dtype() == DType::kFloat32;
      const bool v_is_bf16 = tensor_lists[3][j]->dtype() == DType::kBFloat16;
      NVTE_CHECK((m_is_fp32 && v_is_fp32) || (m_is_bf16 && v_is_bf16),
                 "First and second moment tensors must both be Float32 or both be BFloat16, but "
                 "tensor ",
                 j, " has first moment dtype=", to_string(tensor_lists[2][j]->dtype()),
                 " and second moment dtype=", to_string(tensor_lists[3][j]->dtype()));
    }
    NVTE_CHECK(tensor_lists[4][j]->dtype() == DType::kInt16, "Param remainder tensor ", j,
               " has dtype=", to_string(tensor_lists[4][j]->dtype()),
               ", but expected dtype=", to_string(DType::kInt16));
  }

  // Get moment dtype (m and v have the same dtype, already validated above)
  const auto moment_type_te = tensor_lists[2][0]->dtype();

  // Launch kernel
  const bool use_64bit_indexing = requires_64bit_indexing(tensor_lists);
  if (rng_state != nullptr) {
    const AdamRngState adam_rng = resolve_adam_rng_state(rng_state);
    if (use_64bit_indexing) {
      TRANSFORMER_ENGINE_TYPE_SWITCH_NON_FP8ONLY(
          g_in_type_te, g_in_type,
          TRANSFORMER_ENGINE_TYPE_SWITCH_FP32_BF16(
              moment_type_te, moment_type,
              multi_tensor_apply_prefix<5>(
                  (int64_t)BLOCK_SIZE, (int64_t)chunk_size, noop_flag, tensor_lists,
                  AdamFunctorMasterParamRemainder<g_in_type, float, moment_type, int64_t, true>(),
                  stream, beta1, beta2, bias_correction1, bias_correction2, epsilon, lr,
                  (adamMode_t)mode, weight_decay, adam_rng);));
    } else {
      TRANSFORMER_ENGINE_TYPE_SWITCH_NON_FP8ONLY(
          g_in_type_te, g_in_type,
          TRANSFORMER_ENGINE_TYPE_SWITCH_FP32_BF16(
              moment_type_te, moment_type,
              multi_tensor_apply_prefix<5>(
                  BLOCK_SIZE, chunk_size, noop_flag, tensor_lists,
                  AdamFunctorMasterParamRemainder<g_in_type, float, moment_type, int32_t, true>(),
                  stream, beta1, beta2, bias_correction1, bias_correction2, epsilon, lr,
                  (adamMode_t)mode, weight_decay, adam_rng);));
    }
  } else if (use_64bit_indexing) {
    TRANSFORMER_ENGINE_TYPE_SWITCH_NON_FP8ONLY(
        g_in_type_te, g_in_type,
        TRANSFORMER_ENGINE_TYPE_SWITCH_FP32_BF16(
            moment_type_te, moment_type,
            multi_tensor_apply_prefix<5>(
                (int64_t)BLOCK_SIZE, (int64_t)chunk_size, noop_flag, tensor_lists,
                AdamFunctorMasterParamRemainder<g_in_type, float, moment_type, int64_t, false>(),
                stream, beta1, beta2, bias_correction1, bias_correction2, epsilon, lr,
                (adamMode_t)mode, weight_decay);));
  } else {
    TRANSFORMER_ENGINE_TYPE_SWITCH_NON_FP8ONLY(
        g_in_type_te, g_in_type,
        TRANSFORMER_ENGINE_TYPE_SWITCH_FP32_BF16(
            moment_type_te, moment_type,
            multi_tensor_apply_prefix<5>(
                BLOCK_SIZE, chunk_size, noop_flag, tensor_lists,
                AdamFunctorMasterParamRemainder<g_in_type, float, moment_type, int32_t, false>(),
                stream, beta1, beta2, bias_correction1, bias_correction2, epsilon, lr,
                (adamMode_t)mode, weight_decay);));
  }
  NVTE_CHECK_CUDA(cudaGetLastError());
}

void multi_tensor_adam_fp8_cuda(int chunk_size, Tensor noop_flag,
                                std::vector<std::vector<Tensor *>> tensor_lists, const float lr,
                                const float beta1, const float beta2, const float epsilon,
                                const int step, const int mode, const int bias_correction,
                                const float weight_decay, const DType fp8_dtype,
                                cudaStream_t stream) {
  // Handle bias correction mode
  float bias_correction1 = 1.0f, bias_correction2 = 1.0f;
  if (bias_correction == 1) {
    bias_correction1 = 1 - std::pow(beta1, step);
    bias_correction2 = 1 - std::pow(beta2, step);
  }

  // Check tensor list sizes
  // 8 tensor lists: g, p_fp8, m, v, p_master, scale, amax, scale_inv
  const size_t num_tensor_lists = tensor_lists.size();
  NVTE_CHECK(num_tensor_lists == 8, "Expected 8 tensor lists, but found ", num_tensor_lists);
  const size_t num_tensors_per_list = tensor_lists[0].size();
  for (size_t i = 1; i < num_tensor_lists; i++) {
    NVTE_CHECK(tensor_lists[i].size() == num_tensors_per_list, "Tensor list ", i,
               " has size=", tensor_lists[i].size(), ", but expected size=", num_tensors_per_list);
  }

  // Check tensor dtypes
  const auto g_in_type_te = tensor_lists[0][0]->dtype();
  for (size_t j = 0; j < num_tensors_per_list; j++) {
    NVTE_CHECK(tensor_lists[0][j]->dtype() == g_in_type_te, "Grad tensor ", j,
               " has dtype=", to_string(tensor_lists[0][j]->dtype()),
               ", but expected dtype=", to_string(g_in_type_te));
    NVTE_CHECK(
        tensor_lists[1][j]->dtype() == fp8_dtype || tensor_lists[1][j]->dtype() == DType::kByte,
        "Param tensor ", j, " has dtype=", to_string(tensor_lists[1][j]->dtype()),
        ", but expected dtype=", to_string(fp8_dtype));
    NVTE_CHECK(tensor_lists[2][j]->dtype() == DType::kFloat32, "First moment tensor ", j,
               " has dtype=", to_string(tensor_lists[2][j]->dtype()),
               ", but expected dtype=", to_string(DType::kFloat32));
    NVTE_CHECK(tensor_lists[3][j]->dtype() == DType::kFloat32, "Second moment tensor ", j,
               " has dtype=", to_string(tensor_lists[3][j]->dtype()),
               ", but expected dtype=", to_string(DType::kFloat32));
    NVTE_CHECK(tensor_lists[4][j]->dtype() == DType::kFloat32, "Master param tensor ", j,
               " has dtype=", to_string(tensor_lists[4][j]->dtype()),
               ", but expected dtype=", to_string(DType::kFloat32));
    NVTE_CHECK(tensor_lists[5][j]->dtype() == DType::kFloat32, "Scale tensor ", j,
               " has dtype=", to_string(tensor_lists[5][j]->dtype()),
               ", but expected dtype=", to_string(DType::kFloat32));
    NVTE_CHECK(tensor_lists[6][j]->dtype() == DType::kFloat32, "Absmax tensor ", j,
               " has dtype=", to_string(tensor_lists[6][j]->dtype()),
               ", but expected dtype=", to_string(DType::kFloat32));
    NVTE_CHECK(tensor_lists[7][j]->dtype() == DType::kFloat32, "Scale-inverse tensor ", j,
               " has dtype=", to_string(tensor_lists[7][j]->dtype()),
               ", but expected dtype=", to_string(DType::kFloat32));
  }

  // Launch kernel
  if (requires_64bit_indexing(tensor_lists)) {
    TRANSFORMER_ENGINE_TYPE_SWITCH_FP8ONLY(
        fp8_dtype, FP8_T,
        TRANSFORMER_ENGINE_TYPE_SWITCH_NON_FP8ONLY(
            g_in_type_te, g_in_type,
            multi_tensor_apply_prefix<5, true>(
                (int64_t)BLOCK_SIZE, (int64_t)chunk_size, noop_flag, tensor_lists,
                AdamFunctorMaster<FP8_T, g_in_type, float, float, int64_t>(), stream, beta1, beta2,
                bias_correction1, bias_correction2, epsilon, lr, (adamMode_t)mode, weight_decay);));
  } else {
    TRANSFORMER_ENGINE_TYPE_SWITCH_FP8ONLY(
        fp8_dtype, FP8_T,
        TRANSFORMER_ENGINE_TYPE_SWITCH_NON_FP8ONLY(
            g_in_type_te, g_in_type,
            multi_tensor_apply_prefix<5, true>(
                BLOCK_SIZE, chunk_size, noop_flag, tensor_lists,
                AdamFunctorMaster<FP8_T, g_in_type, float, float, int32_t>(), stream, beta1, beta2,
                bias_correction1, bias_correction2, epsilon, lr, (adamMode_t)mode, weight_decay);));
  }
  NVTE_CHECK_CUDA(cudaGetLastError());
}

void multi_tensor_adam_capturable_cuda(int chunk_size, Tensor noop_flag,
                                       std::vector<std::vector<Tensor *>> tensor_lists, Tensor lr,
                                       const float beta1, const float beta2, const float epsilon,
                                       Tensor step, const int mode, const int bias_correction,
                                       const float weight_decay, Tensor inv_scale,
                                       cudaStream_t stream, const Tensor *rng_state = nullptr) {
  // Check tensor list sizes
  // 4 tensor lists: g, p, m, v
  const size_t num_tensor_lists = tensor_lists.size();
  NVTE_CHECK(num_tensor_lists == 4, "Expected 4 tensor lists, but found ", num_tensor_lists);
  const size_t num_tensors_per_list = tensor_lists[0].size();
  for (size_t i = 1; i < num_tensor_lists; i++) {
    NVTE_CHECK(tensor_lists[i].size() == num_tensors_per_list, "Tensor list ", i,
               " has size=", tensor_lists[i].size(), ", but expected size=", num_tensors_per_list);
  }

  // Check tensor dtypes
  const auto g_in_type_te = tensor_lists[0][0]->dtype();
  const auto p_in_type_te = tensor_lists[1][0]->dtype();
  for (size_t j = 0; j < num_tensors_per_list; j++) {
    NVTE_CHECK(tensor_lists[0][j]->dtype() == g_in_type_te, "Grad tensor ", j,
               " has dtype=", to_string(tensor_lists[0][j]->dtype()),
               ", but expected dtype=", to_string(g_in_type_te));
    NVTE_CHECK(tensor_lists[1][j]->dtype() == p_in_type_te, "Param tensor ", j,
               " has dtype=", to_string(tensor_lists[1][j]->dtype()),
               ", but expected dtype=", to_string(p_in_type_te));
    {
      const bool m_is_fp32 = tensor_lists[2][j]->dtype() == DType::kFloat32;
      const bool m_is_bf16 = tensor_lists[2][j]->dtype() == DType::kBFloat16;
      const bool v_is_fp32 = tensor_lists[3][j]->dtype() == DType::kFloat32;
      const bool v_is_bf16 = tensor_lists[3][j]->dtype() == DType::kBFloat16;
      NVTE_CHECK((m_is_fp32 && v_is_fp32) || (m_is_bf16 && v_is_bf16),
                 "First and second moment tensors must both be Float32 or both be BFloat16, but "
                 "tensor ",
                 j, " has first moment dtype=", to_string(tensor_lists[2][j]->dtype()),
                 " and second moment dtype=", to_string(tensor_lists[3][j]->dtype()));
    }
  }

  // Get moment dtype (m and v have the same dtype, already validated above)
  const auto moment_type_te = tensor_lists[2][0]->dtype();

  // Launch kernel
  const bool use_64bit_indexing = requires_64bit_indexing(tensor_lists);
  if (rng_state != nullptr) {
    NVTE_CHECK(p_in_type_te == DType::kBFloat16 || p_in_type_te == DType::kFloat16,
               "Stochastic rounding requires BFloat16 or Float16 parameters, but got ",
               to_string(p_in_type_te));
    const AdamRngState adam_rng = resolve_adam_rng_state(rng_state);
    if (use_64bit_indexing) {
      TRANSFORMER_ENGINE_TYPE_SWITCH_16BIT(
          p_in_type_te, p_in_type,
          TRANSFORMER_ENGINE_TYPE_SWITCH_NON_FP8ONLY(
              g_in_type_te, g_in_type,
              TRANSFORMER_ENGINE_TYPE_SWITCH_FP32_BF16(
                  moment_type_te, moment_type,
                  multi_tensor_apply_prefix<4>(
                      (int64_t)BLOCK_SIZE, (int64_t)chunk_size, noop_flag, tensor_lists,
                      AdamCapturableFunctor<p_in_type, g_in_type, moment_type, int64_t, true>(),
                      stream, beta1, beta2, reinterpret_cast<int *>(step.data.dptr),
                      bias_correction, epsilon, reinterpret_cast<float *>(lr.data.dptr),
                      (adamMode_t)mode, weight_decay,
                      reinterpret_cast<float *>(inv_scale.data.dptr), adam_rng);)))
    } else {
      TRANSFORMER_ENGINE_TYPE_SWITCH_16BIT(
          p_in_type_te, p_in_type,
          TRANSFORMER_ENGINE_TYPE_SWITCH_NON_FP8ONLY(
              g_in_type_te, g_in_type,
              TRANSFORMER_ENGINE_TYPE_SWITCH_FP32_BF16(
                  moment_type_te, moment_type,
                  multi_tensor_apply_prefix<4>(
                      BLOCK_SIZE, chunk_size, noop_flag, tensor_lists,
                      AdamCapturableFunctor<p_in_type, g_in_type, moment_type, int32_t, true>(),
                      stream, beta1, beta2, reinterpret_cast<int *>(step.data.dptr),
                      bias_correction, epsilon, reinterpret_cast<float *>(lr.data.dptr),
                      (adamMode_t)mode, weight_decay,
                      reinterpret_cast<float *>(inv_scale.data.dptr), adam_rng);)))
    }
  } else if (use_64bit_indexing) {
    TRANSFORMER_ENGINE_TYPE_SWITCH_NON_FP8ONLY(
        p_in_type_te, p_in_type,
        TRANSFORMER_ENGINE_TYPE_SWITCH_NON_FP8ONLY(
            g_in_type_te, g_in_type,
            TRANSFORMER_ENGINE_TYPE_SWITCH_FP32_BF16(
                moment_type_te, moment_type,
                multi_tensor_apply_prefix<4>(
                    (int64_t)BLOCK_SIZE, (int64_t)chunk_size, noop_flag, tensor_lists,
                    AdamCapturableFunctor<p_in_type, g_in_type, moment_type, int64_t>(), stream,
                    beta1, beta2, reinterpret_cast<int *>(step.data.dptr), bias_correction, epsilon,
                    reinterpret_cast<float *>(lr.data.dptr), (adamMode_t)mode, weight_decay,
                    reinterpret_cast<float *>(inv_scale.data.dptr));)))
  } else {
    TRANSFORMER_ENGINE_TYPE_SWITCH_NON_FP8ONLY(
        p_in_type_te, p_in_type,
        TRANSFORMER_ENGINE_TYPE_SWITCH_NON_FP8ONLY(
            g_in_type_te, g_in_type,
            TRANSFORMER_ENGINE_TYPE_SWITCH_FP32_BF16(
                moment_type_te, moment_type,
                multi_tensor_apply_prefix<4>(
                    BLOCK_SIZE, chunk_size, noop_flag, tensor_lists,
                    AdamCapturableFunctor<p_in_type, g_in_type, moment_type, int32_t>(), stream,
                    beta1, beta2, reinterpret_cast<int *>(step.data.dptr), bias_correction, epsilon,
                    reinterpret_cast<float *>(lr.data.dptr), (adamMode_t)mode, weight_decay,
                    reinterpret_cast<float *>(inv_scale.data.dptr));)))
  }

  NVTE_CHECK_CUDA(cudaGetLastError());
}

void multi_tensor_adam_capturable_master_cuda(int chunk_size, Tensor noop_flag,
                                              std::vector<std::vector<Tensor *>> tensor_lists,
                                              Tensor lr, const float beta1, const float beta2,
                                              const float epsilon, Tensor step, const int mode,
                                              const int bias_correction, const float weight_decay,
                                              Tensor inv_scale, cudaStream_t stream,
                                              const Tensor *rng_state = nullptr) {
  // Check tensor list sizes
  // 5 tensor lists: g, p, m, v, p_master
  const size_t num_tensor_lists = tensor_lists.size();
  NVTE_CHECK(num_tensor_lists == 5, "Expected 5 tensor lists, but found ", num_tensor_lists);
  const size_t num_tensors_per_list = tensor_lists[0].size();
  for (size_t i = 1; i < num_tensor_lists; i++) {
    NVTE_CHECK(tensor_lists[i].size() == num_tensors_per_list, "Tensor list ", i,
               " has size=", tensor_lists[i].size(), ", but expected size=", num_tensors_per_list);
  }

  // Check tensor dtypes
  const auto g_in_type_te = tensor_lists[0][0]->dtype();
  const auto p_in_type_te = tensor_lists[1][0]->dtype();
  for (size_t j = 0; j < num_tensors_per_list; j++) {
    NVTE_CHECK(tensor_lists[0][j]->dtype() == g_in_type_te, "Grad tensor ", j,
               " has dtype=", to_string(tensor_lists[0][j]->dtype()),
               ", but expected dtype=", to_string(g_in_type_te));
    NVTE_CHECK(tensor_lists[1][j]->dtype() == p_in_type_te, "Param tensor ", j,
               " has dtype=", to_string(tensor_lists[1][j]->dtype()),
               ", but expected dtype=", to_string(p_in_type_te));
    {
      const bool m_is_fp32 = tensor_lists[2][j]->dtype() == DType::kFloat32;
      const bool m_is_bf16 = tensor_lists[2][j]->dtype() == DType::kBFloat16;
      const bool v_is_fp32 = tensor_lists[3][j]->dtype() == DType::kFloat32;
      const bool v_is_bf16 = tensor_lists[3][j]->dtype() == DType::kBFloat16;
      NVTE_CHECK((m_is_fp32 && v_is_fp32) || (m_is_bf16 && v_is_bf16),
                 "First and second moment tensors must both be Float32 or both be BFloat16, but "
                 "tensor ",
                 j, " has first moment dtype=", to_string(tensor_lists[2][j]->dtype()),
                 " and second moment dtype=", to_string(tensor_lists[3][j]->dtype()));
    }
    NVTE_CHECK(tensor_lists[4][j]->dtype() == DType::kFloat32, "Master param tensor ", j,
               " has dtype=", to_string(tensor_lists[4][j]->dtype()),
               ", but expected dtype=", to_string(DType::kFloat32));
  }

  // Get moment dtype (m and v have the same dtype, already validated above)
  const auto moment_type_te = tensor_lists[2][0]->dtype();

  // Launch kernel
  const bool use_64bit_indexing = requires_64bit_indexing(tensor_lists);
  if (rng_state != nullptr) {
    NVTE_CHECK(p_in_type_te == DType::kBFloat16 || p_in_type_te == DType::kFloat16,
               "Stochastic rounding requires BFloat16 or Float16 parameters, but got ",
               to_string(p_in_type_te));
    const AdamRngState adam_rng = resolve_adam_rng_state(rng_state);
    if (use_64bit_indexing) {
      TRANSFORMER_ENGINE_TYPE_SWITCH_16BIT(
          p_in_type_te, p_in_type,
          TRANSFORMER_ENGINE_TYPE_SWITCH_NON_FP8ONLY(
              g_in_type_te, g_in_type,
              TRANSFORMER_ENGINE_TYPE_SWITCH_FP32_BF16(
                  moment_type_te, moment_type,
                  multi_tensor_apply_prefix<5>(
                      (int64_t)BLOCK_SIZE, (int64_t)chunk_size, noop_flag, tensor_lists,
                      AdamCapturableMasterFunctor<p_in_type, g_in_type, float, moment_type, int64_t,
                                                  true>(),
                      stream, beta1, beta2, reinterpret_cast<int *>(step.data.dptr),
                      bias_correction, epsilon, reinterpret_cast<float *>(lr.data.dptr),
                      (adamMode_t)mode, weight_decay,
                      reinterpret_cast<float *>(inv_scale.data.dptr), adam_rng);)))
    } else {
      TRANSFORMER_ENGINE_TYPE_SWITCH_16BIT(
          p_in_type_te, p_in_type,
          TRANSFORMER_ENGINE_TYPE_SWITCH_NON_FP8ONLY(
              g_in_type_te, g_in_type,
              TRANSFORMER_ENGINE_TYPE_SWITCH_FP32_BF16(
                  moment_type_te, moment_type,
                  multi_tensor_apply_prefix<5>(
                      BLOCK_SIZE, chunk_size, noop_flag, tensor_lists,
                      AdamCapturableMasterFunctor<p_in_type, g_in_type, float, moment_type, int32_t,
                                                  true>(),
                      stream, beta1, beta2, reinterpret_cast<int *>(step.data.dptr),
                      bias_correction, epsilon, reinterpret_cast<float *>(lr.data.dptr),
                      (adamMode_t)mode, weight_decay,
                      reinterpret_cast<float *>(inv_scale.data.dptr), adam_rng);)))
    }
  } else if (use_64bit_indexing) {
    TRANSFORMER_ENGINE_TYPE_SWITCH_NON_FP8ONLY(
        p_in_type_te, p_in_type,
        TRANSFORMER_ENGINE_TYPE_SWITCH_NON_FP8ONLY(
            g_in_type_te, g_in_type,
            TRANSFORMER_ENGINE_TYPE_SWITCH_FP32_BF16(
                moment_type_te, moment_type,
                multi_tensor_apply_prefix<5>(
                    (int64_t)BLOCK_SIZE, (int64_t)chunk_size, noop_flag, tensor_lists,
                    AdamCapturableMasterFunctor<p_in_type, g_in_type, float, moment_type,
                                                int64_t>(),
                    stream, beta1, beta2, reinterpret_cast<int *>(step.data.dptr), bias_correction,
                    epsilon, reinterpret_cast<float *>(lr.data.dptr), (adamMode_t)mode,
                    weight_decay, reinterpret_cast<float *>(inv_scale.data.dptr));)))
  } else {
    TRANSFORMER_ENGINE_TYPE_SWITCH_NON_FP8ONLY(
        p_in_type_te, p_in_type,
        TRANSFORMER_ENGINE_TYPE_SWITCH_NON_FP8ONLY(
            g_in_type_te, g_in_type,
            TRANSFORMER_ENGINE_TYPE_SWITCH_FP32_BF16(
                moment_type_te, moment_type,
                multi_tensor_apply_prefix<5>(
                    BLOCK_SIZE, chunk_size, noop_flag, tensor_lists,
                    AdamCapturableMasterFunctor<p_in_type, g_in_type, float, moment_type,
                                                int32_t>(),
                    stream, beta1, beta2, reinterpret_cast<int *>(step.data.dptr), bias_correction,
                    epsilon, reinterpret_cast<float *>(lr.data.dptr), (adamMode_t)mode,
                    weight_decay, reinterpret_cast<float *>(inv_scale.data.dptr));)))
  }

  NVTE_CHECK_CUDA(cudaGetLastError());
}

}  // namespace multi_tensor_adam
}  // namespace transformer_engine

void nvte_multi_tensor_adam_cuda(int chunk_size, NVTETensor noop_flag, NVTETensor **tensor_lists,
                                 const size_t num_tensor_lists, const size_t num_tensors_per_list,
                                 const float lr, const float beta1, const float beta2,
                                 const float epsilon, const int step, const int mode,
                                 const bool bias_correction, const float weight_decay,
                                 cudaStream_t stream) {
  NVTE_API_CALL(nvte_multi_tensor_adam_cuda);
  using namespace transformer_engine;

  multi_tensor_adam::multi_tensor_adam_cuda(
      chunk_size, *convertNVTETensorCheck(noop_flag),
      convert_tensor_array(tensor_lists, num_tensor_lists, num_tensors_per_list), lr, beta1, beta2,
      epsilon, step, mode, bias_correction, weight_decay, stream);
}

void nvte_multi_tensor_adam_sr_cuda(int chunk_size, NVTETensor noop_flag, NVTETensor **tensor_lists,
                                    const size_t num_tensor_lists,
                                    const size_t num_tensors_per_list, const float lr,
                                    const float beta1, const float beta2, const float epsilon,
                                    const int step, const int mode, const bool bias_correction,
                                    const float weight_decay, NVTETensor rng_state,
                                    cudaStream_t stream) {
  NVTE_API_CALL(nvte_multi_tensor_adam_sr_cuda);
  using namespace transformer_engine;

  multi_tensor_adam::multi_tensor_adam_cuda(
      chunk_size, *convertNVTETensorCheck(noop_flag),
      convert_tensor_array(tensor_lists, num_tensor_lists, num_tensors_per_list), lr, beta1, beta2,
      epsilon, step, mode, bias_correction, weight_decay, stream,
      convertNVTETensorCheck(rng_state));
}

void nvte_multi_tensor_adam_param_remainder_cuda(
    int chunk_size, NVTETensor noop_flag, NVTETensor **tensor_lists, const size_t num_tensor_lists,
    const size_t num_tensors_per_list, const float lr, const float beta1, const float beta2,
    const float epsilon, const int step, const int mode, const bool bias_correction,
    const float weight_decay, cudaStream_t stream) {
  NVTE_API_CALL(nvte_multi_tensor_adam_param_remainder_cuda);
  using namespace transformer_engine;

  multi_tensor_adam::multi_tensor_adam_param_remainder_cuda(
      chunk_size, *convertNVTETensorCheck(noop_flag),
      convert_tensor_array(tensor_lists, num_tensor_lists, num_tensors_per_list), lr, beta1, beta2,
      epsilon, step, mode, bias_correction, weight_decay, stream);
}

void nvte_multi_tensor_adam_param_remainder_sr_cuda(
    int chunk_size, NVTETensor noop_flag, NVTETensor **tensor_lists, const size_t num_tensor_lists,
    const size_t num_tensors_per_list, const float lr, const float beta1, const float beta2,
    const float epsilon, const int step, const int mode, const bool bias_correction,
    const float weight_decay, NVTETensor rng_state, cudaStream_t stream) {
  NVTE_API_CALL(nvte_multi_tensor_adam_param_remainder_sr_cuda);
  using namespace transformer_engine;

  multi_tensor_adam::multi_tensor_adam_param_remainder_cuda(
      chunk_size, *convertNVTETensorCheck(noop_flag),
      convert_tensor_array(tensor_lists, num_tensor_lists, num_tensors_per_list), lr, beta1, beta2,
      epsilon, step, mode, bias_correction, weight_decay, stream,
      convertNVTETensorCheck(rng_state));
}

void nvte_multi_tensor_adam_fp8_cuda(int chunk_size, NVTETensor noop_flag,
                                     NVTETensor **tensor_lists, const size_t num_tensor_lists,
                                     const size_t num_tensors_per_list, const float lr,
                                     const float beta1, const float beta2, const float epsilon,
                                     const int step, const int mode, const bool bias_correction,
                                     const float weight_decay, const NVTEDType fp8_dtype,
                                     cudaStream_t stream) {
  NVTE_API_CALL(nvte_multi_tensor_adam_fp8_cuda);
  using namespace transformer_engine;

  multi_tensor_adam::multi_tensor_adam_fp8_cuda(
      chunk_size, *convertNVTETensorCheck(noop_flag),
      convert_tensor_array(tensor_lists, num_tensor_lists, num_tensors_per_list), lr, beta1, beta2,
      epsilon, step, mode, bias_correction, weight_decay, static_cast<DType>(fp8_dtype), stream);
}

void nvte_multi_tensor_adam_capturable_cuda(
    int chunk_size, NVTETensor noop_flag, NVTETensor **tensor_lists, const size_t num_tensor_lists,
    const size_t num_tensors_per_list, NVTETensor lr, const float beta1, const float beta2,
    const float epsilon, NVTETensor step, const int mode, const bool bias_correction,
    const float weight_decay, NVTETensor inv_scale, cudaStream_t stream) {
  NVTE_API_CALL(nvte_multi_tensor_adam_capturable_cuda);
  using namespace transformer_engine;

  multi_tensor_adam::multi_tensor_adam_capturable_cuda(
      chunk_size, *convertNVTETensorCheck(noop_flag),
      convert_tensor_array(tensor_lists, num_tensor_lists, num_tensors_per_list),
      *convertNVTETensorCheck(lr), beta1, beta2, epsilon, *convertNVTETensorCheck(step), mode,
      bias_correction, weight_decay, *convertNVTETensorCheck(inv_scale), stream);
}

void nvte_multi_tensor_adam_capturable_sr_cuda(
    int chunk_size, NVTETensor noop_flag, NVTETensor **tensor_lists, const size_t num_tensor_lists,
    const size_t num_tensors_per_list, NVTETensor lr, const float beta1, const float beta2,
    const float epsilon, NVTETensor step, const int mode, const bool bias_correction,
    const float weight_decay, NVTETensor inv_scale, NVTETensor rng_state, cudaStream_t stream) {
  NVTE_API_CALL(nvte_multi_tensor_adam_capturable_sr_cuda);
  using namespace transformer_engine;

  multi_tensor_adam::multi_tensor_adam_capturable_cuda(
      chunk_size, *convertNVTETensorCheck(noop_flag),
      convert_tensor_array(tensor_lists, num_tensor_lists, num_tensors_per_list),
      *convertNVTETensorCheck(lr), beta1, beta2, epsilon, *convertNVTETensorCheck(step), mode,
      bias_correction, weight_decay, *convertNVTETensorCheck(inv_scale), stream,
      convertNVTETensorCheck(rng_state));
}

void nvte_multi_tensor_adam_capturable_master_cuda(
    int chunk_size, NVTETensor noop_flag, NVTETensor **tensor_lists, const size_t num_tensor_lists,
    const size_t num_tensors_per_list, NVTETensor lr, const float beta1, const float beta2,
    const float epsilon, NVTETensor step, const int mode, const bool bias_correction,
    const float weight_decay, NVTETensor inv_scale, cudaStream_t stream) {
  NVTE_API_CALL(nvte_multi_tensor_adam_capturable_master_cuda);
  using namespace transformer_engine;

  multi_tensor_adam::multi_tensor_adam_capturable_master_cuda(
      chunk_size, *convertNVTETensorCheck(noop_flag),
      convert_tensor_array(tensor_lists, num_tensor_lists, num_tensors_per_list),
      *convertNVTETensorCheck(lr), beta1, beta2, epsilon, *convertNVTETensorCheck(step), mode,
      bias_correction, weight_decay, *convertNVTETensorCheck(inv_scale), stream);
}

void nvte_multi_tensor_adam_capturable_master_sr_cuda(
    int chunk_size, NVTETensor noop_flag, NVTETensor **tensor_lists, const size_t num_tensor_lists,
    const size_t num_tensors_per_list, NVTETensor lr, const float beta1, const float beta2,
    const float epsilon, NVTETensor step, const int mode, const bool bias_correction,
    const float weight_decay, NVTETensor inv_scale, NVTETensor rng_state, cudaStream_t stream) {
  NVTE_API_CALL(nvte_multi_tensor_adam_capturable_master_sr_cuda);
  using namespace transformer_engine;

  multi_tensor_adam::multi_tensor_adam_capturable_master_cuda(
      chunk_size, *convertNVTETensorCheck(noop_flag),
      convert_tensor_array(tensor_lists, num_tensor_lists, num_tensors_per_list),
      *convertNVTETensorCheck(lr), beta1, beta2, epsilon, *convertNVTETensorCheck(step), mode,
      bias_correction, weight_decay, *convertNVTETensorCheck(inv_scale), stream,
      convertNVTETensorCheck(rng_state));
}
