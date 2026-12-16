/*************************************************************************
 * Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * See LICENSE for license information.
 ************************************************************************/

#include <assert.h>
#include <cuda_fp8.h>
#include <transformer_engine/multi_tensor.h>
#include <transformer_engine/transformer_engine.h>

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

// Initialize per-thread Philox4x32 state with a subsequence unique across both multi_tensor_apply
// launches (start_tensor_this_launch + tensor_loc) and threads within a tensor.
__device__ __forceinline__ void init_adam_philox(PhiloxRng &rng, const uint64_t *rng_state,
                                                 const int start_tensor_this_launch,
                                                 const int64_t tensor_loc,
                                                 const int64_t chunk_idx) {
  const uint64_t global_tensor_idx = static_cast<uint64_t>(start_tensor_this_launch + tensor_loc);
  const uint64_t thread_in_tensor =
      static_cast<uint64_t>(chunk_idx) * static_cast<uint64_t>(blockDim.x) +
      static_cast<uint64_t>(threadIdx.x);
  const size_t rng_sequence = (global_tensor_idx << 32) ^ thread_in_tensor;
  const size_t rng_seed = rng_state != nullptr ? static_cast<size_t>(rng_state[0]) : 0;
  const size_t rng_offset = rng_state != nullptr ? static_cast<size_t>(rng_state[1]) : 0;
  rng.init(rng_seed, rng_sequence, rng_offset);
}

// Unbiased FP32 -> BF16 stochastic rounding using 16 random bits from rand_bits.
// Follows TE's satfinite SR convention: unbiased across [-BF16_MAX, BF16_MAX], saturates finite
// values strictly above BF16_MAX to +/-BF16_MAX, and preserves +/-Inf and quiet NaNs.
__device__ __forceinline__ bf16 stochastic_round_fp32_to_bf16(const float x,
                                                              const uint32_t rand_bits) {
  const uint32_t u32 = __float_as_uint(x);
  if ((u32 & 0x7F800000u) == 0x7F800000u) {
    uint16_t hi = static_cast<uint16_t>(u32 >> 16);
    if ((u32 & 0x7FFFFFFFu) > 0x7F800000u) {
      hi |= 0x0040u;  // Ensure quiet NaN if payload lived only in lower 16 bits.
    }
    return __ushort_as_bfloat16(hi);
  }
  const uint16_t hi = static_cast<uint16_t>(u32 >> 16);
  const uint32_t lo16 = u32 & 0xFFFFu;
  const uint32_t rand16 = rand_bits & 0xFFFFu;
  const uint16_t carry = ((hi & 0x7FFFu) < 0x7F7Fu) ? static_cast<uint16_t>((lo16 + rand16) >> 16)
                                                    : static_cast<uint16_t>(0);
  return __ushort_as_bfloat16(static_cast<uint16_t>(hi + carry));
}

// Unbiased FP32 -> FP16 stochastic rounding using 16 random bits from rand_bits.
// Follows TE's satfinite SR convention: unbiased across [-FP16_MAX, FP16_MAX] (normal, subnormal,
// and underflow-to-zero), saturates finite values with |x| >= 65504 to +/-FP16_MAX, and preserves
// +/-Inf and quiet NaNs.
__device__ __forceinline__ fp16 stochastic_round_fp32_to_fp16(const float x,
                                                              const uint32_t rand_bits) {
  const uint32_t u32 = __float_as_uint(x);
  const uint16_t sign16 = static_cast<uint16_t>((u32 >> 16) & 0x8000u);
  const uint32_t abs_u32 = u32 & 0x7FFFFFFFu;
  if (abs_u32 >= 0x7F800000u) {
    return __ushort_as_half(sign16 | ((abs_u32 > 0x7F800000u) ? 0x7E00u : 0x7C00u));
  }
  // 0x477FE000 == 65504.0f (FP16_MAX); saturate finite magnitudes >= FP16_MAX to +/-FP16_MAX.
  if (abs_u32 >= 0x477FE000u) {
    return __ushort_as_half(sign16 | 0x7BFFu);
  }
  // Normal FP16 range: [2^-14 (0x38800000), 65504.0f). Drop 13 trailing FP32 mantissa bits.
  if (abs_u32 >= 0x38800000u) {
    const uint32_t rounded = (abs_u32 + (rand_bits & 0x1FFFu)) & ~0x1FFFu;
    const uint16_t exp16 = static_cast<uint16_t>(((rounded >> 23) - 112u) << 10);
    const uint16_t mant16 = static_cast<uint16_t>((rounded >> 13) & 0x3FFu);
    return __ushort_as_half(sign16 | exp16 | mant16);
  }
  // Subnormal & underflow range [0, 2^-14): uniform grid with step 2^-24.
  const float scaled = fabsf(x) * 16777216.0f;  // [0, 1024)
  const float base = floorf(scaled);            // exact integer in [0, 1023]
  const float frac = scaled - base;             // exact in [0, 1)
  const float u = (static_cast<float>(rand_bits & 0xFFFFu) + 0.5f) * (1.0f / 65536.0f);
  const uint16_t bits16 = static_cast<uint16_t>(base) + static_cast<uint16_t>(u < frac);
  return __ushort_as_half(sign16 | bits16);
}

template <typename PARAM_T>
__device__ __forceinline__ PARAM_T stochastic_round_fp32_to_16bit(const float x,
                                                                  const uint32_t rand_bits) {
  if constexpr (std::is_same_v<PARAM_T, bf16>) {
    return stochastic_round_fp32_to_bf16(x, rand_bits);
  } else if constexpr (std::is_same_v<PARAM_T, fp16>) {
    return stochastic_round_fp32_to_fp16(x, rand_bits);
  } else {
    static_assert(std::is_same_v<PARAM_T, bf16> || std::is_same_v<PARAM_T, fp16>,
                  "Stochastic rounding is only supported for BF16 and FP16 parameters.");
  }
}

inline const uint64_t *validate_adam_rng_state(const Tensor *rng_state) {
  NVTE_CHECK(rng_state->dtype() == DType::kInt64,
             "RNG state tensor must have dtype Int64, but got ", to_string(rng_state->dtype()));
  NVTE_CHECK(rng_state->data.shape == Shape{2}, "RNG state tensor must have shape [2], but got ",
             rng_state->data.shape);
  return reinterpret_cast<const uint64_t *>(rng_state->data.dptr);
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
                                             TensorListMetadata<5, is_fp8_type> &tl,  // NOLINT(*)
                                             const float beta1, const float beta2,
                                             const float beta1_correction,
                                             const float beta2_correction, const float epsilon,
                                             const float lr, adamMode_t mode, const float decay,
                                             const uint64_t *rng_state = nullptr) {
    // I'd like this kernel to propagate infs/nans.
    // if(*noop_gmem == 1)
    //   return;

    FP8Data<is_fp8_type> fp8_data;

    index_t tensor_loc = tl.block_to_tensor[blockIdx.x];

    // potentially use to pass in list of scalar
    // int tensor_num = tl.start_tensor_this_launch + tensor_loc;

    index_t chunk_idx = tl.block_to_chunk[blockIdx.x];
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

    if constexpr (is_fp8_type) {
      float *scale_ptr = reinterpret_cast<float *>(tl.fp8_meta_addresses[0][tensor_loc]);
      fp8_data.scale = scale_ptr != nullptr ? *scale_ptr : 1;
      fp8_data.amax_ptr = reinterpret_cast<float *>(tl.fp8_meta_addresses[1][tensor_loc]);
      fp8_data.scale_inv_ptr = reinterpret_cast<float *>(tl.fp8_meta_addresses[2][tensor_loc]);
      fp8_data.warp_id = threadIdx.x / THREADS_PER_WARP;
      fp8_data.max = 0;
    }

    PhiloxRng rng;
    if constexpr (STOCHASTIC_ROUNDING) {
      init_adam_philox(rng, rng_state, tl.start_tensor_this_launch, tensor_loc, chunk_idx);
    }

    // see note in multi_tensor_scale_kernel.cu
    for (index_t i_start = 0; i_start < n && i_start < chunk_size; i_start += blockDim.x * ILP) {
      MATH_T r_g[ILP];
      MATH_T r_p[ILP];
      MATH_T r_m[ILP];
      MATH_T r_v[ILP];
#pragma unroll
      for (int ii = 0; ii < ILP; ii++) {
        int i = i_start + threadIdx.x + ii * blockDim.x;
        if (i < n && i < chunk_size) {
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
#pragma unroll
      for (int ii = 0; ii < ILP; ii++) {
        if (mode == ADAM_MODE_0) {  // L2
          r_g[ii] = r_g[ii] + (decay * r_p[ii]);
          r_m[ii] = beta1 * r_m[ii] + (1 - beta1) * r_g[ii];
          r_v[ii] = beta2 * r_v[ii] + (1 - beta2) * r_g[ii] * r_g[ii];
          MATH_T next_m_unbiased = r_m[ii] / beta1_correction;
          MATH_T next_v_unbiased = r_v[ii] / beta2_correction;
          MATH_T denom = sqrtf(next_v_unbiased) + epsilon;
          MATH_T update = next_m_unbiased / denom;
          r_p[ii] = r_p[ii] - (lr * update);
        } else {  // weight decay
          r_m[ii] = beta1 * r_m[ii] + (1 - beta1) * r_g[ii];
          r_v[ii] = beta2 * r_v[ii] + (1 - beta2) * r_g[ii] * r_g[ii];
          MATH_T next_m_unbiased = r_m[ii] / beta1_correction;
          MATH_T next_v_unbiased = r_v[ii] / beta2_correction;
          MATH_T denom = sqrtf(next_v_unbiased) + epsilon;
          MATH_T update = (next_m_unbiased / denom) + (decay * r_p[ii]);
          r_p[ii] = r_p[ii] - (lr * update);
        }
      }

      uint32_t rands[ILP] = {0, 0, 0, 0};
      if constexpr (STOCHASTIC_ROUNDING) {
        static_assert(ILP == 4, "Philox generate4 expects ILP == 4");
        const uint4 rand4 = rng.generate4();
        rands[0] = rand4.x;
        rands[1] = rand4.y;
        rands[2] = rand4.z;
        rands[3] = rand4.w;
      }

#pragma unroll
      for (int ii = 0; ii < ILP; ii++) {
        int i = i_start + threadIdx.x + ii * blockDim.x;
        if (i < n && i < chunk_size) {
          p_master[i] = static_cast<FULL_T>(r_p[ii]);
          m[i] = static_cast<MOMENT_T>(r_m[ii]);
          v[i] = static_cast<MOMENT_T>(r_v[ii]);
          if constexpr (is_fp8_type) {
            __builtin_assume(fp8_data.max >= 0);
            fp8_data.max = fmaxf(fabsf(r_p[ii]), fp8_data.max);
            p[i] = static_cast<PARAM_T>(r_p[ii] * fp8_data.scale);
          } else if constexpr (STOCHASTIC_ROUNDING) {
            p[i] = stochastic_round_fp32_to_16bit<PARAM_T>(r_p[ii], rands[ii]);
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
                                             TensorListMetadata<5> &tl,  // NOLINT(*)
                                             const float beta1, const float beta2,
                                             const float beta1_correction,
                                             const float beta2_correction, const float epsilon,
                                             const float lr, adamMode_t mode, const float decay,
                                             const uint64_t *rng_state = nullptr) {
    index_t tensor_loc = tl.block_to_tensor[blockIdx.x];

    index_t chunk_idx = tl.block_to_chunk[blockIdx.x];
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

    PhiloxRng rng;
    if constexpr (STOCHASTIC_ROUNDING) {
      init_adam_philox(rng, rng_state, tl.start_tensor_this_launch, tensor_loc, chunk_idx);
    }

    // see note in multi_tensor_scale_kernel.cu
    for (index_t i_start = 0; i_start < n && i_start < chunk_size; i_start += blockDim.x * ILP) {
      union fp32_or_int162 {
        float fp32;
        int16_t int16[2];
      };
      fp32_or_int162 local_master_param[ILP];
      int16_t local_p[ILP];
      int16_t local_p_rem[ILP];
      MATH_T r_g[ILP];
      MATH_T r_m[ILP];
      MATH_T r_v[ILP];
#pragma unroll
      for (int ii = 0; ii < ILP; ii++) {
        int i = i_start + threadIdx.x + ii * blockDim.x;
        if (i < n && i < chunk_size) {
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
// Reconstruct FP32 params
#pragma unroll
      for (int ii = 0; ii < ILP; ii++) {
        if constexpr (STOCHASTIC_ROUNDING) {
          const uint16_t raw = static_cast<uint16_t>(local_p_rem[ii]);
          const uint16_t carry = raw >> 15;
          const uint16_t lo15 = raw & 0x7FFFu;
          const uint16_t hi = static_cast<uint16_t>(local_p[ii]) - carry;
          const uint32_t u32 =
              (static_cast<uint32_t>(hi) << 16) | (static_cast<uint32_t>(lo15) << 1);
          local_master_param[ii].fp32 = __uint_as_float(u32);
        } else {
          if (local_p_rem[ii] < 0) local_p[ii]--;  // Undo rounding
          local_master_param[ii].int16[1] = local_p[ii];
          local_master_param[ii].int16[0] = local_p_rem[ii];
        }
      }

      MATH_T *r_p = reinterpret_cast<MATH_T *>(local_master_param);

#pragma unroll
      for (int ii = 0; ii < ILP; ii++) {
        if (mode == ADAM_MODE_0) {  // L2
          r_g[ii] = r_g[ii] + (decay * r_p[ii]);
          r_m[ii] = beta1 * r_m[ii] + (1 - beta1) * r_g[ii];
          r_v[ii] = beta2 * r_v[ii] + (1 - beta2) * r_g[ii] * r_g[ii];
          MATH_T next_m_unbiased = r_m[ii] / beta1_correction;
          MATH_T next_v_unbiased = r_v[ii] / beta2_correction;
          MATH_T denom = sqrtf(next_v_unbiased) + epsilon;
          MATH_T update = next_m_unbiased / denom;
          r_p[ii] = r_p[ii] - (lr * update);
        } else {  // weight decay
          r_m[ii] = beta1 * r_m[ii] + (1 - beta1) * r_g[ii];
          r_v[ii] = beta2 * r_v[ii] + (1 - beta2) * r_g[ii] * r_g[ii];
          MATH_T next_m_unbiased = r_m[ii] / beta1_correction;
          MATH_T next_v_unbiased = r_v[ii] / beta2_correction;
          MATH_T denom = sqrtf(next_v_unbiased) + epsilon;
          MATH_T update = (next_m_unbiased / denom) + (decay * r_p[ii]);
          r_p[ii] = r_p[ii] - (lr * update);
        }
      }

      // Split into BF16 params and remainders
      if constexpr (STOCHASTIC_ROUNDING) {
        static_assert(ILP == 4, "Philox generate4 expects ILP == 4");
        const uint4 rand4 = rng.generate4();
        const uint32_t rands[ILP] = {rand4.x, rand4.y, rand4.z, rand4.w};
#pragma unroll
        for (int ii = 0; ii < ILP; ii++) {
          const uint32_t u32 = __float_as_uint(r_p[ii]);
          if ((u32 & 0x7F800000u) == 0x7F800000u) {
            // Preserve +/-Inf and quiet NaNs without altering exponent/carry.
            uint16_t hi = static_cast<uint16_t>(u32 >> 16);
            if ((u32 & 0x7FFFFFFFu) > 0x7F800000u) {
              hi |= 0x0040u;  // Ensure quiet NaN if payload lived only in lower 16 bits.
            }
            local_p[ii] = static_cast<int16_t>(hi);
            local_p_rem[ii] = 0;
          } else {
            // Two-stage unbiased stochastic rounding into the self-contained 31-bit format:
            //   1. Stochastically round bit 0 to obtain an unbiased 31-bit float (22-bit mantissa),
            //      guarding max finite FP32 (0x7F7FFFFF) against overflowing to Inf.
            //   2. Independently stochastically round the upper 15 remainder bits (lo15) to BF16
            //      with P(carry = 1 | u32_even) = lo15 / 32768 for all values in
            //      [-BF16_MAX, BF16_MAX]. By iterated expectation,
            //      E[bf16(hi + carry)] == E[u32_even] == r_p[ii].
            //   3. Mirroring TE's satfinite SR convention, finite masters with |r_p| > BF16_MAX
            //      ((hi & 0x7FFF) == 0x7F7F) clamp carry = 0 so the model-visible BF16 parameter
            //      saturates to +/-BF16_MAX instead of becoming +/-Inf, while (p, rem) still
            //      preserves the finite 31-bit master.
            const uint32_t r = rands[ii];
            const uint32_t add_bit0 = ((u32 & 0x7FFFFFFFu) < 0x7F7FFFFFu) ? (r & 1u) : 0u;
            const uint32_t u32_even = (u32 + add_bit0) & ~1u;
            const uint16_t hi = static_cast<uint16_t>(u32_even >> 16);
            const uint16_t lo15 = static_cast<uint16_t>((u32_even >> 1) & 0x7FFFu);
            const uint16_t rand15 = static_cast<uint16_t>((r >> 1) & 0x7FFFu);
            const uint16_t carry = ((hi & 0x7FFFu) < 0x7F7Fu)
                                       ? static_cast<uint16_t>((lo15 + rand15) >> 15)
                                       : static_cast<uint16_t>(0);
            local_p[ii] = static_cast<int16_t>(static_cast<uint16_t>(hi + carry));
            local_p_rem[ii] = static_cast<int16_t>(static_cast<uint16_t>((carry << 15) | lo15));
          }
        }
      } else {
#pragma unroll
        for (int ii = 0; ii < ILP; ii++) {
          local_p[ii] = local_master_param[ii].int16[1];
          local_p_rem[ii] = local_master_param[ii].int16[0];
          if (local_p_rem[ii] < 0) local_p[ii]++;  // Round up
        }
      }

#pragma unroll
      for (int ii = 0; ii < ILP; ii++) {
        int i = i_start + threadIdx.x + ii * blockDim.x;
        if (i < n && i < chunk_size) {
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
                                             TensorListMetadata<4> &tl,  // NOLINT(*)
                                             const float beta1, const float beta2,
                                             const float beta1_correction,
                                             const float beta2_correction, const float epsilon,
                                             const float lr, adamMode_t mode, const float decay,
                                             const uint64_t *rng_state = nullptr) {
    // I'd like this kernel to propagate infs/nans.
    // if(*noop_gmem == 1)
    //   return;

    index_t tensor_loc = tl.block_to_tensor[blockIdx.x];

    // potentially use to pass in list of scalar
    // int tensor_num = tl.start_tensor_this_launch + tensor_loc;

    index_t chunk_idx = tl.block_to_chunk[blockIdx.x];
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

    PhiloxRng rng;
    if constexpr (STOCHASTIC_ROUNDING) {
      init_adam_philox(rng, rng_state, tl.start_tensor_this_launch, tensor_loc, chunk_idx);
    }

    // see note in multi_tensor_scale_kernel.cu
    for (index_t i_start = 0; i_start < n && i_start < chunk_size; i_start += blockDim.x * ILP) {
      MATH_T r_g[ILP];
      MATH_T r_p[ILP];
      MATH_T r_m[ILP];
      MATH_T r_v[ILP];
#pragma unroll
      for (int ii = 0; ii < ILP; ii++) {
        int i = i_start + threadIdx.x + ii * blockDim.x;
        if (i < n && i < chunk_size) {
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
#pragma unroll
      for (int ii = 0; ii < ILP; ii++) {
        if (mode == ADAM_MODE_0) {  // L2
          r_g[ii] = r_g[ii] + (decay * r_p[ii]);
          r_m[ii] = beta1 * r_m[ii] + (1 - beta1) * r_g[ii];
          r_v[ii] = beta2 * r_v[ii] + (1 - beta2) * r_g[ii] * r_g[ii];
          MATH_T next_m_unbiased = r_m[ii] / beta1_correction;
          MATH_T next_v_unbiased = r_v[ii] / beta2_correction;
          MATH_T denom = sqrtf(next_v_unbiased) + epsilon;
          MATH_T update = next_m_unbiased / denom;
          r_p[ii] = r_p[ii] - (lr * update);
        } else {  // weight decay
          r_m[ii] = beta1 * r_m[ii] + (1 - beta1) * r_g[ii];
          r_v[ii] = beta2 * r_v[ii] + (1 - beta2) * r_g[ii] * r_g[ii];
          MATH_T next_m_unbiased = r_m[ii] / beta1_correction;
          MATH_T next_v_unbiased = r_v[ii] / beta2_correction;
          MATH_T denom = sqrtf(next_v_unbiased) + epsilon;
          MATH_T update = (next_m_unbiased / denom) + (decay * r_p[ii]);
          r_p[ii] = r_p[ii] - (lr * update);
        }
      }
      uint32_t rands[ILP] = {0, 0, 0, 0};
      if constexpr (STOCHASTIC_ROUNDING) {
        static_assert(ILP == 4, "Philox generate4 expects ILP == 4");
        const uint4 rand4 = rng.generate4();
        rands[0] = rand4.x;
        rands[1] = rand4.y;
        rands[2] = rand4.z;
        rands[3] = rand4.w;
      }
#pragma unroll
      for (int ii = 0; ii < ILP; ii++) {
        int i = i_start + threadIdx.x + ii * blockDim.x;
        if (i < n && i < chunk_size) {
          if constexpr (STOCHASTIC_ROUNDING) {
            p[i] = stochastic_round_fp32_to_16bit<PARAM_T>(r_p[ii], rands[ii]);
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
                                             TensorListMetadata<4> &tl,  // NOLINT(*)
                                             const float beta1, const float beta2, const int *step,
                                             const int bias_correction, const float epsilon,
                                             const float *lr_ptr, adamMode_t mode,
                                             const float decay, const float *inv_scale_ptr,
                                             const uint64_t *rng_state = nullptr) {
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

    index_t tensor_loc = tl.block_to_tensor[blockIdx.x];

    // potentially use to pass in list of scalar
    // int tensor_num = tl.start_tensor_this_launch + tensor_loc;

    index_t chunk_idx = tl.block_to_chunk[blockIdx.x];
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

    PhiloxRng rng;
    if constexpr (STOCHASTIC_ROUNDING) {
      init_adam_philox(rng, rng_state, tl.start_tensor_this_launch, tensor_loc, chunk_idx);
    }

    // see note in multi_tensor_scale_kernel.cu
    for (index_t i_start = 0; i_start < n && i_start < chunk_size; i_start += blockDim.x * ILP) {
      MATH_T r_g[ILP];
      MATH_T r_p[ILP];
      MATH_T r_m[ILP];
      MATH_T r_v[ILP];
#pragma unroll
      for (int ii = 0; ii < ILP; ii++) {
        int i = i_start + threadIdx.x + ii * blockDim.x;
        if (i < n && i < chunk_size) {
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
          int i = i_start + threadIdx.x + ii * blockDim.x;
          if (i < n && i < chunk_size) {
            g[i] = static_cast<GRAD_T>(r_g[ii]);
          }
        }
      }
#pragma unroll
      for (int ii = 0; ii < ILP; ii++) {
        if (mode == ADAM_MODE_0) {  // L2
          r_g[ii] = r_g[ii] + (decay * r_p[ii]);
          r_m[ii] = beta1 * r_m[ii] + (1 - beta1) * r_g[ii];
          r_v[ii] = beta2 * r_v[ii] + (1 - beta2) * r_g[ii] * r_g[ii];
          MATH_T next_m_unbiased = r_m[ii] / beta1_correction;
          MATH_T next_v_unbiased = r_v[ii] / beta2_correction;
          MATH_T denom = sqrtf(next_v_unbiased) + epsilon;
          MATH_T update = next_m_unbiased / denom;
          r_p[ii] = r_p[ii] - (lr * update);
        } else {  // weight decay
          r_m[ii] = beta1 * r_m[ii] + (1 - beta1) * r_g[ii];
          r_v[ii] = beta2 * r_v[ii] + (1 - beta2) * r_g[ii] * r_g[ii];
          MATH_T next_m_unbiased = r_m[ii] / beta1_correction;
          MATH_T next_v_unbiased = r_v[ii] / beta2_correction;
          MATH_T denom = sqrtf(next_v_unbiased) + epsilon;
          MATH_T update = (next_m_unbiased / denom) + (decay * r_p[ii]);
          r_p[ii] = r_p[ii] - (lr * update);
        }
      }
      uint32_t rands[ILP] = {0, 0, 0, 0};
      if constexpr (STOCHASTIC_ROUNDING) {
        static_assert(ILP == 4, "Philox generate4 expects ILP == 4");
        const uint4 rand4 = rng.generate4();
        rands[0] = rand4.x;
        rands[1] = rand4.y;
        rands[2] = rand4.z;
        rands[3] = rand4.w;
      }
#pragma unroll
      for (int ii = 0; ii < ILP; ii++) {
        int i = i_start + threadIdx.x + ii * blockDim.x;
        if (i < n && i < chunk_size) {
          if constexpr (STOCHASTIC_ROUNDING) {
            p[i] = stochastic_round_fp32_to_16bit<PARAM_T>(r_p[ii], rands[ii]);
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
                                             TensorListMetadata<5> &tl,  // NOLINT(*)
                                             const float beta1, const float beta2, const int *step,
                                             const int bias_correction, const float epsilon,
                                             const float *lr_ptr, adamMode_t mode,
                                             const float decay, const float *inv_scale_ptr,
                                             const uint64_t *rng_state = nullptr) {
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

    index_t tensor_loc = tl.block_to_tensor[blockIdx.x];

    // potentially use to pass in list of scalar
    // int tensor_num = tl.start_tensor_this_launch + tensor_loc;

    index_t chunk_idx = tl.block_to_chunk[blockIdx.x];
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

    PhiloxRng rng;
    if constexpr (STOCHASTIC_ROUNDING) {
      init_adam_philox(rng, rng_state, tl.start_tensor_this_launch, tensor_loc, chunk_idx);
    }

    // see note in multi_tensor_scale_kernel.cu
    for (index_t i_start = 0; i_start < n && i_start < chunk_size; i_start += blockDim.x * ILP) {
      MATH_T r_g[ILP];
      MATH_T r_p[ILP];
      MATH_T r_m[ILP];
      MATH_T r_v[ILP];
#pragma unroll
      for (int ii = 0; ii < ILP; ii++) {
        int i = i_start + threadIdx.x + ii * blockDim.x;
        if (i < n && i < chunk_size) {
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
          int i = i_start + threadIdx.x + ii * blockDim.x;
          if (i < n && i < chunk_size) {
            g[i] = static_cast<GRAD_T>(r_g[ii]);
          }
        }
      }
#pragma unroll
      for (int ii = 0; ii < ILP; ii++) {
        if (mode == ADAM_MODE_0) {  // L2
          r_g[ii] = r_g[ii] + (decay * r_p[ii]);
          r_m[ii] = beta1 * r_m[ii] + (1 - beta1) * r_g[ii];
          r_v[ii] = beta2 * r_v[ii] + (1 - beta2) * r_g[ii] * r_g[ii];
          MATH_T next_m_unbiased = r_m[ii] / beta1_correction;
          MATH_T next_v_unbiased = r_v[ii] / beta2_correction;
          MATH_T denom = sqrtf(next_v_unbiased) + epsilon;
          MATH_T update = next_m_unbiased / denom;
          r_p[ii] = r_p[ii] - (lr * update);
        } else {  // weight decay
          r_m[ii] = beta1 * r_m[ii] + (1 - beta1) * r_g[ii];
          r_v[ii] = beta2 * r_v[ii] + (1 - beta2) * r_g[ii] * r_g[ii];
          MATH_T next_m_unbiased = r_m[ii] / beta1_correction;
          MATH_T next_v_unbiased = r_v[ii] / beta2_correction;
          MATH_T denom = sqrtf(next_v_unbiased) + epsilon;
          MATH_T update = (next_m_unbiased / denom) + (decay * r_p[ii]);
          r_p[ii] = r_p[ii] - (lr * update);
        }
      }
      uint32_t rands[ILP] = {0, 0, 0, 0};
      if constexpr (STOCHASTIC_ROUNDING) {
        static_assert(ILP == 4, "Philox generate4 expects ILP == 4");
        const uint4 rand4 = rng.generate4();
        rands[0] = rand4.x;
        rands[1] = rand4.y;
        rands[2] = rand4.z;
        rands[3] = rand4.w;
      }
#pragma unroll
      for (int ii = 0; ii < ILP; ii++) {
        int i = i_start + threadIdx.x + ii * blockDim.x;
        if (i < n && i < chunk_size) {
          if constexpr (STOCHASTIC_ROUNDING) {
            p[i] = stochastic_round_fp32_to_16bit<PARAM_T>(r_p[ii], rands[ii]);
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
    const uint64_t *rng_state_ptr = validate_adam_rng_state(rng_state);
    if (use_64bit_indexing) {
      if (num_tensor_lists == 4) {
        TRANSFORMER_ENGINE_TYPE_SWITCH_16BIT(
            p_in_type_te, p_in_type,
            TRANSFORMER_ENGINE_TYPE_SWITCH_NON_FP8ONLY(
                g_in_type_te, g_in_type,
                TRANSFORMER_ENGINE_TYPE_SWITCH_FP32_BF16(
                    moment_type_te, moment_type,
                    multi_tensor_apply<4>(
                        (int64_t)BLOCK_SIZE, (int64_t)chunk_size, noop_flag, tensor_lists,
                        AdamFunctor<p_in_type, g_in_type, float, moment_type, int64_t, true>(),
                        stream, beta1, beta2, bias_correction1, bias_correction2, epsilon, lr,
                        (adamMode_t)mode, weight_decay, rng_state_ptr);)));
      } else if (num_tensor_lists == 5) {
        TRANSFORMER_ENGINE_TYPE_SWITCH_16BIT(
            p_in_type_te, p_in_type,
            TRANSFORMER_ENGINE_TYPE_SWITCH_NON_FP8ONLY(
                g_in_type_te, g_in_type,
                TRANSFORMER_ENGINE_TYPE_SWITCH_FP32_BF16(
                    moment_type_te, moment_type,
                    multi_tensor_apply<5>(
                        (int64_t)BLOCK_SIZE, (int64_t)chunk_size, noop_flag, tensor_lists,
                        AdamFunctorMaster<p_in_type, g_in_type, float, moment_type, int64_t,
                                          true>(),
                        stream, beta1, beta2, bias_correction1, bias_correction2, epsilon, lr,
                        (adamMode_t)mode, weight_decay, rng_state_ptr);)));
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
                    multi_tensor_apply<4>(
                        BLOCK_SIZE, chunk_size, noop_flag, tensor_lists,
                        AdamFunctor<p_in_type, g_in_type, float, moment_type, int32_t, true>(),
                        stream, beta1, beta2, bias_correction1, bias_correction2, epsilon, lr,
                        (adamMode_t)mode, weight_decay, rng_state_ptr);)));
      } else if (num_tensor_lists == 5) {
        TRANSFORMER_ENGINE_TYPE_SWITCH_16BIT(
            p_in_type_te, p_in_type,
            TRANSFORMER_ENGINE_TYPE_SWITCH_NON_FP8ONLY(
                g_in_type_te, g_in_type,
                TRANSFORMER_ENGINE_TYPE_SWITCH_FP32_BF16(
                    moment_type_te, moment_type,
                    multi_tensor_apply<5>(BLOCK_SIZE, chunk_size, noop_flag, tensor_lists,
                                          AdamFunctorMaster<p_in_type, g_in_type, float,
                                                            moment_type, int32_t, true>(),
                                          stream, beta1, beta2, bias_correction1, bias_correction2,
                                          epsilon, lr, (adamMode_t)mode, weight_decay,
                                          rng_state_ptr);)));
      } else {
        NVTE_ERROR("Expected 4 or 5 tensor lists, but found ", num_tensor_lists);
      }
    }
  } else if (use_64bit_indexing) {
    if (num_tensor_lists == 4) {
      // g, p, m, v
      TRANSFORMER_ENGINE_TYPE_SWITCH_NON_FP8ONLY(
          p_in_type_te, p_in_type,
          TRANSFORMER_ENGINE_TYPE_SWITCH_NON_FP8ONLY(
              g_in_type_te, g_in_type,
              TRANSFORMER_ENGINE_TYPE_SWITCH_FP32_BF16(
                  moment_type_te, moment_type,
                  multi_tensor_apply<4>(
                      (int64_t)BLOCK_SIZE, (int64_t)chunk_size, noop_flag, tensor_lists,
                      AdamFunctor<p_in_type, g_in_type, float, moment_type, int64_t>(), stream,
                      beta1, beta2, bias_correction1, bias_correction2, epsilon, lr,
                      (adamMode_t)mode, weight_decay);)));
    } else if (num_tensor_lists == 5) {
      // g, p, m, v, p_master
      TRANSFORMER_ENGINE_TYPE_SWITCH_NON_FP8ONLY(
          p_in_type_te, p_in_type,
          TRANSFORMER_ENGINE_TYPE_SWITCH_NON_FP8ONLY(
              g_in_type_te, g_in_type,
              TRANSFORMER_ENGINE_TYPE_SWITCH_FP32_BF16(
                  moment_type_te, moment_type,
                  multi_tensor_apply<5>(
                      (int64_t)BLOCK_SIZE, (int64_t)chunk_size, noop_flag, tensor_lists,
                      AdamFunctorMaster<p_in_type, g_in_type, float, moment_type, int64_t>(),
                      stream, beta1, beta2, bias_correction1, bias_correction2, epsilon, lr,
                      (adamMode_t)mode, weight_decay);)));
    } else {
      NVTE_ERROR("Expected 4 or 5 tensor lists, but found ", num_tensor_lists);
    }
  } else {
    if (num_tensor_lists == 4) {
      // g, p, m, v
      TRANSFORMER_ENGINE_TYPE_SWITCH_NON_FP8ONLY(
          p_in_type_te, p_in_type,
          TRANSFORMER_ENGINE_TYPE_SWITCH_NON_FP8ONLY(
              g_in_type_te, g_in_type,
              TRANSFORMER_ENGINE_TYPE_SWITCH_FP32_BF16(
                  moment_type_te, moment_type,
                  multi_tensor_apply<4>(
                      BLOCK_SIZE, chunk_size, noop_flag, tensor_lists,
                      AdamFunctor<p_in_type, g_in_type, float, moment_type, int32_t>(), stream,
                      beta1, beta2, bias_correction1, bias_correction2, epsilon, lr,
                      (adamMode_t)mode, weight_decay);)));
    } else if (num_tensor_lists == 5) {
      // g, p, m, v, p_master
      TRANSFORMER_ENGINE_TYPE_SWITCH_NON_FP8ONLY(
          p_in_type_te, p_in_type,
          TRANSFORMER_ENGINE_TYPE_SWITCH_NON_FP8ONLY(
              g_in_type_te, g_in_type,
              TRANSFORMER_ENGINE_TYPE_SWITCH_FP32_BF16(
                  moment_type_te, moment_type,
                  multi_tensor_apply<5>(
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
  if (rng_state != nullptr) {
    const uint64_t *rng_state_ptr = validate_adam_rng_state(rng_state);
    TRANSFORMER_ENGINE_TYPE_SWITCH_NON_FP8ONLY(
        g_in_type_te, g_in_type,
        TRANSFORMER_ENGINE_TYPE_SWITCH_FP32_BF16(
            moment_type_te, moment_type,
            multi_tensor_apply<5>(
                (int64_t)BLOCK_SIZE, (int64_t)chunk_size, noop_flag, tensor_lists,
                AdamFunctorMasterParamRemainder<g_in_type, float, moment_type, int64_t, true>(),
                stream, beta1, beta2, bias_correction1, bias_correction2, epsilon, lr,
                (adamMode_t)mode, weight_decay, rng_state_ptr);));
  } else {
    TRANSFORMER_ENGINE_TYPE_SWITCH_NON_FP8ONLY(
        g_in_type_te, g_in_type,
        TRANSFORMER_ENGINE_TYPE_SWITCH_FP32_BF16(
            moment_type_te, moment_type,
            multi_tensor_apply<5>(
                (int64_t)BLOCK_SIZE, (int64_t)chunk_size, noop_flag, tensor_lists,
                AdamFunctorMasterParamRemainder<g_in_type, float, moment_type, int64_t, false>(),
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
            multi_tensor_apply<5, true>(
                (int64_t)BLOCK_SIZE, (int64_t)chunk_size, noop_flag, tensor_lists,
                AdamFunctorMaster<FP8_T, g_in_type, float, float, int64_t>(), stream, beta1, beta2,
                bias_correction1, bias_correction2, epsilon, lr, (adamMode_t)mode, weight_decay);));
  } else {
    TRANSFORMER_ENGINE_TYPE_SWITCH_FP8ONLY(
        fp8_dtype, FP8_T,
        TRANSFORMER_ENGINE_TYPE_SWITCH_NON_FP8ONLY(
            g_in_type_te, g_in_type,
            multi_tensor_apply<5, true>(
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
  if (rng_state != nullptr) {
    NVTE_CHECK(p_in_type_te == DType::kBFloat16 || p_in_type_te == DType::kFloat16,
               "Stochastic rounding requires BFloat16 or Float16 parameters, but got ",
               to_string(p_in_type_te));
    const uint64_t *rng_state_ptr = validate_adam_rng_state(rng_state);
    if (requires_64bit_indexing(tensor_lists)) {
      TRANSFORMER_ENGINE_TYPE_SWITCH_16BIT(
          p_in_type_te, p_in_type,
          TRANSFORMER_ENGINE_TYPE_SWITCH_NON_FP8ONLY(
              g_in_type_te, g_in_type,
              TRANSFORMER_ENGINE_TYPE_SWITCH_FP32_BF16(
                  moment_type_te, moment_type,
                  multi_tensor_apply<4>(
                      (int64_t)BLOCK_SIZE, (int64_t)chunk_size, noop_flag, tensor_lists,
                      AdamCapturableFunctor<p_in_type, g_in_type, moment_type, int64_t, true>(),
                      stream, beta1, beta2, reinterpret_cast<int *>(step.data.dptr),
                      bias_correction, epsilon, reinterpret_cast<float *>(lr.data.dptr),
                      (adamMode_t)mode, weight_decay,
                      reinterpret_cast<float *>(inv_scale.data.dptr), rng_state_ptr);)))
    } else {
      TRANSFORMER_ENGINE_TYPE_SWITCH_16BIT(
          p_in_type_te, p_in_type,
          TRANSFORMER_ENGINE_TYPE_SWITCH_NON_FP8ONLY(
              g_in_type_te, g_in_type,
              TRANSFORMER_ENGINE_TYPE_SWITCH_FP32_BF16(
                  moment_type_te, moment_type,
                  multi_tensor_apply<4>(
                      BLOCK_SIZE, chunk_size, noop_flag, tensor_lists,
                      AdamCapturableFunctor<p_in_type, g_in_type, moment_type, int32_t, true>(),
                      stream, beta1, beta2, reinterpret_cast<int *>(step.data.dptr),
                      bias_correction, epsilon, reinterpret_cast<float *>(lr.data.dptr),
                      (adamMode_t)mode, weight_decay,
                      reinterpret_cast<float *>(inv_scale.data.dptr), rng_state_ptr);)))
    }
  } else if (requires_64bit_indexing(tensor_lists)) {
    TRANSFORMER_ENGINE_TYPE_SWITCH_NON_FP8ONLY(
        p_in_type_te, p_in_type,
        TRANSFORMER_ENGINE_TYPE_SWITCH_NON_FP8ONLY(
            g_in_type_te, g_in_type,
            TRANSFORMER_ENGINE_TYPE_SWITCH_FP32_BF16(
                moment_type_te, moment_type,
                multi_tensor_apply<4>(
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
                multi_tensor_apply<4>(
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
  if (rng_state != nullptr) {
    NVTE_CHECK(p_in_type_te == DType::kBFloat16 || p_in_type_te == DType::kFloat16,
               "Stochastic rounding requires BFloat16 or Float16 parameters, but got ",
               to_string(p_in_type_te));
    const uint64_t *rng_state_ptr = validate_adam_rng_state(rng_state);
    if (requires_64bit_indexing(tensor_lists)) {
      TRANSFORMER_ENGINE_TYPE_SWITCH_16BIT(
          p_in_type_te, p_in_type,
          TRANSFORMER_ENGINE_TYPE_SWITCH_NON_FP8ONLY(
              g_in_type_te, g_in_type,
              TRANSFORMER_ENGINE_TYPE_SWITCH_FP32_BF16(
                  moment_type_te, moment_type,
                  multi_tensor_apply<5>(
                      (int64_t)BLOCK_SIZE, (int64_t)chunk_size, noop_flag, tensor_lists,
                      AdamCapturableMasterFunctor<p_in_type, g_in_type, float, moment_type, int64_t,
                                                  true>(),
                      stream, beta1, beta2, reinterpret_cast<int *>(step.data.dptr),
                      bias_correction, epsilon, reinterpret_cast<float *>(lr.data.dptr),
                      (adamMode_t)mode, weight_decay,
                      reinterpret_cast<float *>(inv_scale.data.dptr), rng_state_ptr);)))
    } else {
      TRANSFORMER_ENGINE_TYPE_SWITCH_16BIT(
          p_in_type_te, p_in_type,
          TRANSFORMER_ENGINE_TYPE_SWITCH_NON_FP8ONLY(
              g_in_type_te, g_in_type,
              TRANSFORMER_ENGINE_TYPE_SWITCH_FP32_BF16(
                  moment_type_te, moment_type,
                  multi_tensor_apply<5>(
                      BLOCK_SIZE, chunk_size, noop_flag, tensor_lists,
                      AdamCapturableMasterFunctor<p_in_type, g_in_type, float, moment_type, int32_t,
                                                  true>(),
                      stream, beta1, beta2, reinterpret_cast<int *>(step.data.dptr),
                      bias_correction, epsilon, reinterpret_cast<float *>(lr.data.dptr),
                      (adamMode_t)mode, weight_decay,
                      reinterpret_cast<float *>(inv_scale.data.dptr), rng_state_ptr);)))
    }
  } else if (requires_64bit_indexing(tensor_lists)) {
    TRANSFORMER_ENGINE_TYPE_SWITCH_NON_FP8ONLY(
        p_in_type_te, p_in_type,
        TRANSFORMER_ENGINE_TYPE_SWITCH_NON_FP8ONLY(
            g_in_type_te, g_in_type,
            TRANSFORMER_ENGINE_TYPE_SWITCH_FP32_BF16(
                moment_type_te, moment_type,
                multi_tensor_apply<5>(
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
                multi_tensor_apply<5>(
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
