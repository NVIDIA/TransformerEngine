/*************************************************************************
 * Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * See LICENSE for license information.
 ************************************************************************/

#include <assert.h>
#include <cuda_fp8.h>
#include <transformer_engine/multi_tensor.h>
#include <transformer_engine/transformer_engine.h>

#include <cstdint>

#include "../util/stochastic_rounding.cuh"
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

template <typename PARAM_T, typename GRAD_T, typename FULL_T, typename MOMENT_T, typename index_t>
struct AdamFunctorMaster {
  static constexpr bool is_fp8_type = is_fp8<PARAM_T>::value;

  __device__ __forceinline__ void operator()(index_t chunk_size, volatile int *noop_gmem,
                                             TensorListMetadata<5, is_fp8_type> &tl,  // NOLINT(*)
                                             const float beta1, const float beta2,
                                             const float beta1_correction,
                                             const float beta2_correction, const float epsilon,
                                             const float lr, adamMode_t mode, const float decay) {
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

template <typename GRAD_T, typename FULL_T, typename MOMENT_T, typename index_t>
struct AdamFunctorMasterParamRemainder {
  __device__ __forceinline__ void operator()(index_t chunk_size, volatile int *noop_gmem,
                                             TensorListMetadata<5> &tl,  // NOLINT(*)
                                             const float beta1, const float beta2,
                                             const float beta1_correction,
                                             const float beta2_correction, const float epsilon,
                                             const float lr, adamMode_t mode, const float decay) {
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
        if (local_p_rem[ii] < 0) local_p[ii]--;  // Undo rounding
        local_master_param[ii].int16[1] = local_p[ii];
        local_master_param[ii].int16[0] = local_p_rem[ii];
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

// Split into BF16 params (rounded-to-nearest) and remainders
#pragma unroll
      for (int ii = 0; ii < ILP; ii++) {
        local_p[ii] = local_master_param[ii].int16[1];
        local_p_rem[ii] = local_master_param[ii].int16[0];
        if (local_p_rem[ii] < 0) local_p[ii]++;  // Round up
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

template <typename PARAM_T, typename GRAD_T, typename FULL_T, typename MOMENT_T, typename index_t>
struct AdamFunctor {
  __device__ __forceinline__ void operator()(index_t chunk_size, volatile int *noop_gmem,
                                             TensorListMetadata<4> &tl,  // NOLINT(*)
                                             const float beta1, const float beta2,
                                             const float beta1_correction,
                                             const float beta2_correction, const float epsilon,
                                             const float lr, adamMode_t mode, const float decay) {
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
#pragma unroll
      for (int ii = 0; ii < ILP; ii++) {
        int i = i_start + threadIdx.x + ii * blockDim.x;
        if (i < n && i < chunk_size) {
          p[i] = static_cast<PARAM_T>(r_p[ii]);
          m[i] = static_cast<MOMENT_T>(r_m[ii]);
          v[i] = static_cast<MOMENT_T>(r_v[ii]);
        }
      }
    }
  }
};

template <typename PARAM_T, typename GRAD_T, typename MOMENT_T, typename index_t>
struct AdamCapturableFunctor {
  __device__ __forceinline__ void operator()(index_t chunk_size, volatile int *noop_gmem,
                                             TensorListMetadata<4> &tl,  // NOLINT(*)
                                             const float beta1, const float beta2, const int *step,
                                             const int bias_correction, const float epsilon,
                                             const float *lr_ptr, adamMode_t mode,
                                             const float decay, const float *inv_scale_ptr) {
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
#pragma unroll
      for (int ii = 0; ii < ILP; ii++) {
        int i = i_start + threadIdx.x + ii * blockDim.x;
        if (i < n && i < chunk_size) {
          p[i] = static_cast<PARAM_T>(r_p[ii]);
          m[i] = static_cast<MOMENT_T>(r_m[ii]);
          v[i] = static_cast<MOMENT_T>(r_v[ii]);
        }
      }
    }
  }
};

template <typename PARAM_T, typename GRAD_T, typename FULL_T, typename MOMENT_T, typename index_t>
struct AdamCapturableMasterFunctor {
  __device__ __forceinline__ void operator()(index_t chunk_size, volatile int *noop_gmem,
                                             TensorListMetadata<5> &tl,  // NOLINT(*)
                                             const float beta1, const float beta2, const int *step,
                                             const int bias_correction, const float epsilon,
                                             const float *lr_ptr, adamMode_t mode,
                                             const float decay, const float *inv_scale_ptr) {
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
#pragma unroll
      for (int ii = 0; ii < ILP; ii++) {
        int i = i_start + threadIdx.x + ii * blockDim.x;
        if (i < n && i < chunk_size) {
          p[i] = static_cast<PARAM_T>(r_p[ii]);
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
                            const float weight_decay, cudaStream_t stream) {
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
  if (requires_64bit_indexing(tensor_lists)) {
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
    } else {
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
    } else {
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
    }
  }
  NVTE_CHECK_CUDA(cudaGetLastError());
}

void multi_tensor_adam_param_remainder_cuda(int chunk_size, Tensor noop_flag,
                                            std::vector<std::vector<Tensor *>> tensor_lists,
                                            const float lr, const float beta1, const float beta2,
                                            const float epsilon, const int step, const int mode,
                                            const int bias_correction, const float weight_decay,
                                            cudaStream_t stream) {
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
  TRANSFORMER_ENGINE_TYPE_SWITCH_NON_FP8ONLY(
      g_in_type_te, g_in_type,
      TRANSFORMER_ENGINE_TYPE_SWITCH_FP32_BF16(
          moment_type_te, moment_type,
          multi_tensor_apply<5>(
              (int64_t)BLOCK_SIZE, (int64_t)chunk_size, noop_flag, tensor_lists,
              AdamFunctorMasterParamRemainder<g_in_type, float, moment_type, int64_t>(), stream,
              beta1, beta2, bias_correction1, bias_correction2, epsilon, lr, (adamMode_t)mode,
              weight_decay);));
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
                                       cudaStream_t stream) {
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
  if (requires_64bit_indexing(tensor_lists)) {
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
                                              Tensor inv_scale, cudaStream_t stream) {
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
  if (requires_64bit_indexing(tensor_lists)) {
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

namespace sr = transformer_engine::stochastic_rounding;

template <typename T>
__device__ __forceinline__ bool is_vec4_aligned(const T *ptr) {
  constexpr uintptr_t kAlignMask = sizeof(T) * ILP - 1;
  return (reinterpret_cast<uintptr_t>(ptr) & kAlignMask) == 0;
}

template <typename T>
__device__ __forceinline__ void load_vec4_as_float(const T *ptr, float (&out)[ILP]) {
  static_assert(ILP == 4, "Vectorized Adam SR helpers require ILP == 4.");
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
  static_assert(ILP == 4, "Vectorized Adam SR helpers require ILP == 4.");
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
  const uint2 raw = *reinterpret_cast<const uint2 *>(ptr);
  out[0] = static_cast<int16_t>(raw.x & 0xFFFFu);
  out[1] = static_cast<int16_t>(raw.x >> 16);
  out[2] = static_cast<int16_t>(raw.y & 0xFFFFu);
  out[3] = static_cast<int16_t>(raw.y >> 16);
}

__device__ __forceinline__ void store_vec4_i16(int16_t *ptr, const int16_t (&in)[ILP]) {
  uint2 raw;
  raw.x = (static_cast<uint32_t>(static_cast<uint16_t>(in[1])) << 16) |
          static_cast<uint32_t>(static_cast<uint16_t>(in[0]));
  raw.y = (static_cast<uint32_t>(static_cast<uint16_t>(in[3])) << 16) |
          static_cast<uint32_t>(static_cast<uint16_t>(in[2]));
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

template <bool CAPTURABLE>
struct AdamSRStepArgs;

template <>
struct AdamSRStepArgs<false> {
  float beta1_correction;
  float beta2_correction;
  float lr;
};

template <>
struct AdamSRStepArgs<true> {
  const int *step;
  int bias_correction;
  const float *lr_ptr;
  const float *inv_scale_ptr;
};

// Unified vectorized Philox stochastic-rounding functor covering all 5 16-bit FusedAdam paths:
//   - no-master (HAS_MASTER=false, STORE_REMAINDERS=false, CAPTURABLE=false)
//   - FP32 master (HAS_MASTER=true, STORE_REMAINDERS=false, CAPTURABLE=false)
//   - BF16 int16 remainder (HAS_MASTER=true, STORE_REMAINDERS=true, CAPTURABLE=false)
//   - capturable no-master / master (CAPTURABLE=true, HAS_MASTER=false/true)
template <typename PARAM_T, typename GRAD_T, typename MOMENT_T, typename index_t, bool HAS_MASTER,
          bool STORE_REMAINDERS, bool CAPTURABLE>
struct AdamStochasticRoundingFunctor {
  static_assert(std::is_same_v<PARAM_T, bf16> || std::is_same_v<PARAM_T, fp16>,
                "Stochastic rounding is only supported for BF16 and FP16 parameters.");
  static_assert(!STORE_REMAINDERS || (HAS_MASTER && !CAPTURABLE && std::is_same_v<PARAM_T, bf16>),
                "Parameter remainder SR requires BF16 parameters, master weights, and eager mode.");
  static constexpr int kDepth = HAS_MASTER ? 5 : 4;

  __device__ __forceinline__ void operator()(index_t chunk_size, volatile int *noop_gmem,
                                             TensorListMetadata<kDepth> &tl,  // NOLINT(*)
                                             const float beta1, const float beta2,
                                             const float epsilon, const adamMode_t mode,
                                             const float decay,
                                             const AdamSRStepArgs<CAPTURABLE> step_args,
                                             const sr::PhiloxRngState rng_state) {
    float beta1_correction = 1.0f;
    float beta2_correction = 1.0f;
    float lr = 0.0f;
    float inv_scale = 1.0f;
    bool write_unscaled_grads = false;

    if constexpr (CAPTURABLE) {
      __shared__ float bias_corrections[2];
      if (threadIdx.x == 0) {
        bias_corrections[0] = 1.0f;
        bias_corrections[1] = 1.0f;
        if (step_args.bias_correction == 1) {
          bias_corrections[0] = 1 - pow(beta1, *step_args.step);
          bias_corrections[1] = 1 - pow(beta2, *step_args.step);
        }
      }
      __syncthreads();
      beta1_correction = bias_corrections[0];
      beta2_correction = bias_corrections[1];
      if (*noop_gmem == 1) return;
      lr = *step_args.lr_ptr;
      inv_scale = *step_args.inv_scale_ptr;
      write_unscaled_grads = inv_scale != 1.0f;
    } else {
      beta1_correction = step_args.beta1_correction;
      beta2_correction = step_args.beta2_correction;
      lr = step_args.lr;
    }

    index_t tensor_loc = tl.block_to_tensor[blockIdx.x];
    index_t chunk_idx = tl.block_to_chunk[blockIdx.x];
    index_t n = tl.sizes[tensor_loc];

    GRAD_T *g = reinterpret_cast<GRAD_T *>(tl.addresses[0][tensor_loc]) + chunk_idx * chunk_size;
    PARAM_T *p = reinterpret_cast<PARAM_T *>(tl.addresses[1][tensor_loc]) + chunk_idx * chunk_size;
    MOMENT_T *m =
        reinterpret_cast<MOMENT_T *>(tl.addresses[2][tensor_loc]) + chunk_idx * chunk_size;
    MOMENT_T *v =
        reinterpret_cast<MOMENT_T *>(tl.addresses[3][tensor_loc]) + chunk_idx * chunk_size;
    using MasterPtrT = std::conditional_t<STORE_REMAINDERS, int16_t *, float *>;
    MasterPtrT p_aux = nullptr;
    if constexpr (HAS_MASTER) {
      p_aux = reinterpret_cast<MasterPtrT>(tl.addresses[4][tensor_loc]) + chunk_idx * chunk_size;
    }

    n -= chunk_idx * chunk_size;
    const index_t limit = (n < chunk_size) ? n : chunk_size;

    const uint64_t global_tensor_idx =
        static_cast<uint64_t>(tl.start_tensor_this_launch + tensor_loc);
    const uint64_t thread_in_tensor =
        static_cast<uint64_t>(chunk_idx) * static_cast<uint64_t>(blockDim.x) +
        static_cast<uint64_t>(threadIdx.x);
    sr::PhiloxRng rng;
    sr::PhiloxStream16 philox16;
    sr::init_philox_rng(rng, rng_state, (global_tensor_idx << 32) ^ thread_in_tensor);

    index_t i_start = 0;
    const index_t tile_stride = static_cast<index_t>(blockDim.x) * ILP;
    bool vec_aligned =
        is_vec4_aligned(g) && is_vec4_aligned(p) && is_vec4_aligned(m) && is_vec4_aligned(v);
    if constexpr (HAS_MASTER) {
      vec_aligned = vec_aligned && is_vec4_aligned(p_aux);
    }

    if (vec_aligned) {
      for (; i_start + tile_stride <= limit; i_start += tile_stride) {
        const index_t i_base = i_start + static_cast<index_t>(threadIdx.x) * ILP;
        MATH_T r_g[ILP], r_p[ILP], r_m[ILP], r_v[ILP];
        load_vec4_as_float(g + i_base, r_g);
        if constexpr (CAPTURABLE) {
          if (write_unscaled_grads) {
#pragma unroll
            for (int ii = 0; ii < ILP; ii++) r_g[ii] *= inv_scale;
            store_vec4_from_float(g + i_base, r_g);
          }
        }
        load_vec4_as_float(m + i_base, r_m);
        load_vec4_as_float(v + i_base, r_v);

        if constexpr (STORE_REMAINDERS) {
          int16_t local_p[ILP], local_rem[ILP];
          load_vec4_i16(reinterpret_cast<const int16_t *>(p) + i_base, local_p);
          load_vec4_i16(p_aux + i_base, local_rem);
#pragma unroll
          for (int ii = 0; ii < ILP; ii++) {
            r_p[ii] = sr::reconstruct_bf16_remainder_sr(local_p[ii], local_rem[ii]);
          }
          adam_update_vec4(r_g, r_p, r_m, r_v, beta1, beta2, beta1_correction, beta2_correction,
                           epsilon, lr, mode, decay);
          uint32_t r16[ILP];
          philox16.next4(rng, r16);
#pragma unroll
          for (int ii = 0; ii < ILP; ii++) {
            sr::split_bf16_remainder_sr(r_p[ii], r16[ii], local_p[ii], local_rem[ii]);
          }
          store_vec4_i16(p_aux + i_base, local_rem);
          store_vec4_i16(reinterpret_cast<int16_t *>(p) + i_base, local_p);
        } else {
          if constexpr (HAS_MASTER) {
            load_vec4_as_float(p_aux + i_base, r_p);
          } else {
            load_vec4_as_float(p + i_base, r_p);
          }
          adam_update_vec4(r_g, r_p, r_m, r_v, beta1, beta2, beta1_correction, beta2_correction,
                           epsilon, lr, mode, decay);
          uint32_t r16[ILP];
          philox16.next4(rng, r16);
          *reinterpret_cast<uint2 *>(p + i_base) =
              sr::stochastic_round_fp32_to_16bit_x4<PARAM_T>(r_p, r16);
          if constexpr (HAS_MASTER) {
            store_vec4_from_float(p_aux + i_base, r_p);
          }
        }
        store_vec4_from_float(m + i_base, r_m);
        store_vec4_from_float(v + i_base, r_v);
      }
    }

    for (; i_start < limit; i_start += tile_stride) {
      MATH_T r_g[ILP], r_p[ILP], r_m[ILP], r_v[ILP];
#pragma unroll
      for (int ii = 0; ii < ILP; ii++) {
        const index_t i = i_start + static_cast<index_t>(threadIdx.x + ii * blockDim.x);
        if (i < limit) {
          r_g[ii] = static_cast<MATH_T>(g[i]);
          if constexpr (CAPTURABLE) {
            r_g[ii] *= inv_scale;
          }
          r_m[ii] = static_cast<MATH_T>(m[i]);
          r_v[ii] = static_cast<MATH_T>(v[i]);
          if constexpr (STORE_REMAINDERS) {
            r_p[ii] = sr::reconstruct_bf16_remainder_sr(reinterpret_cast<const int16_t *>(p)[i],
                                                        p_aux[i]);
          } else if constexpr (HAS_MASTER) {
            r_p[ii] = static_cast<MATH_T>(p_aux[i]);
          } else {
            r_p[ii] = static_cast<MATH_T>(p[i]);
          }
        } else {
          r_g[ii] = r_p[ii] = r_m[ii] = r_v[ii] = MATH_T(0);
        }
      }
      if constexpr (CAPTURABLE) {
        if (write_unscaled_grads) {
#pragma unroll
          for (int ii = 0; ii < ILP; ii++) {
            const index_t i = i_start + static_cast<index_t>(threadIdx.x + ii * blockDim.x);
            if (i < limit) g[i] = static_cast<GRAD_T>(r_g[ii]);
          }
        }
      }
      adam_update_vec4(r_g, r_p, r_m, r_v, beta1, beta2, beta1_correction, beta2_correction,
                       epsilon, lr, mode, decay);
      uint32_t r16[ILP];
      philox16.next4(rng, r16);
#pragma unroll
      for (int ii = 0; ii < ILP; ii++) {
        const index_t i = i_start + static_cast<index_t>(threadIdx.x + ii * blockDim.x);
        if (i < limit) {
          if constexpr (STORE_REMAINDERS) {
            int16_t out_p, out_rem;
            sr::split_bf16_remainder_sr(r_p[ii], r16[ii], out_p, out_rem);
            p_aux[i] = out_rem;
            reinterpret_cast<int16_t *>(p)[i] = out_p;
          } else {
            p[i] = sr::stochastic_round_fp32_to_16bit<PARAM_T>(r_p[ii], r16[ii]);
            if constexpr (HAS_MASTER) {
              p_aux[i] = r_p[ii];
            }
          }
          m[i] = static_cast<MOMENT_T>(r_m[ii]);
          v[i] = static_cast<MOMENT_T>(r_v[ii]);
        }
      }
    }
  }
};

void validate_adam_sr_tensor_lists(const std::vector<std::vector<Tensor *>> &tensor_lists,
                                   size_t expected_lists, bool require_bf16_param,
                                   DType expected_aux_dtype, DType &g_type, DType &p_type,
                                   DType &moment_type) {
  NVTE_CHECK(tensor_lists.size() == expected_lists, "Expected ", expected_lists,
             " tensor lists, but found ", tensor_lists.size());
  const size_t num_tensors = tensor_lists[0].size();
  for (size_t i = 1; i < expected_lists; i++) {
    NVTE_CHECK(tensor_lists[i].size() == num_tensors, "Tensor list ", i,
               " has size=", tensor_lists[i].size(), ", but expected size=", num_tensors);
  }
  g_type = tensor_lists[0][0]->dtype();
  p_type = tensor_lists[1][0]->dtype();
  if (require_bf16_param) {
    NVTE_CHECK(p_type == DType::kBFloat16,
               "Parameter remainder stochastic rounding requires BFloat16 parameters, but got ",
               to_string(p_type));
  } else {
    NVTE_CHECK(p_type == DType::kBFloat16 || p_type == DType::kFloat16,
               "Stochastic rounding requires BFloat16 or Float16 parameters, but got ",
               to_string(p_type));
  }
  for (size_t j = 0; j < num_tensors; j++) {
    NVTE_CHECK(tensor_lists[0][j]->dtype() == g_type, "Grad tensor ", j,
               " has dtype=", to_string(tensor_lists[0][j]->dtype()),
               ", but expected dtype=", to_string(g_type));
    NVTE_CHECK(tensor_lists[1][j]->dtype() == p_type, "Param tensor ", j,
               " has dtype=", to_string(tensor_lists[1][j]->dtype()),
               ", but expected dtype=", to_string(p_type));
    const bool m_fp32 = tensor_lists[2][j]->dtype() == DType::kFloat32;
    const bool m_bf16 = tensor_lists[2][j]->dtype() == DType::kBFloat16;
    const bool v_fp32 = tensor_lists[3][j]->dtype() == DType::kFloat32;
    const bool v_bf16 = tensor_lists[3][j]->dtype() == DType::kBFloat16;
    NVTE_CHECK((m_fp32 && v_fp32) || (m_bf16 && v_bf16),
               "First and second moment tensors must both be Float32 or both be BFloat16, but "
               "tensor ",
               j, " has first moment dtype=", to_string(tensor_lists[2][j]->dtype()),
               " and second moment dtype=", to_string(tensor_lists[3][j]->dtype()));
    if (expected_lists == 5) {
      NVTE_CHECK(tensor_lists[4][j]->dtype() == expected_aux_dtype, "Auxiliary param tensor ", j,
                 " has dtype=", to_string(tensor_lists[4][j]->dtype()),
                 ", but expected dtype=", to_string(expected_aux_dtype));
    }
  }
  moment_type = tensor_lists[2][0]->dtype();
}

template <bool HAS_MASTER, bool STORE_REMAINDERS, bool CAPTURABLE, typename index_t>
void dispatch_adam_sr_kernel(int chunk_size, const Tensor &noop_flag,
                             const std::vector<std::vector<Tensor *>> &tensor_lists, DType p_type,
                             DType g_type, DType moment_type, float beta1, float beta2,
                             float epsilon, adamMode_t mode, float weight_decay,
                             const AdamSRStepArgs<CAPTURABLE> &step_args,
                             const sr::PhiloxRngState &adam_rng, cudaStream_t stream) {
  constexpr int kDepth = HAS_MASTER ? 5 : 4;
  if constexpr (STORE_REMAINDERS) {
    TRANSFORMER_ENGINE_TYPE_SWITCH_NON_FP8ONLY(
        g_type, g_in_type,
        TRANSFORMER_ENGINE_TYPE_SWITCH_FP32_BF16(
            moment_type, moment_in_type,
            multi_tensor_apply<kDepth>(
                static_cast<index_t>(BLOCK_SIZE), static_cast<index_t>(chunk_size), noop_flag,
                tensor_lists,
                AdamStochasticRoundingFunctor<bf16, g_in_type, moment_in_type, index_t, true, true,
                                              false>(),
                stream, beta1, beta2, epsilon, mode, weight_decay, step_args, adam_rng);));
  } else {
    TRANSFORMER_ENGINE_TYPE_SWITCH_16BIT(
        p_type, p_in_type,
        TRANSFORMER_ENGINE_TYPE_SWITCH_NON_FP8ONLY(
            g_type, g_in_type,
            TRANSFORMER_ENGINE_TYPE_SWITCH_FP32_BF16(
                moment_type, moment_in_type,
                multi_tensor_apply<kDepth>(
                    static_cast<index_t>(BLOCK_SIZE), static_cast<index_t>(chunk_size), noop_flag,
                    tensor_lists,
                    AdamStochasticRoundingFunctor<p_in_type, g_in_type, moment_in_type, index_t,
                                                  HAS_MASTER, false, CAPTURABLE>(),
                    stream, beta1, beta2, epsilon, mode, weight_decay, step_args, adam_rng);)));
  }
}

void multi_tensor_adam_sr_cuda(int chunk_size, Tensor noop_flag,
                               std::vector<std::vector<Tensor *>> tensor_lists, const float lr,
                               const float beta1, const float beta2, const float epsilon,
                               const int step, const int mode, const int bias_correction,
                               const float weight_decay, const Tensor *rng_state,
                               cudaStream_t stream) {
  const size_t num_lists = tensor_lists.size();
  NVTE_CHECK(num_lists == 4 || num_lists == 5, "Expected 4 or 5 tensor lists, but found ",
             num_lists);
  DType g_type, p_type, moment_type;
  validate_adam_sr_tensor_lists(tensor_lists, num_lists, /*require_bf16_param=*/false,
                                DType::kFloat32, g_type, p_type, moment_type);
  const sr::PhiloxRngState adam_rng = sr::resolve_philox_rng_state(rng_state);
  AdamSRStepArgs<false> step_args{
      bias_correction == 1 ? (1.0f - std::pow(beta1, step)) : 1.0f,
      bias_correction == 1 ? (1.0f - std::pow(beta2, step)) : 1.0f,
      lr,
  };
  const bool use_64bit = requires_64bit_indexing(tensor_lists);
  const auto adam_mode = static_cast<adamMode_t>(mode);
  if (num_lists == 4) {
    if (use_64bit) {
      dispatch_adam_sr_kernel<false, false, false, int64_t>(
          chunk_size, noop_flag, tensor_lists, p_type, g_type, moment_type, beta1, beta2, epsilon,
          adam_mode, weight_decay, step_args, adam_rng, stream);
    } else {
      dispatch_adam_sr_kernel<false, false, false, int32_t>(
          chunk_size, noop_flag, tensor_lists, p_type, g_type, moment_type, beta1, beta2, epsilon,
          adam_mode, weight_decay, step_args, adam_rng, stream);
    }
  } else if (num_lists == 5) {
    if (use_64bit) {
      dispatch_adam_sr_kernel<true, false, false, int64_t>(
          chunk_size, noop_flag, tensor_lists, p_type, g_type, moment_type, beta1, beta2, epsilon,
          adam_mode, weight_decay, step_args, adam_rng, stream);
    } else {
      dispatch_adam_sr_kernel<true, false, false, int32_t>(
          chunk_size, noop_flag, tensor_lists, p_type, g_type, moment_type, beta1, beta2, epsilon,
          adam_mode, weight_decay, step_args, adam_rng, stream);
    }
  } else {
    NVTE_ERROR("Expected 4 or 5 tensor lists, but found ", num_lists);
  }
  NVTE_CHECK_CUDA(cudaGetLastError());
}

void multi_tensor_adam_param_remainder_sr_cuda(int chunk_size, Tensor noop_flag,
                                               std::vector<std::vector<Tensor *>> tensor_lists,
                                               const float lr, const float beta1, const float beta2,
                                               const float epsilon, const int step, const int mode,
                                               const int bias_correction, const float weight_decay,
                                               const Tensor *rng_state, cudaStream_t stream) {
  DType g_type, p_type, moment_type;
  validate_adam_sr_tensor_lists(tensor_lists, 5, /*require_bf16_param=*/true, DType::kInt16, g_type,
                                p_type, moment_type);
  const sr::PhiloxRngState adam_rng = sr::resolve_philox_rng_state(rng_state);
  AdamSRStepArgs<false> step_args{
      bias_correction == 1 ? (1.0f - std::pow(beta1, step)) : 1.0f,
      bias_correction == 1 ? (1.0f - std::pow(beta2, step)) : 1.0f,
      lr,
  };
  const auto adam_mode = static_cast<adamMode_t>(mode);
  if (requires_64bit_indexing(tensor_lists)) {
    dispatch_adam_sr_kernel<true, true, false, int64_t>(
        chunk_size, noop_flag, tensor_lists, p_type, g_type, moment_type, beta1, beta2, epsilon,
        adam_mode, weight_decay, step_args, adam_rng, stream);
  } else {
    dispatch_adam_sr_kernel<true, true, false, int32_t>(
        chunk_size, noop_flag, tensor_lists, p_type, g_type, moment_type, beta1, beta2, epsilon,
        adam_mode, weight_decay, step_args, adam_rng, stream);
  }
  NVTE_CHECK_CUDA(cudaGetLastError());
}

template <bool HAS_MASTER>
void multi_tensor_adam_capturable_sr_impl(int chunk_size, Tensor noop_flag,
                                          std::vector<std::vector<Tensor *>> tensor_lists,
                                          Tensor lr, const float beta1, const float beta2,
                                          const float epsilon, Tensor step, const int mode,
                                          const int bias_correction, const float weight_decay,
                                          Tensor inv_scale, const Tensor *rng_state,
                                          cudaStream_t stream) {
  DType g_type, p_type, moment_type;
  validate_adam_sr_tensor_lists(tensor_lists, HAS_MASTER ? 5 : 4, /*require_bf16_param=*/false,
                                DType::kFloat32, g_type, p_type, moment_type);
  const sr::PhiloxRngState adam_rng = sr::resolve_philox_rng_state(rng_state);
  AdamSRStepArgs<true> step_args{
      reinterpret_cast<const int *>(step.data.dptr),
      bias_correction,
      reinterpret_cast<const float *>(lr.data.dptr),
      reinterpret_cast<const float *>(inv_scale.data.dptr),
  };
  const auto adam_mode = static_cast<adamMode_t>(mode);
  if (requires_64bit_indexing(tensor_lists)) {
    dispatch_adam_sr_kernel<HAS_MASTER, false, true, int64_t>(
        chunk_size, noop_flag, tensor_lists, p_type, g_type, moment_type, beta1, beta2, epsilon,
        adam_mode, weight_decay, step_args, adam_rng, stream);
  } else {
    dispatch_adam_sr_kernel<HAS_MASTER, false, true, int32_t>(
        chunk_size, noop_flag, tensor_lists, p_type, g_type, moment_type, beta1, beta2, epsilon,
        adam_mode, weight_decay, step_args, adam_rng, stream);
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

void nvte_multi_tensor_adam_sr_cuda(int chunk_size, NVTETensor noop_flag, NVTETensor **tensor_lists,
                                    const size_t num_tensor_lists,
                                    const size_t num_tensors_per_list, const float lr,
                                    const float beta1, const float beta2, const float epsilon,
                                    const int step, const int mode, const bool bias_correction,
                                    const float weight_decay, NVTETensor rng_state,
                                    cudaStream_t stream) {
  NVTE_API_CALL(nvte_multi_tensor_adam_sr_cuda);
  using namespace transformer_engine;

  multi_tensor_adam::multi_tensor_adam_sr_cuda(
      chunk_size, *convertNVTETensorCheck(noop_flag),
      convert_tensor_array(tensor_lists, num_tensor_lists, num_tensors_per_list), lr, beta1, beta2,
      epsilon, step, mode, bias_correction, weight_decay, convertNVTETensorCheck(rng_state),
      stream);
}

void nvte_multi_tensor_adam_param_remainder_sr_cuda(
    int chunk_size, NVTETensor noop_flag, NVTETensor **tensor_lists, const size_t num_tensor_lists,
    const size_t num_tensors_per_list, const float lr, const float beta1, const float beta2,
    const float epsilon, const int step, const int mode, const bool bias_correction,
    const float weight_decay, NVTETensor rng_state, cudaStream_t stream) {
  NVTE_API_CALL(nvte_multi_tensor_adam_param_remainder_sr_cuda);
  using namespace transformer_engine;

  multi_tensor_adam::multi_tensor_adam_param_remainder_sr_cuda(
      chunk_size, *convertNVTETensorCheck(noop_flag),
      convert_tensor_array(tensor_lists, num_tensor_lists, num_tensors_per_list), lr, beta1, beta2,
      epsilon, step, mode, bias_correction, weight_decay, convertNVTETensorCheck(rng_state),
      stream);
}

void nvte_multi_tensor_adam_capturable_sr_cuda(
    int chunk_size, NVTETensor noop_flag, NVTETensor **tensor_lists, const size_t num_tensor_lists,
    const size_t num_tensors_per_list, NVTETensor lr, const float beta1, const float beta2,
    const float epsilon, NVTETensor step, const int mode, const bool bias_correction,
    const float weight_decay, NVTETensor inv_scale, NVTETensor rng_state, cudaStream_t stream) {
  NVTE_API_CALL(nvte_multi_tensor_adam_capturable_sr_cuda);
  using namespace transformer_engine;

  multi_tensor_adam::multi_tensor_adam_capturable_sr_impl<false>(
      chunk_size, *convertNVTETensorCheck(noop_flag),
      convert_tensor_array(tensor_lists, num_tensor_lists, num_tensors_per_list),
      *convertNVTETensorCheck(lr), beta1, beta2, epsilon, *convertNVTETensorCheck(step), mode,
      bias_correction, weight_decay, *convertNVTETensorCheck(inv_scale),
      convertNVTETensorCheck(rng_state), stream);
}

void nvte_multi_tensor_adam_capturable_master_sr_cuda(
    int chunk_size, NVTETensor noop_flag, NVTETensor **tensor_lists, const size_t num_tensor_lists,
    const size_t num_tensors_per_list, NVTETensor lr, const float beta1, const float beta2,
    const float epsilon, NVTETensor step, const int mode, const bool bias_correction,
    const float weight_decay, NVTETensor inv_scale, NVTETensor rng_state, cudaStream_t stream) {
  NVTE_API_CALL(nvte_multi_tensor_adam_capturable_master_sr_cuda);
  using namespace transformer_engine;

  multi_tensor_adam::multi_tensor_adam_capturable_sr_impl<true>(
      chunk_size, *convertNVTETensorCheck(noop_flag),
      convert_tensor_array(tensor_lists, num_tensor_lists, num_tensors_per_list),
      *convertNVTETensorCheck(lr), beta1, beta2, epsilon, *convertNVTETensorCheck(step), mode,
      bias_correction, weight_decay, *convertNVTETensorCheck(inv_scale),
      convertNVTETensorCheck(rng_state), stream);
}
