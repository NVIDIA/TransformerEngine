/*************************************************************************
 * Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * See LICENSE for license information.
 ************************************************************************/

#include <assert.h>
#include <cuda_fp8.h>
// Stringstream is a big hammer, but I want to rely on operator<< for dtype.
#include <transformer_engine/multi_tensor.h>
#include <transformer_engine/transformer_engine.h>

#include <iostream>
#include <sstream>

#include "../utils.cuh"
#include "multi_tensor_apply.cuh"

namespace transformer_engine {
namespace multi_tensor_scale {

#define BLOCK_SIZE 512
#define ILP 4
#define VEC_UNROLL 4

template <typename T>
__device__ __forceinline__ bool is_aligned(T *p) {
  return ((uint64_t)p) % (ILP * sizeof(T)) == 0;
}

template <typename T>
__device__ __forceinline__ void load_store(T *dst, T *src, int64_t dst_offset, int64_t src_offset) {
  typedef typename std::aligned_storage<ILP * sizeof(T), ILP * alignof(T)>::type LT;
  ((LT *)dst)[dst_offset] = ((LT *)src)[src_offset];  // NOLINT(*)
}

__device__ __forceinline__ float get_scale_value(float scale) { return scale; }

__device__ __forceinline__ float get_scale_value(const float *scale_ptr) { return *scale_ptr; }

template <typename in_t, typename out_t, typename scale_t>
__device__ __forceinline__ void scale_chunk(int64_t chunk_size, volatile int *is_infinite_gmem,
                                            TensorListMetadata<2> &tl, scale_t scale_arg) {
  // I'd like this kernel to propagate infs/nans.
  // if(*noop_gmem == 1)
  //   return;
  const float scale = get_scale_value(scale_arg);
  int tensor_loc;
  int64_t chunk_idx;
  tl.get_tensor_and_chunk(blockIdx.x, tensor_loc, chunk_idx);
  int64_t n = tl.sizes[tensor_loc];

  in_t *in = reinterpret_cast<in_t *>(tl.addresses[0][tensor_loc]);
  in += chunk_idx * chunk_size;

  out_t *out = reinterpret_cast<out_t *>(tl.addresses[1][tensor_loc]);
  out += chunk_idx * chunk_size;

  n -= chunk_idx * chunk_size;
  const int64_t chunk_len = n < chunk_size ? n : chunk_size;

  bool finite = true;
  in_t r_in[ILP];
  out_t r_out[ILP];

  // to make things simple, we put aligned case in a different code path
  if (chunk_len % ILP == 0 && is_aligned(in) && is_aligned(out)) {
    const int64_t n_vec = chunk_len / ILP;
    const int64_t stride = static_cast<int64_t>(blockDim.x) * VEC_UNROLL;
    int64_t base = threadIdx.x;
    for (; base + static_cast<int64_t>(blockDim.x) * (VEC_UNROLL - 1) < n_vec; base += stride) {
      in_t u_in[VEC_UNROLL][ILP];
      out_t u_out[VEC_UNROLL][ILP];
#pragma unroll
      for (int u = 0; u < VEC_UNROLL; u++) {
        load_store(u_in[u], in, 0, base + static_cast<int64_t>(u) * blockDim.x);
      }
#pragma unroll
      for (int u = 0; u < VEC_UNROLL; u++) {
#pragma unroll
        for (int ii = 0; ii < ILP; ii++) {
          float val = static_cast<float>(u_in[u][ii]);
          u_out[u][ii] = val * scale;
          finite = finite && isfinite(val);
        }
      }
#pragma unroll
      for (int u = 0; u < VEC_UNROLL; u++) {
        load_store(out, u_out[u], base + static_cast<int64_t>(u) * blockDim.x, 0);
      }
    }
    for (int64_t i_start = base; i_start < n_vec; i_start += blockDim.x) {
      // load
      load_store(r_in, in, 0, i_start);
#pragma unroll
      for (int ii = 0; ii < ILP; ii++) {
        float val = static_cast<float>(r_in[ii]);
        r_out[ii] = val * scale;
        finite = finite && isfinite(val);
      }
      // store
      load_store(out, r_out, i_start, 0);
    }
  } else {
    // Non-divergent exit condition for __syncthreads, not necessary here
    for (int64_t i_start = 0; i_start < chunk_len; i_start += blockDim.x * ILP) {
#pragma unroll
      for (int ii = 0; ii < ILP; ii++) {
        r_in[ii] = 0.f;
        int64_t i = i_start + threadIdx.x + ii * blockDim.x;
        if (i < chunk_len) r_in[ii] = in[i];
      }
      // From a pure memory dependency perspective, there's likely no point unrolling
      // the write loop, since writes just fire off once their LDGs arrive.
      // Put another way, the STGs are dependent on the LDGs, but not on each other.
      // There is still compute ILP benefit from unrolling the loop though.
#pragma unroll
      for (int ii = 0; ii < ILP; ii++) {
        r_out[ii] = static_cast<float>(r_in[ii]) * scale;
        finite = finite && isfinite(static_cast<float>(r_in[ii]));
      }
#pragma unroll
      for (int ii = 0; ii < ILP; ii++) {
        int64_t i = i_start + threadIdx.x + ii * blockDim.x;
        if (i < chunk_len) out[i] = r_out[ii];
      }
    }
  }
  if (!finite) *is_infinite_gmem = 1;  // Blindly fire off a write.  These will race but that's ok.
}

template <typename in_t, typename out_t>
struct ScaleFunctor {
  __device__ __forceinline__ void operator()(int64_t chunk_size, volatile int *is_infinite_gmem,
                                             TensorListMetadata<2> &tl,  // NOLINT(*)
                                             float scale) {
    scale_chunk<in_t, out_t>(chunk_size, is_infinite_gmem, tl, scale);
  }
};

template <typename in_t, typename out_t>
struct ScalePtrFunctor {
  __device__ __forceinline__ void operator()(int64_t chunk_size, volatile int *is_infinite_gmem,
                                             TensorListMetadata<2> &tl,  // NOLINT(*)
                                             float *scale_ptr) {
    scale_chunk<in_t, out_t>(chunk_size, is_infinite_gmem, tl, scale_ptr);
  }
};

void multi_tensor_scale_cuda(int chunk_size, Tensor is_infinite,
                             std::vector<std::vector<Tensor *>> tensor_lists, float scale,
                             cudaStream_t stream) {
  TRANSFORMER_ENGINE_TYPE_SWITCH_NON_FP8ONLY(
      tensor_lists[0][0]->dtype(), p_in_type,
      TRANSFORMER_ENGINE_TYPE_SWITCH_NON_FP8ONLY(
          tensor_lists[1][0]->dtype(), g_in_type,
          multi_tensor_apply<2>(BLOCK_SIZE, chunk_size, is_infinite, tensor_lists,
                                ScaleFunctor<p_in_type, g_in_type>(), stream, scale);))
  NVTE_CHECK_CUDA(cudaGetLastError());
}

void multi_tensor_scale_tensor_cuda(int chunk_size, Tensor is_infinite,
                                    std::vector<std::vector<Tensor *>> tensor_lists, float *scale,
                                    cudaStream_t stream) {
  TRANSFORMER_ENGINE_TYPE_SWITCH_NON_FP8ONLY(
      tensor_lists[0][0]->dtype(), p_in_type,
      TRANSFORMER_ENGINE_TYPE_SWITCH_NON_FP8ONLY(
          tensor_lists[1][0]->dtype(), g_in_type,
          multi_tensor_apply<2>(BLOCK_SIZE, chunk_size, is_infinite, tensor_lists,
                                ScalePtrFunctor<p_in_type, g_in_type>(), stream, scale);))
  NVTE_CHECK_CUDA(cudaGetLastError());
}

}  // namespace multi_tensor_scale
}  // namespace transformer_engine

void nvte_multi_tensor_scale_cuda(int chunk_size, NVTETensor is_infinite, NVTETensor **tensor_lists,
                                  const size_t num_tensor_lists, const size_t num_tensors_per_list,
                                  float scale, cudaStream_t stream) {
  NVTE_API_CALL(nvte_multi_tensor_scale_cuda);
  using namespace transformer_engine;

  multi_tensor_scale::multi_tensor_scale_cuda(
      chunk_size, *convertNVTETensorCheck(is_infinite),
      convert_tensor_array(tensor_lists, num_tensor_lists, num_tensors_per_list), scale, stream);
}

void nvte_multi_tensor_scale_tensor_cuda(int chunk_size, NVTETensor is_infinite,
                                         NVTETensor **tensor_lists, const size_t num_tensor_lists,
                                         const size_t num_tensors_per_list, NVTETensor scale,
                                         cudaStream_t stream) {
  NVTE_API_CALL(nvte_multi_tensor_scale_tensor_cuda);
  using namespace transformer_engine;

  Tensor *scale_tensor = convertNVTETensorCheck(scale);
  multi_tensor_scale::multi_tensor_scale_tensor_cuda(
      chunk_size, *convertNVTETensorCheck(is_infinite),
      convert_tensor_array(tensor_lists, num_tensor_lists, num_tensors_per_list),
      reinterpret_cast<float *>(scale_tensor->data.dptr), stream);
}
