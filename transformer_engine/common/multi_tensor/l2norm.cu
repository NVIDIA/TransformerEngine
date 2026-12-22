/*************************************************************************
 * Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * See LICENSE for license information.
 ************************************************************************/

#include <assert.h>
#include <cuda_fp8.h>
#include <transformer_engine/multi_tensor.h>
#include <transformer_engine/transformer_engine.h>

#include "../utils.cuh"
#include "multi_tensor_apply.cuh"

namespace transformer_engine {
namespace multi_tensor_l2norm {

#define BLOCK_SIZE 512
#define ILP 4
#define VEC_UNROLL 4

namespace {

int get_l2norm_grid_cap(int output_size) {
  int device = 0;
  if (cudaGetDevice(&device) != cudaSuccess || device < 0) return output_size;
  static int cached_sm_counts[64] = {0};
  int sm_count = 0;
  if (device < 64) {
    sm_count = cached_sm_counts[device];
    if (sm_count == 0) {
      if (cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, device) == cudaSuccess &&
          sm_count > 0) {
        cached_sm_counts[device] = sm_count;
      }
    }
  } else {
    cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, device);
  }
  if (sm_count <= 0) return output_size;
  // BLOCK_SIZE=512 allows up to 4 resident CTAs/SM on Ampere/Hopper/Blackwell/Rubin.
  // Aligning the persistent grid cap to a full wave avoids tail-wave quantization.
  const int wave_ctas = sm_count * 4;
  if (output_size >= wave_ctas) {
    return (output_size / wave_ctas) * wave_ctas;
  }
  if (output_size >= sm_count) {
    return (output_size / sm_count) * sm_count;
  }
  return output_size;
}

}  // namespace

template <typename T>
__device__ __forceinline__ bool is_aligned(T *p) {
  return ((uint64_t)p) % (ILP * sizeof(T)) == 0;
}

template <typename T>
__device__ __forceinline__ void load_store(T *dst, T *src, int64_t dst_offset, int64_t src_offset) {
  typedef typename std::aligned_storage<ILP * sizeof(T), ILP * alignof(T)>::type LT;
  ((LT *)dst)[dst_offset] = ((LT *)src)[src_offset];  // NOLINT(*)
}

template <typename T>
__device__ __forceinline__ T
reduce_block_into_lanes(T *x, T val, int lanes = 1,
                        bool share_result = false) {  // lanes is intended to be <= 32.
  int tid = threadIdx.x + threadIdx.y * blockDim.x;
  int blockSize = blockDim.x * blockDim.y;  // blockSize is intended to be a multiple of 32.

  if (blockSize >= 64) {
    x[tid] = val;
    __syncthreads();
  }

#pragma unroll
  for (int i = (blockSize >> 1); i >= 64; i >>= 1) {
    if (tid < i) x[tid] = x[tid] + x[tid + i];
    __syncthreads();
  }

  T final;

  if (tid < 32) {
    if (blockSize >= 64)
      final = x[tid] + x[tid + 32];
    else
      final = val;
      // __SYNCWARP();

#pragma unroll
    for (int i = 16; i >= lanes; i >>= 1) final = final + __shfl_down_sync(0xffffffff, final, i);
  }

  if (share_result) {
    if (tid < lanes) x[tid] = final;  // EpilogueOp
    // Make sure the smem result is visible to all warps.
  }
  __syncthreads();
  // Avoid potential write before read race when reduce_block_into_lanes is called back to back

  return final;
}

template <typename T>
__device__ __forceinline__ T
reduce_block_into_lanes_max_op(T *x, T val, int lanes = 1,
                               bool share_result = false) {  // lanes is intended to be <= 32.
  int tid = threadIdx.x + threadIdx.y * blockDim.x;
  int blockSize = blockDim.x * blockDim.y;  // blockSize is intended to be a multiple of 32.

  if (blockSize >= 64) {
    x[tid] = val;
    __syncthreads();
  }

#pragma unroll
  for (int i = (blockSize >> 1); i >= 64; i >>= 1) {
    if (tid < i) x[tid] = fmaxf(fabsf(x[tid]), fabsf(x[tid + i]));
    __syncthreads();
  }

  T final;

  if (tid < 32) {
    if (blockSize >= 64)
      final = fmaxf(fabsf(x[tid]), fabsf(x[tid + 32]));
    else
      final = val;
      // __SYNCWARP();

#pragma unroll
    for (int i = 16; i >= lanes; i >>= 1)
      final = fmaxf(fabsf(final), fabsf(__shfl_down_sync(0xffffffff, final, i)));
  }

  if (share_result) {
    if (tid < lanes) x[tid] = final;  // EpilogueOp
    // Make sure the smem result is visible to all warps.
  }
  __syncthreads();

  return final;
}

template <typename x_t>
struct L2NormFunctor {
  __device__ __forceinline__ void operator()(int64_t chunk_size, volatile int *noop_gmem,
                                             TensorListMetadata<1> &tl,  // NOLINT(*),
                                             float *output, float *output_per_tensor,
                                             bool per_tensor, int max_chunks_per_tensor) {
    // I'd like this kernel to propagate infs/nans.
    // if(*noop_gmem == 1)
    //   return;

    const uint32_t total_chunks = tl.chunk_offsets[tl.num_tensors];
    __shared__ float s_vals[BLOCK_SIZE];

    auto accumulate_chunk = [&](x_t *x, int64_t chunk_len, float vals[ILP]) {
      if (chunk_len % ILP == 0 && is_aligned(x)) {
        const int64_t n_vec = chunk_len / ILP;
        const int64_t stride = static_cast<int64_t>(blockDim.x) * VEC_UNROLL;
        int64_t base = threadIdx.x;
        for (; base + static_cast<int64_t>(blockDim.x) * (VEC_UNROLL - 1) < n_vec; base += stride) {
          x_t r_x[VEC_UNROLL][ILP];
#pragma unroll
          for (int u = 0; u < VEC_UNROLL; u++) {
            load_store(r_x[u], x, 0, base + static_cast<int64_t>(u) * blockDim.x);
          }
#pragma unroll
          for (int u = 0; u < VEC_UNROLL; u++) {
#pragma unroll
            for (int ii = 0; ii < ILP; ii++) {
              float next = static_cast<float>(r_x[u][ii]);
              vals[ii] += next * next;
            }
          }
        }
        x_t r_x[ILP];
        for (int64_t i_start = base; i_start < n_vec; i_start += blockDim.x) {
          load_store(r_x, x, 0, i_start);
#pragma unroll
          for (int ii = 0; ii < ILP; ii++) {
            float next = static_cast<float>(r_x[ii]);
            vals[ii] += next * next;
          }
        }
      } else {
        for (int64_t i_start = 0; i_start < chunk_len; i_start += blockDim.x * ILP) {
#pragma unroll
          for (int ii = 0; ii < ILP; ii++) {
            int64_t i = i_start + threadIdx.x + ii * blockDim.x;
            if (i < chunk_len) {
              float next = static_cast<float>(x[i]);
              vals[ii] += next * next;
            }
          }
        }
      }
    };

    if (!per_tensor) {
      float vals[ILP];
#pragma unroll
      for (int i = 0; i < ILP; i++) vals[i] = 0.f;

      for (uint32_t block_id = blockIdx.x; block_id < total_chunks; block_id += gridDim.x) {
        int tensor_loc;
        int64_t chunk_idx;
        tl.get_tensor_and_chunk(block_id, tensor_loc, chunk_idx);
        int64_t n = tl.sizes[tensor_loc] - chunk_idx * chunk_size;
        int64_t chunk_len = n < chunk_size ? n : chunk_size;
        x_t *x = reinterpret_cast<x_t *>(tl.addresses[0][tensor_loc]) + chunk_idx * chunk_size;
        accumulate_chunk(x, chunk_len, vals);
      }

      float val = 0.f;
#pragma unroll
      for (int i = 0; i < ILP; i++) val += vals[i];

      float final = reduce_block_into_lanes(s_vals, val);
      if (threadIdx.x == 0) {
        if (!isfinite(final))
          *noop_gmem = 1;  // Blindly fire off a write.  These will race but that's ok.
        output[blockIdx.x] += final;
      }
    } else {
      float cta_sum = 0.f;
      for (uint32_t block_id = blockIdx.x; block_id < total_chunks; block_id += gridDim.x) {
        int tensor_loc;
        int64_t chunk_idx;
        tl.get_tensor_and_chunk(block_id, tensor_loc, chunk_idx);
        int64_t n = tl.sizes[tensor_loc] - chunk_idx * chunk_size;
        int64_t chunk_len = n < chunk_size ? n : chunk_size;
        x_t *x = reinterpret_cast<x_t *>(tl.addresses[0][tensor_loc]) + chunk_idx * chunk_size;

        float vals[ILP];
#pragma unroll
        for (int i = 0; i < ILP; i++) vals[i] = 0.f;
        accumulate_chunk(x, chunk_len, vals);

        float val = 0.f;
#pragma unroll
        for (int i = 0; i < ILP; i++) val += vals[i];

        float final = reduce_block_into_lanes(s_vals, val);
        if (threadIdx.x == 0) {
          if (!isfinite(final))
            *noop_gmem = 1;  // Blindly fire off a write.  These will race but that's ok.
          cta_sum += final;
          output_per_tensor[(tl.start_tensor_this_launch + tensor_loc) * max_chunks_per_tensor +
                            chunk_idx] = final;
        }
      }
      if (threadIdx.x == 0) {
        output[blockIdx.x] += cta_sum;
      }
    }
  }
};

template <typename x_t>
struct UnscaleL2NormFunctor {
  __device__ __forceinline__ void operator()(int64_t chunk_size, volatile int *noop_gmem,
                                             TensorListMetadata<1> &tl,  // NOLINT(*),
                                             const float *inv_scale, float *output,
                                             float *output_per_tensor, bool per_tensor,
                                             int max_chunks_per_tensor) {
    // I'd like this kernel to propagate infs/nans.
    // if(*noop_gmem == 1)
    //   return;

    const float scale = *inv_scale;
    const uint32_t total_chunks = tl.chunk_offsets[tl.num_tensors];
    __shared__ float s_vals[BLOCK_SIZE];

    auto accumulate_chunk = [&](x_t *x, int64_t chunk_len, float vals[ILP]) {
      if (chunk_len % ILP == 0 && is_aligned(x)) {
        const int64_t n_vec = chunk_len / ILP;
        const int64_t stride = static_cast<int64_t>(blockDim.x) * VEC_UNROLL;
        int64_t base = threadIdx.x;
        for (; base + static_cast<int64_t>(blockDim.x) * (VEC_UNROLL - 1) < n_vec; base += stride) {
          x_t r_x[VEC_UNROLL][ILP];
#pragma unroll
          for (int u = 0; u < VEC_UNROLL; u++) {
            load_store(r_x[u], x, 0, base + static_cast<int64_t>(u) * blockDim.x);
          }
#pragma unroll
          for (int u = 0; u < VEC_UNROLL; u++) {
#pragma unroll
            for (int ii = 0; ii < ILP; ii++) {
              float next = static_cast<float>(r_x[u][ii]) * scale;
              vals[ii] += next * next;
            }
          }
        }
        x_t r_x[ILP];
        for (int64_t i_start = base; i_start < n_vec; i_start += blockDim.x) {
          load_store(r_x, x, 0, i_start);
#pragma unroll
          for (int ii = 0; ii < ILP; ii++) {
            float next = static_cast<float>(r_x[ii]) * scale;
            vals[ii] += next * next;
          }
        }
      } else {
        for (int64_t i_start = 0; i_start < chunk_len; i_start += blockDim.x * ILP) {
#pragma unroll
          for (int ii = 0; ii < ILP; ii++) {
            int64_t i = i_start + threadIdx.x + ii * blockDim.x;
            if (i < chunk_len) {
              float next = static_cast<float>(x[i]) * scale;
              vals[ii] += next * next;
            }
          }
        }
      }
    };

    if (!per_tensor) {
      float vals[ILP];
#pragma unroll
      for (int i = 0; i < ILP; i++) vals[i] = 0.f;

      for (uint32_t block_id = blockIdx.x; block_id < total_chunks; block_id += gridDim.x) {
        int tensor_loc;
        int64_t chunk_idx;
        tl.get_tensor_and_chunk(block_id, tensor_loc, chunk_idx);
        int64_t n = tl.sizes[tensor_loc] - chunk_idx * chunk_size;
        int64_t chunk_len = n < chunk_size ? n : chunk_size;
        x_t *x = reinterpret_cast<x_t *>(tl.addresses[0][tensor_loc]) + chunk_idx * chunk_size;
        accumulate_chunk(x, chunk_len, vals);
      }

      float val = 0.f;
#pragma unroll
      for (int i = 0; i < ILP; i++) val += vals[i];

      float final = reduce_block_into_lanes(s_vals, val);
      if (threadIdx.x == 0) {
        if (!isfinite(final))
          *noop_gmem = 1;  // Blindly fire off a write.  These will race but that's ok.
        output[blockIdx.x] += final;
      }
    } else {
      float cta_sum = 0.f;
      for (uint32_t block_id = blockIdx.x; block_id < total_chunks; block_id += gridDim.x) {
        int tensor_loc;
        int64_t chunk_idx;
        tl.get_tensor_and_chunk(block_id, tensor_loc, chunk_idx);
        int64_t n = tl.sizes[tensor_loc] - chunk_idx * chunk_size;
        int64_t chunk_len = n < chunk_size ? n : chunk_size;
        x_t *x = reinterpret_cast<x_t *>(tl.addresses[0][tensor_loc]) + chunk_idx * chunk_size;

        float vals[ILP];
#pragma unroll
        for (int i = 0; i < ILP; i++) vals[i] = 0.f;
        accumulate_chunk(x, chunk_len, vals);

        float val = 0.f;
#pragma unroll
        for (int i = 0; i < ILP; i++) val += vals[i];

        float final = reduce_block_into_lanes(s_vals, val);
        if (threadIdx.x == 0) {
          if (!isfinite(final))
            *noop_gmem = 1;  // Blindly fire off a write.  These will race but that's ok.
          cta_sum += final;
          output_per_tensor[(tl.start_tensor_this_launch + tensor_loc) * max_chunks_per_tensor +
                            chunk_idx] = final;
        }
      }
      if (threadIdx.x == 0) {
        output[blockIdx.x] += cta_sum;
      }
    }
  }
};

// Probably better to template, but since we are not likely to support other norm
template <typename x_t>
struct MaxNormFunctor {
  __device__ __forceinline__ void operator()(int64_t chunk_size, volatile int *noop_gmem,
                                             TensorListMetadata<1> &tl,  // NOLINT(*),
                                             float *output, float *output_per_tensor,
                                             bool per_tensor, int max_chunks_per_tensor) {
    // I'd like this kernel to propagate infs/nans.
    // if(*noop_gmem == 1)
    //   return;

    const uint32_t total_chunks = tl.chunk_offsets[tl.num_tensors];
    __shared__ float s_vals[BLOCK_SIZE];
    float cta_max = 0.f;

    for (uint32_t block_id = blockIdx.x; block_id < total_chunks; block_id += gridDim.x) {
      int tensor_loc;
      int64_t chunk_idx;
      tl.get_tensor_and_chunk(block_id, tensor_loc, chunk_idx);
      int64_t n = tl.sizes[tensor_loc] - chunk_idx * chunk_size;
      int64_t chunk_len = n < chunk_size ? n : chunk_size;

      x_t *x = reinterpret_cast<x_t *>(tl.addresses[0][tensor_loc]) + chunk_idx * chunk_size;

      float vals[ILP];
      x_t r_x[ILP];
      for (int i = 0; i < ILP; i++) {
        vals[i] = 0.f;
        r_x[i] = 0;
      }

      if (chunk_len % ILP == 0 && is_aligned(x)) {
        for (int64_t i_start = threadIdx.x; i_start * ILP < chunk_len; i_start += blockDim.x) {
          load_store(r_x, x, 0, i_start);
#pragma unroll
          for (int ii = 0; ii < ILP; ii++) {
            float next = static_cast<float>(r_x[ii]);
            vals[ii] = fmaxf(fabsf(vals[ii]), fabsf(next));
          }
        }
      } else {
        for (int64_t i_start = 0; i_start < chunk_len; i_start += blockDim.x * ILP) {
#pragma unroll
          for (int ii = 0; ii < ILP; ii++) {
            int64_t i = i_start + threadIdx.x + ii * blockDim.x;
            if (i < chunk_len) {
              float next = static_cast<float>(x[i]);
              vals[ii] = fmaxf(fabsf(vals[ii]), fabsf(next));
            }
          }
        }
      }

      float val = 0.f;
      for (int i = 0; i < ILP; i++) val = fmaxf(fabsf(val), fabsf(vals[i]));

      float final = reduce_block_into_lanes_max_op(s_vals, val);

      if (threadIdx.x == 0) {
        if (!isfinite(final))
          *noop_gmem = 1;  // Blindly fire off a write.  These will race but that's ok.
        cta_max = fmaxf(fabsf(cta_max), fabsf(final));
        if (per_tensor)
          output_per_tensor[(tl.start_tensor_this_launch + tensor_loc) * max_chunks_per_tensor +
                            chunk_idx] = final;
      }
    }
    if (threadIdx.x == 0) {
      output[blockIdx.x] = fmaxf(fabsf(output[blockIdx.x]), fabsf(cta_max));
    }
  }
};

__global__ void cleanup(float *output, int output_size, float *output_per_tensor, float *ret,
                        float *ret_per_tensor, bool per_tensor, int max_chunks_per_tensor) {
  __shared__ float vals[512];

  if (blockIdx.x == 0) {
    float val = 0.f;
    for (int i = threadIdx.x; i < output_size; i += blockDim.x) val += output[i];

    float final = reduce_block_into_lanes(vals, val);

    if (threadIdx.x == 0) *ret = sqrt(final);
  }

  if (per_tensor) {
    float *output_this_tensor = output_per_tensor + blockIdx.x * max_chunks_per_tensor;

    float val = 0;
    for (int i = threadIdx.x; i < max_chunks_per_tensor; i += blockDim.x)
      val += output_this_tensor[i];

    float final = reduce_block_into_lanes(vals, val);

    if (threadIdx.x == 0) ret_per_tensor[blockIdx.x] = sqrt(final);
  }
}

__global__ void cleanup_v2(float *output, int output_size, float *output_per_tensor, float *ret,
                           float *ret_per_tensor, bool per_tensor, int max_chunks_per_tensor,
                           int norm_type, float alpha, float beta) {
  __shared__ float vals[512];

  if (blockIdx.x == 0) {
    float val = 0.f;
    if (norm_type == 0) {
      for (int i = threadIdx.x; i < output_size; i += blockDim.x)
        val = fmaxf(fabsf(val), fabsf(output[i]));
      float final = reduce_block_into_lanes_max_op(vals, val);
      if (threadIdx.x == 0) *ret = alpha * (*ret) + beta * final;
    } else {
      for (int i = threadIdx.x; i < output_size; i += blockDim.x) val += output[i];
      float final = reduce_block_into_lanes(vals, val);
      if (threadIdx.x == 0) *ret = sqrt(alpha * (*ret) * (*ret) + beta * final);
    }
  }

  if (per_tensor) {
    float *output_this_tensor = output_per_tensor + blockIdx.x * max_chunks_per_tensor;

    if (norm_type == 0) {
      float val = 0;
      for (int i = threadIdx.x; i < max_chunks_per_tensor; i += blockDim.x)
        val = fmaxf(fabsf(val), fabsf(output_this_tensor[i]));

      float final = reduce_block_into_lanes_max_op(vals, val);

      if (threadIdx.x == 0)
        ret_per_tensor[blockIdx.x] = alpha * ret_per_tensor[blockIdx.x] + beta * final;
    } else {
      float val = 0;
      for (int i = threadIdx.x; i < max_chunks_per_tensor; i += blockDim.x)
        val += output_this_tensor[i];

      float final = reduce_block_into_lanes(vals, val);

      if (threadIdx.x == 0)
        ret_per_tensor[blockIdx.x] =
            sqrt(alpha * ret_per_tensor[blockIdx.x] * ret_per_tensor[blockIdx.x] + beta * final);
    }
  }
}

void multi_tensor_l2norm_cuda(int chunk_size, Tensor noop_flag,
                              std::vector<std::vector<Tensor *>> tensor_lists, Tensor output,
                              Tensor output_per_tensor, Tensor ret, Tensor ret_per_tensor,
                              bool per_tensor, int max_chunks_per_tensor, cudaStream_t stream) {
  const int output_size = static_cast<int>(output.numel());
  NVTE_CHECK(output_size > 0, "multi_tensor_l2norm output scratch buffer must be non-empty");
  const int max_grid_size = get_l2norm_grid_cap(output_size);
  TRANSFORMER_ENGINE_TYPE_SWITCH_NON_FP8ONLY(
      tensor_lists[0][0]->dtype(), dtype,
      multi_tensor_apply_with_max_blocks<1>(
          BLOCK_SIZE, chunk_size, max_grid_size, noop_flag, tensor_lists, L2NormFunctor<dtype>(),
          stream, reinterpret_cast<float *>(output.data.dptr),
          per_tensor ? reinterpret_cast<float *>(output_per_tensor.data.dptr) : nullptr, per_tensor,
          max_chunks_per_tensor);)

  NVTE_CHECK_CUDA(cudaGetLastError());

  // This involves one more small kernel launches, but will be negligible end to end.
  // I could get rid of these by hacking the functor + multi tensor harness with persistence
  // logic, but keeping it simple for now
  cleanup<<<per_tensor ? tensor_lists[0].size() : 1, 512, 0, stream>>>(
      reinterpret_cast<float *>(output.data.dptr), output_size,
      per_tensor ? reinterpret_cast<float *>(output_per_tensor.data.dptr) : nullptr,
      reinterpret_cast<float *>(ret.data.dptr),
      per_tensor ? reinterpret_cast<float *>(ret_per_tensor.data.dptr) : nullptr, per_tensor,
      max_chunks_per_tensor);
  NVTE_CHECK_CUDA(cudaGetLastError());
}

void multi_tensor_unscale_l2norm_cuda(int chunk_size, Tensor noop_flag,
                                      std::vector<std::vector<Tensor *>> tensor_lists,
                                      Tensor output, Tensor output_per_tensor, Tensor ret,
                                      Tensor ret_per_tensor, Tensor inv_scale, bool per_tensor,
                                      int max_chunks_per_tensor, cudaStream_t stream) {
  const int output_size = static_cast<int>(output.numel());
  NVTE_CHECK(output_size > 0, "multi_tensor_unscale_l2norm output scratch buffer must be non-empty");
  const int max_grid_size = get_l2norm_grid_cap(output_size);
  TRANSFORMER_ENGINE_TYPE_SWITCH_NON_FP8ONLY(
      tensor_lists[0][0]->dtype(), dtype,
      multi_tensor_apply_with_max_blocks<1>(
          BLOCK_SIZE, chunk_size, max_grid_size, noop_flag, tensor_lists,
          UnscaleL2NormFunctor<dtype>(), stream, reinterpret_cast<float *>(inv_scale.data.dptr),
          reinterpret_cast<float *>(output.data.dptr),
          per_tensor ? reinterpret_cast<float *>(output_per_tensor.data.dptr) : nullptr, per_tensor,
          max_chunks_per_tensor);)

  NVTE_CHECK_CUDA(cudaGetLastError());

  // This involves one more small kernel launches, but will be negligible end to end.
  // I could get rid of these by hacking the functor + multi tensor harness with persistence
  // logic, but keeping it simple for now
  cleanup<<<per_tensor ? tensor_lists[0].size() : 1, 512, 0, stream>>>(
      reinterpret_cast<float *>(output.data.dptr), output_size,
      per_tensor ? reinterpret_cast<float *>(output_per_tensor.data.dptr) : nullptr,
      reinterpret_cast<float *>(ret.data.dptr),
      per_tensor ? reinterpret_cast<float *>(ret_per_tensor.data.dptr) : nullptr, per_tensor,
      max_chunks_per_tensor);
  NVTE_CHECK_CUDA(cudaGetLastError());
}

}  // namespace multi_tensor_l2norm
}  // namespace transformer_engine

void nvte_multi_tensor_l2norm_cuda(int chunk_size, NVTETensor noop_flag, NVTETensor **tensor_lists,
                                   const size_t num_tensor_lists, const size_t num_tensors_per_list,
                                   NVTETensor output, NVTETensor output_per_tensor, NVTETensor ret,
                                   NVTETensor ret_per_tensor, bool per_tensor,
                                   int max_chunks_per_tensor, cudaStream_t stream) {
  NVTE_API_CALL(nvte_multi_tensor_l2norm_cuda);
  using namespace transformer_engine;

  multi_tensor_l2norm::multi_tensor_l2norm_cuda(
      chunk_size, *convertNVTETensorCheck(noop_flag),
      convert_tensor_array(tensor_lists, num_tensor_lists, num_tensors_per_list),
      *convertNVTETensorCheck(output), *convertNVTETensorCheck(output_per_tensor),
      *convertNVTETensorCheck(ret), *convertNVTETensorCheck(ret_per_tensor), per_tensor,
      max_chunks_per_tensor, stream);
}

void nvte_multi_tensor_unscale_l2norm_cuda(int chunk_size, NVTETensor noop_flag,
                                           NVTETensor **tensor_lists, const size_t num_tensor_lists,
                                           const size_t num_tensors_per_list, NVTETensor output,
                                           NVTETensor output_per_tensor, NVTETensor ret,
                                           NVTETensor ret_per_tensor, NVTETensor inv_scale,
                                           bool per_tensor, int max_chunks_per_tensor,
                                           cudaStream_t stream) {
  NVTE_API_CALL(nvte_multi_tensor_unscale_l2norm_cuda);
  using namespace transformer_engine;

  multi_tensor_l2norm::multi_tensor_unscale_l2norm_cuda(
      chunk_size, *convertNVTETensorCheck(noop_flag),
      convert_tensor_array(tensor_lists, num_tensor_lists, num_tensors_per_list),
      *convertNVTETensorCheck(output), *convertNVTETensorCheck(output_per_tensor),
      *convertNVTETensorCheck(ret), *convertNVTETensorCheck(ret_per_tensor),
      *convertNVTETensorCheck(inv_scale), per_tensor, max_chunks_per_tensor, stream);
}
