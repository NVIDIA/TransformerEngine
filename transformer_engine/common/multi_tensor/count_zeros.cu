/*************************************************************************
 * Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * See LICENSE for license information.
 ************************************************************************/

#include <cuda_runtime.h>
#include <transformer_engine/multi_tensor.h>
#include <transformer_engine/transformer_engine.h>

#include <cstdint>
#include <cstring>

#include "../utils.cuh"
#include "multi_tensor_apply.cuh"

namespace transformer_engine {
namespace multi_tensor_count_zeros {

#define BLOCK_SIZE 512
#define VEC_UNROLL 4

template <typename T>
__device__ __forceinline__ uint32_t is_zero_elem(T v);

template <>
__device__ __forceinline__ uint32_t is_zero_elem<float>(float v) {
  return (__float_as_uint(v) & 0x7FFFFFFFu) == 0u ? 1u : 0u;
}

template <>
__device__ __forceinline__ uint32_t is_zero_elem<fp16>(fp16 v) {
  uint16_t bits;
  memcpy(&bits, &v, sizeof(bits));
  return (bits & 0x7FFFu) == 0u ? 1u : 0u;
}

template <>
__device__ __forceinline__ uint32_t is_zero_elem<bf16>(bf16 v) {
  uint16_t bits;
  memcpy(&bits, &v, sizeof(bits));
  return (bits & 0x7FFFu) == 0u ? 1u : 0u;
}

template <typename T>
__device__ __forceinline__ uint32_t count_zeros_u32_word(uint32_t w);

template <>
__device__ __forceinline__ uint32_t count_zeros_u32_word<float>(uint32_t w) {
  return ((w & 0x7FFFFFFFu) == 0u) ? 1u : 0u;
}

template <>
__device__ __forceinline__ uint32_t count_zeros_u32_word<fp16>(uint32_t w) {
  return (((w & 0x00007FFFu) == 0u) ? 1u : 0u) + (((w & 0x7FFF0000u) == 0u) ? 1u : 0u);
}

template <>
__device__ __forceinline__ uint32_t count_zeros_u32_word<bf16>(uint32_t w) {
  return (((w & 0x00007FFFu) == 0u) ? 1u : 0u) + (((w & 0x7FFF0000u) == 0u) ? 1u : 0u);
}

template <typename T>
__device__ __forceinline__ uint32_t count_zeros_uint4(uint4 v) {
  return count_zeros_u32_word<T>(v.x) + count_zeros_u32_word<T>(v.y) +
         count_zeros_u32_word<T>(v.z) + count_zeros_u32_word<T>(v.w);
}

__device__ __forceinline__ int64_t reduce_block_sum_i64(int64_t *x, int64_t val) {
  const int tid = threadIdx.x;
  const int blockSize = blockDim.x;

  if (blockSize >= 64) {
    x[tid] = val;
    __syncthreads();
  }

#pragma unroll
  for (int i = (blockSize >> 1); i >= 64; i >>= 1) {
    if (tid < i) x[tid] += x[tid + i];
    __syncthreads();
  }

  int64_t final_val = 0;
  if (tid < 32) {
    final_val = (blockSize >= 64) ? (x[tid] + x[tid + 32]) : val;
#pragma unroll
    for (int i = 16; i >= 1; i >>= 1) {
      final_val += __shfl_down_sync(0xffffffff, final_val, i);
    }
  }
  __syncthreads();
  return final_val;
}

template <typename x_t>
struct CountZerosFunctor {
  __device__ __forceinline__ void operator()(int64_t chunk_size, volatile int *noop_gmem,
                                             TensorListMetadata<1> &tl,  // NOLINT(*)
                                             int64_t *output) {
    if (*noop_gmem == 1) return;

    constexpr int64_t kVecElems = static_cast<int64_t>(sizeof(uint4) / sizeof(x_t));
    const uint32_t total_chunks = tl.chunk_offsets[tl.num_tensors];
    __shared__ int64_t s_vals[BLOCK_SIZE];

    int64_t cta_count = 0;

    for (uint32_t block_id = blockIdx.x; block_id < total_chunks; block_id += gridDim.x) {
      int tensor_loc;
      int64_t chunk_idx;
      tl.get_tensor_and_chunk(block_id, tensor_loc, chunk_idx);
      const int64_t n = tl.sizes[tensor_loc] - chunk_idx * chunk_size;
      const int64_t chunk_len = n < chunk_size ? n : chunk_size;
      const x_t *x =
          reinterpret_cast<const x_t *>(tl.addresses[0][tensor_loc]) + chunk_idx * chunk_size;

      uint32_t local_cnt = 0;
      if ((reinterpret_cast<uintptr_t>(x) & (alignof(uint4) - 1)) == 0) {
        const uint4 *x_vec = reinterpret_cast<const uint4 *>(x);
        const int64_t n_vec = chunk_len / kVecElems;
        const int64_t stride = static_cast<int64_t>(blockDim.x) * VEC_UNROLL;
        int64_t base = threadIdx.x;
        for (; base + static_cast<int64_t>(blockDim.x) * (VEC_UNROLL - 1) < n_vec; base += stride) {
          uint4 r[VEC_UNROLL];
#pragma unroll
          for (int u = 0; u < VEC_UNROLL; u++) {
            r[u] = x_vec[base + static_cast<int64_t>(u) * blockDim.x];
          }
#pragma unroll
          for (int u = 0; u < VEC_UNROLL; u++) {
            local_cnt += count_zeros_uint4<x_t>(r[u]);
          }
        }
        for (int64_t i_vec = base; i_vec < n_vec; i_vec += blockDim.x) {
          local_cnt += count_zeros_uint4<x_t>(x_vec[i_vec]);
        }
        const int64_t tail_idx = n_vec * kVecElems + threadIdx.x;
        if (tail_idx < chunk_len) {
          local_cnt += is_zero_elem(x[tail_idx]);
        }
      } else {
        for (int64_t i = threadIdx.x; i < chunk_len; i += blockDim.x) {
          local_cnt += is_zero_elem(x[i]);
        }
      }
      cta_count += static_cast<int64_t>(local_cnt);
    }

    const int64_t final_val = reduce_block_sum_i64(s_vals, cta_count);
    if (threadIdx.x == 0) {
      output[blockIdx.x] += final_val;
    }
  }
};

__global__ void count_zeros_cleanup(const int64_t *output, int output_size, int64_t *ret) {
  __shared__ int64_t vals[BLOCK_SIZE];
  int64_t val = 0;
  for (int i = threadIdx.x; i < output_size; i += blockDim.x) {
    val += output[i];
  }
  const int64_t final_val = reduce_block_sum_i64(vals, val);
  if (threadIdx.x == 0) {
    *ret = final_val;
  }
}

void multi_tensor_count_zeros_cuda(int chunk_size, Tensor noop_flag,
                                   std::vector<std::vector<Tensor *>> tensor_lists, Tensor output,
                                   Tensor ret, cudaStream_t stream) {
  NVTE_CHECK(tensor_lists.size() == 1 && !tensor_lists[0].empty(),
             "multi_tensor_count_zeros expects a single non-empty tensor list");
  NVTE_CHECK(output.dtype() == DType::kInt64,
             "multi_tensor_count_zeros output scratch buffer must have dtype Int64");
  NVTE_CHECK(ret.dtype() == DType::kInt64 && ret.numel() == 1,
             "multi_tensor_count_zeros ret must be a single-element Int64 tensor");
  const int output_size = static_cast<int>(output.numel());
  NVTE_CHECK(output_size > 0, "multi_tensor_count_zeros output scratch buffer must be non-empty");

  const DType expected_dtype = tensor_lists[0][0]->dtype();
  for (const Tensor *t : tensor_lists[0]) {
    NVTE_CHECK(t->dtype() == expected_dtype,
               "multi_tensor_count_zeros expects all tensors in the list to have the same dtype");
  }

  const int max_grid_size = get_multi_tensor_persistent_grid_cap(output_size);
  TRANSFORMER_ENGINE_TYPE_SWITCH_NON_FP8ONLY(
      expected_dtype, dtype,
      multi_tensor_apply_with_max_blocks<1>(BLOCK_SIZE, chunk_size, max_grid_size, noop_flag,
                                            tensor_lists, CountZerosFunctor<dtype>(), stream,
                                            reinterpret_cast<int64_t *>(output.data.dptr));)

  NVTE_CHECK_CUDA(cudaGetLastError());

  count_zeros_cleanup<<<1, BLOCK_SIZE, 0, stream>>>(
      reinterpret_cast<const int64_t *>(output.data.dptr), output_size,
      reinterpret_cast<int64_t *>(ret.data.dptr));
  NVTE_CHECK_CUDA(cudaGetLastError());
}

}  // namespace multi_tensor_count_zeros
}  // namespace transformer_engine

void nvte_multi_tensor_count_zeros_cuda(int chunk_size, NVTETensor noop_flag,
                                        NVTETensor **tensor_lists, const size_t num_tensor_lists,
                                        const size_t num_tensors_per_list, NVTETensor output,
                                        NVTETensor ret, cudaStream_t stream) {
  NVTE_API_CALL(nvte_multi_tensor_count_zeros_cuda);
  using namespace transformer_engine;

  multi_tensor_count_zeros::multi_tensor_count_zeros_cuda(
      chunk_size, *convertNVTETensorCheck(noop_flag),
      convert_tensor_array(tensor_lists, num_tensor_lists, num_tensors_per_list),
      *convertNVTETensorCheck(output), *convertNVTETensorCheck(ret), stream);
}
