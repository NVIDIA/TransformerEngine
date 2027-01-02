/*************************************************************************
 * Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * See LICENSE for license information.
 ************************************************************************/

#include <cuda_runtime.h>
#include <transformer_engine/padding.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "../common.h"
#include "../utils.cuh"

namespace transformer_engine {

namespace {

constexpr int kPaddingThreadsPerBlock = 256;
constexpr int kPaddingWarpsPerBlock = kPaddingThreadsPerBlock / THREADS_PER_WARP;
constexpr int kMaxTensorsPerKernel = 64;  // Args must be <4 KB
// 512 x 16B = 8 KiB per CTA (2 x uint4 per thread): keeps narrow/small multi-tensor
// batches saturated across all SMs while preserving 128-bit memory coalescing.
constexpr size_t kVecsPerBlock = 512;

struct MultiPaddingArgs {
  // (input) Data buffers for input tensors
  void* input_list[kMaxTensorsPerKernel];
  // (output) Data buffers for output tensors
  void* output_list[kMaxTensorsPerKernel];
  // Input matrix heights
  int num_rows_list[kMaxTensorsPerKernel];
  // Target output heights (padded for padding, unpadded for unpadding)
  int target_rows_list[kMaxTensorsPerKernel];
  // Input matrix widths in elements
  int row_length_list[kMaxTensorsPerKernel];
  // Per-tensor byte chunk size for splitting wide low-row tensors in generic path (0 = whole row)
  int chunk_bytes_list[kMaxTensorsPerKernel];
  // Prefix sum (with leading zero) of CUDA blocks needed for each tensor
  int block_range[kMaxTensorsPerKernel + 1];
  // Number of tensors being processed by kernel
  int num_tensors;
};

__device__ __forceinline__ int find_tensor_id(const MultiPaddingArgs& args, int bid) {
  int lo = 0;
  int hi = args.num_tensors - 1;
  while (lo < hi) {
    const int mid = (lo + hi + 1) >> 1;
    if (args.block_range[mid] <= bid) {
      lo = mid;
    } else {
      hi = mid - 1;
    }
  }
  return lo;
}

// Fast 128-bit vectorized flat kernel for 16B-aligned tensors whose row byte
// length is a multiple of 16 bytes.
template <bool kUnpad, typename Type>
__global__ void __launch_bounds__(kPaddingThreadsPerBlock)
    multi_padding_vec16_kernel(MultiPaddingArgs args) {
  const int bid = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int tensor_id = find_tensor_id(args, bid);

  const int local_bid = bid - args.block_range[tensor_id];
  const int num_rows = args.num_rows_list[tensor_id];
  const int target_rows = args.target_rows_list[tensor_id];
  const size_t row_bytes = static_cast<size_t>(args.row_length_list[tensor_id]) * sizeof(Type);
  const size_t row_vecs = row_bytes >> 4;  // row_bytes is guaranteed to be a multiple of 16

  const int copy_rows = kUnpad ? target_rows : ((num_rows < target_rows) ? num_rows : target_rows);
  const size_t copy_vecs = static_cast<size_t>(copy_rows) * row_vecs;
  const size_t total_vecs = static_cast<size_t>(target_rows) * row_vecs;

  const size_t vec_start = static_cast<size_t>(local_bid) * kVecsPerBlock;
  const size_t vec_end =
      (vec_start + kVecsPerBlock < total_vecs) ? (vec_start + kVecsPerBlock) : total_vecs;

  uint4* __restrict__ out4 = reinterpret_cast<uint4*>(args.output_list[tensor_id]);

  // Fast full-block copy path (two 128-bit loads issued back-to-back per thread).
  if (vec_end - vec_start == kVecsPerBlock && vec_end <= copy_vecs) {
    const uint4* __restrict__ in4 = reinterpret_cast<const uint4*>(args.input_list[tensor_id]);
    const size_t idx0 = vec_start + static_cast<size_t>(tid);
    const size_t idx1 = idx0 + kPaddingThreadsPerBlock;
    const uint4 v0 = in4[idx0];
    const uint4 v1 = in4[idx1];
    out4[idx0] = v0;
    out4[idx1] = v1;
    return;
  }

  const size_t copy_end = (vec_end < copy_vecs) ? vec_end : copy_vecs;
  if (vec_start < copy_end) {
    const uint4* __restrict__ in4 = reinterpret_cast<const uint4*>(args.input_list[tensor_id]);
    for (size_t i = vec_start + static_cast<size_t>(tid); i < copy_end;
         i += kPaddingThreadsPerBlock) {
      out4[i] = in4[i];
    }
  }

  if constexpr (!kUnpad) {
    const size_t zero_start = (vec_start > copy_vecs) ? vec_start : copy_vecs;
    const uint4 zero4 = make_uint4(0, 0, 0, 0);
    for (size_t i = zero_start + static_cast<size_t>(tid); i < vec_end;
         i += kPaddingThreadsPerBlock) {
      out4[i] = zero4;
    }
  }
}

__device__ __forceinline__ void copy_bytes_warp(unsigned char* __restrict__ dst,
                                                const unsigned char* __restrict__ src,
                                                size_t nbytes, int lane_id) {
  const uintptr_t dst_addr = reinterpret_cast<uintptr_t>(dst);
  const uintptr_t src_addr = reinterpret_cast<uintptr_t>(src);
  const uintptr_t common = dst_addr | src_addr;

  if ((common & 15) == 0) {
    const size_t n16 = nbytes >> 4;
    uint4* dst4 = reinterpret_cast<uint4*>(dst);
    const uint4* src4 = reinterpret_cast<const uint4*>(src);
    for (size_t i = static_cast<size_t>(lane_id); i < n16; i += THREADS_PER_WARP) {
      dst4[i] = src4[i];
    }
    const size_t tail = n16 << 4;
    if (tail + static_cast<size_t>(lane_id) < nbytes) {
      dst[tail + static_cast<size_t>(lane_id)] = src[tail + static_cast<size_t>(lane_id)];
    }
  } else if ((common & 7) == 0) {
    const size_t n8 = nbytes >> 3;
    uint2* dst2 = reinterpret_cast<uint2*>(dst);
    const uint2* src2 = reinterpret_cast<const uint2*>(src);
    for (size_t i = static_cast<size_t>(lane_id); i < n8; i += THREADS_PER_WARP) {
      dst2[i] = src2[i];
    }
    const size_t tail = n8 << 3;
    if (tail + static_cast<size_t>(lane_id) < nbytes) {
      dst[tail + static_cast<size_t>(lane_id)] = src[tail + static_cast<size_t>(lane_id)];
    }
  } else if ((common & 3) == 0) {
    const size_t n4 = nbytes >> 2;
    uint32_t* dst1 = reinterpret_cast<uint32_t*>(dst);
    const uint32_t* src1 = reinterpret_cast<const uint32_t*>(src);
    for (size_t i = static_cast<size_t>(lane_id); i < n4; i += THREADS_PER_WARP) {
      dst1[i] = src1[i];
    }
    const size_t tail = n4 << 2;
    if (tail + static_cast<size_t>(lane_id) < nbytes) {
      dst[tail + static_cast<size_t>(lane_id)] = src[tail + static_cast<size_t>(lane_id)];
    }
  } else if ((common & 1) == 0) {
    const size_t n2 = nbytes >> 1;
    uint16_t* dst_h = reinterpret_cast<uint16_t*>(dst);
    const uint16_t* src_h = reinterpret_cast<const uint16_t*>(src);
    for (size_t i = static_cast<size_t>(lane_id); i < n2; i += THREADS_PER_WARP) {
      dst_h[i] = src_h[i];
    }
    const size_t tail = n2 << 1;
    if (tail + static_cast<size_t>(lane_id) < nbytes) {
      dst[tail + static_cast<size_t>(lane_id)] = src[tail + static_cast<size_t>(lane_id)];
    }
  } else {
    for (size_t i = static_cast<size_t>(lane_id); i < nbytes; i += THREADS_PER_WARP) {
      dst[i] = src[i];
    }
  }
}

__device__ __forceinline__ void zero_bytes_warp(unsigned char* __restrict__ dst, size_t nbytes,
                                                int lane_id) {
  const uintptr_t dst_addr = reinterpret_cast<uintptr_t>(dst);
  const size_t head = (16 - (dst_addr & 15)) & 15;
  if (head > 0) {
    if (static_cast<size_t>(lane_id) < head && static_cast<size_t>(lane_id) < nbytes) {
      dst[lane_id] = 0;
    }
    if (nbytes <= head) return;
  }
  unsigned char* aligned_dst = dst + head;
  const size_t rem = nbytes - head;
  const size_t n16 = rem >> 4;
  uint4* dst4 = reinterpret_cast<uint4*>(aligned_dst);
  const uint4 zero4 = make_uint4(0, 0, 0, 0);
  for (size_t i = static_cast<size_t>(lane_id); i < n16; i += THREADS_PER_WARP) {
    dst4[i] = zero4;
  }
  const size_t tail_start = head + (n16 << 4);
  if (tail_start + static_cast<size_t>(lane_id) < nbytes) {
    dst[tail_start + static_cast<size_t>(lane_id)] = 0;
  }
}

// General per-row vectorized kernel handling arbitrary row byte lengths and
// arbitrary base pointer alignments.
template <bool kUnpad, typename Type>
__global__ void __launch_bounds__(kPaddingThreadsPerBlock)
    multi_padding_generic_kernel(MultiPaddingArgs args) {
  const int bid = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid / THREADS_PER_WARP;
  const int lane_id = tid % THREADS_PER_WARP;
  const int tensor_id = find_tensor_id(args, bid);

  const int local_bid = bid - args.block_range[tensor_id];
  const int num_rows = args.num_rows_list[tensor_id];
  const int target_rows = args.target_rows_list[tensor_id];
  const size_t row_bytes = static_cast<size_t>(args.row_length_list[tensor_id]) * sizeof(Type);

  const int copy_rows = kUnpad ? target_rows : ((num_rows < target_rows) ? num_rows : target_rows);
  const int chunk_bytes = args.chunk_bytes_list[tensor_id];
  const size_t chunk_sz = (chunk_bytes > 0) ? static_cast<size_t>(chunk_bytes) : row_bytes;
  const size_t chunks_per_row = (chunk_bytes > 0) ? ((row_bytes + chunk_sz - 1) / chunk_sz) : 1;
  const size_t total_work = static_cast<size_t>(target_rows) * chunks_per_row;

  const int global_warp = local_bid * kPaddingWarpsPerBlock + warp_id;
  const int total_warps =
      (args.block_range[tensor_id + 1] - args.block_range[tensor_id]) * kPaddingWarpsPerBlock;

  const unsigned char* in_base = reinterpret_cast<const unsigned char*>(args.input_list[tensor_id]);
  unsigned char* out_base = reinterpret_cast<unsigned char*>(args.output_list[tensor_id]);

  for (size_t idx = static_cast<size_t>(global_warp); idx < total_work;
       idx += static_cast<size_t>(total_warps)) {
    const size_t row = (chunks_per_row == 1) ? idx : (idx / chunks_per_row);
    const size_t byte_off = (chunks_per_row == 1) ? 0 : ((idx % chunks_per_row) * chunk_sz);
    const size_t len = (chunks_per_row == 1)
                           ? row_bytes
                           : ((byte_off + chunk_sz < row_bytes) ? chunk_sz : (row_bytes - byte_off));
    const size_t row_offset = row * row_bytes + byte_off;
    if (static_cast<int>(row) < copy_rows) {
      copy_bytes_warp(out_base + row_offset, in_base + row_offset, len, lane_id);
    } else if constexpr (!kUnpad) {
      zero_bytes_warp(out_base + row_offset, len, lane_id);
    }
  }
}

template <bool kUnpad>
void flush_padding_batch(MultiPaddingArgs& args, bool is_vec16, DType type, cudaStream_t stream) {
  if (args.num_tensors == 0) return;
  const int n_blocks = args.block_range[args.num_tensors];
  if (n_blocks > 0) {
    if (is_vec16) {
      TRANSFORMER_ENGINE_TYPE_SWITCH_ALL(
          type, Type,
          multi_padding_vec16_kernel<kUnpad, Type>
          <<<n_blocks, kPaddingThreadsPerBlock, 0, stream>>>(args););  // NOLINT(*)
    } else {
      TRANSFORMER_ENGINE_TYPE_SWITCH_ALL(
          type, Type,
          multi_padding_generic_kernel<kUnpad, Type>
          <<<n_blocks, kPaddingThreadsPerBlock, 0, stream>>>(args););  // NOLINT(*)
    }
    NVTE_CHECK_CUDA(cudaGetLastError());
  }
  args.num_tensors = 0;
  args.block_range[0] = 0;
}

template <bool kUnpad>
void launch_multi_padding(const std::vector<Tensor*>& input_list,
                          const std::vector<Tensor*>& output_list,
                          const std::vector<int>& target_rows_list, DType type,
                          cudaStream_t stream) {
  MultiPaddingArgs fast_args;
  MultiPaddingArgs generic_args;
  fast_args.num_tensors = 0;
  fast_args.block_range[0] = 0;
  generic_args.num_tensors = 0;
  generic_args.block_range[0] = 0;

  const size_t type_size = typeToSize(type);

  for (size_t tensor_id = 0; tensor_id < input_list.size(); ++tensor_id) {
    const void* in_ptr = input_list[tensor_id]->data.dptr;
    void* out_ptr = output_list[tensor_id]->data.dptr;
    const int num_rows = static_cast<int>(input_list[tensor_id]->data.shape[0]);
    const int target_rows = target_rows_list[tensor_id];
    const int row_length = static_cast<int>(input_list[tensor_id]->data.shape[1]);

    if (target_rows <= 0 || row_length <= 0) {
      continue;
    }

    const size_t row_bytes = static_cast<size_t>(row_length) * type_size;
    const bool is_vec16 = ((reinterpret_cast<uintptr_t>(in_ptr) & 15) == 0) &&
                          ((reinterpret_cast<uintptr_t>(out_ptr) & 15) == 0) &&
                          ((row_bytes & 15) == 0);

    MultiPaddingArgs& dst_args = is_vec16 ? fast_args : generic_args;
    if (dst_args.num_tensors == kMaxTensorsPerKernel) {
      flush_padding_batch<kUnpad>(dst_args, is_vec16, type, stream);
    }

    const int pos = dst_args.num_tensors;
    dst_args.input_list[pos] = const_cast<void*>(in_ptr);
    dst_args.output_list[pos] = out_ptr;
    dst_args.num_rows_list[pos] = num_rows;
    dst_args.target_rows_list[pos] = target_rows;
    dst_args.row_length_list[pos] = row_length;
    dst_args.chunk_bytes_list[pos] = 0;

    int num_blocks = 0;
    if (is_vec16) {
      const size_t total_vecs = static_cast<size_t>(target_rows) * (row_bytes >> 4);
      num_blocks = static_cast<int>((total_vecs + kVecsPerBlock - 1) / kVecsPerBlock);
    } else {
      constexpr size_t kMinRowChunkBytes = 512;  // 1 coalesced 16B warp pass (32 * 16B)
      constexpr size_t kTargetWideRowWarps =
          static_cast<size_t>(kPaddingWarpsPerBlock) * 64;  // 512 warps
      size_t chunk_bytes = row_bytes;
      if (target_rows < static_cast<int>(kTargetWideRowWarps) && row_bytes > kMinRowChunkBytes) {
        chunk_bytes = std::max(kMinRowChunkBytes, (row_bytes + kTargetWideRowWarps - 1) /
                                                      kTargetWideRowWarps);
        chunk_bytes = (chunk_bytes + 15) & ~size_t{15};
        dst_args.chunk_bytes_list[pos] = static_cast<int>(chunk_bytes);
      }
      const size_t chunks_per_row = (row_bytes + chunk_bytes - 1) / chunk_bytes;
      const size_t total_work = static_cast<size_t>(target_rows) * chunks_per_row;
      num_blocks =
          static_cast<int>((total_work + kPaddingWarpsPerBlock - 1) / kPaddingWarpsPerBlock);
    }
    dst_args.block_range[pos + 1] = dst_args.block_range[pos] + num_blocks;
    dst_args.num_tensors++;
  }

  flush_padding_batch<kUnpad>(fast_args, true, type, stream);
  flush_padding_batch<kUnpad>(generic_args, false, type, stream);
}

}  // namespace

void multi_padding(const std::vector<Tensor*> input_list, std::vector<Tensor*> output_list,
                   const std::vector<int> padded_num_rows_list, cudaStream_t stream) {
  // Check that number of tensors is valid
  NVTE_CHECK(output_list.size() == input_list.size(),
             "Number of input and output tensors must match");
  if (input_list.empty()) {
    return;
  }

  // Check that tensor properties are valid
  const DType type = input_list[0]->data.dtype;
  for (size_t tensor_id = 0; tensor_id < input_list.size(); ++tensor_id) {
    const auto& input = *input_list[tensor_id];
    const auto& output = *output_list[tensor_id];
    CheckInputTensor(input, "multi_padding_input_" + std::to_string(tensor_id));
    CheckInputTensor(output, "multi_padding_output_" + std::to_string(tensor_id));

    NVTE_CHECK(input.data.dtype == type, "Input tensor types do not match.");
    NVTE_CHECK(output.data.dtype == type, "Output tensor types do not match.");

    NVTE_CHECK(input.data.shape.size() == 2, "Input tensor must have 2 dimensions.");
    NVTE_CHECK(output.data.shape[0] == static_cast<size_t>(padded_num_rows_list[tensor_id]),
               "output tensor shape does not match padded input shape.");
  }

  launch_multi_padding<false>(input_list, output_list, padded_num_rows_list, type, stream);
}

void multi_unpadding(const std::vector<Tensor*> input_list, std::vector<Tensor*> output_list,
                     const std::vector<int> unpadded_num_rows_list, cudaStream_t stream) {
  // Check that number of tensors is valid
  NVTE_CHECK(output_list.size() == input_list.size(),
             "Number of input and output tensors must match");
  if (input_list.empty()) {
    return;
  }

  // Check that tensor properties are valid
  const DType type = input_list[0]->data.dtype;
  for (size_t tensor_id = 0; tensor_id < input_list.size(); ++tensor_id) {
    const auto& input = *input_list[tensor_id];
    const auto& output = *output_list[tensor_id];
    CheckInputTensor(input, "multi_unpadding_input_" + std::to_string(tensor_id));
    CheckInputTensor(output, "multi_unpadding_output_" + std::to_string(tensor_id));

    NVTE_CHECK(input.data.dtype == type, "Input tensor types do not match.");
    NVTE_CHECK(output.data.dtype == type, "Output tensor types do not match.");

    NVTE_CHECK(input.data.shape.size() == 2, "Input tensor must have 2 dimensions.");
    NVTE_CHECK(output.data.shape[0] == static_cast<size_t>(unpadded_num_rows_list[tensor_id]),
               "output tensor shape does not match padded input shape.");
  }

  launch_multi_padding<true>(input_list, output_list, unpadded_num_rows_list, type, stream);
}

}  // namespace transformer_engine

void nvte_multi_padding(size_t num_tensors, const NVTETensor* input_list, NVTETensor* output_list,
                        const int* padded_num_rows_list, cudaStream_t stream) {
  NVTE_API_CALL(nvte_multi_padding);
  using namespace transformer_engine;
  std::vector<Tensor*> input_list_, output_list_;
  std::vector<int> padded_num_rows_list_;
  for (size_t i = 0; i < num_tensors; ++i) {
    input_list_.push_back(convertNVTETensorCheck(input_list[i]));
    output_list_.push_back(convertNVTETensorCheck(output_list[i]));
    padded_num_rows_list_.push_back(padded_num_rows_list[i]);
  }
  multi_padding(input_list_, output_list_, padded_num_rows_list_, stream);
}

void nvte_multi_unpadding(size_t num_tensors, const NVTETensor* input_list, NVTETensor* output_list,
                          const int* unpadded_num_rows_list, cudaStream_t stream) {
  NVTE_API_CALL(nvte_multi_unpadding);
  using namespace transformer_engine;
  std::vector<Tensor*> input_list_, output_list_;
  std::vector<int> unpadded_num_rows_list_;
  for (size_t i = 0; i < num_tensors; ++i) {
    input_list_.push_back(convertNVTETensorCheck(input_list[i]));
    output_list_.push_back(convertNVTETensorCheck(output_list[i]));
    unpadded_num_rows_list_.push_back(unpadded_num_rows_list[i]);
  }
  multi_unpadding(input_list_, output_list_, unpadded_num_rows_list_, stream);
}
