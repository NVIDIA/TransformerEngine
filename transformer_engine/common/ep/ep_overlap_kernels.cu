/*************************************************************************
 * Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * See LICENSE for license information.
 ************************************************************************/

#include <algorithm>

#include "../common.h"
#include "../util/logging.h"
#include "ep_overlap_kernels.h"

namespace transformer_engine {
namespace ep {

namespace {

constexpr int kThreads = 1024;

// The grid covers the largest fill, so each thread writes at most one word of every fill.
__device__ void apply_fills(const WorkspaceInit& init) {
  const int64_t index = static_cast<int64_t>(blockIdx.x) * kThreads + threadIdx.x;
#pragma unroll
  for (int f = 0; f < WorkspaceInit::kMaxFills; ++f) {
    if (f < init.num_fills) {
      const WorkspaceInit::Fill& fill = init.fills[f];
      if (index < fill.num_words) {
        fill.words[index] = fill.value;
      }
    }
  }
}

// Entry i of an int32 or int64 expert layout vector, widened to int64.
__device__ int64_t load_layout(const void* v, int64_t i, bool int64) {
  return int64 ? static_cast<const int64_t*>(v)[i] : static_cast<const int32_t*>(v)[i];
}

// Block 0 only: the total of the expert layout, then the requant offsets scaled from it.
__device__ void finish_expert_layout(const WorkspaceInit& init) {
  const int tid = threadIdx.x;
  const int64_t num_experts = init.num_experts;
  const bool int64 = init.offsets_dtype == DType::kInt64;
  // TODO(phuonguyen): drop padded_counts + requant_offsets once NCCL EP outputs the final
  // post-drop num total recv tokens, and read the row ends straight from NCCL EP.
  if (init.padded_counts != nullptr && tid == 0) {
    const int64_t total = load_layout(init.expert_offsets, num_experts - 1, int64) +
                          load_layout(init.padded_counts, num_experts - 1, int64);
    if (int64) {
      static_cast<int64_t*>(init.expert_offsets)[num_experts] = total;
    } else {
      static_cast<int32_t*>(init.expert_offsets)[num_experts] = static_cast<int32_t>(total);
    }
  }
  if (init.requant_offsets != nullptr) {
    __syncthreads();
    for (int64_t e = tid; e <= num_experts; e += kThreads) {
      init.requant_offsets[e] = load_layout(init.expert_offsets, e, int64) * init.requant_cols;
    }
  }
}

// A fill never covers a word the expert layout writes, so the two need no ordering.
__global__ void init_workspace_kernel(WorkspaceInit init) {
  apply_fills(init);
  if (blockIdx.x == 0 && init.expert_offsets != nullptr) {
    finish_expert_layout(init);
  }
}

__global__ void accumulate_recv_topk_weight_grads_kernel(const float* slots,
                                                         float* grad_topk_weights, int rows,
                                                         int n_slots) {
  const int row = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= rows) {
    return;
  }
  const float* row_slots = slots + static_cast<int64_t>(row) * n_slots;
  float sum = 0.0f;
  for (int i = 0; i < n_slots; ++i) {
    sum += row_slots[i];
  }
  grad_topk_weights[row] += sum;
}

}  // namespace

void WorkspaceInit::fill_words(void* words, int num_words, int32_t value) {
  if (num_words == 0) {
    return;
  }
  NVTE_CHECK(num_fills < kMaxFills, "too many workspace fills");
  fills[num_fills++] = {static_cast<int32_t*>(words), num_words, value};
}

void WorkspaceInit::fill_bytes(void* words, size_t num_bytes, int32_t value) {
  NVTE_CHECK(num_bytes % sizeof(int32_t) == 0, "a fill must cover whole 32-bit words");
  fill_words(words, static_cast<int>(num_bytes / sizeof(int32_t)), value);
}

// TODO(phuonguyen): drop this launch once the workspace persists across calls and the GEMM and
// NCCL EP kernels reset the words they use.
void init_workspace(const WorkspaceInit& init, cudaStream_t stream) {
  // One block per kThreads words of the largest fill.
  int most_words = 1;
  for (int f = 0; f < init.num_fills; ++f) {
    most_words = std::max(most_words, init.fills[f].num_words);
  }
  const int blocks = static_cast<int>((static_cast<int64_t>(most_words) + kThreads - 1) / kThreads);
  init_workspace_kernel<<<blocks, kThreads, 0, stream>>>(init);
  NVTE_CHECK_CUDA(cudaGetLastError());
}

// Adds the fixed-order sum of each row's per-ffn-column-cluster partial routing-weight gradients,
// so the result is bitwise reproducible. The nondeterministic mode adds atomically and skips this kernel.
void accumulate_recv_topk_weight_grads(const float* slots, float* grad_recv_topk_weights, int rows,
                                       int n_slots, cudaStream_t stream) {
  if (rows == 0) {
    return;
  }
  constexpr int kBlock = 256;
  accumulate_recv_topk_weight_grads_kernel<<<DIVUP(rows, kBlock), kBlock, 0, stream>>>(
      slots, grad_recv_topk_weights, rows, n_slots);
  NVTE_CHECK_CUDA(cudaGetLastError());
}

}  // namespace ep
}  // namespace transformer_engine
