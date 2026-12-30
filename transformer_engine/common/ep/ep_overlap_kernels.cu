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

// Block 0 only: the requant offsets scaled from the expert layout.
// TODO(phuonguyen): drop requant_offsets and scale the row ends in the GEMM instead.
__device__ void write_requant_offsets(const WorkspaceInit& init) {
  for (int64_t e = threadIdx.x; e <= init.num_experts; e += kThreads) {
    init.requant_offsets[e] = init.expert_offsets[e] * init.requant_cols;
  }
}

__global__ void init_workspace_kernel(WorkspaceInit init) {
  apply_fills(init);
  if (blockIdx.x == 0 && init.requant_offsets != nullptr) {
    write_requant_offsets(init);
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
