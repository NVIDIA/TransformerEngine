/*************************************************************************
 * Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * See LICENSE for license information.
 ************************************************************************/

#include <algorithm>

#include "../util/logging.h"
#include "ep_overlap_workspace.h"

namespace transformer_engine {
namespace ep {

namespace {

constexpr int kThreads = 1024;

__global__ void reset_workspace_kernel(WorkspaceReset reset) {
  const int tid = threadIdx.x;
  const int index = blockIdx.x * kThreads + tid;
  const int stride = gridDim.x * kThreads;
#pragma unroll
  for (int f = 0; f < WorkspaceReset::kMaxFills; ++f) {
    if (f < reset.num_fills) {
      for (int i = index; i < reset.fills[f].count; i += stride) {
        reset.fills[f].words[i] = reset.fills[f].iota ? i : reset.fills[f].value;
      }
    }
  }
  if (blockIdx.x != 0 || reset.layout == nullptr) {
    return;
  }
  const int64_t num_experts = reset.num_experts;
  // TODO(phuonguyen): drop offsets + counts once NCCL EP outputs the final post-drop num total
  // recv tokens, and read the row ends straight from NCCL EP.
  if (reset.counts != nullptr && tid == 0) {
    reset.layout[num_experts] = reset.layout[num_experts - 1] + reset.counts[num_experts - 1];
  }
  if (reset.offsets != nullptr) {
    __syncthreads();
    for (int64_t e = tid; e <= num_experts; e += kThreads) {
      reset.offsets[e] = reset.layout[e] * reset.offsets_cols;
    }
  }
}

__global__ void reduce_dprob_slots_kernel(const float* slots, float* dprob, int rows, int n_slots) {
  const int row = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= rows) {
    return;
  }
  const float* row_slots = slots + static_cast<int64_t>(row) * n_slots;
  float sum = 0.0f;
  for (int i = 0; i < n_slots; ++i) {
    sum += row_slots[i];
  }
  dprob[row] = sum;
}

}  // namespace

void WorkspaceReset::fill(void* words, int count, int32_t value) {
  if (count == 0) {
    return;
  }
  NVTE_CHECK(num_fills < kMaxFills, "too many workspace fills");
  fills[num_fills++] = {static_cast<int32_t*>(words), count, value, false};
}

void WorkspaceReset::fill_iota(void* words, int count) {
  if (count == 0) {
    return;
  }
  NVTE_CHECK(num_fills < kMaxFills, "too many workspace fills");
  fills[num_fills++] = {static_cast<int32_t*>(words), count, 0, true};
}

void reset_workspace(const WorkspaceReset& reset, cudaStream_t stream) {
  // One block per kThreads words of the largest fill.
  int most_words = 1;
  for (int f = 0; f < reset.num_fills; ++f) {
    most_words = std::max(most_words, reset.fills[f].count);
  }
  const int blocks = (most_words + kThreads - 1) / kThreads;
  reset_workspace_kernel<<<blocks, kThreads, 0, stream>>>(reset);
  NVTE_CHECK_CUDA(cudaGetLastError());
}

// Fixed-order sum of each row's per-ffn-column-cluster partial routing-weight gradients, so the
// result is bitwise reproducible. The nondeterministic mode adds atomically and skips this kernel.
void reduce_dprob_slots(const float* slots, float* dprob, int rows, int n_slots,
                        cudaStream_t stream) {
  if (rows == 0) {
    return;
  }
  constexpr int kBlock = 256;
  reduce_dprob_slots_kernel<<<(rows + kBlock - 1) / kBlock, kBlock, 0, stream>>>(slots, dprob, rows,
                                                                                 n_slots);
  NVTE_CHECK_CUDA(cudaGetLastError());
}

}  // namespace ep
}  // namespace transformer_engine
