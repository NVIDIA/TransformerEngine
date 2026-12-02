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
        reset.fills[f].words[i] = reset.fills[f].value;
      }
    }
  }
  if (blockIdx.x != 0 || reset.layout == nullptr) {
    return;
  }
  const int64_t num_experts = reset.num_experts;
  const auto load = [&](const void* p, int64_t i) -> int64_t {
    return reset.layout_int64 ? static_cast<const int64_t*>(p)[i]
                              : static_cast<const int32_t*>(p)[i];
  };
  // TODO(phuonguyen): drop offsets + counts once NCCL EP outputs the final post-drop num total
  // recv tokens, and read the row ends straight from NCCL EP.
  if (reset.counts != nullptr && tid == 0) {
    const int64_t end = load(reset.layout, num_experts - 1) + load(reset.counts, num_experts - 1);
    if (reset.layout_int64) {
      static_cast<int64_t*>(reset.layout)[num_experts] = end;
    } else {
      static_cast<int32_t*>(reset.layout)[num_experts] = static_cast<int32_t>(end);
    }
  }
  if (reset.offsets != nullptr) {
    __syncthreads();
    for (int64_t e = tid; e <= num_experts; e += kThreads) {
      reset.offsets[e] = load(reset.layout, e) * reset.offsets_cols;
    }
  }
}

}  // namespace

void WorkspaceReset::fill(void* words, int count, int32_t value) {
  if (count == 0) {
    return;
  }
  NVTE_CHECK(num_fills < kMaxFills, "too many workspace fills");
  fills[num_fills++] = {static_cast<int32_t*>(words), count, value};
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

}  // namespace ep
}  // namespace transformer_engine
