/*************************************************************************
 * Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * See LICENSE for license information.
 ************************************************************************/

#ifndef TRANSFORMER_ENGINE_COMMON_EP_EP_OVERLAP_KERNELS_H_
#define TRANSFORMER_ENGINE_COMMON_EP_EP_OVERLAP_KERNELS_H_

#include <cuda_runtime.h>
#include <stddef.h>
#include <stdint.h>

namespace transformer_engine {
namespace ep {

// Bit patterns of the 32-bit words a fill writes: int32 0 and -1, float 1.0f.
constexpr int32_t kFillZero = 0;
constexpr int32_t kFillMinusOne = -1;
constexpr int32_t kFillOne = 0x3F800000;

// The writes of one launch before a GEMM call: fills of 32-bit words (flags, counters and other
// words the kernels read) and, optionally, the final expert layout and the requant offsets.
struct WorkspaceInit {
  static constexpr int kMaxFills = 8;
  struct Fill {
    int32_t* words;
    int num_words;
    int32_t value;
    bool iota;  // word i is set to i instead of value
  };
  Fill fills[kMaxFills];
  int num_fills = 0;

  // The caller's expert_token_offsets [num_experts + 1] int64: expert 0's start (0), then the row
  // ends. Set to finish the layout and the requant offsets below.
  int64_t* expert_offsets = nullptr;
  int num_experts = 0;
  // Optional [num_experts] int64 padded counts. The launch writes the final post-drop num total
  // recv tokens, expert_offsets[num_experts] = expert_offsets[num_experts - 1] +
  // padded_counts[num_experts - 1].
  const int64_t* padded_counts = nullptr;
  // Optional [num_experts + 1] int64 element offsets of the requant grouped tensor:
  // expert_offsets * requant_cols.
  int64_t* requant_offsets = nullptr;
  int64_t requant_cols = 0;

  // Fill num_words words with value (a kFill* pattern); an empty fill adds nothing.
  void fill_words(void* words, int num_words, int32_t value);
  // Fill the num_bytes bytes (a multiple of 4) from words, as fill_words.
  void fill_bytes(void* words, size_t num_bytes, int32_t value);
  // Fill num_words words with 0, 1, ... num_words - 1: the flags of chunks that are all ready.
  void fill_iota(void* words, int num_words);
};

// One launch performing every fill and the expert layout writes of init.
void init_workspace(const WorkspaceInit& init, cudaStream_t stream);

// grad_recv_topk_weights[row] += the sum of slots[row, 0 .. n_slots) in ascending order, for rows
// rows: the fixed order reduction of a deterministic routing-weight gradient.
void accumulate_recv_topk_weight_grads(const float* slots, float* grad_recv_topk_weights, int rows,
                                       int n_slots, cudaStream_t stream);

}  // namespace ep
}  // namespace transformer_engine

#endif  // TRANSFORMER_ENGINE_COMMON_EP_EP_OVERLAP_KERNELS_H_
