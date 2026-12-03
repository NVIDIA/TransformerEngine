/*************************************************************************
 * Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * See LICENSE for license information.
 ************************************************************************/

#ifndef TRANSFORMER_ENGINE_COMMON_EP_EP_OVERLAP_WORKSPACE_H_
#define TRANSFORMER_ENGINE_COMMON_EP_EP_OVERLAP_WORKSPACE_H_

#include <cuda_runtime.h>
#include <stddef.h>
#include <stdint.h>

namespace transformer_engine {
namespace ep {

// Bit patterns of the words a reset fills with: int32 0 and -1, float 0.0f and 1.0f.
constexpr int32_t kFillZero = 0;
constexpr int32_t kFillMinusOne = -1;
constexpr int32_t kFillOne = 0x3F800000;

// The words one launch writes before a call: constant fills and, optionally, the final post-drop
// num total recv tokens of an expert layout and the requant element offsets read from it.
struct WorkspaceReset {
  static constexpr int kMaxFills = 8;
  struct Fill {
    int32_t* words;
    int count;
    int32_t value;
    bool iota;  // word i is set to i instead of value
  };
  Fill fills[kMaxFills];
  int num_fills = 0;
  // Expert layout [num_experts + 1] int64: expert 0's start (0), then the row ends.
  int64_t* layout = nullptr;
  int num_experts = 0;
  // Optional [num_experts] int64 padded counts. The reset writes the final
  // post-drop num total recv tokens, layout[num_experts] = layout[num_experts - 1] +
  // counts[num_experts - 1].
  const int64_t* counts = nullptr;
  // Optional [num_experts + 1] int64 element offsets of the requant grouped tensor: layout * cols.
  int64_t* offsets = nullptr;
  int64_t offsets_cols = 0;

  // Fill count words from words with value (a kFill* pattern); a zero count adds nothing.
  void fill(void* words, int count, int32_t value);
  // Fill count words with 0, 1, ... count - 1: the flags of chunks that are all ready.
  void fill_iota(void* words, int count);
};

// One launch performing every fill and the layout writes of reset.
void reset_workspace(const WorkspaceReset& reset, cudaStream_t stream);

// dprob[row] = the sum of slots[row, 0 .. n_slots) in ascending order, for rows rows: the fixed
// order reduction of a deterministic routing-weight gradient.
void reduce_dprob_slots(const float* slots, float* dprob, int rows, int n_slots,
                        cudaStream_t stream);

}  // namespace ep
}  // namespace transformer_engine

#endif  // TRANSFORMER_ENGINE_COMMON_EP_EP_OVERLAP_WORKSPACE_H_
