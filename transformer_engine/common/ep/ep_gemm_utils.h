/*************************************************************************
 * Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * See LICENSE for license information.
 ************************************************************************/

#ifndef TRANSFORMER_ENGINE_COMMON_EP_EP_GEMM_UTILS_H_
#define TRANSFORMER_ENGINE_COMMON_EP_EP_GEMM_UTILS_H_

#include <transformer_engine/transformer_engine.h>

#include <cstddef>
#include <cstdint>

#include "../util/logging.h"
#include "ep_gemm_config.h"

namespace transformer_engine {
namespace ep {

// The operand scaling of a MoE overlap op: BF16 (the delayed default) or MXFP8; any other mode is
// unsupported for now.
inline NVTEScalingMode ep_overlap_scaling_mode(NVTETensor t) {
  const NVTEScalingMode mode = nvte_tensor_scaling_mode(t);
  NVTE_CHECK(mode == NVTE_DELAYED_TENSOR_SCALING || mode == NVTE_MXFP8_1D_SCALING,
             "the MoE overlap ops support BF16 or MXFP8 operands only, got scaling mode ",
             static_cast<int>(mode));
  return mode;
}

// Shapes the MXFP8 GEMMs take: compact scale rows of whole 16-byte TMA boxes, SwiGLU tiles and
// expert slabs of whole 128-row scale tiles.
inline void check_ep_mxfp8_dims(size_t hidden, size_t ffn, size_t alignment) {
  NVTE_CHECK(hidden % kMxfp8HiddenMultiple == 0 && ffn % kMxfp8FfnMultiple == 0,
             "MXFP8 needs hidden_dim (", hidden, ") a multiple of ", kMxfp8HiddenMultiple,
             " and ffn_dim (", ffn, ") a multiple of ", kMxfp8FfnMultiple);
  NVTE_CHECK(alignment >= kMxfp8MinAlignment, "MXFP8 needs dispatch_output_per_expert_alignment ",
             kMxfp8MinAlignment, " or ", kRowsPerTile);
}

// The expert layout the GEMMs read: [num_experts + 1] int32 or int64, expert 0's start (0), then
// the row ends from expert_token_offsets[1:], which must start 16-byte aligned. Returns whether
// it is int64. counts, when given, must share its dtype.
inline bool check_ep_expert_token_offsets(const NVTETensor expert_token_offsets, size_t num_experts,
                                          const NVTETensor counts = nullptr) {
  NVTE_CHECK(expert_token_offsets != nullptr, "expert_token_offsets must not be null");
  const NVTEDType dtype = nvte_tensor_type(expert_token_offsets);
  NVTE_CHECK(nvte_tensor_numel(expert_token_offsets) == num_experts + 1 &&
                 (dtype == kNVTEInt32 || dtype == kNVTEInt64),
             "expert_token_offsets must be an int32 or int64 tensor of num_experts + 1 elements");
  const size_t elem = dtype == kNVTEInt64 ? sizeof(int64_t) : sizeof(int32_t);
  const auto *row_ends =
      static_cast<const uint8_t *>(nvte_tensor_data(expert_token_offsets)) + elem;
  NVTE_CHECK(reinterpret_cast<uintptr_t>(row_ends) % 16 == 0,
             "expert_token_offsets[1:] (the per-expert row ends) must start 16-byte aligned");
  if (counts != nullptr) {
    NVTE_CHECK(nvte_tensor_shape(counts).ndim == 1 && nvte_tensor_numel(counts) == num_experts,
               "recv_tokens_per_expert must be a 1-D tensor of num_experts elements");
    NVTE_CHECK(nvte_tensor_type(counts) == dtype,
               "recv_tokens_per_expert and expert_token_offsets must share a dtype, int32 or "
               "int64");
  }
  return dtype == kNVTEInt64;
}

}  // namespace ep
}  // namespace transformer_engine

#endif  // TRANSFORMER_ENGINE_COMMON_EP_EP_GEMM_UTILS_H_
