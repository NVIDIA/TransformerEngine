/*************************************************************************
 * Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * See LICENSE for license information.
 ************************************************************************/

#ifndef TRANSFORMER_ENGINE_COMMON_EP_EP_GEMM_OPERANDS_H_
#define TRANSFORMER_ENGINE_COMMON_EP_EP_GEMM_OPERANDS_H_

#include <transformer_engine/transformer_engine.h>

#include <cstddef>
#include <cstdint>

#include "../common.h"
#include "../tvm_ffi_bridge.h"
#include "../util/cuda_runtime.h"
#include "../util/logging.h"
#include "ep_gemm_config.h"

namespace transformer_engine {
namespace ep {

// The tensor behind a handle, which must be valid.
inline const Tensor &get_tensor(NVTETensor t, const char *name) {
  const Tensor *tensor = convertNVTETensor(t);
  NVTE_CHECK(tensor != nullptr, name, " must be a valid tensor");
  return *tensor;
}

using tvm_ffi_bridge::DLTensorWrapper;

// Operands live on the current device.
inline DLTensorWrapper wrap_data(const NVTEBasicTensor &data, bool flatten_2d) {
  return DLTensorWrapper(data, flatten_2d, cuda::current_device());
}

inline DLTensorWrapper wrap_rowwise(const Tensor &t, bool flatten_2d) {
  return wrap_data(NVTEBasicTensor{t.data.dptr, static_cast<NVTEDType>(t.dtype()), t.shape()},
                   flatten_2d);
}

inline DLTensorWrapper wrap_raw(void *ptr, NVTEDType dtype, size_t count) {
  NVTEShape shape{};
  shape.ndim = 1;
  shape.data[0] = count;
  return wrap_data(NVTEBasicTensor{ptr, dtype, shape}, false);
}

// Columnwise data of an MXFP8 operand.
inline DLTensorWrapper wrap_mxfp8_columnwise(const Tensor &t, bool flatten_2d) {
  NVTE_CHECK(t.columnwise_data.dptr != nullptr, "MXFP8 operand without columnwise data");
  return wrap_data(t.columnwise_data, flatten_2d);
}

// E8M0 scales of a [rows, cols] MXFP8 operand, rowwise or columnwise.
inline DLTensorWrapper wrap_mxfp8_scales(const Tensor &t, bool columnwise, size_t rows,
                                         size_t cols) {
  const SimpleTensor &scales = columnwise ? t.columnwise_scale_inv : t.scale_inv;
  const size_t count = scales.numel();
  NVTE_CHECK(scales.dptr != nullptr && count == rows * cols / MXFP8_SCALE_DIM, "expected ",
             rows * cols / MXFP8_SCALE_DIM, columnwise ? " columnwise" : " rowwise",
             " MXFP8 scales, got ", count);
  return wrap_raw(scales.dptr, kNVTEFloat8E8M0, count);
}

// An MXFP8 operand: E4M3 data with compact or GEMM-swizzled scales.
inline void check_mxfp8(const Tensor &t, bool swizzled, const char *name) {
  NVTE_CHECK(is_mxfp8_scaling(t.scaling_mode) && t.dtype() == DType::kFloat8E4M3, name,
             " must be MXFP8 E4M3");
  NVTE_CHECK(t.with_gemm_swizzled_scales == swizzled, name,
             swizzled ? " needs GEMM-swizzled scales" : " needs compact scales");
}

// A caller-owned 1-D tensor of numel elements of the given dtype.
inline void check_vector(const Tensor &t, size_t numel, DType dtype, const char *name) {
  NVTE_CHECK(t.shape().size() == 1 && t.numel() == numel && t.dtype() == dtype, name,
             " must be a 1-D ", to_string(dtype), " tensor of ", numel, " elements");
}

// The operand scaling of a MoE overlap op: BF16 (the delayed default) or MXFP8; any other mode is
// unsupported for now.
inline NVTEScalingMode overlap_scaling_mode(const Tensor &t) {
  const NVTEScalingMode mode = t.scaling_mode;
  NVTE_CHECK(mode == NVTE_DELAYED_TENSOR_SCALING || mode == NVTE_MXFP8_1D_SCALING,
             "the MoE overlap ops support BF16 or MXFP8 operands only, got scaling mode ",
             static_cast<int>(mode));
  return mode;
}

// Shapes the MXFP8 GEMMs take: compact scale rows of whole 16-byte TMA boxes and SwiGLU tiles.
inline void check_mxfp8_dims(size_t hidden, size_t ffn) {
  NVTE_CHECK(hidden % kMxfp8HiddenMultiple == 0 && ffn % kMxfp8FfnMultiple == 0,
             "MXFP8 needs hidden_dim (", hidden, ") a multiple of ", kMxfp8HiddenMultiple,
             " and ffn_dim (", ffn, ") a multiple of ", kMxfp8FfnMultiple);
}

// Whether an expert layout tensor (expert_token_offsets, recv_tokens_per_expert,
// total_recv_tokens) is int64 rather than int32; any other dtype is rejected.
inline bool is_int64_layout(const Tensor &t, const char *name) {
  const DType dtype = t.dtype();
  NVTE_CHECK(dtype == DType::kInt32 || dtype == DType::kInt64, name,
             " must be int32 or int64, got ", to_string(dtype));
  return dtype == DType::kInt64;
}

// Byte alignment the GEMMs assume for the per-expert row ends: 16 for int64 (as the GEMMs have
// always read them), the element size for int32, so that any int32 buffer of num_experts + 1
// offsets works.
inline size_t row_ends_alignment(bool int64) { return int64 ? 16 : sizeof(int32_t); }

// The expert layout the GEMMs read: [num_experts + 1] int32 or int64 expert token offsets (rows):
// expert 0's start (0), then each expert's padded row end. int64 row ends
// (expert_token_offsets[1:]) must start 16-byte aligned. Returns whether it is int64.
inline bool check_expert_token_offsets(const Tensor &expert_token_offsets, size_t num_experts) {
  const bool int64 = is_int64_layout(expert_token_offsets, "expert_token_offsets");
  check_vector(expert_token_offsets, num_experts + 1, expert_token_offsets.dtype(),
               "expert_token_offsets");
  const size_t elem = int64 ? sizeof(int64_t) : sizeof(int32_t);
  const auto *row_ends = static_cast<const uint8_t *>(expert_token_offsets.data.dptr) + elem;
  NVTE_CHECK(reinterpret_cast<uintptr_t>(row_ends) % row_ends_alignment(int64) == 0,
             "expert_token_offsets[1:] (the per-expert row ends) must start ",
             row_ends_alignment(int64), "-byte aligned");
  return int64;
}

}  // namespace ep
}  // namespace transformer_engine

#endif  // TRANSFORMER_ENGINE_COMMON_EP_EP_GEMM_OPERANDS_H_
