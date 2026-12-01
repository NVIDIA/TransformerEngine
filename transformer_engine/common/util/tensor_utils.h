/*************************************************************************
 * Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * See LICENSE for license information.
 ************************************************************************/

#ifndef TRANSFORMER_ENGINE_COMMON_UTIL_TENSOR_UTILS_H_
#define TRANSFORMER_ENGINE_COMMON_UTIL_TENSOR_UTILS_H_

#include <transformer_engine/transformer_engine.h>

#include <cstddef>
#include <cstdint>

#include "../common.h"
#include "../tvm_ffi_bridge.h"
#include "cuda_runtime.h"
#include "logging.h"

namespace transformer_engine {

using tvm_ffi_bridge::DLTensorWrapper;

// Operands live on the current device.
inline DLTensorWrapper wrap_data(const NVTEBasicTensor &data, bool flatten_2d) {
  return DLTensorWrapper(data, flatten_2d, cuda::current_device());
}

inline DLTensorWrapper wrap_rowwise(NVTETensor t, bool flatten_2d) {
  return wrap_data(NVTEBasicTensor{nvte_tensor_data(t), nvte_tensor_type(t), nvte_tensor_shape(t)},
                   flatten_2d);
}

inline DLTensorWrapper wrap_raw(void *ptr, NVTEDType dtype, size_t count) {
  NVTEShape shape{};
  shape.ndim = 1;
  shape.data[0] = count;
  return wrap_data(NVTEBasicTensor{ptr, dtype, shape}, false);
}

// Columnwise data of an MXFP8 operand.
inline DLTensorWrapper wrap_columnwise(NVTETensor t, bool flatten_2d) {
  const NVTEBasicTensor data = nvte_get_tensor_param(t, kNVTEColumnwiseData);
  NVTE_CHECK(data.data_ptr != nullptr, "MXFP8 operand without columnwise data");
  return wrap_data(data, flatten_2d);
}

// E8M0 scales of a [rows, cols] MXFP8 operand, rowwise or columnwise.
inline DLTensorWrapper wrap_scales(NVTETensor t, bool columnwise, size_t rows, size_t cols) {
  const NVTEBasicTensor scales =
      nvte_get_tensor_param(t, columnwise ? kNVTEColumnwiseScaleInv : kNVTERowwiseScaleInv);
  size_t count = 1;
  for (size_t i = 0; i < scales.shape.ndim; ++i) {
    count *= scales.shape.data[i];
  }
  NVTE_CHECK(scales.data_ptr != nullptr && count == rows * cols / 32, "expected ", rows * cols / 32,
             columnwise ? " columnwise" : " rowwise", " MXFP8 scales, got ", count);
  return wrap_raw(scales.data_ptr, kNVTEFloat8E8M0, count);
}

inline bool is_mxfp8(NVTETensor t) { return is_mxfp8_scaling(nvte_tensor_scaling_mode(t)); }

// An MXFP8 operand: E4M3 data with compact or GEMM-swizzled scales.
inline void check_mxfp8(NVTETensor t, bool swizzled, const char *name) {
  NVTE_CHECK(t != nullptr && is_mxfp8(t) && nvte_tensor_type(t) == kNVTEFloat8E4M3, name,
             " must be MXFP8 E4M3");
  uint8_t with_swizzled = 0;
  nvte_get_tensor_param_v2(t, kNVTEWithGEMMSwizzledScales, &with_swizzled, sizeof(with_swizzled),
                           nullptr);
  NVTE_CHECK((with_swizzled != 0) == swizzled, name,
             swizzled ? " needs GEMM-swizzled scales" : " needs compact scales");
}

// A caller-owned 1-D tensor of numel elements of the given dtype.
inline void check_vector(NVTETensor t, size_t numel, NVTEDType dtype, const char *name) {
  NVTE_CHECK(t != nullptr, name, " must not be null");
  NVTE_CHECK(nvte_tensor_shape(t).ndim == 1 && nvte_tensor_numel(t) == numel &&
                 nvte_tensor_type(t) == dtype,
             name, " must be a 1-D ", to_string(static_cast<DType>(dtype)), " tensor of ", numel,
             " elements");
}

}  // namespace transformer_engine

#endif  // TRANSFORMER_ENGINE_COMMON_UTIL_TENSOR_UTILS_H_
