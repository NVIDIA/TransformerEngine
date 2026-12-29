/*************************************************************************
 * Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * See LICENSE for license information.
 ************************************************************************/

#ifndef TRANSFORMER_ENGINE_PYTORCH_CSRC_TORCH_TENSOR_H_
#define TRANSFORMER_ENGINE_PYTORCH_CSRC_TORCH_TENSOR_H_

#include <transformer_engine/transformer_engine.h>

#include <iterator>

#include "common/util/logging.h"
#include "torch_stable.h"

namespace transformer_engine::pytorch {

inline DType GetTransformerEngineDType(torch_stable::ScalarType t) {
  using torch_stable::ScalarType;
  switch (t) {
    case ScalarType::Float8_e4m3fn:
      return DType::kFloat8E4M3;
    case ScalarType::Float8_e5m2:
      return DType::kFloat8E5M2;
    case ScalarType::Half:
      return DType::kFloat16;
    case ScalarType::Float:
      return DType::kFloat32;
    case ScalarType::BFloat16:
      return DType::kBFloat16;
    case ScalarType::Bool:
    case ScalarType::Byte:
      return DType::kByte;
    case ScalarType::Short:
      return DType::kInt16;
    case ScalarType::Int:
      return DType::kInt32;
    case ScalarType::Long:
      return DType::kInt64;
    default:
      NVTE_ERROR("Invalid type (", static_cast<int>(t), ").");
  }
}

template <typename Shape>
NVTEShape convertTorchShape(const Shape &shape) {
  NVTEShape result{};
  result.ndim = shape.size();
  NVTE_CHECK(result.ndim <= std::size(result.data), "Torch tensor has too many dimensions. ",
             "Max supported: ", std::size(result.data), " and got ", result.ndim, ".");
  for (size_t i = 0; i < result.ndim; ++i) {
    result.data[i] = static_cast<size_t>(shape[i]);
  }
  return result;
}

template <typename Tensor>
TensorWrapper makeTransformerEngineTensor(const Tensor &tensor) {
  const auto dtype = GetTransformerEngineDType(tensor.scalar_type());
  return TensorWrapper(tensor.data_ptr(), convertTorchShape(tensor.sizes()), dtype);
}

}  // namespace transformer_engine::pytorch

#endif  // TRANSFORMER_ENGINE_PYTORCH_CSRC_TORCH_TENSOR_H_
