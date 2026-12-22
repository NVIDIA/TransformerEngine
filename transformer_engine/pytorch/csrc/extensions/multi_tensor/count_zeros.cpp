/*************************************************************************
 * Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * See LICENSE for license information.
 ************************************************************************/

#include "../../extensions.h"

namespace transformer_engine::pytorch {

at::Tensor multi_tensor_count_zeros_cuda(int chunk_size, at::Tensor noop_flag,
                                         std::vector<std::vector<at::Tensor>> tensor_lists) {
  NVTE_CHECK(tensor_lists.size() == 1, "multi_tensor_count_zeros expects a single tensor list");
  auto long_options = noop_flag.options().dtype(at::kLong);
  if (tensor_lists[0].empty()) {
    return at::zeros({1}, long_options);
  }
  long_options = tensor_lists[0][0].options().dtype(at::kLong);
  const auto expected_dtype = tensor_lists[0][0].scalar_type();
  for (const auto &t : tensor_lists[0]) {
    NVTE_CHECK(t.is_cuda(), "multi_tensor_count_zeros expects CUDA tensors");
    NVTE_CHECK(t.is_contiguous(), "multi_tensor_count_zeros expects contiguous tensors");
    NVTE_CHECK(t.scalar_type() == expected_dtype,
               "multi_tensor_count_zeros expects all tensors to share the same dtype");
  }

  constexpr int kCountZerosOutputSize = 2048;
  auto output = at::zeros({kCountZerosOutputSize}, long_options);
  auto ret = at::empty({1}, long_options);

  auto noop_flag_cu = makeTransformerEngineTensor(noop_flag);
  auto [_, __, tensor_lists_ptr, num_lists, num_tensors] =
      makeTransformerEngineTensorList(tensor_lists);
  auto output_cu = makeTransformerEngineTensor(output);
  auto ret_cu = makeTransformerEngineTensor(ret);

  nvte_multi_tensor_count_zeros_cuda(chunk_size, noop_flag_cu.data(), tensor_lists_ptr.data(),
                                     num_lists, num_tensors, output_cu.data(), ret_cu.data(),
                                     at::cuda::getCurrentCUDAStream());

  return ret;
}

}  // namespace transformer_engine::pytorch
