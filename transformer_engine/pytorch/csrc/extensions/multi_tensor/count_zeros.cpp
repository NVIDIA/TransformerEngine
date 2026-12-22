/*************************************************************************
 * Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * See LICENSE for license information.
 ************************************************************************/

#include <c10/cuda/CUDAGuard.h>

#include "../../extensions.h"

namespace transformer_engine::pytorch {

at::Tensor multi_tensor_count_zeros_cuda(int chunk_size, at::Tensor noop_flag,
                                         std::vector<std::vector<at::Tensor>> tensor_lists) {
  NVTE_CHECK(tensor_lists.size() == 1, "multi_tensor_count_zeros expects a single tensor list");
  NVTE_CHECK(noop_flag.is_cuda(), "multi_tensor_count_zeros expects CUDA noop_flag");
  if (tensor_lists[0].empty()) {
    at::cuda::CUDAGuard device_guard(noop_flag.device());
    return at::zeros({1}, noop_flag.options().dtype(at::kLong));
  }
  const auto target_device = tensor_lists[0][0].device();
  NVTE_CHECK(tensor_lists[0][0].is_cuda(), "multi_tensor_count_zeros expects CUDA tensors");
  NVTE_CHECK(noop_flag.device() == target_device,
             "multi_tensor_count_zeros expects noop_flag on the same device as input tensors");
  const auto expected_dtype = tensor_lists[0][0].scalar_type();
  for (const auto &t : tensor_lists[0]) {
    NVTE_CHECK(t.is_cuda(), "multi_tensor_count_zeros expects CUDA tensors");
    NVTE_CHECK(t.device() == target_device,
               "multi_tensor_count_zeros expects all tensors to share the same device");
    NVTE_CHECK(t.is_contiguous(), "multi_tensor_count_zeros expects contiguous tensors");
    NVTE_CHECK(t.scalar_type() == expected_dtype,
               "multi_tensor_count_zeros expects all tensors to share the same dtype");
  }

  at::cuda::CUDAGuard device_guard(target_device);
  auto long_options = tensor_lists[0][0].options().dtype(at::kLong);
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
