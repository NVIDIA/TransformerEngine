/*************************************************************************
 * Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * See LICENSE for license information.
 ************************************************************************/

#include "../../extensions.h"

namespace transformer_engine::pytorch {

void multi_tensor_compute_scale_and_scale_inv_cuda(int chunk_size, at::Tensor noop_flag,
                                                   py::handle tensor_lists, float max_fp8,
                                                   bool force_pow_2_scales, float epsilon) {
  auto noop_flag_cu = makeTransformerEngineTensor(noop_flag);
  auto tl = makeTransformerEngineTensorList(tensor_lists);

  nvte_multi_tensor_compute_scale_and_scale_inv_cuda(
      chunk_size, noop_flag_cu.data(), tl.list_ptrs.data(), tl.num_lists, tl.num_tensors, max_fp8,
      force_pow_2_scales, epsilon, at::cuda::getCurrentCUDAStream());
}

void multi_tensor_compute_scale_inv_e8m0_cuda(int chunk_size, const py::object &dummy,
                                              py::handle tensor_lists) {
  NVTE_CHECK(dummy.is_none(), "No-op flag is not supported.");
  auto tl = makeTransformerEngineTensorList(tensor_lists);

  nvte_multi_tensor_compute_scale_inv_e8m0_cuda(chunk_size, tl.list_ptrs.data(), tl.num_lists,
                                                tl.num_tensors, at::cuda::getCurrentCUDAStream());
}

}  // namespace transformer_engine::pytorch
