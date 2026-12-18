/*************************************************************************
 * Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * See LICENSE for license information.
 ************************************************************************/

#include "../../extensions.h"

namespace transformer_engine::pytorch {

void multi_tensor_sgd_cuda(int chunk_size, at::Tensor noop_flag, py::handle tensor_lists, float wd,
                           float momentum, float dampening, float lr, bool nesterov, bool first_run,
                           bool wd_after_momentum, float scale) {
  auto noop_flag_cu = makeTransformerEngineTensor(noop_flag);
  auto tl = makeTransformerEngineTensorList(tensor_lists);

  nvte_multi_tensor_sgd_cuda(chunk_size, noop_flag_cu.data(), tl.list_ptrs.data(), tl.num_lists,
                             tl.num_tensors, wd, momentum, dampening, lr, nesterov, first_run,
                             wd_after_momentum, scale, at::cuda::getCurrentCUDAStream());
}

}  // namespace transformer_engine::pytorch
