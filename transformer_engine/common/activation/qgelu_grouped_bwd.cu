/*************************************************************************
 * Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * See LICENSE for license information.
 ************************************************************************/

#include "../util/math.h"
#include "./activation_template.h"

void nvte_group_dqgelu(const NVTEGroupedTensor grad, const NVTEGroupedTensor input,
                       NVTEGroupedTensor output, NVTETensor workspace, cudaStream_t stream) {
  NVTE_API_CALL(nvte_group_dqgelu);
  using namespace transformer_engine;
  convertNVTETensorCheck(workspace);
  dispatch::group_quantize_bwd_helper<false, true, Empty, dqgelu<fp32, fp32>>(
      grad, input, output, nullptr, workspace, nullptr, stream);
}
