// Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// See LICENSE for license information.

#ifndef TRANSFORMER_ENGINE_COMMON_CAST_MXFP8_V900_QUANTIZE_H_
#define TRANSFORMER_ENGINE_COMMON_CAST_MXFP8_V900_QUANTIZE_H_

#include "../../common.h"

namespace transformer_engine::rtc {

// Called after the regular grouped MXFP8 validation. Return false to keep the generic path.
bool try_v900_group_quantize(const GroupedTensor &input, GroupedTensor &output, const Tensor &noop,
                             cudaStream_t stream);

}  // namespace transformer_engine::rtc

#endif  // TRANSFORMER_ENGINE_COMMON_CAST_MXFP8_V900_QUANTIZE_H_
