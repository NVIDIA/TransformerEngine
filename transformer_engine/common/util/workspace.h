/*************************************************************************
 * Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * See LICENSE for license information.
 ************************************************************************/

#ifndef TRANSFORMER_ENGINE_COMMON_UTIL_WORKSPACE_H_
#define TRANSFORMER_ENGINE_COMMON_UTIL_WORKSPACE_H_

#include <algorithm>
#include <cstddef>
#include <cstdint>

#include "../common.h"

namespace transformer_engine {

inline void validate_workspace(const Tensor *workspace, size_t required_workspace_size,
                               size_t required_workspace_alignment) {
  if (workspace == nullptr) {
    NVTE_CHECK(required_workspace_size == 0, "Require a ", required_workspace_size,
               " byte workspace, but no workspace was provided.");
    return;
  }
  if (workspace->data.dptr == nullptr) return;
  NVTE_CHECK(workspace->data.buffer_size_bytes() >= std::max(size_t{1}, required_workspace_size),
             "Workspace tensor is smaller than the queried allocation requirement.");
  NVTE_CHECK(required_workspace_alignment <= 1 ||
                 reinterpret_cast<uintptr_t>(workspace->data.dptr) % required_workspace_alignment == 0,
             "Workspace allocation does not satisfy the queried base alignment.");
}

// Returns false for a size query and true after invoking launch.
template <typename Launch>
bool query_workspace_or_launch_kernel(NVTETensor workspace, size_t required_workspace_size,
                                      size_t required_workspace_alignment, Launch &&launch) {
  auto *tensor = workspace != nullptr ? convertNVTETensorCheck(workspace) : nullptr;
  validate_workspace(tensor, required_workspace_size, required_workspace_alignment);
  if (tensor == nullptr) {
    launch(nullptr);
    return true;
  }
  // Execution needs a non-null pointer even when no temporary storage is used.
  const size_t required_bytes = std::max(size_t{1}, required_workspace_size);
  if (tensor->data.dptr == nullptr) {
    tensor->data.dtype = DType::kByte;
    tensor->data.shape = {required_bytes};
    return false;
  }
  launch(tensor);
  return true;
}

}  // namespace transformer_engine

#endif  // TRANSFORMER_ENGINE_COMMON_UTIL_WORKSPACE_H_
