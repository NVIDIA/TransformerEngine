/*************************************************************************
 * Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * See LICENSE for license information.
 ************************************************************************/

#ifndef TRANSFORMER_ENGINE_COMMON_CAST_CORE_GROUPED_TMA_WORKSPACE_H_
#define TRANSFORMER_ENGINE_COMMON_CAST_CORE_GROUPED_TMA_WORKSPACE_H_

#include <cuda.h>

#include <cstddef>
#include <cstdint>

#include "../../common.h"

namespace transformer_engine {
namespace dispatch {
namespace common {

constexpr size_t kGroupedTmaWorkspaceAlignment = 128;

// Non-owning view passed by value to descriptor updater and consumer kernels.
struct GroupedTmaStorageView {
  CUtensorMap *input = nullptr;
  CUtensorMap *act_input = nullptr;
  CUtensorMap *output_rowwise = nullptr;
  CUtensorMap *output_colwise = nullptr;
  size_t *rows = nullptr;
  size_t *cols = nullptr;
  size_t *offsets = nullptr;
};

// One operation's descriptor arrays and mapper metadata. Query and execution
// reconstruct the same offsets from the group count, without retained state.
struct GroupedTmaWorkspaceLayout {
  explicit GroupedTmaWorkspaceLayout(size_t num_tensors) {
    input = reserve<CUtensorMap>(num_tensors);
    act_input = reserve<CUtensorMap>(num_tensors);
    output_rowwise = reserve<CUtensorMap>(num_tensors);
    output_colwise = reserve<CUtensorMap>(num_tensors);
    rows = reserve<size_t>(num_tensors);
    cols = reserve<size_t>(num_tensors);
    offsets = reserve<size_t>(num_tensors);
  }

  size_t size() const { return size_; }
  GroupedTmaStorageView view(void *data) const {
    if (size_ == 0) return {};
    NVTE_CHECK(
        data != nullptr && reinterpret_cast<uintptr_t>(data) % kGroupedTmaWorkspaceAlignment == 0,
        "Grouped TMA workspace must have a 128-byte aligned base pointer.");
    auto *base = static_cast<char *>(data);
    return {reinterpret_cast<CUtensorMap *>(base + input),
            reinterpret_cast<CUtensorMap *>(base + act_input),
            reinterpret_cast<CUtensorMap *>(base + output_rowwise),
            reinterpret_cast<CUtensorMap *>(base + output_colwise),
            reinterpret_cast<size_t *>(base + rows),
            reinterpret_cast<size_t *>(base + cols),
            reinterpret_cast<size_t *>(base + offsets)};
  }

  size_t input, act_input, output_rowwise, output_colwise, rows, cols, offsets;

 private:
  template <typename T>
  size_t reserve(size_t count) {
    const size_t bytes = count * sizeof(T);
    const size_t padding = (kGroupedTmaWorkspaceAlignment - bytes % kGroupedTmaWorkspaceAlignment) %
                           kGroupedTmaWorkspaceAlignment;
    const size_t offset = size_;
    size_ += bytes + padding;
    return offset;
  }
  size_t size_ = 0;
};

inline size_t get_grouped_tma_workspace_size(size_t num_tensors) {
  return GroupedTmaWorkspaceLayout(num_tensors).size();
}

inline size_t grouped_tma_workspace_bytes(const GroupedTensor &tensor) {
  return tensor.all_same_shape() || tensor.all_same_last_dim()
             ? 0
             : get_grouped_tma_workspace_size(tensor.num_tensors);
}

inline GroupedTmaStorageView get_grouped_tma_storage(Tensor *workspace, size_t num_tensors) {
  if (num_tensors == 0) return {};
  return GroupedTmaWorkspaceLayout(num_tensors).view(workspace->data.dptr);
}

}  // namespace common
}  // namespace dispatch
}  // namespace transformer_engine

#endif  // TRANSFORMER_ENGINE_COMMON_CAST_CORE_GROUPED_TMA_WORKSPACE_H_
