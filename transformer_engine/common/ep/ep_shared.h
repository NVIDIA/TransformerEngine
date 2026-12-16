/*************************************************************************
 * Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * See LICENSE for license information.
 ************************************************************************/

#ifndef TRANSFORMER_ENGINE_COMMON_EP_EP_SHARED_H_
#define TRANSFORMER_ENGINE_COMMON_EP_EP_SHARED_H_

#include <transformer_engine/ep_gemm.h>

#include <cstddef>
#include <cstring>

#include "../util/logging.h"

namespace transformer_engine::ep {

constexpr size_t kSharedExpertV1Size = offsetof(NVTEEpSharedExpert, deferred_fc1);
constexpr size_t kSharedExpertV2Size = offsetof(NVTEEpSharedExpert, atomic_counter_claim);
static_assert(offsetof(NVTEEpSharedExpert, reserved_v1) ==
              offsetof(NVTEEpSharedExpert, swiglu_limit) + sizeof(float));

inline NVTEEpSharedExpert normalize_shared_expert(const NVTEEpSharedExpert* source) {
  NVTE_CHECK(source != nullptr, "shared descriptor must not be null");
  size_t bytes;
  std::memcpy(&bytes, source, sizeof(bytes));
  NVTE_CHECK(bytes == kSharedExpertV1Size || bytes == kSharedExpertV2Size ||
                 bytes == sizeof(NVTEEpSharedExpert),
             "invalid shared descriptor size");
  NVTEEpSharedExpert result{};
  std::memcpy(&result, source, bytes);
  result.struct_size = sizeof(result);
  result.reserved_v1 = 0;
  return result;
}

inline void validate_shared_stage_options(const NVTEEpSharedExpert& args, int stage) {
  NVTE_CHECK(args.atomic_counter_claim == 0 || args.atomic_counter_claim == 1,
             "shared_atomic_counter_claim must be 0 or 1");
  NVTE_CHECK(args.atomic_counter_claim == 0 || stage == 0,
             "shared_atomic_counter_claim is supported only for shared FC1 stage 0");
  NVTE_CHECK(args.deferred_fc1 == nullptr || stage == 1,
             "deferred shared FC1 is supported only for combine_fwd and cannot be nested");
  NVTE_CHECK(args.deferred_fc1 == nullptr || args.use_pdl == 0,
             "deferred shared FC1 requires shared_use_pdl=False for its dependent FC2");
}

}  // namespace transformer_engine::ep

#endif  // TRANSFORMER_ENGINE_COMMON_EP_EP_SHARED_H_
