/*************************************************************************
 * Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * See LICENSE for license information.
 ************************************************************************/

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <cstring>
#include <stdexcept>

#include "../../../transformer_engine/common/ep/ep_shared.h"

// Defined in test_c_api.c, which is compiled as C.
extern "C" void call_every_c_api_function(void);

namespace {

// Read through a volatile so the compiler cannot prove the call unreachable.
volatile bool run_c_api_calls = false;

}  // namespace

// The C API calls are compiled as C and linked against the library, so building this test checks
// that the public headers are valid C and that every C API function is exported with C linkage.
// The calls use placeholder arguments, so they are never executed.
TEST(CApiTest, CompilesAndLinksAsC) {
  if (run_c_api_calls) {
    call_every_c_api_function();
  }
}

TEST(EpSharedConfigTest, LegacyPaddingIsNotADeferredDescriptor) {
  using transformer_engine::ep::kSharedExpertV1Size;
  using transformer_engine::ep::normalize_shared_expert;
  static_assert(kSharedExpertV1Size == 112);
  static_assert(sizeof(NVTEEpSharedExpert) == 128);
  static_assert(offsetof(NVTEEpSharedExpert, atomic_counter_claim) == 120);
  static_assert(offsetof(NVTEEpSharedExpert, reserved_v1) == 108);
  static_assert(offsetof(NVTEEpSharedExpert, deferred_fc1) == 112);
  NVTEEpSharedExpert source{};
  source.struct_size = kSharedExpertV1Size;
  source.max_active_clusters = 32;
  source.swiglu_limit = 10.0f;
  source.use_pdl = 1;
  source.deferred_fc1 = &source;  // Beyond the old allocation; must never be copied or read.
  alignas(NVTEEpSharedExpert) std::array<unsigned char, kSharedExpertV1Size> legacy;
  std::memcpy(legacy.data(), &source, legacy.size());
  std::memset(legacy.data() + offsetof(NVTEEpSharedExpert, reserved_v1), 0xa5, sizeof(int));
  const auto normalized =
      normalize_shared_expert(reinterpret_cast<const NVTEEpSharedExpert*>(legacy.data()));
  std::memset(legacy.data(), 0x5a, legacy.size());
  EXPECT_EQ(normalized.struct_size, sizeof(NVTEEpSharedExpert));
  EXPECT_EQ(normalized.deferred_fc1, nullptr);
  EXPECT_EQ(normalized.atomic_counter_claim, 0);
  EXPECT_EQ(normalized.reserved_v1, 0);
  EXPECT_EQ(normalized.max_active_clusters, 32);
  EXPECT_EQ(normalized.use_pdl, 1);
  EXPECT_EQ(normalized.swiglu_limit, 10.0f);
}

TEST(EpSharedConfigTest, DeferredStageGuardsAndOwnedDescriptorCopies) {
  using transformer_engine::ep::normalize_shared_expert;
  using transformer_engine::ep::validate_shared_stage_options;
  NVTEEpSharedExpert inner{};
  inner.struct_size = sizeof(inner);
  inner.use_pdl = 1;
  inner.swiglu_limit = 10.0f;
  NVTEEpSharedExpert source{};
  source.struct_size = sizeof(source);
  source.deferred_fc1 = &inner;
  auto outer = normalize_shared_expert(&source);
  auto first = normalize_shared_expert(outer.deferred_fc1);
  inner.swiglu_limit = 0.0f;
  source.deferred_fc1 = nullptr;
  EXPECT_EQ(first.swiglu_limit, 10.0f);
  EXPECT_NO_THROW(validate_shared_stage_options(outer, 1));
  EXPECT_NO_THROW(validate_shared_stage_options(first, 0));
  for (int stage : {0, 2, 3}) {
    EXPECT_THROW(validate_shared_stage_options(outer, stage), std::runtime_error);
  }
  outer.use_pdl = 1;
  EXPECT_THROW(validate_shared_stage_options(outer, 1), std::runtime_error);
  first.deferred_fc1 = &outer;
  EXPECT_THROW(validate_shared_stage_options(first, 0), std::runtime_error);
  source.struct_size = transformer_engine::ep::kSharedExpertV1Size - 1;
  EXPECT_THROW(normalize_shared_expert(&source), std::runtime_error);
  source.struct_size = sizeof(source) + sizeof(void*);
  EXPECT_THROW(normalize_shared_expert(&source), std::runtime_error);
  EXPECT_THROW(normalize_shared_expert(nullptr), std::runtime_error);
}

TEST(EpSharedConfigTest, DeferredV2NormalizesNewOptionsToZero) {
  using transformer_engine::ep::kSharedExpertV2Size;
  using transformer_engine::ep::normalize_shared_expert;
  static_assert(kSharedExpertV2Size == 120);
  NVTEEpSharedExpert inner{};
  NVTEEpSharedExpert source{};
  source.struct_size = kSharedExpertV2Size;
  source.deferred_fc1 = &inner;
  source.atomic_counter_claim = 1;
  alignas(NVTEEpSharedExpert) std::array<unsigned char, kSharedExpertV2Size> legacy;
  std::memcpy(legacy.data(), &source, legacy.size());
  std::memset(legacy.data() + offsetof(NVTEEpSharedExpert, reserved_v1), 0xa5, sizeof(int));
  const auto normalized =
      normalize_shared_expert(reinterpret_cast<const NVTEEpSharedExpert*>(legacy.data()));
  EXPECT_EQ(normalized.deferred_fc1, &inner);
  EXPECT_EQ(normalized.atomic_counter_claim, 0);
  EXPECT_EQ(normalized.reserved_v1, 0);
}

TEST(EpSharedConfigTest, AtomicClaimsOnlyApplyToFC1) {
  using transformer_engine::ep::normalize_shared_expert;
  using transformer_engine::ep::validate_shared_stage_options;
  NVTEEpSharedExpert inner{};
  inner.struct_size = sizeof(inner);
  inner.atomic_counter_claim = 1;
  inner.use_pdl = 1;
  EXPECT_NO_THROW(validate_shared_stage_options(inner, 0));
  for (int stage : {1, 2, 3}) {
    EXPECT_THROW(validate_shared_stage_options(inner, stage), std::runtime_error);
  }
  NVTEEpSharedExpert outer{};
  outer.struct_size = sizeof(outer);
  outer.deferred_fc1 = &inner;
  auto owned = normalize_shared_expert(&outer);
  EXPECT_EQ(owned.atomic_counter_claim, 0);
  EXPECT_NO_THROW(validate_shared_stage_options(owned, 1));
  owned.use_pdl = 1;
  EXPECT_THROW(validate_shared_stage_options(owned, 1), std::runtime_error);
  owned.use_pdl = 0;
  owned.deferred_fc1 = nullptr;
  EXPECT_NO_THROW(validate_shared_stage_options(owned, 1));
  for (int value : {-1, 2}) {
    inner.atomic_counter_claim = value;
    EXPECT_THROW(validate_shared_stage_options(inner, 0), std::runtime_error);
  }
}

TEST(EpOverlapConfigTest, CombineBudgetDefaults) {
  static_assert(offsetof(NVTEEpOverlapConfig, reserved_v1) == 28);
  static_assert(offsetof(NVTEEpOverlapConfig, combine_reduce_sms) == 32);
  static_assert(offsetof(NVTEEpOverlapConfig, combine_bwd_reduce_sms) == 36);
  const NVTEEpOverlapConfig cfg = NVTE_EP_OVERLAP_CONFIG_INIT;
  EXPECT_EQ(cfg.combine_reduce_sms, 0);
  EXPECT_EQ(cfg.combine_bwd_reduce_sms, 0);
}
