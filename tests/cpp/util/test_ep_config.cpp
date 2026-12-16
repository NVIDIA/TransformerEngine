/*************************************************************************
 * Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * See LICENSE for license information.
 ************************************************************************/

#include <gtest/gtest.h>

#include <array>
#include <cstdlib>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "ep/ep_sm_config.h"

namespace {

using transformer_engine::ep::kNumSmOverrides;
using transformer_engine::ep::resolve_sm_overrides;

constexpr const char* kComm = "NCCL_EP_COMM_SMS";
constexpr const char* kDispatch = "NCCL_EP_DISPATCH_SMS";
constexpr const char* kCombine = "NCCL_EP_COMBINE_SMS";
constexpr const char* kDispatchBwd = "NCCL_EP_DISPATCH_BWD_SMS";
constexpr const char* kCombineBwd = "NCCL_EP_COMBINE_BWD_SMS";
constexpr const char* kShuffle = "NCCL_EP_SHUFFLE_SMS";
constexpr const char* kPreprocess = "NCCL_EP_PREPROCESS_NUM_SMS";
constexpr const char* kReserved = "NVTE_EP_RESERVED_SMS";
constexpr int kDeviceSms = 132;

// Dispatch/combine fwd, dispatch/combine bwd, shuffle, preprocess, reserved.
using Budgets = std::array<int, kNumSmOverrides>;
using Env = std::vector<std::pair<const char*, const char*>>;

NVTEEpGroupConfig make_config(const Budgets& b) {
  NVTEEpGroupConfig config{};
  config.dispatch_fwd_num_sms = b[0];
  config.combine_fwd_num_sms = b[1];
  config.dispatch_bwd_num_sms = b[2];
  config.combine_bwd_num_sms = b[3];
  config.shuffle_num_sms = b[4];
  config.preprocess_num_sms = b[5];
  config.reserved_sms = b[6];
  return config;
}

Budgets to_budgets(const NVTEEpGroupConfig& c) {
  return {c.dispatch_fwd_num_sms, c.combine_fwd_num_sms, c.dispatch_bwd_num_sms,
          c.combine_bwd_num_sms,  c.shuffle_num_sms,     c.preprocess_num_sms,
          c.reserved_sms};
}

class EpSmConfigTest : public ::testing::Test {
 protected:
  static constexpr std::array<const char*, 8> kAllNames = {
      kComm, kDispatch, kCombine, kDispatchBwd, kCombineBwd, kShuffle, kPreprocess, kReserved};

  void SetUp() override {
    for (size_t i = 0; i < kAllNames.size(); ++i) {
      if (const char* value = std::getenv(kAllNames[i])) saved_[i] = value;
    }
    clear();
  }
  void TearDown() override {
    clear();
    for (size_t i = 0; i < kAllNames.size(); ++i) {
      if (saved_[i]) setenv(kAllNames[i], saved_[i]->c_str(), 1);
    }
  }
  static void clear() {
    for (const char* name : kAllNames) unsetenv(name);
  }

 private:
  std::array<std::optional<std::string>, kAllNames.size()> saved_;
};

}  // namespace

TEST_F(EpSmConfigTest, ResolveOverrides) {
  const struct {
    Env env;
    Budgets requested, expected;
    std::array<const char*, kNumSmOverrides> sources;  // variable that set each budget
  } cases[] = {
      // No environment: backward budgets inherit the forward ones.
      {{}, {12, 16, 0, 24, 0, 0, 8}, {12, 16, 12, 24, 0, 0, 8}, {}},
      // The shared variable applies to explicit budgets.
      {{{kComm, "20"}},
       {12, 16, 24, 28, 0, 0, 0},
       {20, 20, 20, 20, 0, 0, 0},
       {kComm, kComm, kComm, kComm}},
      // Operation variables win over the shared one; an invalid backward value is ignored.
      {{{kComm, "20"},
        {kDispatch, "12"},
        {kCombine, "32"},
        {kDispatchBwd, "abc"},
        {kCombineBwd, "24"}},
       {16, 16, 0, 16, 0, 0, 0},
       {12, 32, 12, 24, 0, 0, 0},
       {kDispatch, kCombine, kDispatch, kCombineBwd}},
      // Invalid operation values fall back to the shared one.
      {{{kComm, "20"}, {kDispatch, "0"}, {kCombine, "133"}, {kDispatchBwd, "-1"}},
       {12, 16, 24, 28, 0, 0, 0},
       {20, 20, 20, 20, 0, 0, 0},
       {kComm, kComm, kComm, kComm}},
      // Backward-only override; the other backward budget inherits the forward one.
      {{{kComm, "20"}, {kDispatchBwd, "16"}},
       {16, 16, 0, 0, 0, 0, 0},
       {20, 20, 16, 20, 0, 0, 0},
       {kComm, kComm, kDispatchBwd, kComm}},
      // Local budgets and the reserve.
      {{{kShuffle, "24"}, {kPreprocess, "48"}, {kReserved, "12"}},
       {12, 16, 0, 0, 8, 0, 8},
       {12, 16, 12, 16, 24, 48, 12},
       {nullptr, nullptr, nullptr, nullptr, kShuffle, kPreprocess, kReserved}},
      // A zero reserve disables it; empty and out-of-range values are ignored.
      {{{kReserved, "0"}, {kShuffle, "133"}, {kPreprocess, "0"}, {kComm, ""}},
       {12, 16, 0, 0, 8, 9, 8},
       {12, 16, 12, 16, 8, 9, 0},
       {nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, kReserved}},
  };
  for (const auto& test : cases) {
    SCOPED_TRACE(&test - cases);
    clear();
    for (const auto& [name, value] : test.env) setenv(name, value, 1);
    std::array<const char*, kNumSmOverrides> sources;
    sources.fill("stale");
    const auto resolved = resolve_sm_overrides(make_config(test.requested), kDeviceSms, sources);
    EXPECT_EQ(to_budgets(resolved), test.expected);
    for (size_t i = 0; i < sources.size(); ++i) {
      EXPECT_STREQ(sources[i], test.sources[i]);
    }
  }
}

TEST_F(EpSmConfigTest, RejectsInvalidReservedSms) {
  std::array<const char*, kNumSmOverrides> sources;
  for (const char* value : {"-1", "abc", "8x", "2147483648"}) {
    setenv(kReserved, value, 1);
    EXPECT_THROW(resolve_sm_overrides(make_config({}), kDeviceSms, sources), std::runtime_error);
  }
}
