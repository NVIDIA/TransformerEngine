/*************************************************************************
 * Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * See LICENSE for license information.
 ************************************************************************/

#include <gtest/gtest.h>

#include <array>
#include <cstdlib>
#include <optional>
#include <string>

#include "ep/ep_sm_config.h"

TEST(EpSmConfigTest, ResolveOverrides) {
  constexpr std::array<const char*, 5> names = {"NCCL_EP_COMM_SMS", "NCCL_EP_DISPATCH_SMS",
                                                "NCCL_EP_COMBINE_SMS", "NCCL_EP_DISPATCH_BWD_SMS",
                                                "NCCL_EP_COMBINE_BWD_SMS"};
  std::array<std::optional<std::string>, names.size()> saved;
  for (size_t i = 0; i < names.size(); ++i) {
    if (const char* value = std::getenv(names[i])) saved[i] = value;
  }
  const struct {
    std::array<const char*, 5> env;
    std::array<int, 4> requested, expected, sources;
  } cases[] = {
      {{}, {12, 16, 0, 24}, {12, 16, 12, 24}, {-1, -1, -1, -1}},
      {{"20"}, {12, 16, 24, 28}, {20, 20, 20, 20}, {0, 0, 0, 0}},
      {{"20", "12", "32", "abc", "24"}, {16, 16, 0, 16}, {12, 32, 12, 24}, {1, 2, 1, 4}},
      {{"abc", "", "0", "-1", "133"}, {12, 16, 24, 28}, {12, 16, 24, 28}, {-1, -1, -1, -1}},
      {{"20", "0", "133", "-1", "abc"}, {12, 16, 24, 28}, {20, 20, 20, 20}, {0, 0, 0, 0}},
      {{"20", nullptr, nullptr, "16"}, {16, 16, 0, 0}, {20, 20, 16, 20}, {0, 0, 3, 0}},
  };
  for (const auto& test : cases) {
    SCOPED_TRACE(&test - cases);
    for (size_t i = 0; i < names.size(); ++i) {
      if (test.env[i]) {
        setenv(names[i], test.env[i], 1);
      } else {
        unsetenv(names[i]);
      }
    }
    NVTEEpGroupConfig config{};
    config.dispatch_fwd_num_sms = test.requested[0];
    config.combine_fwd_num_sms = test.requested[1];
    config.dispatch_bwd_num_sms = test.requested[2];
    config.combine_bwd_num_sms = test.requested[3];
    std::array<const char*, 4> sources;
    sources.fill("stale");
    const auto resolved = transformer_engine::ep::resolve_comm_sms(config, 132, sources);
    const std::array<int, 4> got = {resolved.dispatch_fwd_num_sms, resolved.combine_fwd_num_sms,
                                    resolved.dispatch_bwd_num_sms, resolved.combine_bwd_num_sms};
    EXPECT_EQ(got, test.expected);
    for (size_t i = 0; i < sources.size(); ++i) {
      EXPECT_STREQ(sources[i], test.sources[i] < 0 ? nullptr : names[test.sources[i]]);
    }
  }
  for (size_t i = 0; i < names.size(); ++i) {
    if (saved[i]) {
      setenv(names[i], saved[i]->c_str(), 1);
    } else {
      unsetenv(names[i]);
    }
  }
}
