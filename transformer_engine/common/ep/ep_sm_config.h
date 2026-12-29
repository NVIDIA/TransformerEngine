/*************************************************************************
 * Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * See LICENSE for license information.
 ************************************************************************/

#ifndef TRANSFORMER_ENGINE_COMMON_EP_EP_SM_CONFIG_H_
#define TRANSFORMER_ENGINE_COMMON_EP_EP_SM_CONFIG_H_

#include <transformer_engine/ep.h>

#include <array>
#include <climits>
#include <cstdlib>

#include "../util/logging.h"

namespace transformer_engine {
namespace ep {

// Indices into the override sources returned by resolve_sm_overrides.
enum SmOverride {
  kDispatchFwd,
  kCombineFwd,
  kDispatchBwd,
  kCombineBwd,
  kShuffle,
  kPreprocess,
  kReserved,
  kNumSmOverrides
};

// Resolve SM budget environment overrides over the API config. Communication, shuffle and
// preprocess budgets follow NCCL EP's group-creation rules: zero keeps an unknown algorithm
// default, an unset backward budget inherits the resolved forward budget. sources[i] names the
// variable that set budget i, or is null when the API value stands.
inline NVTEEpGroupConfig resolve_sm_overrides(NVTEEpGroupConfig config, int device_sms,
                                              std::array<const char*, kNumSmOverrides>& sources) {
  sources.fill(nullptr);
  const auto override_sms = [device_sms](const char* name, int fallback, const char*& source) {
    const char* value = std::getenv(name);
    if (value == nullptr) return fallback;
    const auto sms = std::strtoul(value, nullptr, 10);
    NVTE_CHECK(sms <= static_cast<unsigned int>(device_sms), "Requested ", name, "=", sms,
               ", but device has ", device_sms, " SMs.");
    if (sms >= 1) {
      source = name;
      return static_cast<int>(sms);
    }
    return fallback;
  };
  const char* shared_source = nullptr;
  const int shared = override_sms("NCCL_EP_COMM_SMS", 0, shared_source);
  sources[kDispatchFwd] = sources[kCombineFwd] = shared_source;
  sources[kDispatchBwd] = sources[kCombineBwd] = shared_source;
  const auto shared_sms = [shared](int requested) { return shared > 0 ? shared : requested; };
  config.dispatch_fwd_num_sms = override_sms(
      "NCCL_EP_DISPATCH_SMS", shared_sms(config.dispatch_fwd_num_sms), sources[kDispatchFwd]);
  config.combine_fwd_num_sms = override_sms(
      "NCCL_EP_COMBINE_SMS", shared_sms(config.combine_fwd_num_sms), sources[kCombineFwd]);
  if (config.dispatch_bwd_num_sms == 0) sources[kDispatchBwd] = sources[kDispatchFwd];
  if (config.combine_bwd_num_sms == 0) sources[kCombineBwd] = sources[kCombineFwd];
  config.dispatch_bwd_num_sms =
      override_sms("NCCL_EP_DISPATCH_BWD_SMS",
                   config.dispatch_bwd_num_sms > 0 ? shared_sms(config.dispatch_bwd_num_sms)
                                                   : config.dispatch_fwd_num_sms,
                   sources[kDispatchBwd]);
  config.combine_bwd_num_sms =
      override_sms("NCCL_EP_COMBINE_BWD_SMS",
                   config.combine_bwd_num_sms > 0 ? shared_sms(config.combine_bwd_num_sms)
                                                  : config.combine_fwd_num_sms,
                   sources[kCombineBwd]);
  config.shuffle_num_sms =
      override_sms("NCCL_EP_SHUFFLE_SMS", config.shuffle_num_sms, sources[kShuffle]);
  config.preprocess_num_sms =
      override_sms("NCCL_EP_PREPROCESS_NUM_SMS", config.preprocess_num_sms, sources[kPreprocess]);

  constexpr const char* kReservedName = "NVTE_EP_RESERVED_SMS";
  const char* reserved = std::getenv(kReservedName);
  if (reserved != nullptr && *reserved != '\0') {
    char* end = nullptr;
    const auto sms = std::strtol(reserved, &end, 10);
    NVTE_CHECK(sms >= 0 && sms <= device_sms, "Requested ", kReservedName, "=", sms,
               ", but device has ", device_sms, " SMs.");
    config.reserved_sms = static_cast<int>(sms);
    sources[kReserved] = kReservedName;
  }
  return config;
}

}  // namespace ep
}  // namespace transformer_engine

#endif  // TRANSFORMER_ENGINE_COMMON_EP_EP_SM_CONFIG_H_
