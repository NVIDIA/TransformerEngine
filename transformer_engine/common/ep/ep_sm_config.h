/*************************************************************************
 * Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * See LICENSE for license information.
 ************************************************************************/

#ifndef TRANSFORMER_ENGINE_COMMON_EP_EP_SM_CONFIG_H_
#define TRANSFORMER_ENGINE_COMMON_EP_EP_SM_CONFIG_H_

#include <transformer_engine/ep.h>

#include <array>
#include <cstdlib>

namespace transformer_engine {
namespace ep {

// Resolve communication overrides as NCCL EP does at group creation. Zero keeps an unknown
// algorithm default; an unset backward budget inherits the resolved forward budget.
inline NVTEEpGroupConfig resolve_comm_sms(NVTEEpGroupConfig config, int device_sms,
                                          std::array<const char*, 4>& sources) {
  const auto override_sms = [device_sms](const char* name, int fallback, const char*& source) {
    const char* value = std::getenv(name);
    if (value == nullptr) return fallback;
    // NCCL EP accepts numeric prefixes and ignores values outside the device's SM range.
    const auto sms = std::strtoul(value, nullptr, 10);
    if (sms >= 1 && sms <= static_cast<unsigned int>(device_sms)) {
      source = name;
      return static_cast<int>(sms);
    }
    return fallback;
  };
  const char* shared_source = nullptr;
  const int shared = override_sms("NCCL_EP_COMM_SMS", 0, shared_source);
  sources.fill(shared_source);
  const auto shared_sms = [shared](int requested) { return shared > 0 ? shared : requested; };
  config.dispatch_fwd_num_sms =
      override_sms("NCCL_EP_DISPATCH_SMS", shared_sms(config.dispatch_fwd_num_sms), sources[0]);
  config.combine_fwd_num_sms =
      override_sms("NCCL_EP_COMBINE_SMS", shared_sms(config.combine_fwd_num_sms), sources[1]);
  if (config.dispatch_bwd_num_sms == 0) sources[2] = sources[0];
  if (config.combine_bwd_num_sms == 0) sources[3] = sources[1];
  config.dispatch_bwd_num_sms =
      override_sms("NCCL_EP_DISPATCH_BWD_SMS",
                   config.dispatch_bwd_num_sms > 0 ? shared_sms(config.dispatch_bwd_num_sms)
                                                   : config.dispatch_fwd_num_sms,
                   sources[2]);
  config.combine_bwd_num_sms =
      override_sms("NCCL_EP_COMBINE_BWD_SMS",
                   config.combine_bwd_num_sms > 0 ? shared_sms(config.combine_bwd_num_sms)
                                                  : config.combine_fwd_num_sms,
                   sources[3]);
  return config;
}

}  // namespace ep
}  // namespace transformer_engine

#endif  // TRANSFORMER_ENGINE_COMMON_EP_EP_SM_CONFIG_H_
