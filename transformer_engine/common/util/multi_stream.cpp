/*************************************************************************
 * Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * See LICENSE for license information.
 ************************************************************************/

#ifndef TRANSFORMER_ENGINE_UTIL_MULTI_STREAM_H_
#define TRANSFORMER_ENGINE_UTIL_MULTI_STREAM_H_

#include "multi_stream.h"

#include <transformer_engine/multi_stream.h>

#include <mutex>
#include <vector>

#include "cuda_runtime.h"
#include "logging.h"

namespace transformer_engine::detail {

cudaStream_t get_compute_stream(int idx) {
  const size_t num_streams = nvte_get_num_compute_streams();
  NVTE_CHECK(0 <= idx && idx < num_streams, "Invalid compute stream (requested idx ", idx,
             ", but there are ", num_streams, " streams)");
  const int num_devices = cuda::num_devices();
  const int device_id = cuda::current_device();
  NVTE_CHECK(0 <= device_id && device_id < num_devices, "Invalid CUDA device ID ", device_id);
  static std::vector<std::vector<cudaStream_t>> streams(num_devices);
  static std::vector<std::once_flag> init_flags(num_devices);
  std::call_once(init_flags[device_id], [&]() {
    streams[device_id].resize(num_streams);
    for (size_t i = 0; i < num_streams; i++) {
      NVTE_CHECK_CUDA(
          cudaStreamCreateWithPriority(&streams[device_id][i], cudaStreamNonBlocking, -1));
    }
  });
  return streams[device_id][idx];
}

cudaEvent_t get_compute_stream_event(int idx) {
  const size_t num_streams = nvte_get_num_compute_streams();
  NVTE_CHECK(0 <= idx && idx < num_streams, "Invalid compute stream (requested idx ", idx,
             ", but there are ", num_streams, " streams)");
  const int num_devices = cuda::num_devices();
  const int device_id = cuda::current_device();
  NVTE_CHECK(0 <= device_id && device_id < num_devices, "Invalid CUDA device ID ", device_id);
  static std::vector<std::vector<cudaEvent_t>> events(num_devices);
  static std::vector<std::once_flag> init_flags(num_devices);
  std::call_once(init_flags[device_id], [&]() {
    events[device_id].resize(num_streams);
    for (size_t i = 0; i < num_streams; i++) {
      NVTE_CHECK_CUDA(cudaEventCreate(&events[device_id][i]));
    }
  });
  return events[device_id][idx];
}

int get_num_compute_streams() {
  static constexpr int num_compute_streams = 4;
  return num_compute_streams;
}

}  // namespace transformer_engine::detail

int nvte_get_num_compute_streams() { return transformer_engine::detail::get_num_compute_streams(); }

cudaStream_t nvte_get_compute_stream(const int idx) {
  return transformer_engine::detail::get_compute_stream(idx);
}

cudaEvent_t nvte_get_compute_stream_event(const int idx) {
  return transformer_engine::detail::get_compute_stream_event(idx);
}

#endif  // TRANSFORMER_ENGINE_UTIL_MULTI_STREAM_H_
