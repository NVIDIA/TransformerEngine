/*************************************************************************
 * Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * See LICENSE for license information.
 ************************************************************************/

#include <cuda_runtime_api.h>
#include <gtest/gtest.h>
#include <transformer_engine/multi_stream.h>

#include <atomic>
#include <string>
#include <thread>
#include <vector>

TEST(UtilTest, MultiStreamPerDevice) {
  const int num_streams = nvte_get_num_compute_streams();
  ASSERT_GT(num_streams, 0);

  int device_count = 0;
  ASSERT_EQ(cudaGetDeviceCount(&device_count), cudaSuccess);
  if (device_count < 2) {
    GTEST_SKIP() << "Requires two CUDA devices";
  }

  std::vector<cudaStream_t> first_streams(device_count, nullptr);
  std::vector<cudaEvent_t> first_events(device_count, nullptr);
  std::vector<std::string> errors(device_count);
  std::atomic<int> ready{0};

  auto worker = [&](int dev) {
    auto record_err = [&](const char* call, cudaError_t err) {
      errors[dev] = std::string("device ") + std::to_string(dev) + ": " + call +
                    " failed: " + cudaGetErrorString(err);
    };

    cudaError_t err = cudaSetDevice(dev);
    if (err != cudaSuccess) {
      record_err("cudaSetDevice", err);
      ready.fetch_add(1);
      return;
    }

    cudaStream_t main_stream = nullptr;
    err = cudaStreamCreateWithFlags(&main_stream, cudaStreamNonBlocking);
    if (err != cudaSuccess) {
      record_err("cudaStreamCreateWithFlags", err);
      ready.fetch_add(1);
      return;
    }

    // Wait so all device threads enter nvte_get_compute_stream* concurrently.
    ready.fetch_add(1);
    while (ready.load() < device_count) {
      std::this_thread::yield();
    }

    cudaEvent_t start_event = nvte_get_compute_stream_event(0);
    first_events[dev] = start_event;
    first_streams[dev] = nvte_get_compute_stream(0);

    // Mirror the cross-stream synchronization sequence used by multi_stream_cublas_gemm.
    err = cudaEventRecord(start_event, main_stream);
    if (err != cudaSuccess) {
      record_err("cudaEventRecord(start)", err);
      cudaStreamDestroy(main_stream);
      return;
    }
    for (int s = 0; s < num_streams; s++) {
      cudaStream_t compute_stream = nvte_get_compute_stream(s);
      err = cudaStreamWaitEvent(compute_stream, start_event);
      if (err != cudaSuccess) {
        record_err("cudaStreamWaitEvent(compute)", err);
        cudaStreamDestroy(main_stream);
        return;
      }
    }
    for (int s = 0; s < num_streams; s++) {
      cudaStream_t compute_stream = nvte_get_compute_stream(s);
      cudaEvent_t done_event = nvte_get_compute_stream_event(s);
      err = cudaEventRecord(done_event, compute_stream);
      if (err != cudaSuccess) {
        record_err("cudaEventRecord(done)", err);
        cudaStreamDestroy(main_stream);
        return;
      }
      err = cudaStreamWaitEvent(main_stream, done_event);
      if (err != cudaSuccess) {
        record_err("cudaStreamWaitEvent(main)", err);
        cudaStreamDestroy(main_stream);
        return;
      }
    }
    err = cudaStreamSynchronize(main_stream);
    if (err != cudaSuccess) {
      record_err("cudaStreamSynchronize", err);
    }
    cudaStreamDestroy(main_stream);
  };

  std::vector<std::thread> threads;
  threads.reserve(device_count);
  for (int dev = 0; dev < device_count; dev++) {
    threads.emplace_back(worker, dev);
  }
  for (auto& t : threads) {
    t.join();
  }

  for (int dev = 0; dev < device_count; dev++) {
    EXPECT_TRUE(errors[dev].empty()) << errors[dev];
    EXPECT_NE(first_streams[dev], nullptr);
    EXPECT_NE(first_events[dev], nullptr);
  }
  for (int i = 0; i < device_count; i++) {
    for (int j = i + 1; j < device_count; j++) {
      EXPECT_NE(first_streams[i], first_streams[j]);
      EXPECT_NE(first_events[i], first_events[j]);
    }
  }
}
