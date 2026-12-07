/*************************************************************************
 * Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * See LICENSE for license information.
 ************************************************************************/

// JAX-owned execution of generic graphs built with the cuDNN Python frontend.
#include <cuda_runtime_api.h>
#include <cudnn.h>
#include <cudnn_frontend.h>
#include <cudnn_frontend_version.h>
#include <xla/ffi/api/ffi.h>

#include <algorithm>
#include <array>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "../extensions.h"
#include "common/util/logging.h"
#include "cudnn_utils.h"

namespace transformer_engine {
namespace jax {
namespace {

namespace ffi = xla::ffi;

template <typename T>
T Attribute(ffi::Dictionary &attrs, const char *name) {
  auto value = attrs.get<T>(name);
  if (value.has_error()) {
    throw std::runtime_error(std::string("Missing cuDNN graph attribute: ") + name);
  }
  return value.value();
}

using Graph = cudnn_frontend::graph::Graph;

struct GraphCache {
  std::mutex mutex;
  std::unordered_map<std::string, std::string> serialized_plans;
  std::unordered_map<std::string, std::shared_ptr<Graph>> device_graphs;
};

GraphCache &GetGraphCache() {
  static GraphCache cache;
  return cache;
}

std::string GraphKey(int64_t hash0, int64_t hash1) {
  return std::to_string(hash0) + ":" + std::to_string(hash1);
}

std::shared_ptr<Graph> GetGraph(cudaStream_t stream, ffi::Dictionary &attrs) {
  const auto version = Attribute<int64_t>(attrs, "cudnn_frontend_version");
  if (version != CUDNN_FRONTEND_VERSION) {
    throw std::runtime_error(
        "cuDNN frontend Python/C++ version mismatch for graph deserialization.");
  }
  int device;
  NVTE_CHECK_CUDA(cudaGetDevice(&device));
  const auto key =
      GraphKey(Attribute<int64_t>(attrs, "graph_hash0"), Attribute<int64_t>(attrs, "graph_hash1"));
  auto &cache = GetGraphCache();
  const auto device_key = std::to_string(device) + ":" + key;
  std::unique_lock<std::mutex> lock(cache.mutex);
  if (const auto graph = cache.device_graphs.find(device_key); graph != cache.device_graphs.end()) {
    return graph->second;
  }

  cudaStreamCaptureStatus capture_status;
  NVTE_CHECK_CUDA(cudaStreamIsCapturing(stream, &capture_status));
  if (capture_status != cudaStreamCaptureStatusNone) {
    throw std::runtime_error("Initialize the cuDNN attention graph before CUDA Graph capture.");
  }

  std::string_view data;
  const auto embedded_plan = attrs.get<std::string_view>("serialized_graph");
  if (embedded_plan.has_value()) {
    data = embedded_plan.value();
  } else {
    auto plan = cache.serialized_plans.find(key);
    if (plan == cache.serialized_plans.end()) {
      // Loading an executable can bypass lowering and the SPMD partitioner. Release the lock
      // before re-entering Python so another lowering can register its plans while we rebuild.
      const auto description = Attribute<std::string_view>(attrs, "graph_description");
      lock.unlock();
      auto serialized = RebuildCudnnAttentionPlan(description);
      lock.lock();
      if (const auto graph = cache.device_graphs.find(device_key);
          graph != cache.device_graphs.end()) {
        return graph->second;
      }
      plan = cache.serialized_plans.try_emplace(key, std::move(serialized)).first;
    }
    data = plan->second;
  }
  auto graph = std::make_shared<Graph>();
  const std::vector<uint8_t> serialized(data.begin(), data.end());
  auto handle = nvte_get_cudnn_handle();
  // cuDNN warms the plan with its own throwaway capture. Keep that capture off XLA's stream.
  NVTE_CHECK_CUDNN(cudnnSetStream(handle, captureStreamForCurrentDevice()));
  cudnn_frontend::error_t status;
  try {
    status = graph->deserialize(handle, serialized, /*enforce_precompiled=*/true);
  } catch (...) {
    cudnnSetStream(handle, stream);
    throw;
  }
  NVTE_CHECK_CUDNN(cudnnSetStream(handle, stream));
  if (!status.is_good()) throw std::runtime_error(status.get_message());
  cache.device_graphs.emplace(device_key, graph);
  return graph;
}

struct Scalar {
  alignas(16) std::array<uint8_t, 16> value{};
};

const std::vector<Scalar> &GetScalars(ffi::Span<const uint8_t> values) {
  // cuDNN's FP8 GQA reductions can read host scalars after execute returns.
  // Immutable cached storage must also outlive CUDA graph capture and replay.
  const std::string key(values.begin(), values.end());
  static std::mutex mutex;
  static std::unordered_map<std::string, std::vector<Scalar>> cache;
  std::lock_guard<std::mutex> lock(mutex);
  auto [entry, inserted] = cache.try_emplace(key);
  if (inserted) {
    auto &scalars = entry->second;
    scalars.resize(values.size() / 16);
    for (size_t i = 0; i < scalars.size(); ++i) {
      std::copy_n(values.begin() + i * 16, 16, scalars[i].value.begin());
    }
  }
  return entry->second;
}

ffi::Error InitializeGraph(cudaStream_t stream, ffi::RemainingArgs, ffi::RemainingRets,
                           ffi::Dictionary attrs) {
  try {
    GetGraph(stream, attrs);
    return ffi::Error::Success();
  } catch (const std::exception &error) {
    return ffi::Error::Internal(std::string("JAX cuDNN attention initialization: ") + error.what());
  }
}

ffi::Error ExecuteGraph(cudaStream_t stream, ffi::RemainingArgs args, ffi::RemainingRets rets,
                        ffi::Dictionary attrs) {
  try {
    auto graph = GetGraph(stream, attrs);
    auto handle = nvte_get_cudnn_handle();
    NVTE_CHECK_CUDNN(cudnnSetStream(handle, stream));
    auto input_uids = Attribute<ffi::Span<const int64_t>>(attrs, "input_uids");
    auto output_uids = Attribute<ffi::Span<const int64_t>>(attrs, "output_uids");
    auto input_indices = attrs.get<ffi::Span<const int64_t>>("input_indices");
    auto input_offsets = attrs.get<ffi::Span<const int64_t>>("input_offsets");
    auto output_indices = attrs.get<ffi::Span<const int64_t>>("output_indices");
    auto output_offsets = attrs.get<ffi::Span<const int64_t>>("output_offsets");
    auto output_fill_values = attrs.get<ffi::Span<const int64_t>>("output_fill_values");
    if (rets.size() == 0 ||
        (output_fill_values.has_value() && output_fill_values.value().size() != rets.size() - 1)) {
      throw std::runtime_error("Invalid cuDNN output initialization bindings.");
    }
    std::unordered_map<int64_t, void *> pointers;
    for (size_t i = 0; i < input_uids.size(); ++i) {
      const auto index = input_indices.has_value() ? input_indices.value()[i] : i;
      auto buf = args.get<ffi::AnyBuffer>(index);
      if (buf.has_error()) throw std::runtime_error("Invalid cuDNN input buffer binding.");
      auto ptr = static_cast<uint8_t *>(buf.value().untyped_data());
      pointers.emplace(input_uids[i],
                       ptr + (input_offsets.has_value() ? input_offsets.value()[i] : 0));
    }
    for (size_t i = 0; i < rets.size() - 1; ++i) {
      auto buf = rets.get<ffi::AnyBuffer>(i);
      if (buf.has_error()) throw std::runtime_error("Invalid cuDNN output buffer binding.");
      // Negative or absent fill values leave fully written outputs uninitialized.
      const int64_t fill = output_fill_values.has_value() ? output_fill_values.value()[i] : -1;
      if (fill >= 0 && buf.value()->size_bytes()) {
        NVTE_CHECK_CUDA(
            cudaMemsetAsync(buf.value()->untyped_data(), fill, buf.value()->size_bytes(), stream));
      }
    }
    for (size_t i = 0; i < output_uids.size(); ++i) {
      if (output_uids[i] < 0) continue;
      const auto index = output_indices.has_value() ? output_indices.value()[i] : i;
      auto buf = rets.get<ffi::AnyBuffer>(index);
      if (buf.has_error()) throw std::runtime_error("Invalid cuDNN output buffer binding.");
      auto ptr = static_cast<uint8_t *>(buf.value()->untyped_data());
      pointers.emplace(output_uids[i],
                       ptr + (output_offsets.has_value() ? output_offsets.value()[i] : 0));
    }
    auto scalar_uids = Attribute<ffi::Span<const int64_t>>(attrs, "scalar_uids");
    auto scalar_sizes = Attribute<ffi::Span<const int64_t>>(attrs, "scalar_sizes");
    auto scalar_values = Attribute<ffi::Span<const uint8_t>>(attrs, "scalar_values");
    if (scalar_sizes.size() != scalar_uids.size() ||
        scalar_values.size() != scalar_uids.size() * 16) {
      throw std::runtime_error("Invalid cuDNN pass-by-value scalar bindings.");
    }
    const auto &scalars = GetScalars(scalar_values);
    for (size_t i = 0; i < scalars.size(); ++i) {
      if (scalar_sizes[i] < 0 || scalar_sizes[i] > 16) {
        throw std::runtime_error("Invalid cuDNN pass-by-value scalar size.");
      }
      pointers.emplace(scalar_uids[i], const_cast<uint8_t *>(scalars[i].value.data()));
    }
    auto workspace = rets.get<ffi::AnyBuffer>(rets.size() - 1);
    if (workspace.has_error()) throw std::runtime_error("Missing cuDNN graph workspace.");
    auto status = graph->execute(handle, pointers, workspace.value()->untyped_data());
    if (!status.is_good()) throw std::runtime_error(status.get_message());
    NVTE_CHECK_CUDA(cudaGetLastError());
    return ffi::Error::Success();
  } catch (const std::exception &error) {
    return ffi::Error::Internal(std::string("JAX cuDNN attention: ") + error.what());
  }
}

}  // namespace

void RegisterCudnnGraph(int64_t hash0, int64_t hash1, std::string serialized_graph) {
  auto &cache = GetGraphCache();
  std::lock_guard<std::mutex> lock(cache.mutex);
  cache.serialized_plans.try_emplace(GraphKey(hash0, hash1), std::move(serialized_graph));
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(CudnnGraphHandler, ExecuteGraph,
                              xla::ffi::Ffi::Bind()
                                  .Ctx<xla::ffi::PlatformStream<cudaStream_t>>()
                                  .RemainingArgs()
                                  .RemainingRets()
                                  .Attrs(),
                              {xla::ffi::Traits::kCmdBufferCompatible});

XLA_FFI_DEFINE_HANDLER_SYMBOL(CudnnGraphInitializeHandler, InitializeGraph,
                              xla::ffi::Ffi::Bind<xla::ffi::ExecutionStage::kInitialize>()
                                  .Ctx<xla::ffi::PlatformStream<cudaStream_t>>()
                                  .RemainingArgs()
                                  .RemainingRets()
                                  .Attrs());

}  // namespace jax
}  // namespace transformer_engine
