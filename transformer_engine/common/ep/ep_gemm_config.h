/*************************************************************************
 * Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * See LICENSE for license information.
 ************************************************************************/

#ifndef TRANSFORMER_ENGINE_COMMON_EP_EP_GEMM_CONFIG_H_
#define TRANSFORMER_ENGINE_COMMON_EP_EP_GEMM_CONFIG_H_

#include <transformer_engine/transformer_engine.h>
#include <tvm/ffi/any.h>
#include <tvm/ffi/container/array.h>
#include <tvm/ffi/function.h>

#include <cstddef>
#include <cstdint>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <string>
#include <tuple>
#include <unordered_map>

#include "../tvm_ffi_bridge.h"
#include "../util/cuda_runtime.h"

namespace transformer_engine {
namespace ep {

// Rows per GEMM M tile (cluster tile M); the expert alignment equals it.
constexpr size_t kRowsPerTile = 256;
// GEMM CTA tile N; combine readiness flags cover a multiple of it.
constexpr size_t kTileN = 256;
constexpr size_t kClusterSize = 2;
// Cluster extent along N, as CLUSTER_MN[1] of CuTeDSL/ep_gemm/_common.py.
constexpr size_t kClusterTileN = 1;

// FP32 slots per row of the deterministic routing-weight gradient of a GEMM with n columns: one per
// N tile, as _dprob_slots_per_row of CuTeDSL/ep_gemm/dispatch_gemm.py (tiles are scheduled per cluster).
inline size_t dprob_slots_per_row(size_t n) {
  const size_t cluster_cols = kTileN * kClusterTileN;
  return (n + cluster_cols - 1) / cluster_cols * kClusterTileN;
}

// MXFP8 GEMM shape requirements: hidden and ffn dims.
constexpr size_t kMxfp8HiddenMultiple = 512;
constexpr size_t kMxfp8FfnMultiple = 256;

// Signal-aware grouped GEMMs (CuTeDSL via TVM-FFI), keyed by configuration. The first
// get_kernel of a configuration compiles: call it at warmup, outside graph capture.

// Byte offsets inside a GEMM workspace: total size, then the words the entry points reset.
struct WorkspaceLayout {
  size_t total_bytes;
  size_t counter;  // dispatch GEMM, weight gradient: claim counter
  size_t signal;   // dispatch GEMM: tile flags; combine GEMM: column-chunk flags
  size_t state;    // dispatch GEMM: scheduler state
};

// Compiled functions and workspace layouts depend on the architecture of the current device.
inline std::string arch_key() { return "_sm" + std::to_string(cuda::sm_arch()); }

// Cache of compiled TVM-FFI GEMM functions keyed by a configuration string, read under a shared
// lock. The first lookup of a configuration compiles, so warm up outside graph capture.
// Configurations carry sizes that do not fit the 32-bit id of tvm_ffi_bridge::TVMFFIConfigCache.
//
// A miss runs make() under tvm_ffi_bridge::cutedsl_python_mutex() (process-wide; make() calls into
// Python), after looking the key up again: threads missing the same key at once (XLA's per-device
// threads when one process drives several GPUs) run make() once, and the others wait and then
// read the cached value. Only a present value is cached, so a kernel that registers later is
// found; a make() that throws or returns nothing releases the mutex, and the next waiter runs
// make() itself. The map's lock is never held across make(). A waiter holding the GIL releases it
// while it waits (tvm_ffi_bridge::lock_releasing_gil), as make() needs the GIL.
template <typename Value>
class KeyedCache {
 public:
  // Process lifetime, as TVMFFIConfigCache: nothing is destroyed at static teardown.
  static KeyedCache &create() { return *new KeyedCache(); }

  // The value of key, from make() on a miss (see above).
  template <typename Make>
  std::optional<Value> get(const std::string &key, Make &&make) {
    if (std::optional<Value> value = find(key)) {
      return value;
    }
    std::unique_lock<std::recursive_mutex> python_lock(tvm_ffi_bridge::cutedsl_python_mutex(),
                                                       std::defer_lock);
    tvm_ffi_bridge::lock_releasing_gil(&python_lock);
    // Another thread may have made it while this one waited.
    if (std::optional<Value> value = find(key)) {
      return value;
    }
    std::optional<Value> value = make();
    if (!value.has_value()) {
      return value;
    }
    std::unique_lock<std::shared_mutex> lock(mutex_);
    return map_.emplace(key, std::move(*value)).first->second;
  }

 private:
  KeyedCache() = default;

  std::optional<Value> find(const std::string &key) {
    std::shared_lock<std::shared_mutex> lock(mutex_);
    auto it = map_.find(key);
    if (it != map_.end()) {
      return it->second;
    }
    return std::nullopt;
  }

  std::shared_mutex mutex_;
  std::unordered_map<std::string, Value> map_;
};

// Cache key: the prefix, every argument of the configuration, and the device architecture.
template <typename Args>
std::string config_key(const char *prefix, const Args &args) {
  std::string key = prefix;
  std::apply([&](const auto &...value) { ((key += "_" + std::to_string(value)), ...); }, args);
  return key + arch_key();
}

template <typename Config>
std::optional<tvm::ffi::Function> get_cached_kernel(const Config &config) {
  tvm_ffi_bridge::TVMFFICentral &central = tvm_ffi_bridge::TVMFFICentral::getInstance();
  if (!central.get_cutedsl_backend_enabled()) {
    return central.load_tvm_ffi_function(config);
  }
  static auto &cache = KeyedCache<tvm::ffi::Function>::create();
  // A failed compile throws and a missing kernel is not cached; both are retried on the next call.
  // Concurrent first calls compile once (KeyedCache).
  return cache.get(config.to_key(), [&] { return central.load_tvm_ffi_function(config); });
}

// Calls the global function `name` with the configuration's arguments, prefixed by `prefix`.
template <typename Config, typename... Prefix>
std::optional<tvm::ffi::Any> call_entry(const char *name, const Config &config,
                                        const Prefix &...prefix) {
  // Without TVM-FFI the bridge's lookup function pointer is null.
  if (!tvm_ffi_bridge::TVMFFICentral::getInstance().get_tvm_ffi_available()) {
    return std::nullopt;
  }
  auto fn = tvm::ffi::Function::GetGlobal(name);
  if (!fn.has_value()) {
    return std::nullopt;
  }
  return std::apply([&](const auto &...args) { return (*fn)(prefix..., args...); }, config.args());
}

template <typename Config>
bool retrieve_from_python(const Config &config, const std::string &fn_name) {
  auto result = call_entry(Config::kEntrypointName, config, tvm::ffi::String(fn_name));
  return result.has_value() && result->template try_cast<bool>().value_or(false);
}

// The layout entry returns [total, counter, signal, state], [total, signal, entries] or
// [total, counter].
template <typename Config>
std::optional<WorkspaceLayout> query_layout_from_python(const Config &config) {
  auto result = call_entry(Config::kLayoutName, config);
  if (!result.has_value()) {
    return std::nullopt;
  }
  auto offsets = result->template try_cast<tvm::ffi::Array<int64_t>>();
  if (!offsets.has_value()) {
    return std::nullopt;
  }
  const auto at = [&](size_t i) { return static_cast<size_t>((*offsets)[i]); };
  if (offsets->size() == 4) {
    return WorkspaceLayout{at(0), at(1), at(2), at(3)};
  }
  if (offsets->size() == 3) {
    return WorkspaceLayout{at(0), 0, at(1), 0};
  }
  if (offsets->size() == 2) {
    return WorkspaceLayout{at(0), at(1), 0, 0};
  }
  return std::nullopt;
}

// query_layout_from_python, kept per configuration once found.
template <typename Config>
std::optional<WorkspaceLayout> query_layout(const Config &config) {
  static auto &cache = KeyedCache<WorkspaceLayout>::create();
  return cache.get(config.to_key(), [&] { return query_layout_from_python(config); });
}

// GEMM behind the dispatch: waits on the dispatch tile flags.
struct EpDispatchGemmConfig {
  static constexpr const char *kEntrypointName = "get_ep_dispatch_gemm_function";
  static constexpr const char *kLayoutName = "get_ep_dispatch_gemm_workspace_layout";

  size_t rows;  // receive capacity
  size_t k;     // reduction size
  size_t n;     // GEMM output columns
  size_t num_experts;
  int num_clusters;  // persistent clusters beside its NCCL EP call's SMs
  bool backward;  // the second GEMM's data gradient and SwiGLU backward instead of the first GEMM
  NVTEScalingMode scaling_mode;  // operand scaling: delayed for BF16, MXFP8 1D for MXFP8
  size_t token_alignment;        // rows per expert slab are a multiple of it
  // Forward: the dispatch writes the expert offsets and the row total, the entry before the row
  // ends and the row ends, after the caller set them to -1.
  bool device_layout = false;
  // MXFP8 backward: writes the columnwise d and h, the weight gradient operands of the first and
  // second GEMM.
  bool d_col = true;
  bool h = true;
  // Backward: the routing-weight gradient in per-tile slots, summed in a fixed order afterwards.
  bool deterministic = false;
  // The GLU gate and up are whole halves of the GEMM output instead of alternating 32-column
  // blocks.
  bool glu_gate_then_up = false;
  // Dtype of the per-expert row ends (expert token offsets): int32 or int64.
  DType row_ends_dtype = DType::kInt64;

  // In the parameter order of the get_ep_* function of CuTeDSL/ep_gemm/dispatch_gemm.py.
  auto args() const {
    return std::make_tuple(static_cast<int64_t>(rows), static_cast<int64_t>(k),
                           static_cast<int64_t>(n), static_cast<int64_t>(num_experts), num_clusters,
                           backward, static_cast<int64_t>(scaling_mode),
                           static_cast<int64_t>(token_alignment), device_layout, d_col, h,
                           deterministic, glu_gate_then_up, static_cast<int64_t>(row_ends_dtype));
  }

  std::string to_key() const { return config_key("ep_dispatch_gemm", args()); }

  bool retrieve_func_from_python(const std::string &fn_name) const {
    return retrieve_from_python(*this, fn_name);
  }

  std::optional<tvm::ffi::Function> get_kernel() const { return get_cached_kernel(*this); }

  std::optional<WorkspaceLayout> workspace_layout() const { return query_layout(*this); }
};

// GEMM in front of the combine: publishes finished column chunks of its output.
struct EpCombineGemmConfig {
  static constexpr const char *kEntrypointName = "get_ep_combine_gemm_function";
  static constexpr const char *kLayoutName = "get_ep_combine_gemm_workspace_layout";

  size_t rows;  // receive capacity
  size_t k;     // reduction size
  size_t n;     // output columns
  size_t num_experts;
  int num_clusters;  // persistent clusters beside the combine's SMs
  size_t n_chunk;    // columns per readiness flag
  bool dependents_at_entry;
  bool backward;                 // the data gradient of the first GEMM instead of the second GEMM
  NVTEScalingMode scaling_mode;  // operand scaling: delayed for BF16, MXFP8 1D for MXFP8
  // Clusters launched, 0: num_clusters. Those past num_clusters stop after the first chunk.
  int grid_clusters = 0;
  // Dtype of the per-expert row ends (expert token offsets): int32 or int64.
  DType row_ends_dtype = DType::kInt64;

  // In the parameter order of the get_ep_* function of CuTeDSL/ep_gemm/combine_gemm.py.
  auto args() const {
    return std::make_tuple(static_cast<int64_t>(rows), static_cast<int64_t>(k),
                           static_cast<int64_t>(n), static_cast<int64_t>(num_experts), num_clusters,
                           static_cast<int64_t>(n_chunk), dependents_at_entry, backward,
                           static_cast<int64_t>(scaling_mode), grid_clusters,
                           static_cast<int64_t>(row_ends_dtype));
  }

  std::string to_key() const { return config_key("ep_combine_gemm", args()); }

  bool retrieve_func_from_python(const std::string &fn_name) const {
    return retrieve_from_python(*this, fn_name);
  }

  std::optional<tvm::ffi::Function> get_kernel() const { return get_cached_kernel(*this); }

  // total_bytes and the byte offset of signal[]; the other words are unused.
  std::optional<WorkspaceLayout> workspace_layout() const { return query_layout(*this); }
};

// Weight gradient chained behind a backward GEMM: a persistent grid that claims output tiles from
// the workspace counter.
struct EpWgradConfig {
  static constexpr const char *kEntrypointName = "get_ep_wgrad_function";
  static constexpr const char *kLayoutName = "get_ep_wgrad_workspace_layout";

  size_t rows;  // receive capacity
  size_t m;     // rows of each expert's weight gradient
  size_t n;     // columns of each expert's weight gradient
  size_t num_experts;
  int num_clusters;              // persistent clusters
  bool fp32_out;                 // FP32 instead of BF16 weight gradient
  bool accumulate;               // add to the weight gradient instead of writing it
  bool dependents_at_entry;      // let the kernel behind it start at entry
  NVTEScalingMode scaling_mode;  // operand scaling: delayed for BF16, MXFP8 1D for MXFP8
  size_t token_alignment;        // rows per expert slab are a multiple of it
  size_t routed_tokens;          // rows a rank receives at capacity under uniform routing, unpadded
  DType row_ends_dtype = DType::kInt64;  // dtype of the per-expert row ends: int32 or int64

  bool is_mxfp8() const { return scaling_mode == NVTE_MXFP8_1D_SCALING; }

  // In the parameter order of the get_ep_* function of CuTeDSL/ep_gemm/wgrad_gemm.py.
  auto args() const {
    return std::make_tuple(
        static_cast<int64_t>(rows), static_cast<int64_t>(m), static_cast<int64_t>(n),
        static_cast<int64_t>(num_experts), num_clusters, fp32_out, accumulate, dependents_at_entry,
        static_cast<int64_t>(scaling_mode), static_cast<int64_t>(token_alignment),
        static_cast<int64_t>(routed_tokens), static_cast<int64_t>(row_ends_dtype));
  }

  std::string to_key() const { return config_key("ep_wgrad", args()); }

  bool retrieve_func_from_python(const std::string &fn_name) const {
    return retrieve_from_python(*this, fn_name);
  }

  std::optional<tvm::ffi::Function> get_kernel() const { return get_cached_kernel(*this); }

  // total_bytes and the byte offset of the claim counter.
  std::optional<WorkspaceLayout> workspace_layout() const { return query_layout(*this); }
};

}  // namespace ep
}  // namespace transformer_engine

#endif  // TRANSFORMER_ENGINE_COMMON_EP_EP_GEMM_CONFIG_H_
