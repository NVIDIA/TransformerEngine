/*************************************************************************
 * Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * See LICENSE for license information.
 ************************************************************************/

#include <transformer_engine/ep_gemm.h>

#include "../util/logging.h"

#if defined(NVTE_WITH_NCCL_EP) && defined(NVTE_WITH_CUTEDSL)

#include <cuda_runtime.h>
#include <tvm/ffi/error.h>

#include <algorithm>
#include <climits>
#include <cstdlib>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "../cast/mxfp8/requantize_mxfp8_cutedsl.cuh"
#include "../common.h"
#include "../util/cuda_runtime.h"
#include "../util/tensor_utils.h"
#include "ep_backend.h"
#include "ep_gemm_config.h"
#include "ep_gemm_utils.h"
#include "ep_overlap_workspace.h"

namespace ep = transformer_engine::ep;

namespace {

constexpr size_t kWorkspaceAlign = 128;
// What a missing CuTeDSL kernel needs.
constexpr const char* kCutedslNeeds =
    "needs TE built with NVTE_WITH_CUTEDSL=1, NVTE_ENABLE_CUTEDSL_BACKEND=1, NVTE_MOE_OVERLAP=1, "
    "the nvidia-cudnn-frontend package with the EP grouped GEMM kernels, and SM 10.0, 10.3 or 10.7";
using ep::check_ep_expert_token_offsets;
using ep::check_ep_mxfp8_dims;
using ep::ep_overlap_scaling_mode;
using ep::kClusterSize;
using ep::kRowsPerTile;
using ep::kTileN;
using transformer_engine::check_mxfp8;
using transformer_engine::check_vector;
using transformer_engine::DLTensorWrapper;
using transformer_engine::is_mxfp8;
using transformer_engine::wrap_columnwise;
using transformer_engine::wrap_raw;
using transformer_engine::wrap_rowwise;
using transformer_engine::wrap_scales;

size_t align_up(size_t value) {
  return (value + kWorkspaceAlign - 1) / kWorkspaceAlign * kWorkspaceAlign;
}

// Hidden columns per combine flag. configured overrides the default of one NCCL EP push tile
// (1024 bfloat16 elements, or the row when shorter); the last chunk of a row the width does not
// divide is the shorter remainder.
size_t combine_chunk(size_t n, int configured) {
  NVTE_CHECK(n % kTileN == 0, "output columns (", n, ") must be a multiple of ", kTileN);
  if (configured <= 0) return std::min<size_t>(n, 1024);
  const size_t chunk = static_cast<size_t>(configured);
  NVTE_CHECK(chunk >= kTileN && chunk % kTileN == 0, "combine_chunk_hidden (", chunk,
             ") must be a multiple of ", kTileN, " and at least ", kTileN);
  NVTE_CHECK(chunk <= n, "combine_chunk_hidden (", chunk,
             ") must not exceed the hidden dimension (", n, ")");
  return chunk;
}

// Group and layer state checked by every entry point.
struct EpGemmContext {
  ep::EPBackend& backend;
  const NVTEEpGroupConfig& group;
  NVTEEpLayerConfig layer_cfg;
  int num_clusters;
  int all_clusters;  // clusters of every SM
  // max_recv_tokens_per_rank == 0: the caller sized the recv buffers with nvte_ep_prepare.
  bool eager;

  size_t alignment() const { return layer_cfg.dispatch_output_per_expert_alignment; }
  // Rows the dispatch writes per readiness flag and the GEMM waits on.
  size_t signal_unit_tokens() const { return alignment(); }
};

// comm_sms: the group's SM count of the NCCL EP call that the entry point overlaps; the GEMM runs
// on the other SMs.
EpGemmContext make_context(const NVTEEpLayerConfig* layer_cfg, int NVTEEpSmConfig::*comm_sms) {
  const NVTEEpLayerConfig cfg = ep::normalize_layer_config(layer_cfg);
  const size_t alignment = cfg.dispatch_output_per_expert_alignment;
  NVTE_CHECK(alignment == kRowsPerTile, "dispatch_output_per_expert_alignment must be ",
             kRowsPerTile, " for the overlapped ops, got ", alignment);
  ep::EPBackend& backend = ep::EPBackend::get();
  const NVTEEpGroupConfig& group = backend.group_config();
  NVTE_CHECK(group.num_comm_sms > 0, "the overlapped ops need an explicit num_comm_sms");
  NVTE_CHECK(!group.zero_copy, "the overlapped ops do not support zero-copy");
  // The GEMMs take the SMs left beside the ep_bootstrap counts, which these variables would
  // change for the NCCL EP kernels only.
  for (const char* name : {"NCCL_EP_COMM_SMS", "NCCL_EP_DISPATCH_SMS", "NCCL_EP_COMBINE_SMS",
                           "NCCL_EP_DISPATCH_BWD_SMS", "NCCL_EP_COMBINE_BWD_SMS"}) {
    NVTE_CHECK(std::getenv(name) == nullptr,
               "the overlapped ops split the SMs by the ep_bootstrap "
               "counts; unset ",
               name);
  }
  const int sm_count = transformer_engine::cuda::sm_count();
  const int comm_sms_count = group.sm_config.*comm_sms;
  NVTE_CHECK(sm_count - comm_sms_count >= static_cast<int>(kClusterSize), "fewer than ",
             kClusterSize, " SMs left beside the ", comm_sms_count, " communication SMs");
  // The GEMM tails take the clusters of every SM.
  const int max_clusters =
      transformer_engine::cuda::max_active_clusters(static_cast<int>(kClusterSize));
  NVTE_CHECK(max_clusters == sm_count / static_cast<int>(kClusterSize), "the device runs ",
             max_clusters, " clusters of ", kClusterSize, " SMs at once, not ", sm_count, " / ",
             kClusterSize);
  // The dispatch writes one flag per alignment rows and the GEMM waits on it. dispatch_chunk_tokens
  // is a placeholder: the kernel honors only the alignment until it supports coarser granularity.
  const int dispatch_chunk = group.overlap_config.dispatch_chunk_tokens;
  NVTE_CHECK(dispatch_chunk == 0 || static_cast<size_t>(dispatch_chunk) == alignment,
             "dispatch_chunk_tokens (", dispatch_chunk,
             ") is not supported yet: set it to the alignment (", alignment,
             ") or leave it 0 until the dispatch kernel supports coarser granularity");
  EpGemmContext ctx{backend,
                    group,
                    cfg,
                    (sm_count - comm_sms_count) / static_cast<int>(kClusterSize),
                    sm_count / static_cast<int>(kClusterSize),
                    group.max_recv_tokens_per_rank == 0};
  return ctx;
}

// A 2D tensor of the given shape.
void check_2d(const NVTETensor t, size_t rows, size_t cols, const char* name) {
  const NVTEShape shape = nvte_tensor_shape(t);
  NVTE_CHECK(shape.ndim == 2 && shape.data[0] == rows && shape.data[1] == cols, name, " must be [",
             rows, ", ", cols, "]");
}

// Rows: the group capacity, or any multiple of the flag rows in eager mode.
void check_rows(const EpGemmContext& ctx, size_t rows, const char* name) {
  NVTE_CHECK(rows % ctx.signal_unit_tokens() == 0, name, " rows (", rows,
             ") must be a multiple of ", ctx.signal_unit_tokens());
  NVTE_CHECK(ctx.eager || rows == static_cast<size_t>(ctx.group.max_recv_tokens_per_rank), name,
             " has ", rows, " rows, max_recv_tokens_per_rank is ",
             ctx.group.max_recv_tokens_per_rank);
}

// Whether the forward dispatch counts the routing itself and writes the caller's expert layout. As
// NCCL EP's dispatch_pull_count_capable for the overlapped group (pull-push flow in one LSA team):
// not in eager mode and at most 65536 / 32 local experts. Without drops only: with them the
// dispatch reports the pre-drop row total.
bool dispatch_writes_layout(const EpGemmContext& ctx, size_t num_local_experts) {
  return !ctx.eager && !ctx.group.drop_on_overflow && num_local_experts <= 65536 / 32;
}

// The forward combine_gemm GEMM of [rows, k] inputs and n output columns.
ep::EpCombineGemmConfig combine_fwd_config(const EpGemmContext& ctx, size_t rows, size_t k,
                                           size_t n, size_t num_experts,
                                           NVTEScalingMode scaling_mode) {
  return ep::EpCombineGemmConfig{rows,
                                 k,
                                 n,
                                 num_experts,
                                 ctx.num_clusters,
                                 combine_chunk(n, ctx.group.overlap_config.combine_chunk_hidden),
                                 true,
                                 false,
                                 scaling_mode,
                                 ctx.alignment(),
                                 ctx.all_clusters};
}

// The forward dispatch_gemm GEMM of [rows, hidden] tokens and n output columns.
ep::EpDispatchGemmConfig dispatch_fwd_config(const EpGemmContext& ctx, size_t rows, size_t hidden,
                                             size_t n, size_t num_experts,
                                             NVTEScalingMode scaling_mode) {
  return ep::EpDispatchGemmConfig{
      rows,         hidden,           n,
      num_experts,  ctx.num_clusters, false,
      scaling_mode, ctx.alignment(),  dispatch_writes_layout(ctx, num_experts)};
}

// The backward combine_gemm GEMM: the data gradient of [rows, hidden] inputs and ffn output
// columns.
// The routing-weight gradient is summed in a fixed order unless the layer allows atomics.
ep::EpDispatchGemmConfig combine_bwd_config(const EpGemmContext& ctx, size_t rows, size_t hidden,
                                            size_t ffn, size_t num_experts,
                                            NVTEScalingMode scaling_mode) {
  ep::EpDispatchGemmConfig config{
      rows, hidden, ffn, num_experts, ctx.num_clusters, true, scaling_mode, ctx.alignment()};
  config.deterministic = ctx.layer_cfg.allow_nondeterministic == 0;
  return config;
}

// With the weight gradient the dispatch backward starts behind the weight gradient's base, which
// waits for the GEMM to complete: the GEMM publishes nothing and runs in the stock tile order.
bool dispatch_bwd_plain(const EpGemmContext& ctx, bool with_wgrad) {
  return with_wgrad && ctx.num_clusters > 0;
}

// The backward dispatch_gemm GEMM of [rows, k] inputs and hidden output columns. With the weight
// gradient it runs alone on every SM. The combine's chunk schedule is the group's, so peers agree
// on it whether or not this rank computes a weight gradient.
ep::EpCombineGemmConfig dispatch_bwd_config(const EpGemmContext& ctx, size_t rows, size_t k,
                                            size_t hidden, size_t num_experts,
                                            NVTEScalingMode scaling_mode, bool with_wgrad) {
  const bool plain = dispatch_bwd_plain(ctx, with_wgrad);
  const size_t chunk = combine_chunk(hidden, ctx.group.overlap_config.combine_chunk_hidden);
  return ep::EpCombineGemmConfig{rows,
                                 k,
                                 hidden,
                                 num_experts,
                                 with_wgrad ? ctx.all_clusters : ctx.num_clusters,
                                 plain ? 0 : chunk,
                                 !plain,
                                 true,
                                 scaling_mode,
                                 ctx.alignment()};
}

// Per-call scratch for the GEMM's readiness flags and state, sliced from the caller's workspace.
// ScratchLayout is the byte layout; nvte_ep_overlap_workspace_size uses it to size the workspace
// without a buffer, and claim_scratch uses it to resolve the pointers in GemmScratch.
struct ScratchLayout {
  size_t alpha;    // [num_experts] float32 per-expert output scale, set to 1 (reused as norm_const)
  size_t ones;     // [rows] float32 of 1, the probability operand when the GEMM is unweighted
  size_t offsets;  // [num_experts + 1] int64 element offsets of the MXFP8 requant grouped tensor
  size_t wgrad;    // backward weight-gradient accumulation workspace, empty when no weight gradient
  size_t dprob_slots;  // [rows, slots per row] float32 of a deterministic routing-weight gradient
  size_t flags;        // int32 chunk flags of a combine the GEMM does not publish, all ready
  size_t total;        // end offset: the bytes the caller must provide
};

ScratchLayout scratch_layout(size_t gemm_bytes, size_t num_experts, size_t rows, bool unit_probs,
                             size_t wgrad_bytes, size_t dprob_slots_bytes = 0,
                             size_t flag_words = 0) {
  ScratchLayout l;
  l.alpha = align_up(gemm_bytes);
  l.ones = l.alpha + align_up(sizeof(float) * num_experts);
  l.offsets = l.ones + (unit_probs ? align_up(sizeof(float) * rows) : 0);
  l.wgrad = l.offsets + align_up(sizeof(int64_t) * (num_experts + 1));
  l.dprob_slots = l.wgrad + align_up(wgrad_bytes);
  l.flags = l.dprob_slots + align_up(dprob_slots_bytes);
  l.total = l.flags + align_up(sizeof(int32_t) * flag_words);
  return l;
}

// Resolved pointers into the workspace slices, plus the words each launch resets. layout is the
// caller's expert_token_offsets, whose row ends the GEMMs read.
struct GemmScratch {
  uint8_t* base;
  uint8_t* wgrad = nullptr;
  int64_t* layout = nullptr;     // [num_experts + 1]
  float* alpha = nullptr;        // [num_experts]
  float* ones = nullptr;         // [rows]
  float* dprob_slots = nullptr;  // [rows * slots per row] deterministic routing-weight gradient
  int64_t* offsets = nullptr;    // [num_experts + 1] requant grouped-tensor element offsets
  int32_t* signal = nullptr;     // [signal_capacity] readiness flags
  int32_t* flags = nullptr;      // [flag words] chunk flags the GEMM does not publish
  int signal_capacity = 0;
  int num_experts = 0;
  ep::WorkspaceReset reset;
};

GemmScratch claim_scratch(uint8_t* base, size_t workspace_bytes, size_t gemm_bytes,
                          size_t num_experts, size_t rows, bool unit_probs, size_t wgrad_bytes,
                          size_t dprob_slots_bytes = 0, size_t flag_words = 0) {
  const ScratchLayout l = scratch_layout(gemm_bytes, num_experts, rows, unit_probs, wgrad_bytes,
                                         dprob_slots_bytes, flag_words);
  NVTE_CHECK(l.total <= workspace_bytes, "the EP overlap workspace needs ", l.total, " bytes, got ",
             workspace_bytes, "; size it with nvte_ep_overlap_workspace_size");
  GemmScratch scratch{base};
  if (wgrad_bytes > 0) {
    scratch.wgrad = base + l.wgrad;
  }
  if (dprob_slots_bytes > 0) {
    scratch.dprob_slots = reinterpret_cast<float*>(base + l.dprob_slots);
  }
  if (flag_words > 0) {
    scratch.flags = reinterpret_cast<int32_t*>(base + l.flags);
  }
  scratch.alpha = reinterpret_cast<float*>(base + l.alpha);
  scratch.offsets = reinterpret_cast<int64_t*>(base + l.offsets);
  scratch.num_experts = static_cast<int>(num_experts);
  scratch.reset.fill(scratch.alpha, scratch.num_experts, ep::kFillOne);
  if (unit_probs) {
    scratch.ones = reinterpret_cast<float*>(base + l.ones);
    scratch.reset.fill(scratch.ones, static_cast<int>(rows), ep::kFillOne);
  }
  return scratch;
}

// Base pointer and byte capacity of the caller's workspace tensor.
std::pair<uint8_t*, size_t> workspace_span(const NVTETensor workspace) {
  NVTE_CHECK(workspace != nullptr, "the EP overlap ops need a workspace tensor");
  void* const ptr = nvte_tensor_data(workspace);
  NVTE_CHECK(ptr != nullptr && nvte_tensor_type(workspace) == kNVTEByte,
             "the EP overlap workspace must be a non-null uint8 tensor");
  NVTE_CHECK(reinterpret_cast<uintptr_t>(ptr) % kWorkspaceAlign == 0,
             "the EP overlap workspace must be ", kWorkspaceAlign, "-byte aligned");
  return {static_cast<uint8_t*>(ptr), nvte_tensor_numel(workspace)};
}

// Words of a GEMM that waits on the dispatch tile flags: its tile counter, flags and scheduler
// state.
void set_signal_words(GemmScratch& scratch, const ep::WorkspaceLayout& layout, size_t slots) {
  scratch.signal = reinterpret_cast<int32_t*>(scratch.base + layout.signal);
  scratch.signal_capacity = static_cast<int>(slots);
  scratch.reset.fill(scratch.base + layout.counter, 1, ep::kFillZero);
  scratch.reset.fill(scratch.signal, scratch.signal_capacity, ep::kFillMinusOne);
  scratch.reset.fill(scratch.base + layout.state, (layout.total_bytes - layout.state) / 4,
                     ep::kFillZero);
}

// Words of a GEMM that publishes column chunks: its first zeroed_bytes (scheduler words, zero at
// entry) and chunk flags.
void set_chunk_words(GemmScratch& scratch, const ep::WorkspaceLayout& layout, size_t chunks,
                     size_t zeroed_bytes) {
  scratch.signal = reinterpret_cast<int32_t*>(scratch.base + layout.signal);
  scratch.signal_capacity = static_cast<int>(chunks);
  scratch.reset.fill(scratch.base, zeroed_bytes / 4, ep::kFillZero);
  scratch.reset.fill(scratch.signal, scratch.signal_capacity, ep::kFillMinusOne);
}

// Words of a GEMM that publishes nothing: its first gemm_bytes (zero at entry), and the chunk flags
// of the combine behind it, all ready.
void set_published_chunk_words(GemmScratch& scratch, size_t gemm_bytes, size_t chunks) {
  scratch.signal = scratch.flags;
  scratch.signal_capacity = static_cast<int>(chunks);
  scratch.reset.fill(scratch.base, gemm_bytes / 4, ep::kFillZero);
  scratch.reset.fill_iota(scratch.flags, scratch.signal_capacity);
}

// The caller's expert layout the GEMMs read, checked by check_ep_expert_token_offsets.
void set_layout(GemmScratch& scratch, NVTETensor expert_token_offsets) {
  scratch.layout = static_cast<int64_t*>(nvte_tensor_data(expert_token_offsets));
  scratch.reset.layout = scratch.layout;
  scratch.reset.num_experts = scratch.num_experts;
}

// The per-expert row ends operand: the layout past expert 0's start.
DLTensorWrapper wrap_row_ends(const GemmScratch& scratch) {
  return wrap_raw(scratch.layout + 1, kNVTEInt64, scratch.num_experts);
}

// Compiled GEMM and workspace layout of a configuration.
template <typename Config>
tvm::ffi::Function get_gemm(const Config& config, ep::WorkspaceLayout* layout) {
  auto kernel = config.get_kernel();
  NVTE_CHECK(kernel.has_value(), "the EP grouped GEMM is not available: ", kCutedslNeeds);
  const auto offsets = config.workspace_layout();
  NVTE_CHECK(offsets.has_value(), "cannot query the GEMM workspace layout");
  *layout = *offsets;
  return *kernel;
}

// The dispatch GEMM on `clusters` more clusters than the first launch's, which share its workspace.
tvm::ffi::Function get_tail_gemm(ep::EpDispatchGemmConfig config, int clusters,
                                 const ep::WorkspaceLayout& layout, const char* name) {
  config.num_clusters = clusters;
  ep::WorkspaceLayout tail_layout;
  const tvm::ffi::Function tail = get_gemm(config, &tail_layout);
  NVTE_CHECK(tail_layout.total_bytes == layout.total_bytes &&
                 tail_layout.counter == layout.counter && tail_layout.signal == layout.signal &&
                 tail_layout.state == layout.state,
             name, " has another workspace layout");
  return tail;
}

// A weight gradient chained behind a backward GEMM: weight_grad[e] = grad^T x over the rows of
// expert e, written or added to.
struct Wgrad {
  NVTETensor grad;
  NVTETensor x;
  NVTETensor weight_grad;
  ep::EpWgradConfig config;  // each launch sets its clusters and wait options
  ep::WorkspaceLayout layout;
};

// Checks the weight-gradient operands of a backward entry; nullopt without weight_grad. MXFP8
// reads both operands columnwise. signal_unit_tokens: as its launches pass it, which can select
// another kernel and workspace layout.
std::optional<Wgrad> make_wgrad(const EpGemmContext& ctx, NVTETensor grad, NVTETensor x,
                                NVTETensor weight_grad, bool accumulate, size_t rows,
                                size_t num_experts, NVTEScalingMode scaling_mode,
                                size_t signal_unit_tokens = 0) {
  const bool mxfp8 = transformer_engine::is_mxfp8_scaling(scaling_mode);
  if (weight_grad == nullptr) {
    NVTE_CHECK(x == nullptr, "wgrad_input needs weight_grad");
    return std::nullopt;
  }
  NVTE_CHECK(x != nullptr, "weight_grad needs wgrad_input");
  NVTE_CHECK(rows > 0, "the chained weight gradient needs received rows");
  NVTE_CHECK(nvte_tensor_shape(grad).ndim == 2 && nvte_tensor_shape(x).ndim == 2,
             "wgrad_input and the gradient must be 2D");
  const NVTEShape shape = nvte_tensor_shape(weight_grad);
  NVTE_CHECK(shape.ndim == 3 && shape.data[0] == num_experts,
             "weight_grad must be [num_local_experts, m, n]");
  NVTE_CHECK(reinterpret_cast<uintptr_t>(nvte_tensor_data(weight_grad)) % 16 == 0,
             "weight_grad must be 16-byte aligned");
  const size_t m = shape.data[1];
  const size_t n = shape.data[2];
  NVTE_CHECK(nvte_tensor_shape(grad).data[1] == m && nvte_tensor_shape(x).data[0] == rows &&
                 nvte_tensor_shape(x).data[1] == n,
             "weight_grad must be [num_local_experts, ", nvte_tensor_shape(grad).data[1],
             ", n] with wgrad_input [recv_capacity, n]");
  if (mxfp8) {
    check_mxfp8(x, true, "wgrad_input");
    // Both operands are read columnwise: [rows, cols] E4M3 data and rows * cols / 32 scales.
    const auto check_columnwise = [rows](NVTETensor t, size_t cols, const char* name) {
      const NVTEBasicTensor data = nvte_get_tensor_param(t, kNVTEColumnwiseData);
      const NVTEBasicTensor scales = nvte_get_tensor_param(t, kNVTEColumnwiseScaleInv);
      size_t scale_count = 1;
      for (size_t i = 0; i < scales.shape.ndim; ++i) {
        scale_count *= scales.shape.data[i];
      }
      NVTE_CHECK(data.data_ptr != nullptr && scales.data_ptr != nullptr,
                 "the MXFP8 weight gradient needs columnwise ", name, " data and scales");
      NVTE_CHECK(data.shape.ndim == 2 && data.shape.data[0] == rows && data.shape.data[1] == cols,
                 "the columnwise MXFP8 ", name, " must be [", rows, ", ", cols, "]");
      NVTE_CHECK(scale_count == rows * cols / 32, "the columnwise MXFP8 ", name, " needs ",
                 rows * cols / 32, " scales, got ", scale_count);
    };
    check_columnwise(grad, m, "gradient");
    check_columnwise(x, n, "wgrad_input");
  } else {
    NVTE_CHECK(nvte_tensor_type(x) == kNVTEBFloat16, "wgrad_input must be bfloat16");
  }
  const NVTEDType out_type = nvte_tensor_type(weight_grad);
  NVTE_CHECK(out_type == kNVTEBFloat16 || out_type == kNVTEFloat32,
             "weight_grad must be bfloat16 or float32");
  const size_t routed_tokens =
      static_cast<size_t>(ctx.group.max_tokens_per_rank) * ctx.layer_cfg.top_k;
  Wgrad wgrad{grad,
              x,
              weight_grad,
              {rows, m, n, num_experts, 1, out_type == kNVTEFloat32, accumulate, false,
               signal_unit_tokens, scaling_mode, ctx.alignment(), routed_tokens},
              {}};
  const auto layout = wgrad.config.workspace_layout();
  NVTE_CHECK(layout.has_value(), "cannot query the weight-gradient workspace layout");
  wgrad.layout = *layout;
  return wgrad;
}

// One launch of a weight gradient on num_clusters clusters (none: no launch), a programmatic
// dependent of the kernel before it. Launches sharing the call's workspace split the tiles.
// wait_primary_at_start: no load before that kernel completes. signal_unit_tokens (BF16): the
// launch takes the dispatch flags of that many rows each: no load before every flag of the expert
// rows is set, in place of wait_primary_at_start.
void launch_wgrad(const Wgrad& wgrad, const GemmScratch& scratch, int num_clusters,
                  bool wait_primary_at_start, size_t signal_unit_tokens, cudaStream_t stream) {
  if (num_clusters <= 0) {
    return;
  }
  ep::EpWgradConfig config = wgrad.config;
  config.num_clusters = num_clusters;
  config.wait_primary_at_start = wait_primary_at_start;
  config.signal_unit_tokens = signal_unit_tokens;
  ep::WorkspaceLayout layout;
  const tvm::ffi::Function gemm = get_gemm(config, &layout);
  // The call sized the scratch from its base configuration. A base and tail must land on one
  // workspace and the same tile-counter offset so they share one counter instead of each resetting
  // and re-running the whole GEMM.
  NVTE_CHECK(
      layout.total_bytes <= wgrad.layout.total_bytes && layout.counter == wgrad.layout.counter,
      "weight-gradient launches must share one workspace and tile counter");
  auto out = wrap_rowwise(wgrad.weight_grad, false);
  auto row_ends = wrap_row_ends(scratch);
  auto ws = wrap_raw(scratch.wgrad, kNVTEByte, layout.total_bytes);
  // The tile counter the launches share: the caller zeroed it and the kernel does not reset it, so
  // a base and tail into one workspace split one tile list instead of each draining it.
  auto counter = wrap_raw(scratch.wgrad + layout.counter, kNVTEInt32, 1);
  if (config.is_mxfp8()) {
    auto grad = wrap_columnwise(wgrad.grad, true);
    auto x = wrap_columnwise(wgrad.x, true);
    auto grad_scales = wrap_scales(wgrad.grad, true, config.rows, config.m);
    auto x_scales = wrap_scales(wgrad.x, true, config.rows, config.n);
    gemm(&grad, &x, &grad_scales, &x_scales, &out, &row_ends, &ws, &counter,
         static_cast<void*>(stream));
    return;
  }
  auto grad = wrap_rowwise(wgrad.grad, true);
  auto x = wrap_rowwise(wgrad.x, true);
  if (signal_unit_tokens > 0) {
    auto signal = wrap_raw(scratch.signal, kNVTEInt32, config.rows / signal_unit_tokens);
    gemm(&grad, &x, &out, &row_ends, &ws, &counter, &signal, static_cast<void*>(stream));
    return;
  }
  gemm(&grad, &x, &out, &row_ends, &ws, &counter, static_cast<void*>(stream));
}

// The columnwise MXFP8 copy of t's received rows, requantized from its rowwise data and compact
// scales into GEMM-swizzled columnwise scales per expert slab. It runs after the preceding kernel
// on the stream, on every SM. The expert slabs are given by the element offsets reset_workspace
// writes from the expert layout.
void launch_requant(NVTETensor t, const GemmScratch& scratch, size_t rows, size_t cols,
                    size_t num_experts, cudaStream_t stream) {
  using namespace transformer_engine;
  const NVTEBasicTensor row_data{nvte_tensor_data(t), nvte_tensor_type(t), nvte_tensor_shape(t)};
  const NVTEBasicTensor row_sf = nvte_get_tensor_param(t, kNVTERowwiseScaleInv);
  const NVTEBasicTensor col_data = nvte_get_tensor_param(t, kNVTEColumnwiseData);
  const NVTEBasicTensor col_sf = nvte_get_tensor_param(t, kNVTEColumnwiseScaleInv);
  const std::vector<size_t> shape{rows, cols};
  const std::vector<size_t> scale_shape{rows * cols / 32};
  const std::vector<size_t> offset_shape{num_experts + 1};
  GroupedTensorWrapper input(num_experts, shape, NVTE_MXFP8_1D_SCALING);
  input.set_rowwise_data(row_data.data_ptr, static_cast<DType>(row_data.dtype), shape);
  input.set_rowwise_scale_inv(row_sf.data_ptr, DType::kFloat8E8M0, scale_shape);
  input.set_tensor_offsets(scratch.offsets, DType::kInt64, offset_shape);
  GroupedTensorWrapper output(num_experts, shape, NVTE_MXFP8_1D_SCALING);
  output.set_columnwise_data(col_data.data_ptr, static_cast<DType>(col_data.dtype), shape);
  output.set_columnwise_scale_inv(col_sf.data_ptr, DType::kFloat8E8M0, scale_shape);
  output.set_tensor_offsets(scratch.offsets, DType::kInt64, offset_shape);
  output.set_with_gemm_swizzled_scales(true);
  GroupedTensor* const in = convertNVTEGroupedTensorCheck(input.data());
  GroupedTensor* const out = convertNVTEGroupedTensorCheck(output.data());
  const bool ok = cutedsl_backend::mxfp8_requantize_cutedsl(*in, out, nullptr, stream,
                                                            /*force_warp_tile=*/true);
  NVTE_CHECK(ok, "the EP MXFP8 requant is not available: ", kCutedslNeeds);
}

// Bytes of the chained weight-gradient workspace of a backward GEMM over num_experts slabs of
// [m, n], as make_wgrad sizes it; the max over the output precisions, which the query lacks.
size_t wgrad_workspace_bytes(const EpGemmContext& ctx, size_t rows, size_t m, size_t n,
                             size_t num_experts, NVTEScalingMode scaling_mode) {
  const size_t routed_tokens =
      static_cast<size_t>(ctx.group.max_tokens_per_rank) * ctx.layer_cfg.top_k;
  size_t bytes = 0;
  std::string skipped;  // why the last variant was left out
  for (const bool fp32_out : {false, true}) {
    const ep::EpWgradConfig config{rows,
                                   m,
                                   n,
                                   num_experts,
                                   1,
                                   fp32_out,
                                   false,
                                   false,
                                   0,
                                   scaling_mode,
                                   ctx.alignment(),
                                   routed_tokens};
    // The output precision is not known here, so size over both. A variant the device does not
    // support (e.g. the SM 10.7 FP32 MXFP8 weight gradient at or below 256 rows) is rejected with
    // a TVM-FFI error while building its kernel; skip it rather than failing the sizing of a
    // supported call.
    try {
      const auto layout = config.workspace_layout();
      if (layout.has_value()) {
        bytes = std::max(bytes, layout->total_bytes);
      } else {
        skipped = "its workspace layout is not available";
      }
    } catch (const tvm::ffi::Error& e) {
      skipped = e.message();
    }
  }
  NVTE_CHECK(bytes > 0, "no EP weight-gradient GEMM supports weight gradients of [", m, ", ", n,
             "]: ", skipped);
  return bytes;
}

// total_bytes of a GEMM configuration, or a clear error when the kernel is unavailable.
template <typename Config>
size_t gemm_workspace_bytes(const Config& config) {
  const auto layout = config.workspace_layout();
  NVTE_CHECK(layout.has_value(), "the EP grouped GEMM is not available: ", kCutedslNeeds);
  return layout->total_bytes;
}

}  // namespace

extern "C" {

// Returns the max scratch over every op of the group, not per op: the scratch is small, so one
// size that fits any call lets a caller size one workspace instead of querying each op.
size_t nvte_ep_overlap_workspace_size(size_t hidden_dim, size_t ffn_dim, size_t num_local_experts,
                                      size_t recv_capacity, int with_weight_grad, int mxfp8,
                                      const NVTEEpLayerConfig* layer_cfg) {
  NVTE_API_CALL(nvte_ep_overlap_workspace_size);
  using namespace transformer_engine;
  const size_t ne = num_local_experts;
  const size_t rows = recv_capacity;
  const NVTEScalingMode mx = mxfp8 != 0 ? NVTE_MXFP8_1D_SCALING : NVTE_DELAYED_TENSOR_SCALING;
  const bool wg = with_weight_grad != 0;
  size_t need = 0;
  // Largest scratch of a call whose GEMM uses `config`; unit_probs sizes the per-row ones buffer
  // and wgrad the weight-gradient workspace.
  const auto consider = [&](const auto& config, bool unit_probs, size_t wgrad,
                            size_t dprob_slots_bytes = 0, size_t flag_words = 0) {
    need = std::max(need, scratch_layout(gemm_workspace_bytes(config), ne, rows, unit_probs, wgrad,
                                         dprob_slots_bytes, flag_words)
                              .total);
  };

  // Forward dispatch: FC1 + SwiGLU, no weight gradient.
  {
    const EpGemmContext ctx = make_context(layer_cfg, &NVTEEpSmConfig::dispatch_fwd_num_sms);
    consider(dispatch_fwd_config(ctx, rows, hidden_dim, 2 * ffn_dim, ne, mx), false, 0);
  }
  // Forward combine: FC2. Size the unit-probs row buffer, which the MXFP8 path omits.
  {
    const EpGemmContext ctx = make_context(layer_cfg, &NVTEEpSmConfig::combine_fwd_num_sms);
    consider(combine_fwd_config(ctx, rows, ffn_dim, hidden_dim, ne, mx), true, 0);
  }
  // Backward combine: FC2 dgrad + SwiGLU backward, with the FC2 weight gradient [hidden, ffn].
  {
    const EpGemmContext ctx = make_context(layer_cfg, &NVTEEpSmConfig::dispatch_bwd_num_sms);
    const size_t wgrad = wg ? wgrad_workspace_bytes(ctx, rows, hidden_dim, ffn_dim, ne, mx) : 0;
    // The call's mode is not known here, so size both the atomic and the deterministic
    // routing-weight gradient.
    ep::EpDispatchGemmConfig config = combine_bwd_config(ctx, rows, hidden_dim, ffn_dim, ne, mx);
    const size_t slots_bytes = rows * ep::dprob_slots_per_row(ffn_dim) * sizeof(float);
    for (const bool deterministic : {false, true}) {
      config.deterministic = deterministic;
      consider(config, false, wgrad, deterministic ? slots_bytes : 0);
    }
  }
  // Backward dispatch: FC1 dgrad, with the FC1 weight gradient [2 * ffn, hidden].
  {
    const EpGemmContext ctx = make_context(layer_cfg, &NVTEEpSmConfig::combine_bwd_num_sms);
    const bool plain = dispatch_bwd_plain(ctx, wg);
    const size_t chunk = combine_chunk(hidden_dim, ctx.group.overlap_config.combine_chunk_hidden);
    const size_t wgrad = wg ? wgrad_workspace_bytes(ctx, rows, 2 * ffn_dim, hidden_dim, ne, mx) : 0;
    consider(dispatch_bwd_config(ctx, rows, 2 * ffn_dim, hidden_dim, ne, mx, wg), true, wgrad, 0,
             plain ? DIVUP(hidden_dim, chunk) : 0);
  }
  return need;
}

void nvte_ep_dispatch_gemm_fwd(NVTETensor handle_mem, const NVTETensor topk_idx,
                               const NVTETensor tokens, NVTECommWindow tokens_win,
                               const NVTETensor topk_weights, const NVTETensor weight,
                               NVTETensor recv_tokens, NVTETensor recv_topk_weights,
                               NVTETensor gemm_out, NVTETensor act_out,
                               NVTETensor recv_tokens_per_expert, NVTETensor expert_token_offsets,
                               NVTETensor total_recv_tokens, NVTETensor workspace,
                               NVTE_Activation_Type activation, const NVTEEpLayerConfig* layer_cfg,
                               cudaStream_t stream) {
  NVTE_API_CALL(nvte_ep_dispatch_gemm_fwd);
  using namespace transformer_engine;
  NVTE_CHECK(activation == NVTE_Activation_Type::SWIGLU,
             "nvte_ep_dispatch_gemm_fwd supports only the SwiGLU activation");
  const EpGemmContext ctx = make_context(layer_cfg, &NVTEEpSmConfig::dispatch_fwd_num_sms);
  checkCuDriverContext(stream);
  const auto [ws_base, ws_bytes] = workspace_span(workspace);

  NVTE_CHECK(nvte_tensor_shape(tokens).ndim == 2 && nvte_tensor_shape(recv_tokens).ndim == 2 &&
                 nvte_tensor_shape(weight).ndim == 3,
             "tokens and recv_tokens must be 2D and weight [num_local_experts, 2 * ffn_dim, "
             "hidden_dim]");
  const size_t rows = nvte_tensor_shape(recv_tokens).data[0];
  const size_t hidden = nvte_tensor_shape(tokens).data[1];
  const size_t num_experts = nvte_tensor_shape(weight).data[0];
  const size_t n = nvte_tensor_shape(weight).data[1];
  check_rows(ctx, rows, "recv_tokens");
  NVTE_CHECK(nvte_tensor_shape(weight).data[2] == hidden &&
                 nvte_tensor_shape(recv_tokens).data[1] == hidden,
             "weight columns and recv_tokens columns must equal the tokens columns (", hidden, ")");
  NVTE_CHECK(num_experts * ctx.group.ep_size == static_cast<size_t>(ctx.group.num_experts),
             "weight has ", num_experts, " experts, expected num_experts / ep_size = ",
             ctx.group.num_experts / ctx.group.ep_size);
  NVTE_CHECK(n % 2 == 0, "weight rows (", n, ") must be 2 * the act_out columns: SwiGLU");
  check_2d(act_out, rows, n / 2, "act_out");
  check_2d(gemm_out, rows, n, "gemm_out");
  check_ep_expert_token_offsets(expert_token_offsets, num_experts, recv_tokens_per_expert);
  check_vector(recv_topk_weights, rows, kNVTEFloat32, "recv_topk_weights");
  NVTE_CHECK(total_recv_tokens == nullptr || (nvte_tensor_numel(total_recv_tokens) == 1 &&
                                              nvte_tensor_type(total_recv_tokens) == kNVTEInt64),
             "total_recv_tokens must be an int64 tensor of 1 element");
  const NVTEScalingMode scaling_mode = ep_overlap_scaling_mode(tokens);
  const bool mxfp8 = scaling_mode == NVTE_MXFP8_1D_SCALING;
  if (mxfp8) {
    check_mxfp8(tokens, false, "tokens");
    check_mxfp8(recv_tokens, false, "recv_tokens");
    check_mxfp8(weight, true, "weight");
    check_mxfp8(act_out, true, "act_out");
    NVTE_CHECK(nvte_tensor_type(gemm_out) == kNVTEBFloat16, "gemm_out must be bfloat16");
    check_ep_mxfp8_dims(hidden, n / 2);
  } else {
    NVTE_CHECK(
        nvte_tensor_type(tokens) == kNVTEBFloat16 && nvte_tensor_type(weight) == kNVTEBFloat16,
        "tokens and weight must be bfloat16 or MXFP8");
  }

  // The GEMM runs beside the dispatch, and its tail on the SMs the dispatch frees. Both launches
  // claim tiles from one workspace.
  ep::WorkspaceLayout layout;
  const ep::EpDispatchGemmConfig config =
      dispatch_fwd_config(ctx, rows, hidden, n, num_experts, scaling_mode);
  // No count exchange before the dispatch when the dispatch writes the GEMM's expert layout.
  const bool device_layout = config.device_layout;
  std::vector<tvm::ffi::Function> gemms{get_gemm(config, &layout)};
  const int tail_clusters = ctx.all_clusters - ctx.num_clusters;
  if (tail_clusters > 0) {
    gemms.push_back(get_tail_gemm(config, tail_clusters, layout, "the GEMM tail"));
  }
  GemmScratch scratch =
      claim_scratch(ws_base, ws_bytes, layout.total_bytes, num_experts, rows, false, 0);
  set_signal_words(scratch, layout, rows / ctx.signal_unit_tokens());
  // NCCL EP writes the expert starts, layout[0, num_experts), and the padded counts.
  set_layout(scratch, expert_token_offsets);
  TensorWrapper offsets(scratch.layout, std::vector<size_t>{num_experts}, DType::kInt64);

  // The dispatch publishes one flag per slot of rows; the GEMM behind it consumes ready tiles.
  TensorWrapper signal(scratch.signal,
                       std::vector<size_t>{static_cast<size_t>(scratch.signal_capacity)},
                       DType::kInt32);
  const ep::EpSignal dispatch_signal{signal.data(), ctx.signal_unit_tokens()};
  NVTECommWindow no_window{};
  if (device_layout) {
    // Flags, scheduler state and unset layout entries, before the dispatch that sets them. The
    // fused dispatch writes the starts and the padded counts in one scan, and the num total recv
    // tokens after them, final as it does not run with drops.
    scratch.reset.fill(scratch.layout, static_cast<int>((num_experts + 1) * 2),
                       ep::kFillMinusOne);  // in int32 words
    ep::reset_workspace(scratch.reset, stream);
    TensorWrapper total(scratch.layout + num_experts, std::vector<size_t>{1}, DType::kInt64);
    ctx.backend.prepare_and_dispatch(handle_mem, topk_idx, tokens, tokens_win, topk_weights,
                                     no_window, recv_tokens, no_window, recv_topk_weights,
                                     no_window, recv_tokens_per_expert, total.data(),
                                     offsets.data(), &dispatch_signal, ctx.layer_cfg, stream);
  } else {
    // Capacity mode runs the routing prepare; eager mode ran nvte_ep_prepare already.
    if (!ctx.eager) {
      ctx.backend.prepare(handle_mem, topk_idx, recv_tokens_per_expert, total_recv_tokens,
                          offsets.data(), ctx.layer_cfg, stream);
    }
    // Flags, scheduler state and the final post-drop num total recv tokens, from NCCL EP's
    // post-drop starts and counts, before the dispatch that sets the flags.
    scratch.reset.counts = static_cast<const int64_t*>(nvte_tensor_data(recv_tokens_per_expert));
    ep::reset_workspace(scratch.reset, stream);
    ctx.backend.dispatch(handle_mem, topk_idx, tokens, tokens_win, topk_weights, no_window,
                         recv_tokens, no_window, recv_topk_weights, no_window, &dispatch_signal,
                         ctx.layer_cfg, stream);
  }

  // The GEMM is a programmatic dependent of the dispatch: tiles start as their flags are set. The
  // tail is the GEMM's programmatic dependent.
  auto a = wrap_rowwise(recv_tokens, true);
  auto b = wrap_rowwise(weight, false);
  auto c = wrap_rowwise(gemm_out, true);
  auto d = wrap_rowwise(act_out, true);
  auto row_ends = wrap_row_ends(scratch);
  auto alpha = wrap_raw(scratch.alpha, kNVTEFloat32, num_experts);
  auto ws = wrap_raw(scratch.base, kNVTEByte, layout.total_bytes);
  if (mxfp8) {
    auto sfb = wrap_scales(weight, false, num_experts * n, hidden);
    auto sfa = wrap_scales(recv_tokens, false, rows, hidden);
    auto sfd = wrap_scales(act_out, false, rows, n / 2);
    auto norm_const = wrap_raw(scratch.alpha, kNVTEFloat32, 1);
    for (const tvm::ffi::Function& gemm : gemms) {
      gemm(&a, &b, &sfb, &sfa, &c, &d, &sfd, &row_ends, &alpha, &norm_const, &ws,
           static_cast<void*>(stream));
    }
  } else {
    auto prob = wrap_rowwise(recv_topk_weights, false);
    for (const tvm::ffi::Function& gemm : gemms) {
      gemm(&a, &b, &c, &d, &row_ends, &alpha, &prob, &ws, static_cast<void*>(stream));
    }
  }
  // The layout the dispatch wrote ends in the recv total; no row drops in this mode. It follows
  // the GEMM launches so that it does not sit between the dispatch and its programmatic dependent.
  if (device_layout && total_recv_tokens != nullptr) {
    NVTE_CHECK_CUDA(cudaMemcpyAsync(nvte_tensor_data(total_recv_tokens),
                                    scratch.layout + num_experts, sizeof(int64_t),
                                    cudaMemcpyDefault, stream));
  }
}

void nvte_ep_combine_gemm_fwd(NVTETensor handle_mem, const NVTETensor gemm_in,
                              const NVTETensor recv_topk_weights,
                              const NVTETensor expert_token_offsets, const NVTETensor weight,
                              NVTETensor expert_out, NVTETensor result, NVTETensor workspace,
                              const NVTEEpLayerConfig* layer_cfg, cudaStream_t stream) {
  NVTE_API_CALL(nvte_ep_combine_gemm_fwd);
  using namespace transformer_engine;
  const EpGemmContext ctx = make_context(layer_cfg, &NVTEEpSmConfig::combine_fwd_num_sms);
  checkCuDriverContext(stream);
  const auto [ws_base, ws_bytes] = workspace_span(workspace);

  NVTE_CHECK(nvte_tensor_shape(gemm_in).ndim == 2 && nvte_tensor_shape(weight).ndim == 3,
             "gemm_in must be 2D and weight [num_local_experts, hidden_dim, ffn_dim]");
  const size_t rows = nvte_tensor_shape(gemm_in).data[0];
  const size_t k = nvte_tensor_shape(gemm_in).data[1];
  const size_t num_experts = nvte_tensor_shape(weight).data[0];
  const size_t n = nvte_tensor_shape(weight).data[1];
  check_rows(ctx, rows, "gemm_in");
  NVTE_CHECK(nvte_tensor_shape(weight).data[2] == k, "weight columns must equal gemm_in columns");
  check_2d(expert_out, rows, n, "expert_out");
  NVTE_CHECK(nvte_tensor_shape(result).ndim == 2 && nvte_tensor_shape(result).data[1] == n,
             "result must be [T, ", n, "]");
  const NVTEScalingMode scaling_mode = ep_overlap_scaling_mode(gemm_in);
  const bool mxfp8 = scaling_mode == NVTE_MXFP8_1D_SCALING;
  if (mxfp8) {
    check_mxfp8(gemm_in, true, "gemm_in");
    check_mxfp8(weight, true, "weight");
    check_ep_mxfp8_dims(n, k);
  } else {
    NVTE_CHECK(
        nvte_tensor_type(gemm_in) == kNVTEBFloat16 && nvte_tensor_type(weight) == kNVTEBFloat16,
        "gemm_in and weight must be bfloat16 or MXFP8");
  }
  check_ep_expert_token_offsets(expert_token_offsets, num_experts);
  const bool weighted = recv_topk_weights != nullptr;
  NVTE_CHECK(!weighted || (nvte_tensor_type(recv_topk_weights) == kNVTEFloat32 &&
                           nvte_tensor_numel(recv_topk_weights) == rows),
             "recv_topk_weights must be float32 [recv_capacity]");

  // The GEMM launches on every SM; the clusters past those beside the combine stop after the
  // first chunk and leave their SMs to the combine.
  ep::WorkspaceLayout layout;
  const ep::EpCombineGemmConfig config =
      combine_fwd_config(ctx, rows, k, n, num_experts, scaling_mode);
  const size_t n_chunk = config.n_chunk;
  const tvm::ffi::Function gemm = get_gemm(config, &layout);
  // Own workspace for the signal, scheduler and alpha words; the expert layout is the caller's
  // expert_token_offsets the dispatch wrote.
  GemmScratch scratch =
      claim_scratch(ws_base, ws_bytes, layout.total_bytes, num_experts, rows, !weighted, 0);
  set_chunk_words(scratch, layout, DIVUP(n, n_chunk), layout.signal);
  set_layout(scratch, expert_token_offsets);
  ep::reset_workspace(scratch.reset, stream);

  // The GEMM fills the flags; the combine is its programmatic dependent.
  auto a = wrap_rowwise(gemm_in, true);
  auto b = wrap_rowwise(weight, false);
  auto d = wrap_rowwise(expert_out, true);
  auto row_ends = wrap_row_ends(scratch);
  auto alpha = wrap_raw(scratch.alpha, kNVTEFloat32, num_experts);
  auto prob = weighted ? wrap_rowwise(recv_topk_weights, false)
                       : wrap_raw(scratch.ones, kNVTEFloat32, rows);
  auto ws = wrap_raw(scratch.base, kNVTEByte, layout.total_bytes);
  if (mxfp8) {
    auto sfb = wrap_scales(weight, false, num_experts * n, k);
    auto sfa = wrap_scales(gemm_in, false, rows, k);
    gemm(&a, &b, &sfb, &sfa, &d, &row_ends, &alpha, &prob, &ws, static_cast<void*>(stream));
  } else {
    gemm(&a, &b, &d, &row_ends, &alpha, &prob, &ws, static_cast<void*>(stream));
  }

  NVTECommWindow no_window{};
  TensorWrapper signal(scratch.base + layout.signal, std::vector<size_t>{DIVUP(n, n_chunk)},
                       DType::kInt32);
  const ep::EpSignal combine_signal{signal.data(), n_chunk};
  ctx.backend.combine(handle_mem, expert_out, no_window, result, &combine_signal, ctx.layer_cfg,
                      stream);
}

void nvte_ep_combine_gemm_bwd(
    NVTETensor handle_mem, const NVTETensor grad_result, NVTECommWindow grad_result_win,
    const NVTETensor gemm_out, const NVTETensor recv_topk_weights,
    const NVTETensor expert_token_offsets, const NVTETensor weight, const NVTETensor wgrad_input,
    NVTETensor grad_expert_out, NVTETensor grad_gemm_out, NVTETensor grad_recv_topk_weights,
    NVTETensor act_out, NVTETensor weight_grad, int accumulate_weight_grad, NVTETensor workspace,
    NVTE_Activation_Type activation, const NVTEEpLayerConfig* layer_cfg, cudaStream_t stream) {
  NVTE_API_CALL(nvte_ep_combine_gemm_bwd);
  using namespace transformer_engine;
  NVTE_CHECK(activation == NVTE_Activation_Type::SWIGLU,
             "nvte_ep_combine_gemm_bwd supports only the SwiGLU activation");
  const EpGemmContext ctx = make_context(layer_cfg, &NVTEEpSmConfig::dispatch_bwd_num_sms);
  checkCuDriverContext(stream);
  const auto [ws_base, ws_bytes] = workspace_span(workspace);

  NVTE_CHECK(nvte_tensor_shape(grad_expert_out).ndim == 2 && nvte_tensor_shape(weight).ndim == 3,
             "grad_expert_out must be 2D and weight [num_local_experts, hidden_dim, ffn_dim]");
  const size_t rows = nvte_tensor_shape(grad_expert_out).data[0];
  const size_t hidden = nvte_tensor_shape(grad_expert_out).data[1];
  const size_t num_experts = nvte_tensor_shape(weight).data[0];
  const size_t ffn = nvte_tensor_shape(weight).data[2];
  check_rows(ctx, rows, "grad_expert_out");
  NVTE_CHECK(nvte_tensor_shape(weight).data[1] == hidden,
             "weight must be [experts, hidden, ffn] with hidden the grad_expert_out columns");
  check_2d(gemm_out, rows, 2 * ffn, "gemm_out");
  check_2d(grad_gemm_out, rows, 2 * ffn, "grad_gemm_out");
  NVTE_CHECK(
      nvte_tensor_shape(grad_result).ndim == 2 && nvte_tensor_shape(grad_result).data[1] == hidden,
      "grad_result must be [T, ", hidden, "]");
  NVTE_CHECK(nvte_tensor_type(gemm_out) == kNVTEBFloat16, "gemm_out must be bfloat16");
  const NVTEScalingMode scaling_mode = ep_overlap_scaling_mode(grad_result);
  const bool mxfp8 = scaling_mode == NVTE_MXFP8_1D_SCALING;
  if (mxfp8) {
    check_mxfp8(grad_result, false, "grad_result");
    check_mxfp8(grad_expert_out, false, "grad_expert_out");
    check_mxfp8(weight, true, "weight");
    check_mxfp8(grad_gemm_out, true, "grad_gemm_out");
    if (act_out != nullptr) {
      check_mxfp8(act_out, true, "act_out");
      NVTE_CHECK(nvte_tensor_shape(act_out).data[1] == ffn, "act_out must have ffn columns");
    }
    NVTE_CHECK(act_out != nullptr || weight_grad == nullptr,
               "the MXFP8 weight gradient reads the act_out this call writes");
    check_ep_mxfp8_dims(hidden, ffn);
  } else {
    NVTE_CHECK(
        nvte_tensor_type(grad_result) == kNVTEBFloat16 && nvte_tensor_type(weight) == kNVTEBFloat16,
        "grad_result and weight must be bfloat16 or MXFP8");
    NVTE_CHECK(act_out == nullptr, "act_out is written for MXFP8 only");
  }
  check_ep_expert_token_offsets(expert_token_offsets, num_experts);
  check_vector(recv_topk_weights, rows, kNVTEFloat32, "recv_topk_weights");
  check_vector(grad_recv_topk_weights, rows, kNVTEFloat32, "grad_recv_topk_weights");

  // The MXFP8 weight gradient reads the columnwise grad_expert_out that this call writes.
  const bool requant =
      mxfp8 && nvte_get_tensor_param(grad_expert_out, kNVTEColumnwiseData).data_ptr != nullptr;
  NVTE_CHECK(!mxfp8 || weight_grad == nullptr || requant,
             "the MXFP8 weight gradient needs the columnwise grad_expert_out");
  // The BF16 weight gradient takes the dispatch flags.
  const size_t wgrad_signal_tokens = mxfp8 ? 0 : ctx.signal_unit_tokens();
  const std::optional<Wgrad> wgrad =
      make_wgrad(ctx, grad_expert_out, wgrad_input, weight_grad, accumulate_weight_grad, rows,
                 num_experts, scaling_mode, wgrad_signal_tokens);

  ep::WorkspaceLayout layout;
  ep::EpDispatchGemmConfig config =
      combine_bwd_config(ctx, rows, hidden, ffn, num_experts, scaling_mode);
  // MXFP8: the columnwise grad_gemm_out and act_out are written when set.
  config.d_col =
      mxfp8 && nvte_get_tensor_param(grad_gemm_out, kNVTEColumnwiseData).data_ptr != nullptr;
  config.h = act_out != nullptr;
  // The GEMM writes each row's routing-weight gradient into one slot per output tile, which a
  // kernel after the weight gradient sums in a fixed order; or adds it atomically.
  const size_t dprob_slots_per_row = ep::dprob_slots_per_row(ffn);
  NVTE_CHECK(rows * dprob_slots_per_row <= static_cast<size_t>(INT_MAX),
             "too many routing-weight gradient slots: ", rows, " x ", dprob_slots_per_row);
  const size_t dprob_slots_bytes =
      config.deterministic ? rows * dprob_slots_per_row * sizeof(float) : 0;
  tvm::ffi::Function gemm = get_gemm(config, &layout);
  GemmScratch scratch =
      claim_scratch(ws_base, ws_bytes, layout.total_bytes, num_experts, rows, false,
                    wgrad ? wgrad->layout.total_bytes : 0, dprob_slots_bytes);
  set_signal_words(scratch, layout, rows / ctx.signal_unit_tokens());
  if (wgrad) {
    scratch.reset.fill(scratch.wgrad + wgrad->layout.counter, 1, ep::kFillZero);
  }
  if (config.deterministic) {
    scratch.reset.fill(scratch.dprob_slots, static_cast<int>(rows * dprob_slots_per_row),
                       ep::kFillZero);
  } else {
    // The GEMM adds each row's routing-weight gradient into grad_recv_topk_weights.
    scratch.reset.fill(nvte_tensor_data(grad_recv_topk_weights), static_cast<int>(rows),
                       ep::kFillZero);
  }
  set_layout(scratch, expert_token_offsets);
  if (requant) {
    scratch.reset.offsets = scratch.offsets;
    scratch.reset.offsets_cols = static_cast<int64_t>(hidden);
  }
  ep::reset_workspace(scratch.reset, stream);

  // The reverse dispatch publishes one flag per slot; the GEMM consumes ready tiles.
  TensorWrapper signal(scratch.signal,
                       std::vector<size_t>{static_cast<size_t>(scratch.signal_capacity)},
                       DType::kInt32);
  const ep::EpSignal dispatch_signal{signal.data(), ctx.signal_unit_tokens()};
  NVTECommWindow no_window{};
  ctx.backend.combine_bwd(handle_mem, grad_result, grad_result_win, grad_expert_out, no_window,
                          &dispatch_signal, ctx.layer_cfg, stream);

  // FC2 data gradient with the SwiGLU backward in its epilogue.
  auto a = wrap_rowwise(grad_expert_out, true);
  auto c = wrap_rowwise(gemm_out, true);
  auto d = wrap_rowwise(grad_gemm_out, true);
  auto dprob = config.deterministic
                   ? wrap_raw(scratch.dprob_slots, kNVTEFloat32, rows * dprob_slots_per_row)
                   : wrap_rowwise(grad_recv_topk_weights, false);
  // Sums the slots once the GEMM and its tail complete: stream order, after everything launched.
  const auto reduce_dprob = [&] {
    if (config.deterministic) {
      ep::reduce_dprob_slots(scratch.dprob_slots,
                             static_cast<float*>(nvte_tensor_data(grad_recv_topk_weights)),
                             static_cast<int>(rows), static_cast<int>(dprob_slots_per_row), stream);
    }
  };
  auto row_ends = wrap_row_ends(scratch);
  auto alpha = wrap_raw(scratch.alpha, kNVTEFloat32, num_experts);
  auto prob = wrap_rowwise(recv_topk_weights, false);
  auto ws = wrap_raw(scratch.base, kNVTEByte, layout.total_bytes);
  if (mxfp8) {
    // The columnwise forward weight; the epilogue also recomputes act_out columnwise.
    auto b = wrap_columnwise(weight, false);
    auto sfb = wrap_scales(weight, true, num_experts * hidden, ffn);
    auto sfa = wrap_scales(grad_expert_out, false, rows, hidden);
    // An output that is not written passes as None.
    DLTensorWrapper d_col, sfd_col, h, sfh_col;
    if (config.d_col) {
      d_col = wrap_columnwise(grad_gemm_out, true);
      sfd_col = wrap_scales(grad_gemm_out, true, rows, 2 * ffn);
    }
    if (config.h) {
      h = wrap_columnwise(act_out, true);
      sfh_col = wrap_scales(act_out, true, rows, ffn);
    }
    auto sfd_row = wrap_scales(grad_gemm_out, false, rows, 2 * ffn);
    auto norm_const = wrap_raw(scratch.alpha, kNVTEFloat32, 1);
    gemm(&a, &b, &sfb, &sfa, &c, &d, &d_col, &sfd_row, &sfd_col, &h, &sfh_col, &dprob, &row_ends,
         &alpha, &prob, &norm_const, &ws, static_cast<void*>(stream));
    // Its tail on the SMs the reverse dispatch frees takes the tiles the GEMM has not claimed.
    const int tail_clusters = ctx.all_clusters - ctx.num_clusters;
    if (tail_clusters > 0) {
      const tvm::ffi::Function tail = get_tail_gemm(config, tail_clusters, layout, "the dGLU tail");
      tail(&a, &b, &sfb, &sfa, &c, &d, &d_col, &sfd_row, &sfd_col, &h, &sfh_col, &dprob, &row_ends,
           &alpha, &prob, &norm_const, &ws, static_cast<void*>(stream));
    }
    // The columnwise grad_expert_out, on every SM once the GEMM and its tail complete: only then
    // are all rows delivered, and it takes no per-tile readiness signal.
    if (requant) {
      launch_requant(grad_expert_out, scratch, rows, hidden, num_experts, stream);
    }
    // The weight gradient once the GEMM and the requant complete: its base, which then lets its
    // tail in. An added or FP32 one runs on every SM: its kernel launches a helper kernel in front,
    // so a tail would wait for the base to complete.
    if (wgrad) {
      // As wgrad_gemm.build_kernel: the dense kernel implements every MXFP8 shape TE takes, so
      // only these get the stock kernel.
      const bool helper = wgrad->config.accumulate || wgrad->config.fp32_out;
      const int base_clusters = helper ? ctx.all_clusters : ctx.num_clusters;
      launch_wgrad(*wgrad, scratch, base_clusters, true, 0, stream);
      launch_wgrad(*wgrad, scratch, ctx.all_clusters - base_clusters, false, 0, stream);
    }
    reduce_dprob();
    return;
  }
  auto b = wrap_rowwise(weight, false);
  gemm(&a, &b, &c, &d, &dprob, &row_ends, &alpha, &prob, &ws, static_cast<void*>(stream));
  // The weight gradient on every SM: beside the GEMM, each tile once the dispatch flags of its rows
  // are set.
  if (wgrad) {
    launch_wgrad(*wgrad, scratch, ctx.all_clusters, true, wgrad_signal_tokens, stream);
  }
  reduce_dprob();
}

void nvte_ep_dispatch_gemm_bwd(NVTETensor handle_mem, const NVTETensor grad_gemm_out,
                               const NVTETensor grad_recv_topk_weights,
                               const NVTETensor expert_token_offsets, const NVTETensor weight,
                               const NVTETensor wgrad_input, NVTETensor grad_recv_tokens,
                               NVTETensor grad_tokens, NVTETensor grad_topk_weights,
                               NVTETensor weight_grad, int accumulate_weight_grad,
                               NVTETensor workspace, const NVTEEpLayerConfig* layer_cfg,
                               cudaStream_t stream) {
  NVTE_API_CALL(nvte_ep_dispatch_gemm_bwd);
  using namespace transformer_engine;
  const EpGemmContext ctx = make_context(layer_cfg, &NVTEEpSmConfig::combine_bwd_num_sms);
  checkCuDriverContext(stream);
  const auto [ws_base, ws_bytes] = workspace_span(workspace);

  NVTE_CHECK(nvte_tensor_shape(grad_gemm_out).ndim == 2 &&
                 nvte_tensor_shape(grad_recv_tokens).ndim == 2 &&
                 nvte_tensor_shape(weight).ndim == 3,
             "grad_gemm_out and grad_recv_tokens must be 2D and weight [num_local_experts, "
             "2 * ffn_dim, hidden_dim]");
  const size_t rows = nvte_tensor_shape(grad_gemm_out).data[0];
  const size_t k = nvte_tensor_shape(grad_gemm_out).data[1];
  const size_t hidden = nvte_tensor_shape(grad_recv_tokens).data[1];
  const size_t num_experts = nvte_tensor_shape(weight).data[0];
  check_rows(ctx, rows, "grad_gemm_out");
  NVTE_CHECK(nvte_tensor_shape(weight).data[1] == k && nvte_tensor_shape(weight).data[2] == hidden,
             "weight must be [experts, 2 * ffn, hidden]");
  check_2d(grad_recv_tokens, rows, hidden, "grad_recv_tokens");
  NVTE_CHECK(
      nvte_tensor_shape(grad_tokens).ndim == 2 && nvte_tensor_shape(grad_tokens).data[1] == hidden,
      "grad_tokens must be [T, ", hidden, "]");
  check_ep_expert_token_offsets(expert_token_offsets, num_experts);
  check_vector(grad_recv_topk_weights, rows, kNVTEFloat32, "grad_recv_topk_weights");
  const NVTEScalingMode scaling_mode = ep_overlap_scaling_mode(grad_gemm_out);
  const bool mxfp8 = scaling_mode == NVTE_MXFP8_1D_SCALING;
  if (mxfp8) {
    check_mxfp8(grad_gemm_out, true, "grad_gemm_out");
    check_mxfp8(weight, true, "weight");
    NVTE_CHECK(nvte_tensor_type(grad_recv_tokens) == kNVTEBFloat16,
               "grad_recv_tokens must be bfloat16");
    check_ep_mxfp8_dims(hidden, k / 2);
  } else {
    NVTE_CHECK(nvte_tensor_type(grad_gemm_out) == kNVTEBFloat16 &&
                   nvte_tensor_type(weight) == kNVTEBFloat16,
               "grad_gemm_out and weight must be bfloat16 or MXFP8");
  }
  const std::optional<Wgrad> wgrad =
      make_wgrad(ctx, grad_gemm_out, wgrad_input, weight_grad, accumulate_weight_grad, rows,
                 num_experts, scaling_mode);
  // MXFP8: the call writes the columnwise wgrad_input from its rowwise data when that is set.
  const bool requant =
      wgrad && mxfp8 && nvte_get_tensor_param(wgrad_input, kNVTERowwiseData).data_ptr != nullptr;
  // The one flag of the whole row of a plain GEMM is reset to 0, published.
  const bool plain = dispatch_bwd_plain(ctx, wgrad.has_value());
  const size_t chunk = combine_chunk(hidden, ctx.group.overlap_config.combine_chunk_hidden);
  const size_t num_chunks = DIVUP(hidden, chunk);

  // With the weight gradient the weight gradient runs beside the dispatch backward.
  ep::WorkspaceLayout layout;
  const ep::EpCombineGemmConfig config =
      dispatch_bwd_config(ctx, rows, k, hidden, num_experts, scaling_mode, wgrad.has_value());
  const tvm::ffi::Function gemm = get_gemm(config, &layout);
  GemmScratch scratch =
      claim_scratch(ws_base, ws_bytes, layout.total_bytes, num_experts, rows, true,
                    wgrad ? wgrad->layout.total_bytes : 0, 0, plain ? num_chunks : 0);
  if (plain) {
    set_published_chunk_words(scratch, layout.total_bytes, num_chunks);
  } else {
    set_chunk_words(scratch, layout, num_chunks, layout.signal);
  }
  if (wgrad) {
    scratch.reset.fill(scratch.wgrad + wgrad->layout.counter, 1, ep::kFillZero);
  }
  set_layout(scratch, expert_token_offsets);
  if (requant) {
    scratch.reset.offsets = scratch.offsets;
    scratch.reset.offsets_cols = static_cast<int64_t>(hidden);
  }
  ep::reset_workspace(scratch.reset, stream);
  // The columnwise wgrad_input, before the GEMM. It reads the resident dispatched tokens, so it
  // needs no readiness signal.
  if (requant) {
    launch_requant(wgrad_input, scratch, rows, hidden, num_experts, stream);
  }

  // The GEMM fills the flags; the dispatch backward is its programmatic dependent.
  auto a = wrap_rowwise(grad_gemm_out, true);
  auto d = wrap_rowwise(grad_recv_tokens, true);
  auto row_ends = wrap_row_ends(scratch);
  auto alpha = wrap_raw(scratch.alpha, kNVTEFloat32, num_experts);
  auto prob = wrap_raw(scratch.ones, kNVTEFloat32, rows);
  auto ws = wrap_raw(scratch.base, kNVTEByte, layout.total_bytes);
  if (mxfp8) {
    // The columnwise forward weight.
    auto b = wrap_columnwise(weight, false);
    auto sfb = wrap_scales(weight, true, num_experts * k, hidden);
    auto sfa = wrap_scales(grad_gemm_out, false, rows, k);
    gemm(&a, &b, &sfb, &sfa, &d, &row_ends, &alpha, &prob, &ws, static_cast<void*>(stream));
  } else {
    auto b = wrap_rowwise(weight, false);
    gemm(&a, &b, &d, &row_ends, &alpha, &prob, &ws, static_cast<void*>(stream));
  }
  // The weight gradient starts once the GEMM completes and lets the dispatch backward in. The
  // dispatch backward completes after it, so a launch behind them would find no tiles left.
  if (wgrad) {
    launch_wgrad(*wgrad, scratch, ctx.num_clusters, true, 0, stream);
  }

  NVTECommWindow no_window{};
  TensorWrapper signal(scratch.signal, std::vector<size_t>{num_chunks}, DType::kInt32);
  const ep::EpSignal combine_signal{signal.data(), chunk};
  ctx.backend.dispatch_bwd(handle_mem, grad_recv_tokens, no_window, grad_recv_topk_weights,
                           no_window, grad_tokens, grad_topk_weights, &combine_signal,
                           ctx.layer_cfg, stream);
}

}  // extern "C"

#else  // !(NVTE_WITH_NCCL_EP && NVTE_WITH_CUTEDSL): throwing stubs.

namespace {
[[noreturn]] void ep_gemm_not_built() {
  NVTE_ERROR(
      "The EP grouped GEMMs need TransformerEngine built with NVTE_WITH_NCCL_EP=1 and "
      "NVTE_WITH_CUTEDSL=1.");
}
}  // namespace

extern "C" {

size_t nvte_ep_overlap_workspace_size(size_t, size_t, size_t, size_t, int, int,
                                      const NVTEEpLayerConfig*) {
  ep_gemm_not_built();
}

void nvte_ep_dispatch_gemm_fwd(NVTETensor, NVTETensor, NVTETensor, NVTECommWindow, NVTETensor,
                               NVTETensor, NVTETensor, NVTETensor, NVTETensor, NVTETensor,
                               NVTETensor, NVTETensor, NVTETensor, NVTETensor, NVTE_Activation_Type,
                               const NVTEEpLayerConfig*, cudaStream_t) {
  ep_gemm_not_built();
}

void nvte_ep_combine_gemm_fwd(NVTETensor, NVTETensor, NVTETensor, NVTETensor, NVTETensor,
                              NVTETensor, NVTETensor, NVTETensor, const NVTEEpLayerConfig*,
                              cudaStream_t) {
  ep_gemm_not_built();
}

void nvte_ep_combine_gemm_bwd(NVTETensor, NVTETensor, NVTECommWindow, NVTETensor, NVTETensor,
                              NVTETensor, NVTETensor, NVTETensor, NVTETensor, NVTETensor,
                              NVTETensor, NVTETensor, NVTETensor, int, NVTETensor,
                              NVTE_Activation_Type, const NVTEEpLayerConfig*, cudaStream_t) {
  ep_gemm_not_built();
}

void nvte_ep_dispatch_gemm_bwd(NVTETensor, NVTETensor, NVTETensor, NVTETensor, NVTETensor,
                               NVTETensor, NVTETensor, NVTETensor, NVTETensor, NVTETensor, int,
                               NVTETensor, const NVTEEpLayerConfig*, cudaStream_t) {
  ep_gemm_not_built();
}

}  // extern "C"

#endif
