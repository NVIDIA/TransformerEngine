/*************************************************************************
 * Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * See LICENSE for license information.
 ************************************************************************/

#include <transformer_engine/ep_gemm.h>

#include "../util/logging.h"

#if defined(NVTE_WITH_NCCL_EP)

#include <cuda_runtime.h>
#include <tvm/ffi/error.h>

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstring>
#include <exception>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "../cast/mxfp8/requantize_mxfp8_cutedsl.cuh"
#include "../common.h"
#include "../util/cuda_runtime.h"
#include "ep_backend.h"
#include "ep_gemm_config.h"
#include "ep_gemm_operands.h"
#include "ep_overlap_kernels.h"
#include "ep_shared.h"
#include "nccl_ep_provider.h"

namespace ep = transformer_engine::ep;

namespace {

constexpr size_t kWorkspaceAlign = 128;
// What a missing CuTeDSL kernel needs.
constexpr const char* kCutedslNeeds =
    "needs nvidia-cudnn-frontend 1.35.1 or newer with the EP grouped GEMM kernels, the "
    "nvidia-cutlass-dsl backend, and SM 10.0, 10.3 or 10.7";
using ep::check_expert_token_offsets;
using ep::check_mxfp8;
using ep::check_mxfp8_dims;
using ep::check_vector;
using ep::DLTensorWrapper;
using ep::get_tensor;
using ep::kClusterSize;
using ep::kRowsPerTile;
using ep::kTileN;
using ep::overlap_scaling_mode;
using ep::wrap_mxfp8_columnwise;
using ep::wrap_mxfp8_scales;
using ep::wrap_raw;
using ep::wrap_rowwise;
using transformer_engine::DIVUP_TO_MULTIPLE;
using transformer_engine::DType;
using transformer_engine::is_aligned_ptr;
using transformer_engine::MXFP8_SCALE_DIM;
using transformer_engine::Tensor;

size_t align_up(size_t value) { return DIVUP_TO_MULTIPLE(value, kWorkspaceAlign); }

// Hidden columns per combine flag: configured, else one NCCL EP push tile (1024 bfloat16 elements
// or the row when shorter). The last chunk of a row is the shorter remainder.
size_t combine_chunk(size_t n, int configured) {
  NVTE_CHECK(n > 0 && n % kTileN == 0, "output columns (", n, ") must be a positive multiple of ",
             kTileN);
  if (configured <= 0) return std::min<size_t>(n, 1024);
  const size_t chunk = static_cast<size_t>(configured);
  NVTE_CHECK(chunk >= kTileN && chunk % kTileN == 0, "combine_chunk_hidden (", chunk,
             ") must be a multiple of ", kTileN, " and at least ", kTileN);
  NVTE_CHECK(chunk <= n, "combine_chunk_hidden (", chunk,
             ") must not exceed the hidden dimension (", n, ")");
  // A chunk must fit NCCL EP's push tile of a bfloat16 row (up to 4 16-byte vectors per lane of a
  // warp): a multiple of it, or a divisor of it in whole 256-column steps.
  const size_t push_tile = std::min<size_t>(4, transformer_engine::DIVUP(n / 8, size_t{32})) * 256;
  NVTE_CHECK(chunk % push_tile == 0 || (chunk < push_tile && push_tile % chunk == 0),
             "combine_chunk_hidden (", chunk, ") must be a multiple of the ", push_tile,
             "-column combine push tile or a divisor of it");
  return chunk;
}

// FP32 routing-weight gradient slots of rows rows: one per output tile and row when deterministic,
// none when the GEMM adds atomically. A fill counts them in 32 bits.
size_t dprob_slot_count(bool deterministic, size_t rows, size_t ffn) {
  if (!deterministic) return 0;
  const size_t slots_per_row = ep::dprob_slots_per_row(ffn);
  NVTE_CHECK(rows * slots_per_row <= static_cast<size_t>(INT_MAX),
             "too many routing-weight gradient slots: ", rows, " x ", slots_per_row);
  return rows * slots_per_row;
}

// Group and layer state checked by every entry point.
struct EpGemmContext {
  ep::EPBackend& backend;
  const NVTEEpGroupConfig& group;
  NVTEEpLayerConfig layer_cfg;
  NVTEEpOverlapConfig overlap_cfg;
  int num_clusters;
  int all_clusters;      // clusters of every SM in the cap (tails after the comm)
  int combine_clusters;  // clusters beside the comm and the combine reduce
  // max_recv_tokens_per_rank == 0: the caller sized the recv buffers with nvte_ep_prepare.
  bool eager;

  // The per-expert slab alignment, which is also the rows the dispatch writes per readiness flag
  // and the GEMM waits on.
  size_t alignment() const { return layer_cfg.dispatch_output_per_expert_alignment; }
};

// comm_sms: the group's SM count of the NCCL EP call that the entry point overlaps; the GEMM runs
// on the other SMs.
EpGemmContext make_context(const NVTEEpLayerConfig* layer_cfg,
                           const NVTEEpOverlapConfig* overlap_cfg,
                           int NVTEEpGroupConfig::*comm_sms) {
  const NVTEEpLayerConfig cfg = ep::normalize_layer_config(layer_cfg);
  const size_t alignment = cfg.dispatch_output_per_expert_alignment;
  NVTE_CHECK(alignment == kRowsPerTile, "dispatch_output_per_expert_alignment must be ",
             kRowsPerTile, " for the overlapped ops, got ", alignment);
  ep::EPBackend& backend = ep::EPBackend::get();
  const NVTEEpGroupConfig& group = backend.group_config();
  NVTE_CHECK(group.overlap != 0, "the overlapped ops need ep_bootstrap with overlap on");
  NVTE_CHECK(!group.zero_copy, "the overlapped ops do not support zero-copy");
  // An NCCL EP SM-count variable set at bootstrap changes its SM counts but not the GEMMs' share.
  NVTE_CHECK(backend.sm_count_env() == nullptr,
             "the overlapped ops split the SMs by the ep_bootstrap counts; unset ",
             backend.sm_count_env(), " before ep_bootstrap");
  // ep_sm_count() caps the concurrent fused-EP SMs (device minus reserved_sms). combine_clusters
  // also leaves the combine reduce (combine_reserve_sms()) room beside the GEMM.
  const int ep_sm = backend.ep_sm_count();
  const int comm_sms_count = group.*comm_sms;
  NVTE_CHECK(comm_sms_count > 0,
             "the overlapped ops need an explicit SM budget for the NCCL EP call they overlap; set "
             "it at ep_bootstrap");
  const int combine_reserve = backend.combine_reserve_sms();
  NVTE_CHECK(ep_sm - comm_sms_count >= static_cast<int>(kClusterSize), "fewer than ", kClusterSize,
             " SMs left beside the ", comm_sms_count, " communication SMs");
  // The dispatch writes one flag per alignment rows and the GEMM waits on it.
  EpGemmContext ctx{
      backend,
      group,
      cfg,
      ep::normalize_overlap_config(overlap_cfg),
      (ep_sm - comm_sms_count) / static_cast<int>(kClusterSize),
      ep_sm / static_cast<int>(kClusterSize),
      std::max(1, (ep_sm - comm_sms_count - combine_reserve) / static_cast<int>(kClusterSize)),
      group.max_recv_tokens_per_rank == 0};
  return ctx;
}

// A 2D tensor of the given shape.
void check_2d(const Tensor& t, size_t rows, size_t cols, const char* name) {
  const auto shape = t.shape();
  NVTE_CHECK(shape.size() == 2 && shape[0] == rows && shape[1] == cols, name, " must be [", rows,
             ", ", cols, "]");
}

// Rows: the group capacity, or any positive multiple of the flag rows in eager mode.
void check_rows(const EpGemmContext& ctx, size_t rows, const char* name) {
  NVTE_CHECK(rows > 0 && rows % ctx.alignment() == 0, name, " rows (", rows,
             ") must be a positive multiple of ", ctx.alignment());
  NVTE_CHECK(ctx.eager || rows == static_cast<size_t>(ctx.group.max_recv_tokens_per_rank), name,
             " has ", rows, " rows, max_recv_tokens_per_rank is ",
             ctx.group.max_recv_tokens_per_rank);
}

// The weight's expert count: the group's experts per rank.
void check_group_experts(const EpGemmContext& ctx, size_t num_experts) {
  NVTE_CHECK(num_experts * ctx.group.ep_size == static_cast<size_t>(ctx.group.num_experts),
             "weight has ", num_experts, " experts, expected num_experts / ep_size = ",
             ctx.group.num_experts / ctx.group.ep_size);
}

// Upper bound on the rows a rank can receive without drops: all dispatched tokens routed top_k
// ways, plus per-expert alignment padding.
size_t eager_cap_rows(const EpGemmContext& ctx, size_t num_local_experts) {
  const size_t align = ctx.alignment();
  const size_t cap_tokens = static_cast<size_t>(ctx.group.max_tokens_per_rank) *
                            static_cast<size_t>(ctx.group.ep_size) *
                            static_cast<size_t>(ctx.layer_cfg.top_k);
  return ((cap_tokens + align - 1) / align) * align + align * num_local_experts;
}

// Rows the GEMM is compiled for: the dropless ceiling in eager mode, so one kernel serves every
// receive count, otherwise the actual receive rows.
size_t compile_rows(const EpGemmContext& ctx, size_t rows, size_t num_local_experts) {
  return ctx.eager ? eager_cap_rows(ctx, num_local_experts) : rows;
}

// Presents a `rows`-row operand (or its scales) to the kernel as `crows` rows. The kernel reads
// only the rows the expert offsets cover.
DLTensorWrapper at_rows(DLTensorWrapper operand, size_t rows, size_t crows) {
  operand.shape[0] = operand.shape[0] / static_cast<int64_t>(rows) * static_cast<int64_t>(crows);
  return operand;
}

// Whether the forward dispatch counts the routing and writes the expert layout itself. Eager and
// scan modes have the prepare write it, as do drops, which make the dispatch report the pre-drop
// row total.
// TODO(Phuong): drop the overflow check once NCCL EP writes the post-drop total to
// offsets[num_experts].
bool dispatch_writes_layout(const EpGemmContext& ctx) {
  return !ctx.eager && !ctx.backend.scan_metadata() && !ctx.group.drop_on_overflow;
}

// The forward combine_gemm GEMM of [rows, k] inputs and n output columns.
ep::EpCombineGemmConfig combine_fwd_config(const EpGemmContext& ctx, size_t rows, size_t k,
                                           size_t n, size_t num_experts,
                                           NVTEScalingMode scaling_mode) {
  // With a reserve the extra first-chunk clusters would overlap the communication SMs.
  const int grid_clusters = ctx.group.reserved_sms > 0 ? ctx.combine_clusters : ctx.all_clusters;
  return ep::EpCombineGemmConfig{rows,
                                 k,
                                 n,
                                 num_experts,
                                 ctx.combine_clusters,
                                 combine_chunk(n, ctx.overlap_cfg.combine_chunk_hidden),
                                 true,
                                 false,
                                 scaling_mode,
                                 grid_clusters};
}

// The forward dispatch_gemm GEMM of [rows, hidden] tokens and n output columns.
ep::EpDispatchGemmConfig dispatch_fwd_config(const EpGemmContext& ctx, size_t rows, size_t hidden,
                                             size_t n, size_t num_experts,
                                             NVTEScalingMode scaling_mode) {
  ep::EpDispatchGemmConfig config{rows,         hidden,           n,
                                  num_experts,  ctx.num_clusters, false,
                                  scaling_mode, ctx.alignment(),  dispatch_writes_layout(ctx)};
  config.glu_gate_then_up = ctx.overlap_cfg.glu_gate_then_up != 0;
  config.swiglu_limit = ctx.overlap_cfg.swiglu_limit;
  config.activation = ctx.overlap_cfg.activation;
  config.probability_in_fc2 = ctx.overlap_cfg.probability_in_fc2 != 0;
  NVTE_CHECK(scaling_mode != NVTE_MXFP8_1D_SCALING || !config.probability_in_fc2,
             "MXFP8 always applies routing probabilities in FC2");
  return config;
}

// The FC2 dgrad GEMM of the backward combine_gemm: the data gradient of [rows, hidden] inputs and
// ffn output columns. The routing-weight gradient is summed in a fixed order unless atomics are allowed.
ep::EpDispatchGemmConfig fc2_dgrad_config(const EpGemmContext& ctx, size_t rows, size_t hidden,
                                          size_t ffn, size_t num_experts,
                                          NVTEScalingMode scaling_mode) {
  ep::EpDispatchGemmConfig config{
      rows, hidden, ffn, num_experts, ctx.num_clusters, true, scaling_mode, ctx.alignment()};
  config.deterministic = ctx.group.deterministic != 0;
  config.glu_gate_then_up = ctx.overlap_cfg.glu_gate_then_up != 0;
  config.swiglu_limit = ctx.overlap_cfg.swiglu_limit;
  config.activation = ctx.overlap_cfg.activation;
  config.probability_in_fc2 = ctx.overlap_cfg.probability_in_fc2 != 0;
  NVTE_CHECK(scaling_mode != NVTE_MXFP8_1D_SCALING || !config.probability_in_fc2,
             "MXFP8 always applies routing probabilities in FC2");
  return config;
}

// The FC1 dgrad GEMM of the backward dispatch_gemm, of [rows, k] inputs and hidden output columns. With a weight
// gradient the dispatch backward starts behind the weight gradient, so the GEMM publishes
// nothing and runs alone on every SM in the stock tile order; without one the dispatch backward
// follows the GEMM's chunks. The chunk width is the overlap config's, the same on every rank.
ep::EpCombineGemmConfig fc1_dgrad_config(const EpGemmContext& ctx, size_t rows, size_t k,
                                         size_t hidden, size_t num_experts,
                                         NVTEScalingMode scaling_mode, bool with_wgrad) {
  const size_t chunk = combine_chunk(hidden, ctx.overlap_cfg.combine_chunk_hidden);
  return ep::EpCombineGemmConfig{rows,
                                 k,
                                 hidden,
                                 num_experts,
                                 with_wgrad ? ctx.all_clusters : ctx.combine_clusters,
                                 with_wgrad ? 0 : chunk,
                                 !with_wgrad,
                                 true,
                                 scaling_mode};
}

// Which optional slices the per-call scratch holds, and their sizes.
struct ScratchSpec {
  size_t num_experts;
  size_t rows;
  size_t wgrad_bytes = 0;        // weight-gradient workspace, empty when no weight gradient
  size_t dprob_slots_bytes = 0;  // [rows, slots per row] float32 of a deterministic gradient
  bool row_ones = true;          // a row-sized probability operand of ones; else expert-sized only
};

// Byte offsets of the per-call scratch in the caller's workspace, after the GEMM's own bytes; sizes
// the scratch without a buffer.
struct ScratchLayout {
  size_t ones;             // [max(num_experts, rows)] float32 of 1
  size_t requant_offsets;  // [num_experts + 1] int64 element offsets of the MXFP8 requant tensor
  size_t wgrad;
  size_t dprob_slots;
  size_t total;  // end offset: the bytes the caller must provide
};

ScratchLayout scratch_layout(size_t gemm_bytes, const ScratchSpec& spec) {
  ScratchLayout l;
  l.ones = align_up(gemm_bytes);
  l.requant_offsets = l.ones + align_up(sizeof(float) * std::max(spec.num_experts, spec.rows));
  l.wgrad = l.requant_offsets + align_up(sizeof(int64_t) * (spec.num_experts + 1));
  l.dprob_slots = l.wgrad + align_up(spec.wgrad_bytes);
  l.total = l.dprob_slots + align_up(spec.dprob_slots_bytes);
  return l;
}

// Pointers into the workspace slices, and the initialization of the words a call reads, which
// init_workspace writes in one launch. expert_offsets is the caller's expert_token_offsets, whose
// row ends the GEMMs read.
struct GemmScratch {
  uint8_t* base;
  uint8_t* wgrad = nullptr;
  int64_t* expert_offsets = nullptr;  // [num_experts + 1]
  // The per-expert output scale, the norm_const, and the probability operand of an unweighted GEMM
  // are all 1, so they share one buffer.
  float* ones = nullptr;               // [max(num_experts, rows)]
  float* dprob_slots = nullptr;        // [rows * slots per row]
  int64_t* requant_offsets = nullptr;  // [num_experts + 1]
  int32_t* signal = nullptr;           // [signal_capacity] flags the GEMM waits on or publishes
  int signal_capacity = 0;
  int num_experts = 0;
  ep::WorkspaceInit init;

  // A GEMM that waits on the dispatch's tile flags: its claim counter and scheduler state start at
  // zero, its flags unset.
  void init_tile_flags(const ep::WorkspaceLayout& layout, size_t num_flags) {
    signal = reinterpret_cast<int32_t*>(base + layout.signal);
    signal_capacity = static_cast<int>(num_flags);
    init.fill_words(base + layout.counter, 1, ep::kFillZero);
    init.fill_words(signal, signal_capacity, ep::kFillMinusOne);
    init.fill_bytes(base + layout.state, layout.total_bytes - layout.state, ep::kFillZero);
  }

  // A GEMM that publishes column chunks: its scheduler words, the workspace before the flags,
  // start at zero and the chunk flags unset.
  void init_chunk_flags(const ep::WorkspaceLayout& layout, size_t num_chunks) {
    signal = reinterpret_cast<int32_t*>(base + layout.signal);
    signal_capacity = static_cast<int>(num_chunks);
    init.fill_bytes(base, layout.signal, ep::kFillZero);
    init.fill_words(signal, signal_capacity, ep::kFillMinusOne);
  }

  // A GEMM that publishes nothing: its whole workspace starts at zero.
  void init_no_flags(const ep::WorkspaceLayout& layout) {
    init.fill_bytes(base, layout.total_bytes, ep::kFillZero);
  }

  // The layout entries a fused dispatch sets are unset (-1) until it does.
  void unset_expert_offsets() {
    init.fill_bytes(expert_offsets, sizeof(int64_t) * (num_experts + 1), ep::kFillMinusOne);
  }

  // The claim counter of a weight gradient starts at zero.
  void init_wgrad_counter(const ep::WorkspaceLayout& wgrad_layout) {
    init.fill_words(wgrad + wgrad_layout.counter, 1, ep::kFillZero);
  }

  // The requant element offsets of rows of cols columns, from the expert layout.
  void init_requant_offsets(size_t cols) {
    init.requant_offsets = requant_offsets;
    init.requant_cols = static_cast<int64_t>(cols);
  }
};

// The scratch the caller's workspace holds after the GEMM's own gemm_bytes, over the caller's
// expert layout the GEMMs read, checked by check_expert_token_offsets.
GemmScratch claim_scratch(uint8_t* base, size_t workspace_bytes, size_t gemm_bytes,
                          const ScratchSpec& spec, const Tensor& expert_token_offsets) {
  const ScratchLayout l = scratch_layout(gemm_bytes, spec);
  NVTE_CHECK(l.total <= workspace_bytes, "the EP overlap workspace needs ", l.total, " bytes, got ",
             workspace_bytes, "; size it with nvte_ep_overlap_workspace_size");
  GemmScratch scratch{base};
  scratch.num_experts = static_cast<int>(spec.num_experts);
  scratch.expert_offsets = static_cast<int64_t*>(expert_token_offsets.data.dptr);
  scratch.init.expert_offsets = scratch.expert_offsets;
  scratch.init.num_experts = scratch.num_experts;
  if (spec.wgrad_bytes > 0) {
    scratch.wgrad = base + l.wgrad;
  }
  if (spec.dprob_slots_bytes > 0) {
    scratch.dprob_slots = reinterpret_cast<float*>(base + l.dprob_slots);
  }
  scratch.ones = reinterpret_cast<float*>(base + l.ones);
  scratch.requant_offsets = reinterpret_cast<int64_t*>(base + l.requant_offsets);
  scratch.init.fill_words(
      scratch.ones,
      static_cast<int>(spec.row_ones ? std::max(spec.num_experts, spec.rows) : spec.num_experts),
      ep::kFillOne);
  return scratch;
}

// Base pointer and byte capacity of the caller's workspace tensor.
std::pair<uint8_t*, size_t> workspace_span(const NVTETensor workspace) {
  const Tensor* const tensor = transformer_engine::convertNVTETensor(workspace);
  NVTE_CHECK(tensor != nullptr, "the EP overlap ops need a workspace tensor");
  void* const ptr = tensor->data.dptr;
  NVTE_CHECK(ptr != nullptr && tensor->dtype() == DType::kByte,
             "the EP overlap workspace must be a non-null uint8 tensor");
  NVTE_CHECK(is_aligned_ptr(ptr, kWorkspaceAlign), "the EP overlap workspace must be ",
             kWorkspaceAlign, "-byte aligned");
  return {static_cast<uint8_t*>(ptr), tensor->numel()};
}

// The per-expert row ends operand: the expert layout past expert 0's start.
DLTensorWrapper wrap_row_ends(const GemmScratch& scratch) {
  return wrap_raw(scratch.expert_offsets + 1, kNVTEInt64, scratch.num_experts);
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
  const Tensor* grad;
  const Tensor* x;
  const Tensor* weight_grad;
  ep::EpWgradConfig config;  // the launch sets its clusters
  ep::WorkspaceLayout layout;
};

// Checks the weight-gradient operands of a backward entry; nullopt without weight_grad. MXFP8
// reads both operands columnwise. dependents_at_entry selects a kernel and workspace layout, so
// it must match the launch.
std::optional<Wgrad> make_wgrad(const EpGemmContext& ctx, const Tensor& grad, const Tensor* x,
                                const Tensor* weight_grad, bool accumulate, size_t rows,
                                size_t num_experts, NVTEScalingMode scaling_mode,
                                bool dependents_at_entry, size_t compiled_rows) {
  const bool mxfp8 = transformer_engine::is_mxfp8_scaling(scaling_mode);
  if (weight_grad == nullptr) {
    NVTE_CHECK(x == nullptr, "wgrad_input needs weight_grad");
    return std::nullopt;
  }
  NVTE_CHECK(x != nullptr, "weight_grad needs wgrad_input");
  const auto grad_shape = grad.shape();
  const auto x_shape = x->shape();
  NVTE_CHECK(grad_shape.size() == 2 && x_shape.size() == 2,
             "wgrad_input and the gradient must be 2D");
  const auto shape = weight_grad->shape();
  NVTE_CHECK(shape.size() == 3 && shape[0] == num_experts,
             "weight_grad must be [num_local_experts, m, n]");
  NVTE_CHECK(is_aligned_ptr(weight_grad->data.dptr, 16), "weight_grad must be 16-byte aligned");
  const size_t m = shape[1];
  const size_t n = shape[2];
  NVTE_CHECK(grad_shape[1] == m && x_shape[0] == rows && x_shape[1] == n,
             "weight_grad must be [num_local_experts, ", grad_shape[1],
             ", n] with wgrad_input [recv_capacity, n]");
  if (mxfp8) {
    check_mxfp8(*x, true, "wgrad_input");
    // Both operands are read columnwise: [rows, cols] E4M3 data and rows * cols / 32 scales.
    const auto check_columnwise = [rows](const Tensor& t, size_t cols, const char* name) {
      const auto& data = t.columnwise_data;
      const auto& scales = t.columnwise_scale_inv;
      NVTE_CHECK(data.dptr != nullptr && scales.dptr != nullptr,
                 "the MXFP8 weight gradient needs columnwise ", name, " data and scales");
      NVTE_CHECK(data.shape.size() == 2 && data.shape[0] == rows && data.shape[1] == cols,
                 "the columnwise MXFP8 ", name, " must be [", rows, ", ", cols, "]");
      NVTE_CHECK(scales.numel() == rows * cols / MXFP8_SCALE_DIM, "the columnwise MXFP8 ", name,
                 " needs ", rows * cols / MXFP8_SCALE_DIM, " scales, got ", scales.numel());
    };
    check_columnwise(grad, m, "gradient");
    check_columnwise(*x, n, "wgrad_input");
  } else {
    NVTE_CHECK(x->dtype() == DType::kBFloat16, "wgrad_input must be bfloat16");
  }
  const DType out_type = weight_grad->dtype();
  NVTE_CHECK(out_type == DType::kBFloat16 || out_type == DType::kFloat32,
             "weight_grad must be bfloat16 or float32");
  const size_t routed_tokens =
      static_cast<size_t>(ctx.group.max_tokens_per_rank) * ctx.layer_cfg.top_k;
  Wgrad wgrad{&grad,
              x,
              weight_grad,
              {compiled_rows, m, n, num_experts, 1, out_type == DType::kFloat32, accumulate,
               dependents_at_entry, scaling_mode, ctx.alignment(), routed_tokens},
              {}};
  const auto layout = wgrad.config.workspace_layout();
  NVTE_CHECK(layout.has_value(), "cannot query the weight-gradient workspace layout");
  wgrad.layout = *layout;
  return wgrad;
}

// One weight-gradient launch on num_clusters clusters: a plain launch that starts once the kernel
// before it completes. With config.dependents_at_entry the kernel behind it starts at its entry.
void launch_wgrad(const Wgrad& wgrad, const GemmScratch& scratch, int num_clusters,
                  cudaStream_t stream) {
  ep::EpWgradConfig config = wgrad.config;
  config.num_clusters = num_clusters;
  ep::WorkspaceLayout layout;
  const tvm::ffi::Function gemm = get_gemm(config, &layout);
  NVTE_CHECK(
      layout.total_bytes <= wgrad.layout.total_bytes && layout.counter == wgrad.layout.counter,
      "the weight-gradient workspace layout depends on its cluster count");
  const size_t rows = wgrad.grad->shape()[0];
  const size_t crows = config.rows;
  auto out = wrap_rowwise(*wgrad.weight_grad, false);
  auto row_ends = wrap_row_ends(scratch);
  auto ws = wrap_raw(scratch.wgrad, kNVTEByte, layout.total_bytes);
  // The tile counter, zeroed by the caller and not reset by the kernel.
  auto counter = wrap_raw(scratch.wgrad + layout.counter, kNVTEInt32, 1);
  if (config.is_mxfp8()) {
    auto grad = at_rows(wrap_mxfp8_columnwise(*wgrad.grad, true), rows, crows);
    auto x = at_rows(wrap_mxfp8_columnwise(*wgrad.x, true), rows, crows);
    auto grad_scales = at_rows(wrap_mxfp8_scales(*wgrad.grad, true, rows, config.m), rows, crows);
    auto x_scales = at_rows(wrap_mxfp8_scales(*wgrad.x, true, rows, config.n), rows, crows);
    gemm(&grad, &x, &grad_scales, &x_scales, &out, &row_ends, &ws, &counter,
         static_cast<void*>(stream));
    return;
  }
  auto grad = at_rows(wrap_rowwise(*wgrad.grad, true), rows, crows);
  auto x = at_rows(wrap_rowwise(*wgrad.x, true), rows, crows);
  gemm(&grad, &x, &out, &row_ends, &ws, &counter, static_cast<void*>(stream));
}

// Requantizes t's received rows from rowwise data and compact scales into columnwise data with
// GEMM-swizzled scales per expert slab, on every SM after the preceding kernel. The slabs come from
// the element offsets init_workspace writes.
// TODO(Phuong): bound it by reserved_sms once the warp-tile requant kernel is persistent.
void launch_requant(const Tensor& t, const GemmScratch& scratch, size_t rows, size_t cols,
                    size_t num_experts, cudaStream_t stream) {
  using namespace transformer_engine;
  const std::vector<size_t> shape{rows, cols};
  const std::vector<size_t> scale_shape{rows * cols / MXFP8_SCALE_DIM};
  const std::vector<size_t> offset_shape{num_experts + 1};
  const std::vector<size_t> first_dims_shape{num_experts};
  GroupedTensorWrapper input(num_experts, shape, NVTE_MXFP8_1D_SCALING);
  input.set_rowwise_data(t.data.dptr, t.dtype(), shape);
  input.set_rowwise_scale_inv(t.scale_inv.dptr, DType::kFloat8E8M0, scale_shape);
  input.set_tensor_offsets(scratch.requant_offsets, DType::kInt64, offset_shape);
  // Mark the slabs as unequal so the requant takes the offset-driven kernel; the expert boundaries
  // come from tensor_offsets, so the first_dims values themselves are unread.
  input.set_first_dims(scratch.requant_offsets, DType::kInt64, first_dims_shape);
  GroupedTensorWrapper output(num_experts, shape, NVTE_MXFP8_1D_SCALING);
  output.set_columnwise_data(t.columnwise_data.dptr, t.columnwise_data.dtype, shape);
  output.set_columnwise_scale_inv(t.columnwise_scale_inv.dptr, DType::kFloat8E8M0, scale_shape);
  output.set_tensor_offsets(scratch.requant_offsets, DType::kInt64, offset_shape);
  output.set_with_gemm_swizzled_scales(true);
  GroupedTensor* const in = convertNVTEGroupedTensorCheck(input.data());
  GroupedTensor* const out = convertNVTEGroupedTensorCheck(output.data());
  const bool ok = cutedsl_backend::mxfp8_requantize_cutedsl(*in, out, nullptr, stream);
  NVTE_CHECK(ok, "the EP MXFP8 requant is not available: ", kCutedslNeeds);
}

// Bytes of the chained weight-gradient workspace over num_experts slabs of [m, n], maximized over
// the kernel variants make_wgrad / launch_wgrad can select (output precision, accumulate), which
// differ in workspace size.
size_t wgrad_workspace_bytes(const EpGemmContext& ctx, size_t rows, size_t m, size_t n,
                             size_t num_experts, NVTEScalingMode scaling_mode,
                             bool dependents_at_entry) {
  const size_t routed_tokens =
      static_cast<size_t>(ctx.group.max_tokens_per_rank) * ctx.layer_cfg.top_k;
  size_t bytes = 0;
  std::string skipped;  // why the last variant was left out
  for (const bool fp32_out : {false, true}) {
    for (const bool accumulate : {false, true}) {
      const ep::EpWgradConfig config{rows,
                                     m,
                                     n,
                                     num_experts,
                                     1,
                                     fp32_out,
                                     accumulate,
                                     dependents_at_entry,
                                     scaling_mode,
                                     ctx.alignment(),
                                     routed_tokens};
      // A variant the device or scaling mode does not support (e.g. the SM 10.7 FP32 MXFP8 weight
      // gradient at or below 256 rows) throws a TVM-FFI error while building; skip it.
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

struct SharedWorkspaceLayout {
  size_t total;
  size_t counter;
  size_t row_end;
  size_t alpha;
};

SharedWorkspaceLayout shared_layout(const ep::EpSharedGemmConfig& config) {
  NVTE_CHECK(config.stage >= 0 && config.stage < 4, "shared stage must be 0, 1, 2 or 3");
  NVTE_CHECK(config.rows > 0 && config.rows <= INT_MAX, "shared rows must be in [1, INT_MAX]");
  NVTE_CHECK(
      config.hidden > 0 && config.hidden % 256 == 0 && config.ffn > 0 && config.ffn % 256 == 0,
      "shared hidden and ffn must be positive multiples of 256");
  NVTE_CHECK(
      config.num_clusters > 0 && config.num_clusters <= transformer_engine::cuda::sm_count() / 2,
      "shared_max_active_clusters must fit the device's two-SM clusters");
  NVTE_CHECK(std::isfinite(config.swiglu_limit) && config.swiglu_limit >= 0,
             "shared swiglu_limit must be finite and nonnegative");
  static auto& cache = ep::KeyedCache<SharedWorkspaceLayout>::create();
  auto layout = cache.get(config.to_key(), [&]() -> std::optional<SharedWorkspaceLayout> {
    auto result = ep::call_entry(ep::EpSharedGemmConfig::kLayoutName, config);
    if (!result.has_value()) return std::nullopt;
    auto values = result->try_cast<tvm::ffi::Array<int64_t>>();
    NVTE_CHECK(values.has_value() && values->size() == 4, "invalid shared workspace layout");
    for (int i = 0; i < 4; ++i) NVTE_CHECK((*values)[i] >= 0, "negative shared workspace offset");
    return SharedWorkspaceLayout{
        static_cast<size_t>((*values)[0]), static_cast<size_t>((*values)[1]),
        static_cast<size_t>((*values)[2]), static_cast<size_t>((*values)[3])};
  });
  NVTE_CHECK(layout.has_value(), "shared expert ", kCutedslNeeds);
  NVTE_CHECK(layout->row_end + sizeof(int64_t) <= layout->total &&
                 layout->alpha + sizeof(float) <= layout->total &&
                 layout->counter + sizeof(int32_t) <= layout->total,
             "shared workspace offsets exceed allocation");
  return *layout;
}

// Validate and initialize before any routed kernels. Launching the cached dense kernel bundle
// inserts no helper, preserving PDL predecessor adjacency wherever the API schedules it.
class SharedLaunch {
 public:
  SharedLaunch(int stage, const NVTEEpSharedExpert* args, cudaStream_t stream,
               bool initialize_now = true, NVTETensor routed_output = nullptr)
      : args_(args) {
    if (args_ == nullptr) return;
    owned_args_ = ep::normalize_shared_expert(args_);
    args_ = &owned_args_;
    ep::validate_shared_stage_options(*args_, stage);
    const auto& weight = get_tensor(args_->weight, "shared_weight");
    const auto wshape = weight.shape();
    NVTE_CHECK(wshape.size() == 3 && wshape[0] == 1,
               "shared_weight must have one local expert [1, output, input]");
    const bool fc1 = stage == 0 || stage == 3;
    const size_t hidden = fc1 ? wshape[2] : wshape[1];
    NVTE_CHECK(!fc1 || wshape[1] % 2 == 0, "shared_weight FC1 must have 2*ffn rows");
    const size_t ffn = fc1 ? wshape[1] / 2 : wshape[2];
    const NVTETensor row_tensor = fc1 ? args_->input : stage == 1 ? args_->act : args_->grad_output;
    const auto rshape = get_tensor(row_tensor, "shared input").shape();
    NVTE_CHECK(rshape.size() == 2, "shared input must be two-dimensional");
    const size_t rows = rshape[0];
    config_ = {stage,
               rows,
               hidden,
               ffn,
               args_->max_active_clusters,
               args_->use_pdl != 0,
               args_->swiglu_limit,
               args_->atomic_counter_claim != 0,
               args_->deferred_fc1 != nullptr};
    const auto aligned = [](const Tensor& t, const char* name) {
      NVTE_CHECK(reinterpret_cast<uintptr_t>(t.data.dptr) % 16 == 0, name,
                 " must be 16-byte aligned");
    };
    const auto check = [&](NVTETensor t, const char* name, size_t m, size_t n) {
      const auto& value = get_tensor(t, name);
      check_2d(value, m, n, name);
      aligned(value, name);
      NVTE_CHECK(value.dtype() == DType::kBFloat16, name, " must be BF16");
    };
    NVTE_CHECK(weight.dtype() == DType::kBFloat16, "shared_weight must be BF16");
    aligned(weight, "shared_weight");
    // These dense BF16 outputs can be written by concurrent grids.
    const auto disjoint_outputs = [](NVTETensor left, NVTETensor right) {
      const auto& lhs = get_tensor(left, "first output");
      const auto& rhs = get_tensor(right, "second output");
      const auto a = reinterpret_cast<uintptr_t>(lhs.data.dptr);
      const auto b = reinterpret_cast<uintptr_t>(rhs.data.dptr);
      NVTE_CHECK(a <= b ? lhs.numel() * sizeof(uint16_t) <= b - a
                        : rhs.numel() * sizeof(uint16_t) <= a - b,
                 "shared expert requires non-overlapping output buffers");
    };
    if (stage == 0 || stage == 3) check(args_->input, "shared_x", rows, hidden);
    if (stage == 0 || stage == 2) check(args_->gate_up, "shared_gate_up", rows, 2 * ffn);
    if (stage <= 2) check(args_->act, "shared_act", rows, ffn);
    if (stage == 1) check(args_->output, "shared_out", rows, hidden);
    if (stage == 1) {
      disjoint_outputs(args_->output, routed_output);
      const auto& out = get_tensor(args_->output, "shared_out");
      const auto a = reinterpret_cast<uintptr_t>(out.data.dptr);
      const size_t output_bytes = rows * hidden * sizeof(uint16_t);
      const auto disjoint = [&](NVTETensor tensor, size_t bytes, const char* name) {
        const auto b = reinterpret_cast<uintptr_t>(get_tensor(tensor, name).data.dptr);
        NVTE_CHECK(a <= b ? output_bytes <= b - a : bytes <= a - b,
                   "shared FC2 requires non-overlapping output and ", name);
      };
      disjoint(args_->act, rows * ffn * sizeof(uint16_t), "shared_act");
      disjoint(args_->weight, hidden * ffn * sizeof(uint16_t), "shared_weight");
      if (args_->deferred_fc1 != nullptr) {
        const auto first = ep::normalize_shared_expert(args_->deferred_fc1);
        for (const auto tensor : {first.input, first.weight, first.gate_up}) {
          const auto shape = get_tensor(tensor, "deferred shared FC1 saved tensor").shape();
          size_t bytes = sizeof(uint16_t);
          for (const auto dim : shape) bytes *= dim;
          disjoint(tensor, bytes, "deferred shared FC1 saved tensor");
        }
        disjoint(args_->workspace, workspace_span(args_->workspace).second, "shared_workspace");
        disjoint(first.workspace, workspace_span(first.workspace).second, "shared_fc1_workspace");
      }
    }
    if (stage == 2) check(args_->grad_output, "shared_grad_out", rows, hidden);
    if (stage >= 2) {
      check(args_->grad_gate_up, "shared_grad_gate_up", rows, 2 * ffn);
      const auto& dw = get_tensor(args_->weight_grad, "shared_weight_grad");
      aligned(dw, "shared_weight_grad");
      NVTE_CHECK(dw.shape() == wshape && dw.dtype() == DType::kBFloat16,
                 "shared_weight_grad must have the BF16 shared_weight shape");
    }
    if (stage == 3) {
      check(args_->grad_x_gate, "shared_grad_x_gate", rows, hidden);
      check(args_->grad_x_up, "shared_grad_x_up", rows, hidden);
      disjoint_outputs(args_->grad_x_gate, args_->grad_x_up);
      disjoint_outputs(args_->grad_x_gate, routed_output);
      disjoint_outputs(args_->grad_x_up, routed_output);
    }
    const auto layout = shared_layout(config_);
    auto [base, bytes] = workspace_span(args_->workspace);
    NVTE_CHECK(bytes >= layout.total, "shared_workspace is too small");
    NVTE_CHECK(reinterpret_cast<uintptr_t>(base) % 16 == 0,
               "shared_workspace must be 16-byte aligned");
    layout_ = layout;
    kernel_ = config_.get_kernel();
    NVTE_CHECK(kernel_.has_value(), "shared expert ", kCutedslNeeds);
    // Metadata lives in disjoint ranges; zeroing the whole allocation concurrently with the
    // scalar fills would race. Each fill below has a distinct destination.
    init_.fill_words(base + layout.row_end, 1, static_cast<int32_t>(rows));
    init_.fill_words(base + layout.row_end + sizeof(int32_t), 1, ep::kFillZero);
    init_.fill_words(base + layout.alpha, 1, ep::kFillOne);
    init_.fill_words(base + layout.counter, 1, ep::kFillZero);
    if (layout.total > 128) init_.fill_bytes(base + 128, layout.total - 128, ep::kFillZero);
    if (initialize_now) initialize(stream);
  }

  void initialize(cudaStream_t stream) const {
    if (args_ != nullptr) ep::init_workspace(init_, stream);
  }

  void launch(cudaStream_t stream) const {
    if (args_ == nullptr) return;
    const auto wrap = [](NVTETensor t) {
      return wrap_rowwise(get_tensor(t, "shared operand"), false);
    };
    auto w = wrap(args_->weight);
    auto ws = wrap_raw(get_tensor(args_->workspace, "shared_workspace").data.dptr, kNVTEByte,
                       layout_.total);
    switch (config_.stage) {
      case 0: {
        auto x = wrap(args_->input), gu = wrap(args_->gate_up), act = wrap(args_->act);
        (*kernel_)(&x, &w, &gu, &act, &ws, static_cast<void*>(stream));
        break;
      }
      case 1: {
        auto act = wrap(args_->act), out = wrap(args_->output);
        (*kernel_)(&act, &w, &out, &ws, static_cast<void*>(stream));
        break;
      }
      case 2: {
        auto dy = wrap(args_->grad_output), gu = wrap(args_->gate_up), act = wrap(args_->act);
        auto dgu = wrap(args_->grad_gate_up), dw = wrap(args_->weight_grad);
        (*kernel_)(&dy, &w, &gu, &act, &dgu, &dw, &ws, static_cast<void*>(stream));
        break;
      }
      case 3: {
        auto x = wrap(args_->input), dgu = wrap(args_->grad_gate_up);
        auto dxg = wrap(args_->grad_x_gate), dxu = wrap(args_->grad_x_up);
        auto dw = wrap(args_->weight_grad);
        (*kernel_)(&x, &w, &dgu, &dxg, &dxu, &dw, &ws, static_cast<void*>(stream));
        break;
      }
    }
  }

 private:
  NVTEEpSharedExpert owned_args_{};
  const NVTEEpSharedExpert* args_;
  ep::WorkspaceInit init_{};
  ep::EpSharedGemmConfig config_{};
  SharedWorkspaceLayout layout_{};
  std::optional<tvm::ffi::Function> kernel_;
};

}  // namespace

extern "C" {

int nvte_ep_supports_shared_combine(void) { return ep::nccl_ep::supports_shared_combine() ? 1 : 0; }

size_t nvte_ep_shared_workspace_size(int stage, size_t rows, size_t hidden_dim, size_t ffn_dim,
                                     int max_active_clusters, int use_pdl, float swiglu_limit) {
  const ep::EpSharedGemmConfig config{
      stage, rows, hidden_dim, ffn_dim, max_active_clusters, use_pdl != 0, swiglu_limit};
  return shared_layout(config).total;
}

// The max scratch over every op of the group, so one workspace fits any call.
size_t nvte_ep_overlap_workspace_size(size_t hidden_dim, size_t ffn_dim, size_t num_local_experts,
                                      size_t recv_capacity, int with_weight_grad, int mxfp8,
                                      const NVTEEpLayerConfig* layer_cfg,
                                      const NVTEEpOverlapConfig* overlap_cfg) {
  NVTE_API_CALL(nvte_ep_overlap_workspace_size);
  using namespace transformer_engine;
  const size_t ne = num_local_experts;
  // Eager GEMMs compile at the dropless ceiling, so the workspace is sized for it.
  const EpGemmContext dispatch_fwd_ctx =
      make_context(layer_cfg, overlap_cfg, &NVTEEpGroupConfig::dispatch_fwd_num_sms);
  check_group_experts(dispatch_fwd_ctx, ne);
  const size_t rows = compile_rows(dispatch_fwd_ctx, recv_capacity, ne);
  const NVTEScalingMode mx = mxfp8 != 0 ? NVTE_MXFP8_1D_SCALING : NVTE_DELAYED_TENSOR_SCALING;
  const bool wg = with_weight_grad != 0;
  size_t need = 0;
  // Largest scratch of a call whose GEMM uses `config` and whose scratch is `spec`.
  const auto consider = [&](const auto& config, const ScratchSpec& spec) {
    need = std::max(need, scratch_layout(gemm_workspace_bytes(config), spec).total);
  };

  // Forward dispatch: FC1 + SwiGLU, no weight gradient.
  consider(dispatch_fwd_config(dispatch_fwd_ctx, rows, hidden_dim, 2 * ffn_dim, ne, mx),
           {ne, rows});
  // Forward combine: FC2.
  {
    const EpGemmContext ctx =
        make_context(layer_cfg, overlap_cfg, &NVTEEpGroupConfig::combine_fwd_num_sms);
    consider(combine_fwd_config(ctx, rows, ffn_dim, hidden_dim, ne, mx), {ne, rows});
  }
  // Backward combine: FC2 dgrad + SwiGLU backward, with the FC2 weight gradient [hidden, ffn].
  {
    const EpGemmContext ctx =
        make_context(layer_cfg, overlap_cfg, &NVTEEpGroupConfig::dispatch_bwd_num_sms);
    ScratchSpec spec{ne, rows};
    spec.wgrad_bytes =
        wg ? wgrad_workspace_bytes(ctx, rows, hidden_dim, ffn_dim, ne, mx, false) : 0;
    const ep::EpDispatchGemmConfig config =
        fc2_dgrad_config(ctx, rows, hidden_dim, ffn_dim, ne, mx);
    spec.dprob_slots_bytes = dprob_slot_count(config.deterministic, rows, ffn_dim) * sizeof(float);
    consider(config, spec);
  }
  // Backward dispatch: FC1 dgrad, with the FC1 weight gradient [2 * ffn, hidden].
  {
    const EpGemmContext ctx =
        make_context(layer_cfg, overlap_cfg, &NVTEEpGroupConfig::combine_bwd_num_sms);
    ScratchSpec spec{ne, rows};
    spec.wgrad_bytes =
        wg ? wgrad_workspace_bytes(ctx, rows, 2 * ffn_dim, hidden_dim, ne, mx, true) : 0;
    consider(fc1_dgrad_config(ctx, rows, 2 * ffn_dim, hidden_dim, ne, mx, wg), spec);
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
                               NVTEEpActivation activation, const NVTEEpLayerConfig* layer_cfg,
                               const NVTEEpOverlapConfig* overlap_cfg, cudaStream_t stream) {
  nvte_ep_dispatch_gemm_fwd_with_shared(
      handle_mem, topk_idx, tokens, tokens_win, topk_weights, weight, recv_tokens,
      recv_topk_weights, gemm_out, act_out, recv_tokens_per_expert, expert_token_offsets,
      total_recv_tokens, workspace, activation, layer_cfg, overlap_cfg, nullptr, stream);
}

void nvte_ep_dispatch_gemm_fwd_with_shared(
    NVTETensor handle_mem, const NVTETensor topk_idx, const NVTETensor tokens,
    NVTECommWindow tokens_win, const NVTETensor topk_weights, const NVTETensor weight,
    NVTETensor recv_tokens, NVTETensor recv_topk_weights, NVTETensor gemm_out, NVTETensor act_out,
    NVTETensor recv_tokens_per_expert, NVTETensor expert_token_offsets,
    NVTETensor total_recv_tokens, NVTETensor workspace, NVTEEpActivation activation,
    const NVTEEpLayerConfig* layer_cfg, const NVTEEpOverlapConfig* overlap_cfg,
    const NVTEEpSharedExpert* shared, cudaStream_t stream) {
  NVTE_API_CALL(nvte_ep_dispatch_gemm_fwd);
  using namespace transformer_engine;
  NVTE_CHECK(activation == NVTE_EP_ACTIVATION_SWIGLU || activation == NVTE_EP_ACTIVATION_SITU,
             "unsupported EP activation");
  const EpGemmContext ctx =
      make_context(layer_cfg, overlap_cfg, &NVTEEpGroupConfig::dispatch_fwd_num_sms);
  checkCuDriverContext(stream);
  NVTE_CHECK(shared == nullptr ||
                 overlap_scaling_mode(get_tensor(tokens, "tokens")) != NVTE_MXFP8_1D_SCALING,
             "Shared expert overlap requires BF16 routed operands");
  SharedLaunch shared_launch(0, shared, stream);
  const bool shared_pdl = shared != nullptr && shared->use_pdl != 0;
  const auto [ws_base, ws_bytes] = workspace_span(workspace);
  const Tensor& tokens_t = get_tensor(tokens, "tokens");
  const Tensor& recv_tokens_t = get_tensor(recv_tokens, "recv_tokens");
  const Tensor& weight_t = get_tensor(weight, "weight");
  const Tensor& gemm_out_t = get_tensor(gemm_out, "gemm_out");
  const Tensor& act_out_t = get_tensor(act_out, "act_out");
  const Tensor& expert_token_offsets_t = get_tensor(expert_token_offsets, "expert_token_offsets");
  const Tensor& recv_tokens_per_expert_t =
      get_tensor(recv_tokens_per_expert, "recv_tokens_per_expert");
  const Tensor& recv_topk_weights_t = get_tensor(recv_topk_weights, "recv_topk_weights");
  const Tensor* const total_recv_tokens_t =
      transformer_engine::convertNVTETensor(total_recv_tokens);

  NVTE_CHECK(tokens_t.shape().size() == 2 && recv_tokens_t.shape().size() == 2 &&
                 weight_t.shape().size() == 3,
             "tokens and recv_tokens must be 2D and weight [num_local_experts, 2 * ffn_dim, "
             "hidden_dim]");
  const size_t rows = recv_tokens_t.shape()[0];
  const size_t hidden = tokens_t.shape()[1];
  const size_t num_experts = weight_t.shape()[0];
  const size_t n = weight_t.shape()[1];
  check_rows(ctx, rows, "recv_tokens");
  NVTE_CHECK(weight_t.shape()[2] == hidden && recv_tokens_t.shape()[1] == hidden,
             "weight columns and recv_tokens columns must equal the tokens columns (", hidden, ")");
  check_group_experts(ctx, num_experts);
  NVTE_CHECK(n % 2 == 0, "weight rows (", n, ") must be 2 * the act_out columns: SwiGLU");
  check_2d(act_out_t, rows, n / 2, "act_out");
  check_2d(gemm_out_t, rows, n, "gemm_out");
  check_expert_token_offsets(expert_token_offsets_t, num_experts);
  check_vector(recv_tokens_per_expert_t, num_experts, DType::kInt64, "recv_tokens_per_expert");
  check_vector(recv_topk_weights_t, rows, DType::kFloat32, "recv_topk_weights");
  NVTE_CHECK(total_recv_tokens_t == nullptr || (total_recv_tokens_t->numel() == 1 &&
                                                total_recv_tokens_t->dtype() == DType::kInt64),
             "total_recv_tokens must be an int64 tensor of 1 element");
  const NVTEScalingMode scaling_mode = overlap_scaling_mode(tokens_t);
  const bool mxfp8 = scaling_mode == NVTE_MXFP8_1D_SCALING;
  if (mxfp8) {
    check_mxfp8(tokens_t, false, "tokens");
    check_mxfp8(recv_tokens_t, false, "recv_tokens");
    check_mxfp8(weight_t, true, "weight");
    check_mxfp8(act_out_t, true, "act_out");
    NVTE_CHECK(gemm_out_t.dtype() == DType::kBFloat16, "gemm_out must be bfloat16");
    check_mxfp8_dims(hidden, n / 2);
  } else {
    NVTE_CHECK(tokens_t.dtype() == DType::kBFloat16 && weight_t.dtype() == DType::kBFloat16,
               "tokens and weight must be bfloat16 or MXFP8");
    NVTE_CHECK(recv_tokens_t.dtype() == DType::kBFloat16 &&
                   gemm_out_t.dtype() == DType::kBFloat16 && act_out_t.dtype() == DType::kBFloat16,
               "recv_tokens, gemm_out and act_out must be bfloat16");
  }

  // The GEMM runs beside the dispatch and its tail on the SMs the dispatch frees, both claiming
  // tiles from one workspace.
  const size_t crows = compile_rows(ctx, rows, num_experts);
  ep::WorkspaceLayout layout;
  const ep::EpDispatchGemmConfig config =
      dispatch_fwd_config(ctx, crows, hidden, n, num_experts, scaling_mode);
  NVTE_CHECK(config.activation == activation, "activation must match overlap configuration");
  // No count exchange before the dispatch when the dispatch writes the GEMM's expert layout.
  const bool device_layout = config.device_layout;
  std::vector<tvm::ffi::Function> gemms{get_gemm(config, &layout)};
  // No tail with a reserve: it would take the reserved SMs while the dispatch runs.
  const int tail_clusters = ctx.group.reserved_sms > 0 ? 0 : ctx.all_clusters - ctx.num_clusters;
  if (tail_clusters > 0) {
    gemms.push_back(get_tail_gemm(config, tail_clusters, layout, "the GEMM tail"));
  }
  ScratchSpec scratch_spec{num_experts, crows};
  scratch_spec.row_ones = config.probability_in_fc2;
  GemmScratch scratch =
      claim_scratch(ws_base, ws_bytes, layout.total_bytes, scratch_spec, expert_token_offsets_t);
  scratch.init_tile_flags(layout, crows / ctx.alignment());
  // NCCL EP writes the expert starts, expert_offsets[0, num_experts), and the padded counts.
  TensorWrapper expert_starts(scratch.expert_offsets, std::vector<size_t>{num_experts},
                              DType::kInt64);

  // The dispatch publishes one flag per slot of rows; the GEMM behind it consumes ready tiles.
  TensorWrapper signal(scratch.signal,
                       std::vector<size_t>{static_cast<size_t>(scratch.signal_capacity)},
                       DType::kInt32);
  const ep::EpSignal dispatch_signal{signal.data(), ctx.alignment()};
  NVTECommWindow no_window{};
  if (device_layout) {
    // Flags, scheduler state and unset layout entries, before the dispatch that sets them. The
    // fused dispatch writes the starts and the padded counts in one scan, and the num total recv
    // tokens after them, final as it does not run with drops.
    scratch.unset_expert_offsets();
    ep::init_workspace(scratch.init, stream);
    TensorWrapper total(scratch.expert_offsets + num_experts, std::vector<size_t>{1},
                        DType::kInt64);
    ctx.backend.prepare_and_dispatch(handle_mem, topk_idx, tokens, tokens_win, topk_weights,
                                     no_window, recv_tokens, no_window, recv_topk_weights,
                                     no_window, recv_tokens_per_expert, total.data(),
                                     expert_starts.data(), &dispatch_signal, ctx.layer_cfg, stream);
  } else {
    // Capacity mode runs the routing prepare; eager mode ran nvte_ep_prepare already.
    if (!ctx.eager) {
      ctx.backend.prepare(handle_mem, topk_idx, recv_tokens_per_expert, total_recv_tokens,
                          expert_starts.data(), ctx.layer_cfg, stream);
    }
    // Flags, scheduler state and the final post-drop num total recv tokens, from NCCL EP's
    // post-drop starts and counts, before the dispatch that sets the flags.
    scratch.init.padded_counts = static_cast<const int64_t*>(recv_tokens_per_expert_t.data.dptr);
    ep::init_workspace(scratch.init, stream);
    ctx.backend.dispatch(handle_mem, topk_idx, tokens, tokens_win, topk_weights, no_window,
                         recv_tokens, no_window, recv_topk_weights, no_window, &dispatch_signal,
                         ctx.layer_cfg, stream);
  }

  // Shared inputs are already local and ready. Release the routed head from the shared FC1's
  // entry; it still consumes the dispatch's row flags. Exit waits join dispatch -> shared FC1
  // -> routed head -> routed tail, so subsequent ordinary launches see every output complete.
  if (shared_pdl) {
    shared_launch.launch(stream);
  }
  // Routed tiles start as the dispatch's flags are set. The tail is the head's dependent.
  auto a = at_rows(wrap_rowwise(recv_tokens_t, true), rows, crows);
  auto b = wrap_rowwise(weight_t, false);
  auto c = at_rows(wrap_rowwise(gemm_out_t, true), rows, crows);
  auto d = at_rows(wrap_rowwise(act_out_t, true), rows, crows);
  auto row_ends = wrap_row_ends(scratch);
  auto alpha = wrap_raw(scratch.ones, kNVTEFloat32, num_experts);
  auto ws = wrap_raw(scratch.base, kNVTEByte, layout.total_bytes);
  if (mxfp8) {
    auto sfb = wrap_mxfp8_scales(weight_t, false, num_experts * n, hidden);
    auto sfa = at_rows(wrap_mxfp8_scales(recv_tokens_t, false, rows, hidden), rows, crows);
    auto sfd = at_rows(wrap_mxfp8_scales(act_out_t, false, rows, n / 2), rows, crows);
    auto norm_const = wrap_raw(scratch.ones, kNVTEFloat32, 1);
    for (const tvm::ffi::Function& gemm : gemms) {
      gemm(&a, &b, &sfb, &sfa, &c, &d, &sfd, &row_ends, &alpha, &norm_const, &ws,
           static_cast<void*>(stream));
    }
  } else {
    auto prob = config.probability_in_fc2
                    ? wrap_raw(scratch.ones, kNVTEFloat32, crows)
                    : at_rows(wrap_rowwise(recv_topk_weights_t, false), rows, crows);
    for (const tvm::ffi::Function& gemm : gemms) {
      gemm(&a, &b, &c, &d, &row_ends, &alpha, &prob, &ws, static_cast<void*>(stream));
    }
  }
  if (!shared_pdl) {
    shared_launch.launch(stream);
  }
  // The layout the dispatch wrote ends in the recv total; no row drops in this mode. It follows
  // the GEMM launches so that it does not sit between the dispatch and its programmatic dependent.
  if (device_layout && total_recv_tokens != nullptr) {
    NVTE_CHECK_CUDA(cudaMemcpyAsync(total_recv_tokens_t->data.dptr,
                                    scratch.expert_offsets + num_experts, sizeof(int64_t),
                                    cudaMemcpyDefault, stream));
  }
}

void nvte_ep_combine_gemm_fwd(NVTETensor handle_mem, const NVTETensor gemm_in,
                              const NVTETensor recv_topk_weights,
                              const NVTETensor expert_token_offsets, const NVTETensor weight,
                              NVTETensor expert_out, NVTETensor result, NVTETensor workspace,
                              const NVTEEpLayerConfig* layer_cfg,
                              const NVTEEpOverlapConfig* overlap_cfg, cudaStream_t stream) {
  nvte_ep_combine_gemm_fwd_with_shared(handle_mem, gemm_in, recv_topk_weights, expert_token_offsets,
                                       weight, expert_out, result, workspace, layer_cfg,
                                       overlap_cfg, nullptr, stream);
}

void nvte_ep_combine_gemm_fwd_with_shared(
    NVTETensor handle_mem, const NVTETensor gemm_in, const NVTETensor recv_topk_weights,
    const NVTETensor expert_token_offsets, const NVTETensor weight, NVTETensor expert_out,
    NVTETensor result, NVTETensor workspace, const NVTEEpLayerConfig* layer_cfg,
    const NVTEEpOverlapConfig* overlap_cfg, const NVTEEpSharedExpert* shared, cudaStream_t stream) {
  NVTE_API_CALL(nvte_ep_combine_gemm_fwd);
  using namespace transformer_engine;
  const EpGemmContext ctx =
      make_context(layer_cfg, overlap_cfg, &NVTEEpGroupConfig::combine_fwd_num_sms);
  checkCuDriverContext(stream);
  const auto shared_options =
      shared != nullptr ? std::optional<NVTEEpSharedExpert>(ep::normalize_shared_expert(shared))
                        : std::nullopt;
  if (shared_options.has_value()) ep::validate_shared_stage_options(*shared_options, 1);
  const auto deferred_options =
      shared_options.has_value() && shared_options->deferred_fc1 != nullptr
          ? std::optional<NVTEEpSharedExpert>(
                ep::normalize_shared_expert(shared_options->deferred_fc1))
          : std::nullopt;
  NVTE_CHECK(shared == nullptr ||
                 overlap_scaling_mode(get_tensor(gemm_in, "gemm_in")) != NVTE_MXFP8_1D_SCALING,
             "Shared expert overlap requires BF16 routed operands");
  SharedLaunch shared_launch(1, shared, stream, false, result);
  SharedLaunch deferred_launch(0, deferred_options.has_value() ? &*deferred_options : nullptr,
                               stream, false);
  const auto [ws_base, ws_bytes] = workspace_span(workspace);
  const Tensor& gemm_in_t = get_tensor(gemm_in, "gemm_in");
  const Tensor& weight_t = get_tensor(weight, "weight");
  const Tensor& expert_out_t = get_tensor(expert_out, "expert_out");
  const Tensor& result_t = get_tensor(result, "result");
  const Tensor& expert_token_offsets_t = get_tensor(expert_token_offsets, "expert_token_offsets");
  const Tensor* const recv_topk_weights_t =
      transformer_engine::convertNVTETensor(recv_topk_weights);

  NVTE_CHECK(gemm_in_t.shape().size() == 2 && weight_t.shape().size() == 3,
             "gemm_in must be 2D and weight [num_local_experts, hidden_dim, ffn_dim]");
  const size_t rows = gemm_in_t.shape()[0];
  const size_t k = gemm_in_t.shape()[1];
  const size_t num_experts = weight_t.shape()[0];
  const size_t n = weight_t.shape()[1];
  check_rows(ctx, rows, "gemm_in");
  check_group_experts(ctx, num_experts);
  NVTE_CHECK(weight_t.shape()[2] == k, "weight columns must equal gemm_in columns");
  check_2d(expert_out_t, rows, n, "expert_out");
  NVTE_CHECK(result_t.shape().size() == 2 && result_t.shape()[1] == n, "result must be [T, ", n,
             "]");
  const NVTEScalingMode scaling_mode = overlap_scaling_mode(gemm_in_t);
  const bool mxfp8 = scaling_mode == NVTE_MXFP8_1D_SCALING;
  if (mxfp8) {
    check_mxfp8(gemm_in_t, true, "gemm_in");
    check_mxfp8(weight_t, true, "weight");
    check_mxfp8_dims(n, k);
  } else {
    NVTE_CHECK(gemm_in_t.dtype() == DType::kBFloat16 && weight_t.dtype() == DType::kBFloat16,
               "gemm_in and weight must be bfloat16 or MXFP8");
  }
  check_expert_token_offsets(expert_token_offsets_t, num_experts);
  const bool weighted = recv_topk_weights_t != nullptr;
  NVTE_CHECK(!ctx.overlap_cfg.probability_in_fc2 || weighted,
             "probability_in_fc2 requires recv_topk_weights in the combine GEMM");
  if (weighted) {
    check_vector(*recv_topk_weights_t, rows, DType::kFloat32, "recv_topk_weights");
  }
  if (deferred_options.has_value()) {
    NVTE_CHECK(!mxfp8, "deferred shared FC1 requires BF16 routed operands");
    const auto& first = *deferred_options;
    const auto& second = *shared_options;
    NVTE_CHECK(first.use_pdl && !second.use_pdl,
               "deferred shared FC1 requires PDL on FC1 and an ordinary FC2 launch");
    const auto& first_act = get_tensor(first.act, "shared_fc1_act");
    const auto& second_act = get_tensor(second.act, "shared_act");
    NVTE_CHECK(
        first_act.data.dptr == second_act.data.dptr && first_act.shape() == second_act.shape(),
        "deferred shared FC1 and FC2 must use the same activation buffer");
    const auto first_weight = get_tensor(first.weight, "shared_fc1_weight").shape();
    const auto second_weight = get_tensor(second.weight, "shared_weight").shape();
    NVTE_CHECK(first_weight[2] == second_weight[1] && first_weight[1] == 2 * second_weight[2],
               "deferred shared FC1 and FC2 hidden/FFN dimensions must match");
    const auto [first_base, first_bytes] = workspace_span(first.workspace);
    const auto [second_base, second_bytes] = workspace_span(second.workspace);
    const auto a = reinterpret_cast<uintptr_t>(first_base);
    const auto b = reinterpret_cast<uintptr_t>(second_base);
    NVTE_CHECK(a <= b ? first_bytes <= b - a : second_bytes <= a - b,
               "deferred shared FC1 and FC2 need non-overlapping workspaces");
  }

  // Without a reserve the GEMM launches on every SM and the clusters past those beside the combine
  // stop after the first chunk, leaving their SMs to the combine; with one it launches on the
  // clusters beside the combine only.
  ep::WorkspaceLayout layout;
  const size_t crows = compile_rows(ctx, rows, num_experts);
  ep::EpCombineGemmConfig config = combine_fwd_config(ctx, crows, k, n, num_experts, scaling_mode);
  const size_t n_chunk = config.n_chunk;
  const tvm::ffi::Function gemm = get_gemm(config, &layout);
  // Own workspace for the signal, scheduler and alpha words; the expert layout is the caller's
  // expert_token_offsets the dispatch wrote.
  ScratchSpec scratch_spec{num_experts, crows};
  scratch_spec.row_ones = !weighted;
  GemmScratch scratch =
      claim_scratch(ws_base, ws_bytes, layout.total_bytes, scratch_spec, expert_token_offsets_t);
  scratch.init_chunk_flags(layout, DIVUP(n, n_chunk));
  // The host callback runs synchronously within combine, including during graph capture.
  // All shared metadata and scratch are prepared outside the PDL chain.
  struct SharedWork {
    SharedLaunch& fc1;
    SharedLaunch& fc2;
    bool invoked = false;
    std::exception_ptr error;
  } work{deferred_launch, shared_launch, false, {}};
  ncclEpCombineConfig_t schedule = NCCL_EP_COMBINE_CONFIG_INIT;
  schedule.reduce_num_sms = static_cast<unsigned int>(ctx.overlap_cfg.combine_reduce_sms);
  if (deferred_options) {
    schedule.before_reduce_context = &work;
    schedule.enqueue_before_reduce = [](void* context, cudaStream_t s) noexcept -> ncclResult_t {
      auto& pending = *static_cast<SharedWork*>(context);
      if (pending.invoked) return ncclInternalError;
      pending.invoked = true;
      try {
        pending.fc1.launch(s);  // Independent local inputs. Join push at exit.
        pending.fc2.launch(s);  // Wait for FC1, then release reduce at entry.
        return ncclSuccess;
      } catch (...) {
        pending.error = std::current_exception();
        return ncclInternalError;
      }
    };
  }
  const bool custom = deferred_options.has_value() || schedule.reduce_num_sms != 0;
  if (custom) {
    TensorWrapper ready(scratch.base + layout.signal, std::vector<size_t>{DIVUP(n, n_chunk)},
                        DType::kInt32);
    const ep::EpSignal signal{ready.data(), n_chunk};
    ctx.backend.validate_combine_config(handle_mem, expert_out, result, signal, ctx.layer_cfg,
                                        schedule);
  }
  // Separate initialized metadata/counters precede the whole routed/PDL chain.
  // The original shared FC2 initializer keeps its position when no FC1 is deferred.
  shared_launch.initialize(stream);
  deferred_launch.initialize(stream);
  ep::init_workspace(scratch.init, stream);

  // The GEMM fills the flags; the combine is its programmatic dependent.
  auto a = at_rows(wrap_rowwise(gemm_in_t, true), rows, crows);
  auto b = wrap_rowwise(weight_t, false);
  auto d = at_rows(wrap_rowwise(expert_out_t, true), rows, crows);
  auto row_ends = wrap_row_ends(scratch);
  auto alpha = wrap_raw(scratch.ones, kNVTEFloat32, num_experts);
  auto prob = weighted ? at_rows(wrap_rowwise(*recv_topk_weights_t, false), rows, crows)
                       : wrap_raw(scratch.ones, kNVTEFloat32, crows);
  auto ws = wrap_raw(scratch.base, kNVTEByte, layout.total_bytes);
  if (mxfp8) {
    auto sfb = wrap_mxfp8_scales(weight_t, false, num_experts * n, k);
    auto sfa = at_rows(wrap_mxfp8_scales(gemm_in_t, false, rows, k), rows, crows);
    gemm(&a, &b, &sfb, &sfa, &d, &row_ends, &alpha, &prob, &ws, static_cast<void*>(stream));
  } else {
    gemm(&a, &b, &d, &row_ends, &alpha, &prob, &ws, static_cast<void*>(stream));
  }

  NVTECommWindow no_window{};
  TensorWrapper signal(scratch.base + layout.signal, std::vector<size_t>{DIVUP(n, n_chunk)},
                       DType::kInt32);
  const ep::EpSignal combine_signal{signal.data(), n_chunk};
  try {
    ctx.backend.combine(handle_mem, expert_out, no_window, result, &combine_signal, ctx.layer_cfg,
                        stream, custom ? &schedule : nullptr);
  } catch (...) {
    if (work.error) std::rethrow_exception(work.error);
    throw;
  }
  if (deferred_options) {
    NVTE_CHECK(work.invoked, "NCCL EP did not enqueue shared work before reduction");
  } else {
    // Stagewise FC1 ran during dispatch. FC2 follows combine on this path.
    shared_launch.launch(stream);
  }
}

void nvte_ep_combine_gemm_bwd(NVTETensor handle_mem, const NVTETensor grad_result,
                              NVTECommWindow grad_result_win, const NVTETensor gemm_out,
                              const NVTETensor recv_topk_weights,
                              const NVTETensor expert_token_offsets, const NVTETensor weight,
                              const NVTETensor wgrad_input, NVTETensor grad_expert_out,
                              NVTETensor grad_gemm_out, NVTETensor grad_recv_topk_weights,
                              NVTETensor act_out, NVTETensor weight_grad,
                              int accumulate_weight_grad, NVTETensor workspace,
                              NVTEEpActivation activation, const NVTEEpLayerConfig* layer_cfg,
                              const NVTEEpOverlapConfig* overlap_cfg, cudaStream_t stream) {
  nvte_ep_combine_gemm_bwd_with_shared(handle_mem, grad_result, grad_result_win, gemm_out,
                                       recv_topk_weights, expert_token_offsets, weight, wgrad_input,
                                       grad_expert_out, grad_gemm_out, grad_recv_topk_weights,
                                       act_out, weight_grad, accumulate_weight_grad, workspace,
                                       activation, layer_cfg, overlap_cfg, nullptr, stream);
}

void nvte_ep_combine_gemm_bwd_with_shared(
    NVTETensor handle_mem, const NVTETensor grad_result, NVTECommWindow grad_result_win,
    const NVTETensor gemm_out, const NVTETensor recv_topk_weights,
    const NVTETensor expert_token_offsets, const NVTETensor weight, const NVTETensor wgrad_input,
    NVTETensor grad_expert_out, NVTETensor grad_gemm_out, NVTETensor grad_recv_topk_weights,
    NVTETensor act_out, NVTETensor weight_grad, int accumulate_weight_grad, NVTETensor workspace,
    NVTEEpActivation activation, const NVTEEpLayerConfig* layer_cfg,
    const NVTEEpOverlapConfig* overlap_cfg, const NVTEEpSharedExpert* shared, cudaStream_t stream) {
  NVTE_API_CALL(nvte_ep_combine_gemm_bwd);
  using namespace transformer_engine;
  NVTE_CHECK(activation == NVTE_EP_ACTIVATION_SWIGLU || activation == NVTE_EP_ACTIVATION_SITU,
             "unsupported EP activation");
  const EpGemmContext ctx =
      make_context(layer_cfg, overlap_cfg, &NVTEEpGroupConfig::dispatch_bwd_num_sms);
  checkCuDriverContext(stream);
  NVTE_CHECK(shared == nullptr || overlap_scaling_mode(get_tensor(grad_result, "grad_result")) !=
                                      NVTE_MXFP8_1D_SCALING,
             "Shared expert overlap requires BF16 routed operands");
  SharedLaunch shared_launch(2, shared, stream);
  const auto [ws_base, ws_bytes] = workspace_span(workspace);
  const Tensor& grad_result_t = get_tensor(grad_result, "grad_result");
  const Tensor& gemm_out_t = get_tensor(gemm_out, "gemm_out");
  const Tensor& recv_topk_weights_t = get_tensor(recv_topk_weights, "recv_topk_weights");
  const Tensor& expert_token_offsets_t = get_tensor(expert_token_offsets, "expert_token_offsets");
  const Tensor& weight_t = get_tensor(weight, "weight");
  const Tensor& grad_expert_out_t = get_tensor(grad_expert_out, "grad_expert_out");
  const Tensor& grad_gemm_out_t = get_tensor(grad_gemm_out, "grad_gemm_out");
  const Tensor& grad_recv_topk_weights_t =
      get_tensor(grad_recv_topk_weights, "grad_recv_topk_weights");
  const Tensor* const wgrad_input_t = transformer_engine::convertNVTETensor(wgrad_input);
  const Tensor* const act_out_t = transformer_engine::convertNVTETensor(act_out);
  const Tensor* const weight_grad_t = transformer_engine::convertNVTETensor(weight_grad);

  NVTE_CHECK(grad_expert_out_t.shape().size() == 2 && weight_t.shape().size() == 3,
             "grad_expert_out must be 2D and weight [num_local_experts, hidden_dim, ffn_dim]");
  const size_t rows = grad_expert_out_t.shape()[0];
  const size_t hidden = grad_expert_out_t.shape()[1];
  const size_t num_experts = weight_t.shape()[0];
  const size_t ffn = weight_t.shape()[2];
  check_rows(ctx, rows, "grad_expert_out");
  check_group_experts(ctx, num_experts);
  NVTE_CHECK(weight_t.shape()[1] == hidden,
             "weight must be [experts, hidden, ffn] with hidden the grad_expert_out columns");
  check_2d(gemm_out_t, rows, 2 * ffn, "gemm_out");
  check_2d(grad_gemm_out_t, rows, 2 * ffn, "grad_gemm_out");
  NVTE_CHECK(grad_result_t.shape().size() == 2 && grad_result_t.shape()[1] == hidden,
             "grad_result must be [T, ", hidden, "]");
  NVTE_CHECK(gemm_out_t.dtype() == DType::kBFloat16, "gemm_out must be bfloat16");
  const NVTEScalingMode scaling_mode = overlap_scaling_mode(grad_result_t);
  const bool mxfp8 = scaling_mode == NVTE_MXFP8_1D_SCALING;
  if (mxfp8) {
    check_mxfp8(grad_result_t, false, "grad_result");
    check_mxfp8(grad_expert_out_t, false, "grad_expert_out");
    check_mxfp8(weight_t, true, "weight");
    check_mxfp8(grad_gemm_out_t, true, "grad_gemm_out");
    if (act_out != nullptr) {
      check_mxfp8(*act_out_t, true, "act_out");
      check_2d(*act_out_t, rows, ffn, "act_out");
    }
    NVTE_CHECK(act_out != nullptr || weight_grad == nullptr,
               "the MXFP8 weight gradient reads the act_out this call writes");
    check_mxfp8_dims(hidden, ffn);
  } else {
    NVTE_CHECK(grad_result_t.dtype() == DType::kBFloat16 && weight_t.dtype() == DType::kBFloat16,
               "grad_result and weight must be bfloat16 or MXFP8");
    NVTE_CHECK(grad_expert_out_t.dtype() == DType::kBFloat16 &&
                   grad_gemm_out_t.dtype() == DType::kBFloat16,
               "grad_expert_out and grad_gemm_out must be bfloat16 or MXFP8");
    NVTE_CHECK(!ctx.overlap_cfg.probability_in_fc2 || weight_grad == nullptr || act_out != nullptr,
               "probability_in_fc2 requires recomputed weighted act_out for the FC2 gradient");
    if (act_out != nullptr) {
      check_2d(*act_out_t, rows, ffn, "act_out");
      NVTE_CHECK(act_out_t->dtype() == DType::kBFloat16, "act_out must be bfloat16");
      NVTE_CHECK(weight_grad == nullptr ||
                     (wgrad_input_t != nullptr && wgrad_input_t->data.dptr == act_out_t->data.dptr),
                 "BF16 recomputed act_out must also be the weight gradient input");
    }
  }
  check_expert_token_offsets(expert_token_offsets_t, num_experts);
  check_vector(recv_topk_weights_t, rows, DType::kFloat32, "recv_topk_weights");
  check_vector(grad_recv_topk_weights_t, rows, DType::kFloat32, "grad_recv_topk_weights");

  // The MXFP8 weight gradient reads the columnwise grad_expert_out that this call writes.
  const bool requant = mxfp8 && grad_expert_out_t.columnwise_data.dptr != nullptr;
  NVTE_CHECK(!mxfp8 || weight_grad == nullptr || requant,
             "the MXFP8 weight gradient needs the columnwise grad_expert_out");
  const size_t crows = compile_rows(ctx, rows, num_experts);
  // BF16 shared operands are ready independently of reverse dispatch. Schedule that work
  // before the routed dGLU; other recipes retain the trailing shared launch.
  const bool shared_early = shared != nullptr && shared->use_pdl != 0 && !mxfp8;
  // A trailing shared launch may overlap the routed weight gradient unless a deterministic
  // dprob reduction follows it and retains the original completion boundary.
  const bool release_shared =
      !shared_early && shared != nullptr && shared->use_pdl != 0 && ctx.group.deterministic == 0;
  const std::optional<Wgrad> wgrad =
      make_wgrad(ctx, grad_expert_out_t, wgrad_input_t, weight_grad_t, accumulate_weight_grad, rows,
                 num_experts, scaling_mode, release_shared, crows);

  ep::WorkspaceLayout layout;
  ep::EpDispatchGemmConfig config =
      fc2_dgrad_config(ctx, crows, hidden, ffn, num_experts, scaling_mode);
  NVTE_CHECK(config.activation == activation, "activation must match overlap configuration");
  // MXFP8 also writes columnwise grad_gemm_out when requested.
  config.d_col = mxfp8 && grad_gemm_out_t.columnwise_data.dptr != nullptr;
  config.h = act_out != nullptr;
  // The GEMM writes each row's routing-weight gradient into one slot per output tile, which a
  // kernel after the weight gradient sums in a fixed order; or adds it atomically.
  const size_t dprob_slots = dprob_slot_count(config.deterministic, crows, ffn);
  tvm::ffi::Function gemm = get_gemm(config, &layout);
  ScratchSpec scratch_spec{num_experts, crows};
  scratch_spec.row_ones = false;
  scratch_spec.wgrad_bytes = wgrad ? wgrad->layout.total_bytes : 0;
  scratch_spec.dprob_slots_bytes = dprob_slots * sizeof(float);
  GemmScratch scratch =
      claim_scratch(ws_base, ws_bytes, layout.total_bytes, scratch_spec, expert_token_offsets_t);
  scratch.init_tile_flags(layout, crows / ctx.alignment());
  if (wgrad) {
    scratch.init_wgrad_counter(wgrad->layout);
  }
  if (config.deterministic) {
    scratch.init.fill_words(scratch.dprob_slots, static_cast<int>(dprob_slots), ep::kFillZero);
  }
  if (requant) {
    scratch.init_requant_offsets(hidden);
  }
  ep::init_workspace(scratch.init, stream);

  // The reverse dispatch publishes one flag per slot; the GEMM consumes ready tiles.
  TensorWrapper signal(scratch.signal,
                       std::vector<size_t>{static_cast<size_t>(scratch.signal_capacity)},
                       DType::kInt32);
  const ep::EpSignal dispatch_signal{signal.data(), ctx.alignment()};
  NVTECommWindow no_window{};
  ctx.backend.combine_bwd(handle_mem, grad_result, grad_result_win, grad_expert_out, no_window,
                          &dispatch_signal, ctx.layer_cfg, stream);
  // The same-stream PDL chain preserves the original dispatch producer's admission guarantee.
  // Routed dGLU still consumes its original readiness flags. Shared dW2 reads saved activation
  // and local grad_output, so it does not need the shared dGLU output.
  if (shared_early) {
    shared_launch.launch(stream);
  }

  // FC2 data gradient with the SwiGLU backward in its epilogue.
  auto a = at_rows(wrap_rowwise(grad_expert_out_t, true), rows, crows);
  auto c = at_rows(wrap_rowwise(gemm_out_t, true), rows, crows);
  auto d = at_rows(wrap_rowwise(grad_gemm_out_t, true), rows, crows);
  auto dprob = config.deterministic
                   ? wrap_raw(scratch.dprob_slots, kNVTEFloat32, dprob_slots)
                   : at_rows(wrap_rowwise(grad_recv_topk_weights_t, false), rows, crows);
  auto row_ends = wrap_row_ends(scratch);
  auto alpha = wrap_raw(scratch.ones, kNVTEFloat32, num_experts);
  auto prob = at_rows(wrap_rowwise(recv_topk_weights_t, false), rows, crows);
  auto ws = wrap_raw(scratch.base, kNVTEByte, layout.total_bytes);
  // The GEMM's tail on the SMs the reverse dispatch frees takes the tiles the GEMM has not claimed;
  // none with a reserve, as it would take the reserved SMs.
  const int tail_clusters = ctx.group.reserved_sms > 0 ? 0 : ctx.all_clusters - ctx.num_clusters;
  if (mxfp8) {
    // The columnwise forward weight; the epilogue also recomputes act_out columnwise.
    auto b = wrap_mxfp8_columnwise(weight_t, false);
    auto sfb = wrap_mxfp8_scales(weight_t, true, num_experts * hidden, ffn);
    auto sfa = at_rows(wrap_mxfp8_scales(grad_expert_out_t, false, rows, hidden), rows, crows);
    // An output that is not written passes as None.
    DLTensorWrapper d_col, sfd_col, h, sfh_col;
    if (config.d_col) {
      d_col = at_rows(wrap_mxfp8_columnwise(grad_gemm_out_t, true), rows, crows);
      sfd_col = at_rows(wrap_mxfp8_scales(grad_gemm_out_t, true, rows, 2 * ffn), rows, crows);
    }
    if (config.h) {
      h = at_rows(wrap_mxfp8_columnwise(*act_out_t, true), rows, crows);
      sfh_col = at_rows(wrap_mxfp8_scales(*act_out_t, true, rows, ffn), rows, crows);
    }
    auto sfd_row = at_rows(wrap_mxfp8_scales(grad_gemm_out_t, false, rows, 2 * ffn), rows, crows);
    auto norm_const = wrap_raw(scratch.ones, kNVTEFloat32, 1);
    const auto launch = [&](const tvm::ffi::Function& fn) {
      fn(&a, &b, &sfb, &sfa, &c, &d, &d_col, &sfd_row, &sfd_col, &h, &sfh_col, &dprob, &row_ends,
         &alpha, &prob, &norm_const, &ws, static_cast<void*>(stream));
    };
    launch(gemm);
    if (tail_clusters > 0) {
      launch(get_tail_gemm(config, tail_clusters, layout, "the dGLU tail"));
    }
  } else {
    auto b = wrap_rowwise(weight_t, false);
    DLTensorWrapper h;
    if (config.h) h = at_rows(wrap_rowwise(*act_out_t, true), rows, crows);
    const auto launch = [&](const tvm::ffi::Function& fn) {
      fn(&a, &b, &c, &d, &dprob, &h, &row_ends, &alpha, &prob, &ws, static_cast<void*>(stream));
    };
    launch(gemm);
    if (tail_clusters > 0) {
      launch(get_tail_gemm(config, tail_clusters, layout, "the dGLU tail"));
    }
  }
  // The columnwise grad_expert_out, on every SM once the GEMM and its tail complete: only then
  // are all rows delivered, and it takes no per-tile readiness signal.
  if (requant) {
    launch_requant(grad_expert_out_t, scratch, rows, hidden, num_experts, stream);
  }
  // The weight gradient on every SM once the GEMM, its tail and the requant complete.
  if (wgrad) {
    launch_wgrad(*wgrad, scratch, ctx.all_clusters, stream);
  }
  // Sums the slots once the GEMM and its tail complete: stream order, after everything launched.
  if (config.deterministic) {
    ep::accumulate_recv_topk_weight_grads(
        scratch.dprob_slots, static_cast<float*>(grad_recv_topk_weights_t.data.dptr),
        static_cast<int>(rows), static_cast<int>(ep::dprob_slots_per_row(ffn)), stream);
  }
  if (!shared_early) {
    shared_launch.launch(stream);
  }
}

void nvte_ep_dispatch_gemm_bwd(NVTETensor handle_mem, const NVTETensor grad_gemm_out,
                               const NVTETensor grad_recv_topk_weights,
                               const NVTETensor expert_token_offsets, const NVTETensor weight,
                               const NVTETensor wgrad_input, NVTETensor grad_recv_tokens,
                               NVTETensor grad_tokens, NVTETensor grad_topk_weights,
                               NVTETensor weight_grad, int accumulate_weight_grad,
                               NVTETensor workspace, const NVTEEpLayerConfig* layer_cfg,
                               const NVTEEpOverlapConfig* overlap_cfg, cudaStream_t stream) {
  nvte_ep_dispatch_gemm_bwd_with_shared(
      handle_mem, grad_gemm_out, grad_recv_topk_weights, expert_token_offsets, weight, wgrad_input,
      grad_recv_tokens, grad_tokens, grad_topk_weights, weight_grad, accumulate_weight_grad,
      workspace, layer_cfg, overlap_cfg, nullptr, stream);
}

void nvte_ep_dispatch_gemm_bwd_with_shared(
    NVTETensor handle_mem, const NVTETensor grad_gemm_out, const NVTETensor grad_recv_topk_weights,
    const NVTETensor expert_token_offsets, const NVTETensor weight, const NVTETensor wgrad_input,
    NVTETensor grad_recv_tokens, NVTETensor grad_tokens, NVTETensor grad_topk_weights,
    NVTETensor weight_grad, int accumulate_weight_grad, NVTETensor workspace,
    const NVTEEpLayerConfig* layer_cfg, const NVTEEpOverlapConfig* overlap_cfg,
    const NVTEEpSharedExpert* shared, cudaStream_t stream) {
  NVTE_API_CALL(nvte_ep_dispatch_gemm_bwd);
  using namespace transformer_engine;
  const EpGemmContext ctx =
      make_context(layer_cfg, overlap_cfg, &NVTEEpGroupConfig::combine_bwd_num_sms);
  checkCuDriverContext(stream);
  NVTE_CHECK(shared == nullptr || overlap_scaling_mode(get_tensor(
                                      grad_gemm_out, "grad_gemm_out")) != NVTE_MXFP8_1D_SCALING,
             "Shared expert overlap requires BF16 routed operands");
  SharedLaunch shared_launch(3, shared, stream, true, grad_tokens);
  const bool shared_pdl = shared != nullptr && shared->use_pdl != 0;
  const auto [ws_base, ws_bytes] = workspace_span(workspace);
  const Tensor& grad_gemm_out_t = get_tensor(grad_gemm_out, "grad_gemm_out");
  const Tensor& grad_recv_topk_weights_t =
      get_tensor(grad_recv_topk_weights, "grad_recv_topk_weights");
  const Tensor& expert_token_offsets_t = get_tensor(expert_token_offsets, "expert_token_offsets");
  const Tensor& weight_t = get_tensor(weight, "weight");
  const Tensor& grad_recv_tokens_t = get_tensor(grad_recv_tokens, "grad_recv_tokens");
  const Tensor& grad_tokens_t = get_tensor(grad_tokens, "grad_tokens");
  const Tensor* const wgrad_input_t = transformer_engine::convertNVTETensor(wgrad_input);
  const Tensor* const weight_grad_t = transformer_engine::convertNVTETensor(weight_grad);

  NVTE_CHECK(grad_gemm_out_t.shape().size() == 2 && grad_recv_tokens_t.shape().size() == 2 &&
                 weight_t.shape().size() == 3,
             "grad_gemm_out and grad_recv_tokens must be 2D and weight [num_local_experts, "
             "2 * ffn_dim, hidden_dim]");
  const size_t rows = grad_gemm_out_t.shape()[0];
  const size_t k = grad_gemm_out_t.shape()[1];
  const size_t hidden = grad_recv_tokens_t.shape()[1];
  const size_t num_experts = weight_t.shape()[0];
  check_rows(ctx, rows, "grad_gemm_out");
  check_group_experts(ctx, num_experts);
  NVTE_CHECK(weight_t.shape()[1] == k && weight_t.shape()[2] == hidden,
             "weight must be [experts, 2 * ffn, hidden]");
  check_2d(grad_recv_tokens_t, rows, hidden, "grad_recv_tokens");
  NVTE_CHECK(grad_tokens_t.shape().size() == 2 && grad_tokens_t.shape()[1] == hidden,
             "grad_tokens must be [T, ", hidden, "]");
  check_expert_token_offsets(expert_token_offsets_t, num_experts);
  check_vector(grad_recv_topk_weights_t, rows, DType::kFloat32, "grad_recv_topk_weights");
  const NVTEScalingMode scaling_mode = overlap_scaling_mode(grad_gemm_out_t);
  const bool mxfp8 = scaling_mode == NVTE_MXFP8_1D_SCALING;
  if (mxfp8) {
    check_mxfp8(grad_gemm_out_t, true, "grad_gemm_out");
    check_mxfp8(weight_t, true, "weight");
    NVTE_CHECK(grad_recv_tokens_t.dtype() == DType::kBFloat16, "grad_recv_tokens must be bfloat16");
    check_mxfp8_dims(hidden, k / 2);
  } else {
    NVTE_CHECK(grad_gemm_out_t.dtype() == DType::kBFloat16 && weight_t.dtype() == DType::kBFloat16,
               "grad_gemm_out and weight must be bfloat16 or MXFP8");
  }
  const size_t crows = compile_rows(ctx, rows, num_experts);
  const std::optional<Wgrad> wgrad =
      make_wgrad(ctx, grad_gemm_out_t, wgrad_input_t, weight_grad_t, accumulate_weight_grad, rows,
                 num_experts, scaling_mode, /*dependents_at_entry=*/true, crows);
  // MXFP8: the call writes the columnwise wgrad_input from its rowwise data when that is set.
  const bool requant = wgrad && mxfp8 && wgrad_input_t->data.dptr != nullptr;
  const size_t chunk = combine_chunk(hidden, ctx.overlap_cfg.combine_chunk_hidden);
  const size_t num_chunks = DIVUP(hidden, chunk);

  // The weight gradient runs beside the dispatch backward.
  ep::WorkspaceLayout layout;
  ep::EpCombineGemmConfig config =
      fc1_dgrad_config(ctx, crows, k, hidden, num_experts, scaling_mode, wgrad.has_value());
  const bool shared_tail = shared_pdl && !mxfp8 && wgrad.has_value();
  NVTE_CHECK(ctx.overlap_cfg.combine_bwd_reduce_sms == 0 || wgrad.has_value(),
             "backward reduction budget requires a routed weight gradient (unsignaled combine)");
  if (shared_tail || ctx.overlap_cfg.combine_bwd_reduce_sms != 0) {
    NVTE_CHECK(ep::nccl_ep::combine_config_size() >= NCCL_EP_COMBINE_CONFIG_V3_SIZE,
               "NCCL EP combine-config V4 is required for shared backward PDL or a backward "
               "reduction budget");
  }
  // The original ordinary dgrad/wgrad/push chain is unchanged. Only the final ordinary
  // reduction releases shared work; it still waits for push completion before reading staging.
  const tvm::ffi::Function gemm = get_gemm(config, &layout);
  ScratchSpec scratch_spec{num_experts, crows};
  scratch_spec.wgrad_bytes = wgrad ? wgrad->layout.total_bytes : 0;
  GemmScratch scratch =
      claim_scratch(ws_base, ws_bytes, layout.total_bytes, scratch_spec, expert_token_offsets_t);
  if (wgrad) {
    scratch.init_no_flags(layout);
  } else {
    scratch.init_chunk_flags(layout, num_chunks);
  }
  if (wgrad) {
    scratch.init_wgrad_counter(wgrad->layout);
  }
  if (requant) {
    scratch.init_requant_offsets(hidden);
  }
  ep::init_workspace(scratch.init, stream);
  // The columnwise wgrad_input, before the GEMM. It reads the resident dispatched tokens, so it
  // needs no readiness signal.
  if (requant) {
    launch_requant(*wgrad_input_t, scratch, rows, hidden, num_experts, stream);
  }

  // Without a weight gradient the GEMM fills the chunk flags and the dispatch backward is its
  // programmatic dependent; with one the GEMM publishes nothing and runs to completion first.
  auto a = at_rows(wrap_rowwise(grad_gemm_out_t, true), rows, crows);
  auto d = at_rows(wrap_rowwise(grad_recv_tokens_t, true), rows, crows);
  auto row_ends = wrap_row_ends(scratch);
  auto alpha = wrap_raw(scratch.ones, kNVTEFloat32, num_experts);
  auto prob = wrap_raw(scratch.ones, kNVTEFloat32, crows);
  auto ws = wrap_raw(scratch.base, kNVTEByte, layout.total_bytes);
  if (mxfp8) {
    // The columnwise forward weight.
    auto b = wrap_mxfp8_columnwise(weight_t, false);
    auto sfb = wrap_mxfp8_scales(weight_t, true, num_experts * k, hidden);
    auto sfa = at_rows(wrap_mxfp8_scales(grad_gemm_out_t, false, rows, k), rows, crows);
    gemm(&a, &b, &sfb, &sfa, &d, &row_ends, &alpha, &prob, &ws, static_cast<void*>(stream));
  } else {
    auto b = wrap_rowwise(weight_t, false);
    gemm(&a, &b, &d, &row_ends, &alpha, &prob, &ws, static_cast<void*>(stream));
  }
  // The weight gradient starts once the GEMM completes and lets the dispatch backward in.
  if (wgrad) {
    // The push launches its reduce after the wgrad, so the wgrad keeps every SM beside the comm.
    launch_wgrad(*wgrad, scratch, ctx.num_clusters, stream);
  }

  NVTECommWindow no_window{};
  TensorWrapper signal(scratch.signal, std::vector<size_t>{num_chunks}, DType::kInt32);
  const ep::EpSignal combine_signal{signal.data(), chunk};
  // Preserve the existing bridge when routed wgrad is omitted or for other routed recipes.
  // Both schedules retain the unsignaled push with wgrad, or the original flags without wgrad.
  if (shared_pdl && !shared_tail) {
    shared_launch.launch(stream);
  }
  ctx.backend.dispatch_bwd(handle_mem, grad_recv_tokens, no_window, grad_recv_topk_weights,
                           no_window, grad_tokens, grad_topk_weights,
                           wgrad ? nullptr : &combine_signal, ctx.layer_cfg, stream,
                           ctx.overlap_cfg.combine_bwd_reduce_sms, shared_tail);
  // Independent shared operands are ready from the previous API. Elected exit joins retain
  // the reduction's completion contract without keeping every completed shared CTA resident.
  if (!shared_pdl || shared_tail) {
    shared_launch.launch(stream);
  }
}

}  // extern "C"

#else  // !NVTE_WITH_NCCL_EP: throwing stubs.

namespace {
[[noreturn]] void ep_gemm_not_built() {
  NVTE_ERROR("The EP grouped GEMMs need TransformerEngine built with NVTE_WITH_NCCL_EP=1.");
}
}  // namespace

extern "C" {

int nvte_ep_supports_shared_combine(void) { return 0; }

size_t nvte_ep_overlap_workspace_size(size_t, size_t, size_t, size_t, int, int,
                                      const NVTEEpLayerConfig*, const NVTEEpOverlapConfig*) {
  ep_gemm_not_built();
}

void nvte_ep_dispatch_gemm_fwd(NVTETensor, NVTETensor, NVTETensor, NVTECommWindow, NVTETensor,
                               NVTETensor, NVTETensor, NVTETensor, NVTETensor, NVTETensor,
                               NVTETensor, NVTETensor, NVTETensor, NVTETensor, NVTEEpActivation,
                               const NVTEEpLayerConfig*, const NVTEEpOverlapConfig*, cudaStream_t) {
  ep_gemm_not_built();
}

void nvte_ep_combine_gemm_fwd(NVTETensor, NVTETensor, NVTETensor, NVTETensor, NVTETensor,
                              NVTETensor, NVTETensor, NVTETensor, const NVTEEpLayerConfig*,
                              const NVTEEpOverlapConfig*, cudaStream_t) {
  ep_gemm_not_built();
}

void nvte_ep_combine_gemm_bwd(NVTETensor, NVTETensor, NVTECommWindow, NVTETensor, NVTETensor,
                              NVTETensor, NVTETensor, NVTETensor, NVTETensor, NVTETensor,
                              NVTETensor, NVTETensor, NVTETensor, int, NVTETensor, NVTEEpActivation,
                              const NVTEEpLayerConfig*, const NVTEEpOverlapConfig*, cudaStream_t) {
  ep_gemm_not_built();
}

void nvte_ep_dispatch_gemm_bwd(NVTETensor, NVTETensor, NVTETensor, NVTETensor, NVTETensor,
                               NVTETensor, NVTETensor, NVTETensor, NVTETensor, NVTETensor, int,
                               NVTETensor, const NVTEEpLayerConfig*, const NVTEEpOverlapConfig*,
                               cudaStream_t) {
  ep_gemm_not_built();
}

size_t nvte_ep_shared_workspace_size(int, size_t, size_t, size_t, int, int, float) {
  ep_gemm_not_built();
}

void nvte_ep_dispatch_gemm_fwd_with_shared(
    NVTETensor handle_mem, const NVTETensor topk_idx, const NVTETensor tokens,
    NVTECommWindow tokens_win, const NVTETensor topk_weights, const NVTETensor weight,
    NVTETensor recv_tokens, NVTETensor recv_topk_weights, NVTETensor gemm_out, NVTETensor act_out,
    NVTETensor recv_tokens_per_expert, NVTETensor expert_token_offsets,
    NVTETensor total_recv_tokens, NVTETensor workspace, NVTEEpActivation activation,
    const NVTEEpLayerConfig* layer_cfg, const NVTEEpOverlapConfig* overlap_cfg,
    const NVTEEpSharedExpert* shared, cudaStream_t stream) {
  ep_gemm_not_built();
}

void nvte_ep_combine_gemm_fwd_with_shared(
    NVTETensor handle_mem, const NVTETensor gemm_in, const NVTETensor recv_topk_weights,
    const NVTETensor expert_token_offsets, const NVTETensor weight, NVTETensor expert_out,
    NVTETensor result, NVTETensor workspace, const NVTEEpLayerConfig* layer_cfg,
    const NVTEEpOverlapConfig* overlap_cfg, const NVTEEpSharedExpert* shared, cudaStream_t stream) {
  ep_gemm_not_built();
}

void nvte_ep_combine_gemm_bwd_with_shared(
    NVTETensor handle_mem, const NVTETensor grad_result, NVTECommWindow grad_result_win,
    const NVTETensor gemm_out, const NVTETensor recv_topk_weights,
    const NVTETensor expert_token_offsets, const NVTETensor weight, const NVTETensor wgrad_input,
    NVTETensor grad_expert_out, NVTETensor grad_gemm_out, NVTETensor grad_recv_topk_weights,
    NVTETensor act_out, NVTETensor weight_grad, int accumulate_weight_grad, NVTETensor workspace,
    NVTEEpActivation activation, const NVTEEpLayerConfig* layer_cfg,
    const NVTEEpOverlapConfig* overlap_cfg, const NVTEEpSharedExpert* shared, cudaStream_t stream) {
  ep_gemm_not_built();
}

void nvte_ep_dispatch_gemm_bwd_with_shared(
    NVTETensor handle_mem, const NVTETensor grad_gemm_out, const NVTETensor grad_recv_topk_weights,
    const NVTETensor expert_token_offsets, const NVTETensor weight, const NVTETensor wgrad_input,
    NVTETensor grad_recv_tokens, NVTETensor grad_tokens, NVTETensor grad_topk_weights,
    NVTETensor weight_grad, int accumulate_weight_grad, NVTETensor workspace,
    const NVTEEpLayerConfig* layer_cfg, const NVTEEpOverlapConfig* overlap_cfg,
    const NVTEEpSharedExpert* shared, cudaStream_t stream) {
  ep_gemm_not_built();
}

}  // extern "C"

#endif
