/*************************************************************************
 * Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * See LICENSE for license information.
 ************************************************************************/

/*! \file ep.h
 *  \brief Public C API for Expert Parallelism. Per-step ops are
 *         allocation-free and CUDA graph-capturable.
 *
 *  Per layer: call nvte_ep_handle_mem_size(layer_cfg) for the buffer size;
 *  allocate handle_mem as a kByte NVTETensor. Per step: nvte_ep_prepare seeds
 *  routing, then nvte_ep_dispatch / nvte_ep_combine / _bwd consume it. Each per-step op
 *  takes the layer config explicitly and binds from handle_mem, so handle_mem may be
 *  relocated between calls.
 *
 *  The *_v2 ops are deprecated aliases kept for source compatibility; they forward to the
 *  identically-signed base ops. Use the base ops.
 */

#ifndef TRANSFORMER_ENGINE_EP_H_
#define TRANSFORMER_ENGINE_EP_H_

#include <cuda_runtime_api.h>
#include <stddef.h>
#include <transformer_engine/comm_window.h>
#include <transformer_engine/transformer_engine.h>

#ifdef __cplusplus
extern "C" {
#endif

/* -- Config structs ------------------------------------------------------- */
/* Each config begins with struct_size so the API can add fields without
 * breaking ABI. The backend reads only the bytes struct_size covers and
 * zero-defaults the rest; struct_size 0 means the base layout. Append new
 * fields at the end only; never reorder, resize, or remove existing ones. */

/*! \brief Group-level EP configuration (fixed for the EP group lifetime). */
typedef struct {
  /*! Struct size in bytes, or 0 for the base layout. Set to
   *  sizeof(NVTEEpGroupConfig) to include fields added in newer versions. */
  size_t struct_size;
  /*! EP world size. */
  int ep_size;
  /*! Total experts across all ranks. */
  int num_experts;
  /*! Upper bound on tokens this rank sends per dispatch. */
  int max_tokens_per_rank;
  /*! Upper bound on tokens this rank receives per dispatch. 0 selects eager
   *  mode: the caller sizes recv buffers to the per-routing recv count. */
  int max_recv_tokens_per_rank;
  /*! Token hidden dimension. */
  int hidden_dim;
  /*! Widest token dtype the group will dispatch; sizes staging buffers.
   *  Required (no default): must be set to a real token dtype. Per-dispatch
   *  tensors may use any dtype with element size <= this. */
  NVTEDType max_token_dtype;
  /*! Zero-copy dispatch/combine. When nonzero, payload tensors must be backed
   *  by NVTECommWindow handles and transfer in place (no staging copies);
   *  0 (default) = staged. */
  int zero_copy;
  /*! Upper bound on the per-layer top_k; sizes NCCL EP internal buffers. Required in eager
   *  mode (max_recv_tokens_per_rank == 0); 0 = unset, which skips the bound check. */
  int num_topk;
  /*! Recv overflow policy. Nonzero drops tokens past max_recv_tokens_per_rank
   *  and continues; 0 (default) traps. Not supported in eager mode. */
  int drop_on_overflow;
  /*! Nonzero makes EP outputs and gradients reproducible (with a slight performance overhead);
   *  0 (default) allows nondeterministic token delivery and accumulation order. */
  int deterministic;
  /*! Nonzero when the overlapped ep_gemm.h ops run on this group. With deterministic, it forces
   *  the scan metadata exchange. 0 (default) leaves the exchange to NCCL EP. */
  int overlap;
  /*! SMs the overlapped ep_gemm.h ops leave free for other streams; 0 (default) uses all SMs.
   *  The MXFP8 backward requant is not bounded by it. */
  int reserved_sms;
  /*! SM budget of the forward dispatch NCCL EP kernels: nvte_ep_dispatch(_v2),
   *  nvte_ep_prepare_and_dispatch. 0 (default) leaves it to NCCL EP. */
  int dispatch_fwd_num_sms;
  /*! SM budget of the forward combine NCCL EP kernels: nvte_ep_combine(_v2). 0 (default) leaves
   *  it to NCCL EP. */
  int combine_fwd_num_sms;
  /*! SM budget of the backward dispatch NCCL EP kernels, which carry the combine's gradient:
   *  nvte_ep_combine_bwd(_v2). 0 (default) inherits dispatch_fwd_num_sms. */
  int dispatch_bwd_num_sms;
  /*! SM budget of the backward combine NCCL EP kernels, which carry the dispatch's gradient:
   *  nvte_ep_dispatch_bwd(_v2). 0 (default) inherits combine_fwd_num_sms. */
  int combine_bwd_num_sms;
  /*! SM budget of the local shuffle/permute kernels. 0 (default) leaves it to NCCL EP. */
  int shuffle_num_sms;
  /*! SM budget of the dispatch/combine preprocess kernels. 0 (default) leaves it to NCCL EP. */
  int preprocess_num_sms;
} NVTEEpGroupConfig;

/*! \brief Per-layer configuration consumed by nvte_ep_handle_mem_size,
 *         nvte_ep_prepare and the per-step ops.
 */
typedef struct {
  /*! Struct size in bytes, or 0 for the base layout. Set to
   *  sizeof(NVTEEpLayerConfig) to include fields added in newer versions. */
  size_t struct_size;
  /*! Per-token expert fan-out (> 0). */
  int top_k;
  /*! Per-expert recv-slab alignment in tokens (power of two; 0/1 disables).
   *  When > 1, each expert's slab in recv_tokens is zero-padded up to a
   *  multiple of this for downstream per-expert GEMM alignment. */
  size_t dispatch_output_per_expert_alignment;
  /*! topk_idx dtype used at prepare (kNVTEInt32 or kNVTEInt64). Read only by the
   *  per-step ops. */
  NVTEDType topk_idx_dtype;
} NVTEEpLayerConfig;

/* Zero-init a config with struct_size set to the current layout:
 *   NVTEEpGroupConfig cfg = NVTE_EP_GROUP_CONFIG_INIT;
 *   cfg.ep_size = ...; */
#define NVTE_EP_GROUP_CONFIG_INIT {sizeof(NVTEEpGroupConfig)}
#define NVTE_EP_LAYER_CONFIG_INIT {sizeof(NVTEEpLayerConfig)}

/* -- Bootstrap ------------------------------------------------------------ */

/*! \brief Bootstrap the EP backend from an existing NCCL EP sub-communicator.
 *         Requires SM>=90.
 *
 *  This call validates that the runtime NCCL is >=2.30.4 and then loads the
 *  optional libnccl_ep.so library. Non-EP users do not load the library.
 *
 *  ep_comm is borrowed and must span exactly group_config.ep_size ranks. The
 *  caller retains ownership and must keep it alive until nvte_ep_shutdown()
 *  returns. Re-init after shutdown is allowed; double-init throws. One EP
 *  group per local device, bound to the current CUDA device.
 *
 *  \param[in] ep_comm      Opaque ncclComm_t for the EP sub-group.
 *  \param[in] group_config Group-level EP configuration (struct_size set).
 */
void nvte_ep_initialize(void* ep_comm, const NVTEEpGroupConfig* group_config);

/*! \brief Tear down all local EP backends. Idempotent. Does not destroy ep_comm. */
void nvte_ep_shutdown(void);

/* -- Layer sizing (host-only) --------------------------------------------- */

/*! \brief Report the handle_mem byte size required for the given layer config.
 *
 *  handle_mem is a per-layer kByte routing-state buffer; allocate once and
 *  thread the same pointer through every prepare/dispatch/combine/_bwd call
 *  for that layer. Host-only;
 *  returns the maximum required size across initialized local devices. Size
 *  is stable while the initialized groups and layer config remain unchanged.
 *
 *  \param[in] layer_cfg  Per-call layer configuration (struct_size set).
 *  \return size in bytes for the handle_mem buffer.
 */
size_t nvte_ep_handle_mem_size(const NVTEEpLayerConfig* layer_cfg);

/* -- Per-step ops (all allocation-free, CUDA graph-capturable) ------------ */

/*! \brief Seed handle_mem with this step's routing plan.
 *
 *  Stages per-expert offsets and counts for topk_idx into handle_mem so the
 *  matching dispatch/combine/_bwd can run with no further routing computation.
 *  Must precede every dispatch/combine/_bwd that uses this handle_mem.
 *  recv_tokens_per_expert and total_recv_tokens_per_rank become host-valid after
 *  a stream sync.
 *
 *  \param[in]     handle_mem                 uint8 routing-state buffer.
 *  \param[in]     topk_idx                   [T, top_k] int64 routing indices.
 *  \param[out]    recv_tokens_per_expert     [num_local_experts] int32/int64 counts.
 *  \param[out]    total_recv_tokens_per_rank Optional [1] int32/int64 scalar: padded
 *                                            recv-slot total for this rank. May be null.
 *  \param[out]    expert_offsets             Optional [num_local_experts] int32/int64 padded
 *                                            start row of each expert. May be null.
 *  \param[in]     layer_cfg                  Per-call layer configuration (struct_size set).
 *  \param[in]     stream                     CUDA stream.
 *
 *  The int outputs share one dtype.
 */
void nvte_ep_prepare(NVTETensor handle_mem, NVTETensor topk_idx, NVTETensor recv_tokens_per_expert,
                     NVTETensor total_recv_tokens_per_rank, NVTETensor expert_offsets,
                     const NVTEEpLayerConfig* layer_cfg, cudaStream_t stream);

/*! \brief Dispatch tokens (and routing weights) to expert ranks.
 *
 *  Each local token is sent to its top_k destinations; recv_tokens is laid out
 *  expert-major (contiguous per-expert slabs, padded per layer_cfg). The
 *  *_win arguments enable zero-copy via symmem windows; pass NVTECommWindow{}
 *  when unused. Requires a prior nvte_ep_prepare on this handle_mem.
 *
 *  tokens/recv_tokens may be high-precision (bf16/fp16) or FP8:
 *  for the latter, set rowwise data and rowwise scale-inverse (unswizzled
 *  [T, hidden_dim/block]) on the tensor and the scales are routed alongside the
 *  data. tokens and recv_tokens must share a scaling mode. For now, only MXFP8
 *  (NVTE_MXFP8_1D_SCALING, e4m3 data + e8m0 scales) is supported.
 *
 *  \param[in]     handle_mem             uint8 routing-state buffer (from prepare).
 *  \param[in]     topk_idx               [T, top_k] int64 sparse routing indices.
 *  \param[in]     tokens                 [T, hidden_dim] input tokens.
 *  \param[in]     tokens_win             Optional symmem window for tokens.
 *  \param[in]     topk_weights           [T, top_k] float32 weights, or null in backward.
 *  \param[in]     topk_weights_win       Optional symmem window for topk_weights.
 *  \param[out]    recv_tokens            [recv_T, hidden_dim] received tokens.
 *  \param[in]     recv_tokens_win        Optional symmem window for recv_tokens.
 *  \param[out]    recv_topk_weights      [recv_T] float32 per-slot weights, or null in backward.
 *  \param[in]     recv_topk_weights_win  Optional symmem window for recv_topk_weights.
 *  \param[in]     layer_cfg              Required; must match the config used at nvte_ep_prepare.
 *  \param[in]     stream                 CUDA stream.
 */
void nvte_ep_dispatch(NVTETensor handle_mem, NVTETensor topk_idx, NVTETensor tokens,
                      NVTECommWindow tokens_win, NVTETensor topk_weights,
                      NVTECommWindow topk_weights_win, NVTETensor recv_tokens,
                      NVTECommWindow recv_tokens_win, NVTETensor recv_topk_weights,
                      NVTECommWindow recv_topk_weights_win, const NVTEEpLayerConfig* layer_cfg,
                      cudaStream_t stream);

/*! \brief Deprecated alias for nvte_ep_dispatch.
 *
 *  \deprecated Use nvte_ep_dispatch instead.
 */
static inline void nvte_ep_dispatch_v2(NVTETensor handle_mem, NVTETensor topk_idx,
                                       NVTETensor tokens, NVTECommWindow tokens_win,
                                       NVTETensor topk_weights, NVTECommWindow topk_weights_win,
                                       NVTETensor recv_tokens, NVTECommWindow recv_tokens_win,
                                       NVTETensor recv_topk_weights,
                                       NVTECommWindow recv_topk_weights_win,
                                       const NVTEEpLayerConfig* layer_cfg, cudaStream_t stream) {
  nvte_ep_dispatch(handle_mem, topk_idx, tokens, tokens_win, topk_weights, topk_weights_win,
                   recv_tokens, recv_tokens_win, recv_topk_weights, recv_topk_weights_win,
                   layer_cfg, stream);
}

/*! \brief Fused prepare + dispatch.
 *
 *  Seeds handle_mem with this step's routing (as nvte_ep_prepare) and then
 *  dispatches tokens (as nvte_ep_dispatch) in a single call. Per-expert recv
 *  counts are produced by the dispatch and written to recv_tokens_per_expert;
 *  they are not available before the dispatch returns. No separate
 *  nvte_ep_prepare is needed. CUDA graph-capturable: the counts stay on device,
 *  so no host-side stream sync is needed to size the recv buffers.
 *
 *  \param[in]     handle_mem             uint8 routing-state buffer.
 *  \param[in]     topk_idx               [T, top_k] int64 routing indices.
 *  \param[in]     tokens                 [T, hidden_dim] input tokens.
 *  \param[in]     tokens_win             Optional symmem window for tokens.
 *  \param[in]     topk_weights           [T, top_k] float32 weights.
 *  \param[in]     topk_weights_win       Optional symmem window for topk_weights.
 *  \param[out]    recv_tokens            [recv_T, hidden_dim] received tokens.
 *  \param[in]     recv_tokens_win        Optional symmem window for recv_tokens.
 *  \param[out]    recv_topk_weights      [recv_T] float32 per-slot weights.
 *  \param[in]     recv_topk_weights_win  Optional symmem window for recv_topk_weights.
 *  \param[out]    recv_tokens_per_expert [num_local_experts] int32/int64 counts.
 *  \param[out]    total_recv_tokens_per_rank [1] int32/int64 scalar recv total, or null.
 *  \param[in]     layer_cfg              Per-call layer configuration (struct_size set).
 *  \param[in]     stream                 CUDA stream.
 */
void nvte_ep_prepare_and_dispatch(NVTETensor handle_mem, NVTETensor topk_idx, NVTETensor tokens,
                                  NVTECommWindow tokens_win, NVTETensor topk_weights,
                                  NVTECommWindow topk_weights_win, NVTETensor recv_tokens,
                                  NVTECommWindow recv_tokens_win, NVTETensor recv_topk_weights,
                                  NVTECommWindow recv_topk_weights_win,
                                  NVTETensor recv_tokens_per_expert,
                                  NVTETensor total_recv_tokens_per_rank,
                                  const NVTEEpLayerConfig* layer_cfg, cudaStream_t stream);

/*! \brief Scatter-sum expert outputs back to originating ranks.
 *
 *  Inverse of dispatch: the top_k destination slots for token t are summed
 *  into result[t]. Sums are unweighted; pre-scale expert_out by
 *  recv_topk_weights (and the valid-slot mask) before calling. Requires a
 *  prior nvte_ep_prepare on this handle_mem.
 *
 *  \param[in]  handle_mem      uint8 routing-state buffer (from prepare).
 *  \param[in]  expert_out      [recv_T, hidden_dim] pre-weighted expert outputs.
 *  \param[in]  expert_out_win  Optional symmem window for expert_out.
 *  \param[out] result          [T, hidden_dim] combined output.
 *  \param[in]  layer_cfg       Required; must match the config used at nvte_ep_prepare.
 *  \param[in]  stream          CUDA stream.
 */
void nvte_ep_combine(NVTETensor handle_mem, NVTETensor expert_out, NVTECommWindow expert_out_win,
                     NVTETensor result, const NVTEEpLayerConfig* layer_cfg, cudaStream_t stream);

/*! \brief Deprecated alias for nvte_ep_combine.
 *
 *  \deprecated Use nvte_ep_combine instead.
 */
static inline void nvte_ep_combine_v2(NVTETensor handle_mem, NVTETensor expert_out,
                                      NVTECommWindow expert_out_win, NVTETensor result,
                                      const NVTEEpLayerConfig* layer_cfg, cudaStream_t stream) {
  nvte_ep_combine(handle_mem, expert_out, expert_out_win, result, layer_cfg, stream);
}

/*! \brief Backward of dispatch: route per-recv-slot grads back to source.
 *
 *  Sums the top_k recv-slot grads into grad_tokens[t]; scatters per-slot
 *  recv-weight grads into grad_topk_weights[t, k]. Padded recv slots
 *  contribute nothing. Requires a prior nvte_ep_prepare on this handle_mem.
 *
 *  \param[in]  handle_mem               uint8 routing-state buffer (from prepare).
 *  \param[in]  grad                     [recv_capacity, hidden_dim] grad w.r.t. recv_tokens.
 *  \param[in]  grad_win                 Optional symmem window for grad.
 *  \param[in]  g_recv_topk_weights      [recv_capacity] f32 grad w.r.t. recv_topk_weights.
 *  \param[in]  g_recv_topk_weights_win  Optional symmem window for g_recv_topk_weights.
 *  \param[out] grad_tokens              [T, hidden_dim] grad w.r.t. tokens.
 *  \param[out] grad_topk_weights        [T, top_k] f32 grad w.r.t. topk_weights.
 *  \param[in]  layer_cfg                Required; must match the config used at nvte_ep_prepare.
 *  \param[in]  stream                   CUDA stream.
 */
void nvte_ep_dispatch_bwd(NVTETensor handle_mem, NVTETensor grad, NVTECommWindow grad_win,
                          NVTETensor g_recv_topk_weights, NVTECommWindow g_recv_topk_weights_win,
                          NVTETensor grad_tokens, NVTETensor grad_topk_weights,
                          const NVTEEpLayerConfig* layer_cfg, cudaStream_t stream);

/*! \brief Deprecated alias for nvte_ep_dispatch_bwd.
 *
 *  \deprecated Use nvte_ep_dispatch_bwd instead.
 */
static inline void nvte_ep_dispatch_bwd_v2(NVTETensor handle_mem, NVTETensor grad,
                                           NVTECommWindow grad_win, NVTETensor g_recv_topk_weights,
                                           NVTECommWindow g_recv_topk_weights_win,
                                           NVTETensor grad_tokens, NVTETensor grad_topk_weights,
                                           const NVTEEpLayerConfig* layer_cfg,
                                           cudaStream_t stream) {
  nvte_ep_dispatch_bwd(handle_mem, grad, grad_win, g_recv_topk_weights, g_recv_topk_weights_win,
                       grad_tokens, grad_topk_weights, layer_cfg, stream);
}

/*! \brief Backward of combine: replicate each source-token grad to its recv
 *         slots from the forward.
 *
 *  Padded recv slots in grad_expert_out are zeroed. Requires a prior
 *  nvte_ep_prepare on this handle_mem.
 *
 *  \param[in]  handle_mem           uint8 routing-state buffer (from prepare).
 *  \param[in]  grad                 [T, hidden_dim] grad w.r.t. result.
 *  \param[in]  grad_win             Optional symmem window for grad.
 *  \param[out] grad_expert_out      [recv_capacity, hidden_dim] grad w.r.t. expert_out.
 *  \param[in]  grad_expert_out_win  Optional symmem window for grad_expert_out.
 *  \param[in]  layer_cfg            Required; must match the config used at nvte_ep_prepare.
 *  \param[in]  stream               CUDA stream.
 */
void nvte_ep_combine_bwd(NVTETensor handle_mem, NVTETensor grad, NVTECommWindow grad_win,
                         NVTETensor grad_expert_out, NVTECommWindow grad_expert_out_win,
                         const NVTEEpLayerConfig* layer_cfg, cudaStream_t stream);

/*! \brief Deprecated alias for nvte_ep_combine_bwd.
 *
 *  \deprecated Use nvte_ep_combine_bwd instead.
 */
static inline void nvte_ep_combine_bwd_v2(NVTETensor handle_mem, NVTETensor grad,
                                          NVTECommWindow grad_win, NVTETensor grad_expert_out,
                                          NVTECommWindow grad_expert_out_win,
                                          const NVTEEpLayerConfig* layer_cfg, cudaStream_t stream) {
  nvte_ep_combine_bwd(handle_mem, grad, grad_win, grad_expert_out, grad_expert_out_win, layer_cfg,
                      stream);
}

/* -- NVFP4 token rows ------------------------------------------------------ */
/* Pack, decode and receive kernels for moving NVFP4 tokens through the
 * unscaled EP dispatch / combine-backward path. They do not need NCCL EP and
 * are available in every build. Pack and receive need Blackwell (SM 10.0+).
 *
 * Packed row layout, row_bytes per token (a multiple of 16 and at least
 * H/2 + H/16 + 4): [H/2 bytes of E2M1 pairs (low nibble first) | H/16 E4M3
 * block scales (one per 16 elements) | FP32 token decode scale | zero pad].
 * The token decode scale is a power of two: the smallest 2^e with
 * amax <= 6 * 448 * 2^e (0 for an all-zero token). */

/*! \brief Quantize BF16 tokens to packed NVFP4 rows.
 *
 *  \param[in]     input          BF16 tokens [T, H]; H % 512 == 0 and H <= 16384.
 *  \param[out]    packed         Packed rows, kByte [T, row_bytes].
 *  \param[in]     rng_state      Optional (may be NULL) int64 [2] (seed, offset) on device.
 *                                When given, E2M1 values are stochastically rounded; else RN.
 *  \param[in]     use_fast_math  Use the approximate reciprocal, as NVTE_USE_FAST_MATH does for
 *                                TE's NVFP4 casts.
 *  \param[in]     stream         CUDA stream.
 */
void nvte_ep_nvfp4_pack(const NVTETensor input, NVTETensor packed, const NVTETensor rng_state,
                        int use_fast_math, cudaStream_t stream);

/*! \brief Decode packed NVFP4 rows to BF16.
 *
 *  \param[in]     packed         Packed rows, kByte [R, row_bytes].
 *  \param[in]     counts         Optional (may be NULL) int64 [G] on device. When given, only the
 *                                first min(sum(counts), R) rows are decoded and the rest of
 *                                ``output`` is left untouched (CUDA-graph safe).
 *  \param[out]    output         BF16 [R, H]; H % 64 == 0.
 *  \param[in]     stream         CUDA stream.
 */
void nvte_ep_nvfp4_unpack(const NVTETensor packed, const NVTETensor counts, NVTETensor output,
                          cudaStream_t stream);

/*! \brief Build the per-expert NVFP4 grouped-GEMM operands straight from packed rows.
 *
 *  Rows are grouped by expert: group g owns counts[g] consecutive rows, each count a multiple
 *  of 128. The rowwise operand reuses the sender's E2M1 codes; its block scales are re-expressed
 *  against the group scale G = max token decode scale of the group (exact while they stay in
 *  E4M3's normal range). The columnwise operand is the 16-point random Hadamard transform along
 *  tokens, quantized in the same pass. Second-level amaxes are row_amax[g] = 6 * 448 * G and
 *  col_amax[g] = 4 * 6 * 448 * G (a bound of the post-RHT amax, so no amax pass is needed).
 *  Scales use the GEMM-swizzled layout. Bounded on device by ``counts`` (CUDA-graph safe).
 *  With round-to-nearest, the RHT runs on tensor cores (FP16 MMA); with stochastic rounding, on
 *  CUDA cores. The two summation orders can change a few columnwise codes by one step.
 *
 *  \param[in]     packed         Packed rows (see above), kByte [R, row_bytes]; R % 128 == 0.
 *  \param[in]     counts         int64 [G] on device, 1 <= G <= 128.
 *  \param[in,out] workspace      int32 [G] scratch.
 *  \param[in]     sign_mask      RHT random signs: bit i set when sign i is -1.
 *  \param[out]    row_data       kByte [R * H / 2].
 *  \param[out]    row_scale      kByte [R * H / 16].
 *  \param[out]    col_data       kByte [R * H / 2]; group g is [H, counts[g]].
 *  \param[out]    col_scale      kByte [R * H / 16].
 *  \param[out]    row_amax       float32 [G].
 *  \param[out]    col_amax       float32 [G].
 *  \param[in]     rng_state      Optional (may be NULL) int64 [2] (seed, offset) on device:
 *                                stochastic rounding of the columnwise operand when given.
 *  \param[in]     hidden         H; H % 256 == 0.
 *  \param[in]     use_fast_math  Use the approximate reciprocal.
 *  \param[in]     stream         CUDA stream.
 */
void nvte_ep_nvfp4_direct_receive(const NVTETensor packed, const NVTETensor counts,
                                  NVTETensor workspace, uint32_t sign_mask, NVTETensor row_data,
                                  NVTETensor row_scale, NVTETensor col_data, NVTETensor col_scale,
                                  NVTETensor row_amax, NVTETensor col_amax,
                                  const NVTETensor rng_state, size_t hidden, int use_fast_math,
                                  cudaStream_t stream);

#ifdef __cplusplus
}
#endif

#endif  // TRANSFORMER_ENGINE_EP_H_
