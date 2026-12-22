/*************************************************************************
 * Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * See LICENSE for license information.
 ************************************************************************/

/*! \file ep_gemm.h
 *  \brief Expert-parallel grouped GEMMs overlapped with the NCCL EP dispatch and combine.
 *
 *  Each call overlaps an expert-MLP stage's grouped GEMMs with an NCCL EP transfer on disjoint SMs.
 *  The backward calls also compute the stage's weight gradient when weight_grad is non-null.
 *  T = tokens this rank dispatches; row-sized tensors have recv_capacity rows.
 *
 *  Overlap (see each call's Schedule):
 *    - Dispatch side: the dispatch leads, signaling each row tile; the GEMM consumes tiles beside
 *      it (head), then a tail joins on the SMs the dispatch frees. A weight gradient runs once the
 *      GEMM completes.
 *    - Combine side: the GEMM leads and publishes hidden-column chunks; once chunk 0 is ready,
 *      the combine pushes each chunk beside the remaining GEMM chunks. With a weight gradient,
 *      the FC1 backward combine instead overlaps the weight gradient.
 *    - Each backward call overlaps the reverse of its forward's transfer: the FC2 backward with a
 *      dispatch backward, the FC1 backward with a combine backward.
 *
 *  Requirements (all calls):
 *    - SM 10.0, 10.3 or 10.7; EP within one NVLink domain; zero_copy off.
 *    - dispatch_output_per_expert_alignment is 256.
 *    - The CuTeDSL backend with the EP grouped GEMM kernels.
 *    - NCCL EP runtime 0.3.1 or newer, for signaling.
 *    - recv_tokens_per_expert, expert_token_offsets and total_recv_tokens are int64.
 *    - MXFP8: hidden_dim a multiple of 512, ffn_dim a multiple of 256.
 *    - First call per shape compiles its GEMM: run it at warmup, outside CUDA graph capture.
 *    - Run a group's calls on one stream, in the same order on every rank. This is not checked;
 *      violating it can corrupt data or hang.
 *    - A PDL kernel launched after nvte_ep_dispatch_gemm_bwd must wait before it reads the call's
 *      outputs.
 *
 *  SM budgets: NVTEEpGroupConfig *_num_sms fields (ep.h), set at nvte_ep_initialize, not layer_cfg.
 *  Workspace: caller-owned uint8 of the size nvte_ep_overlap_workspace_size returns, 128-byte
 *  aligned. Each call resets it before use, so one buffer can be reused across the group's calls.
 */

#ifndef TRANSFORMER_ENGINE_EP_GEMM_H_
#define TRANSFORMER_ENGINE_EP_GEMM_H_

#include <cuda_runtime_api.h>
#include <stddef.h>
#include <transformer_engine/ep.h>
#include <transformer_engine/transformer_engine.h>

#ifdef __cplusplus
extern "C" {
#endif

/*! \brief Activation between the two grouped GEMMs of the overlap ops. */
typedef enum {
  NVTE_EP_ACTIVATION_SWIGLU = 0, /*!< SwiGLU. */
  NVTE_EP_ACTIVATION_SITU = 1,   /*!< SiTU with gate scale 4 and up scale 25. */
} NVTEEpActivation;

/*! \brief Per-call overlap configuration. Pass NULL for the defaults. Use the same values on every
 *         rank. */
typedef struct {
  /*! Struct size in bytes, or 0 for the original layout. Set to sizeof(NVTEEpOverlapConfig). */
  size_t struct_size;
  /*! Hidden columns per combine flag. 0 takes one push tile (<= 1024); else a multiple of the push
   *  tile within the hidden dimension or a 256-multiple divisor of it. */
  int combine_chunk_hidden;
  /*! GLU channel order of the first GEMM's output, read by nvte_ep_dispatch_gemm_fwd and
   *  nvte_ep_combine_gemm_bwd. 0 (default) pairs gate and up in alternating 32-column blocks.
   *  Nonzero puts the whole gate half first, then the up half. */
  int glu_gate_then_up;
  /*! SwiGLU limit: 0 disables clamping. A positive finite value clamps gate from above
   *  and up to [-limit, limit], before applying SiLU and the routing probability. */
  float swiglu_limit;
  /*! Activation used for workspace specialization; must match the call activation. */
  int activation;
  /*! BF16 forward: leave FC1 activation unweighted; FC2 receives routing weights. */
  int probability_in_fc2;
  /*! Tail padding of the original 32-byte config; ignored. */
  int reserved;
  /*! Positive sigmoid scale for clamped GLU. Zero-initialized configs use 1. */
  float geglu_alpha;
  /*! Shift of the up branch after clamping (default 0). */
  float linear_offset;
} NVTEEpOverlapConfig;

#define NVTE_EP_OVERLAP_CONFIG_INIT {sizeof(NVTEEpOverlapConfig)}

/*! \brief Dispatch overlapped with the first grouped GEMM and SwiGLU.
 *
 *  Per expert slab e:
 *
 *      gemm_out = recv_tokens @ weight[e]^T
 *      act_out  = swiglu(gemm_out) * recv_topk_weights   (BF16)
 *      act_out  = swiglu(gemm_out)                       (MXFP8; nvte_ep_combine_gemm_fwd applies
 *                                                         the routing weights)
 *
 *  FC1 evaluates the activation on FP32 accumulators and saves BF16 gate/up for backward.
 *  A positive swiglu_limit clamps gate from above and up to [-limit, limit].
 *  The clamped result is gate * sigmoid(geglu_alpha * gate) * (up + linear_offset).
 *  Non-default scale or offset requires a positive limit.
 *  SiTU uses beta1=4 and beta2=25. BF16 probability_in_fc2 and all MXFP8 calls leave
 *  the activation unweighted. Pass recv_topk_weights to FC2 in those cases.
 *
 *  With MXFP8, tokens, recv_tokens, weight and act_out are MXFP8.
 *
 *  Schedule (time --->; the dispatch runs on dispatch_fwd_num_sms SMs and signals each row tile;
 *  the tail is dropped when SMs are reserved):
 *      dispatch   |--- deliver tiles ---|
 *      FC1+SwiGLU |--- head (other SMs) -------------------------|
 *                 |                     |--- tail (freed SMs) ---|
 *
 *  \param[in,out] handle_mem            uint8 routing-state buffer.
 *  \param[in]     topk_idx               [T, top_k] int32 or int64 routing indices.
 *  \param[in]     tokens                 [T, hidden_dim] input tokens.
 *  \param[in]     tokens_win             Optional symm-mem window for tokens (MXFP8: and, in
 *                                        scale_window, for its scales); NVTECommWindow{} stages
 *                                        them.
 *  \param[in]     topk_weights           [T, top_k] float32 routing weights.
 *  \param[in]     weight                 [num_local_experts, 2 * ffn_dim, hidden_dim] weights.
 *  \param[out]    recv_tokens            [recv_capacity, hidden_dim] received tokens.
 *  \param[out]    recv_topk_weights      [recv_capacity] float32 per-row routing weights.
 *  \param[out]    gemm_out               [recv_capacity, 2 * ffn_dim] GEMM output.
 *  \param[out]    act_out                [recv_capacity, ffn_dim] SwiGLU output.
 *  \param[in,out] recv_tokens_per_expert [num_local_experts] int64 padded per-expert row counts.
 *                                        Eager mode passes the ones nvte_ep_prepare wrote;
 *                                        capacity mode writes them.
 *  \param[in,out] expert_token_offsets   [num_local_experts + 1] int64 expert layout in rows:
 *                                        expert 0's start (0), then each expert's padded row end.
 *                                        expert_token_offsets[1:] must start 16-byte aligned. The
 *                                        last entry is the padded row total after any overflow
 *                                        drop. Eager mode: nvte_ep_prepare writes the starts.
 *  \param[out]    total_recv_tokens      [1] int64 receive total before any overflow drop, or null.
 *                                        Optional in capacity mode. In eager mode request the
 *                                        total from nvte_ep_prepare and pass null here.
 *  \param[in,out] workspace              uint8 scratch of the size nvte_ep_overlap_workspace_size returns.
 *  \param[in]     activation             Activation between the grouped GEMMs; only
 *                                        NVTE_EP_ACTIVATION_SWIGLU and NVTE_EP_ACTIVATION_SITU are supported.
 *  \param[in]     layer_cfg              Per-layer EP configuration.
 *  \param[in]     overlap_cfg            Overlap tuning, or NULL for the defaults.
 *  \param[in]     stream                 CUDA stream.
 */
void nvte_ep_dispatch_gemm_fwd(NVTETensor handle_mem, const NVTETensor topk_idx,
                               const NVTETensor tokens, NVTECommWindow tokens_win,
                               const NVTETensor topk_weights, const NVTETensor weight,
                               NVTETensor recv_tokens, NVTETensor recv_topk_weights,
                               NVTETensor gemm_out, NVTETensor act_out,
                               NVTETensor recv_tokens_per_expert, NVTETensor expert_token_offsets,
                               NVTETensor total_recv_tokens, NVTETensor workspace,
                               NVTEEpActivation activation, const NVTEEpLayerConfig* layer_cfg,
                               const NVTEEpOverlapConfig* overlap_cfg, cudaStream_t stream);

/*! \brief Second grouped GEMM overlapped with the combine.
 *
 *  Per expert slab e:
 *
 *      expert_out = gemm_in @ weight[e]^T                       (recv_topk_weights == NULL)
 *      expert_out = (gemm_in @ weight[e]^T) * recv_topk_weights (recv_topk_weights != NULL)
 *      result     = unweighted sum of each token's top_k expert_out rows
 *
 *  Schedule (time --->; FC2 runs chunk 0 on all SMs, then frees combine_fwd_num_sms SMs for the
 *  combine to push ready chunks; with reserved SMs it runs on the other SMs throughout):
 *      FC2     |--- chunk 0 (all SMs) ---|--- other SMs -------|
 *      combine |                         |--- push chunks ---------|
 *
 *  \param[in,out] handle_mem            uint8 routing-state buffer.
 *  \param[in]     gemm_in                [recv_capacity, ffn_dim] act_out of
 *                                        nvte_ep_dispatch_gemm_fwd, bfloat16 or MXFP8.
 *  \param[in]     recv_topk_weights      [recv_capacity] float32 routing weights, required for
 *                                        probability_in_fc2. Pass null for unit weights or
 *                                        when the BF16 activation already carries the weights.
 *  \param[in]     expert_token_offsets   [num_local_experts + 1] int64 expert layout from
 *                                        nvte_ep_dispatch_gemm_fwd (the GEMM reads its row ends);
 *                                        expert_token_offsets[1:] must start 16-byte aligned.
 *  \param[in]     weight                 [num_local_experts, hidden_dim, ffn_dim] weights.
 *  \param[out]    expert_out             [recv_capacity, hidden_dim] GEMM output.
 *  \param[out]    result                 [T, hidden_dim] combined output.
 *  \param[in,out] workspace              uint8 scratch of the size nvte_ep_overlap_workspace_size returns.
 *  \param[in]     layer_cfg              Per-layer EP configuration.
 *  \param[in]     overlap_cfg            Overlap tuning, or NULL for the defaults.
 *  \param[in]     stream                 CUDA stream.
 */
void nvte_ep_combine_gemm_fwd(NVTETensor handle_mem, const NVTETensor gemm_in,
                              const NVTETensor recv_topk_weights,
                              const NVTETensor expert_token_offsets, const NVTETensor weight,
                              NVTETensor expert_out, NVTETensor result, NVTETensor workspace,
                              const NVTEEpLayerConfig* layer_cfg,
                              const NVTEEpOverlapConfig* overlap_cfg, cudaStream_t stream);

/*! \brief Backward of nvte_ep_combine_gemm_fwd and the SwiGLU, overlapped with the backward
 *         dispatch.
 *
 *  The backward dispatch scatters grad_result to the expert rows as grad_expert_out (dy). Over
 *  expert e's rows, with W2 its forward weight and wgrad_input the route-weighted activation:
 *
 *      grad_gemm_out          = swiglu_bwd(gemm_out, (dy @ W2) * recv_topk_weights)
 *      grad_recv_topk_weights = sum((dy @ W2) * swiglu(gemm_out), over ffn)   one value per row
 *      weight_grad[e]         = dy^T @ wgrad_input                            [hidden_dim, ffn_dim]
 *
 *  Deterministic mode requires additional workspace.
 *
 *  Schedule (time --->; the backward dispatch runs on dispatch_bwd_num_sms SMs and signals each dY
 *  row tile; the tail is dropped when SMs are reserved; the requant is MXFP8 only, needs the
 *  columnwise grad_expert_out and runs on all SMs even with a reserve):
 *      bwd dispatch |--- deliver tiles ---|
 *      dGLU         |--- head (other SMs) -------------------|
 *                   |                     |--- tail (freed) -|
 *      requant                                               |--- all SMs ---|
 *      FC2 wgrad                                                             |--- all SMs ---|
 *
 *  \param[in,out] handle_mem             uint8 routing-state buffer.
 *  \param[in]     grad_result            [T, hidden_dim] gradient of result.
 *  \param[in]     grad_result_win        Optional symm-mem window for grad_result (MXFP8: and,
 *                                        in scale_window, for its scales); NVTECommWindow{}
 *                                        stages them.
 *  \param[in]     gemm_out               [recv_capacity, 2 * ffn_dim] gemm_out of
 *                                        nvte_ep_dispatch_gemm_fwd.
 *  \param[in]     recv_topk_weights      [recv_capacity] float32 per-row routing weights.
 *  \param[in]     expert_token_offsets   [num_local_experts + 1] int64 expert layout from
 *                                        nvte_ep_dispatch_gemm_fwd; expert_token_offsets[1:]
 *                                        must start 16-byte aligned.
 *  \param[in]     weight                 [num_local_experts, hidden_dim, ffn_dim] forward weights.
 *  \param[in]     wgrad_input            [recv_capacity, ffn_dim] weighted activation for weight_grad.
 *                                        For BF16 weighted in FC1, pass the saved forward output.
 *                                        For probability_in_fc2 or MXFP8, pass the act_out
 *                                        written by this backward call.
 *  \param[out]    grad_expert_out        [recv_capacity, hidden_dim] received gradient of
 *                                        expert_out; MXFP8: rowwise with compact scales and, when
 *                                        its columnwise data is set, also columnwise, its scales
 *                                        GEMM-swizzled per expert slab, for the weight gradient.
 *  \param[out]    grad_gemm_out          [recv_capacity, 2 * ffn_dim] gradient of gemm_out; MXFP8:
 *                                        rowwise and, when its columnwise data is set, also
 *                                        columnwise.
 *  \param[in,out] grad_recv_topk_weights [recv_capacity] float32 gradient of recv_topk_weights;
 *                                        added onto, so the caller zeroes it or sets it to the
 *                                        gradient of another consumer.
 *  \param[out]    act_out                [recv_capacity, ffn_dim] weighted activation computed
 *                                        from saved gate/up, in BF16 or columnwise MXFP8.
 *                                        For BF16, use the same buffer as wgrad_input if writing
 *                                        both act_out and weight_grad. MXFP8 wgrad requires it.
 *  \param[in,out] weight_grad            [num_local_experts, hidden_dim, ffn_dim] bfloat16 or
 *                                        float32 gradient of weight, or null.
 *  \param[in]     accumulate_weight_grad Add to weight_grad instead of writing it.
 *  \param[in,out] workspace              uint8 scratch of the size nvte_ep_overlap_workspace_size returns.
 *  \param[in]     activation             Activation whose backward runs between the grouped GEMMs;
 *                                        NVTE_EP_ACTIVATION_SWIGLU and NVTE_EP_ACTIVATION_SITU are supported.
 *  \param[in]     layer_cfg              Per-layer EP configuration.
 *  \param[in]     overlap_cfg            Overlap tuning, or NULL for the defaults.
 *  \param[in]     stream                 CUDA stream.
 */
void nvte_ep_combine_gemm_bwd(NVTETensor handle_mem, const NVTETensor grad_result,
                              NVTECommWindow grad_result_win, const NVTETensor gemm_out,
                              const NVTETensor recv_topk_weights,
                              const NVTETensor expert_token_offsets, const NVTETensor weight,
                              const NVTETensor wgrad_input, NVTETensor grad_expert_out,
                              NVTETensor grad_gemm_out, NVTETensor grad_recv_topk_weights,
                              NVTETensor act_out, NVTETensor weight_grad,
                              int accumulate_weight_grad, NVTETensor workspace,
                              NVTEEpActivation activation, const NVTEEpLayerConfig* layer_cfg,
                              const NVTEEpOverlapConfig* overlap_cfg, cudaStream_t stream);

/*! \brief Backward of nvte_ep_dispatch_gemm_fwd: FC1 data and weight gradients, overlapped with the
 *         backward combine.
 *
 *  Over expert e's rows, with W1 its forward weight and wgrad_input the received tokens:
 *
 *      grad_recv_tokens = grad_gemm_out @ W1            [recv_capacity, hidden_dim]
 *      weight_grad[e]   = grad_gemm_out^T @ wgrad_input [2 * ffn_dim, hidden_dim]
 *
 *  The backward combine returns grad_recv_tokens as grad_tokens and grad_recv_topk_weights as
 *  grad_topk_weights to the source ranks.
 *
 *  Schedule with weight_grad (time --->; MXFP8 requants wgrad_input first; the combine runs on
 *  combine_bwd_num_sms SMs after FC1 dgrad and overlaps FC1 wgrad):
 *      FC1 dgrad |--- all SMs ---|
 *      combine   |               |--- grad_tokens, grad_topk_weights ---|
 *      FC1 wgrad |               |--- other SMs ------------------------|
 *
 *  Schedule without weight_grad (time --->; FC1 dgrad publishes hidden-column chunks; the combine
 *  pushes each on combine_bwd_num_sms SMs once ready):
 *      FC1 dgrad |--- chunk 0 (other SMs) ---|--- other SMs -------------------|
 *      combine   |                           |--- grad_tokens, grad_topk_weights ---|
 *
 *  \param[in,out] handle_mem            uint8 routing-state buffer.
 *  \param[in]     grad_gemm_out          [recv_capacity, 2 * ffn_dim] from
 *                                        nvte_ep_combine_gemm_bwd; MXFP8 with weight_grad: also
 *                                        columnwise.
 *  \param[in]     grad_recv_topk_weights [recv_capacity] float32 from nvte_ep_combine_gemm_bwd.
 *  \param[in]     expert_token_offsets   [num_local_experts + 1] int64 expert layout from
 *                                        nvte_ep_dispatch_gemm_fwd; expert_token_offsets[1:]
 *                                        must start 16-byte aligned.
 *  \param[in]     weight                 [num_local_experts, 2 * ffn_dim, hidden_dim] forward
 *                                        weights.
 *  \param[in,out] wgrad_input            [recv_capacity, hidden_dim] recv_tokens of
 *                                        nvte_ep_dispatch_gemm_fwd, bfloat16 or columnwise
 *                                        MXFP8; with weight_grad only. MXFP8 with its rowwise
 *                                        data and compact scales also set: the call writes the
 *                                        columnwise data and scales from them.
 *  \param[out]    grad_recv_tokens       [recv_capacity, hidden_dim] gradient of recv_tokens.
 *  \param[out]    grad_tokens            [T, hidden_dim] gradient of tokens.
 *  \param[out]    grad_topk_weights      [T, top_k] float32 gradient of topk_weights.
 *  \param[in,out] weight_grad            [num_local_experts, 2 * ffn_dim, hidden_dim] bfloat16 or
 *                                        float32 gradient of weight, or null; null on every rank
 *                                        of the group or on none.
 *  \param[in]     accumulate_weight_grad Add to weight_grad instead of writing it.
 *  \param[in,out] workspace              uint8 scratch of the size nvte_ep_overlap_workspace_size returns.
 *  \param[in]     layer_cfg              Per-layer EP configuration.
 *  \param[in]     overlap_cfg            Overlap tuning, or NULL for the defaults.
 *  \param[in]     stream                 CUDA stream.
 */
void nvte_ep_dispatch_gemm_bwd(NVTETensor handle_mem, const NVTETensor grad_gemm_out,
                               const NVTETensor grad_recv_topk_weights,
                               const NVTETensor expert_token_offsets, const NVTETensor weight,
                               const NVTETensor wgrad_input, NVTETensor grad_recv_tokens,
                               NVTETensor grad_tokens, NVTETensor grad_topk_weights,
                               NVTETensor weight_grad, int accumulate_weight_grad,
                               NVTETensor workspace, const NVTEEpLayerConfig* layer_cfg,
                               const NVTEEpOverlapConfig* overlap_cfg, cudaStream_t stream);

/*! \brief Byte size of the caller-owned workspace for the four calls.
 *
 *  Sized for the given dimensions, precision and weight-gradient setting. Valid once the EP group
 *  is bootstrapped; compiles nothing.
 *
 *  \param[in] hidden_dim        Hidden size.
 *  \param[in] ffn_dim           Expert FFN size.
 *  \param[in] num_local_experts Experts held by this rank.
 *  \param[in] recv_capacity     Receive capacity in tokens (rows of the receive buffers).
 *  \param[in] with_weight_grad  Nonzero to fit the backward weight-gradient workspace.
 *  \param[in] mxfp8             Nonzero for MXFP8 operands instead of bfloat16.
 *  \param[in] layer_cfg         Per-layer EP configuration.
 *  \param[in] overlap_cfg       Overlap tuning, or NULL for the defaults.
 *  \return Required workspace size in bytes.
 */
size_t nvte_ep_overlap_workspace_size(size_t hidden_dim, size_t ffn_dim, size_t num_local_experts,
                                      size_t recv_capacity, int with_weight_grad, int mxfp8,
                                      const NVTEEpLayerConfig* layer_cfg,
                                      const NVTEEpOverlapConfig* overlap_cfg);

#ifdef __cplusplus
}
#endif

#endif  // TRANSFORMER_ENGINE_EP_GEMM_H_
