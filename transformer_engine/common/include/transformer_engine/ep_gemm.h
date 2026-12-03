/*************************************************************************
 * Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * See LICENSE for license information.
 ************************************************************************/

/*! \file ep_gemm.h
 *  \brief Expert-parallel grouped GEMMs overlapped with the NCCL EP dispatch and combine.
 *
 *  Each call overlaps an expert-MLP stage's grouped GEMMs with an NCCL EP transfer on disjoint SMs;
 *  the backward calls also run the stage's weight gradient (weight_grad[e] = grad^T wgrad_input,
 *  null skips it). T = tokens this rank dispatches; row-sized tensors have recv_capacity rows.
 *
 *    entry                      GEMMs                          EP call       SMs of the EP call
 *    nvte_ep_dispatch_gemm_fwd  FC1 + SwiGLU                   dispatch      dispatch_fwd_num_sms
 *    nvte_ep_combine_gemm_fwd   FC2                            combine       combine_fwd_num_sms
 *    nvte_ep_combine_gemm_bwd   FC2 dgrad + SwiGLU bwd, wgrad  dispatch bwd  dispatch_bwd_num_sms
 *    nvte_ep_dispatch_gemm_bwd  FC1 dgrad, wgrad               combine bwd   combine_bwd_num_sms
 *
 *  Overlap (each call draws its own schedule):
 *    - Dispatch side: the dispatch leads, signaling each row tile; the GEMM consumes tiles beside
 *      it (head), then runs its remaining tiles on all SMs once the dispatch frees its own (tail).
 *    - Combine side: the GEMM leads. The forward combine follows the GEMM's hidden-column chunks
 *      and takes the SMs it frees; the backward combine is unsignaled and overlaps only the weight
 *      gradient.
 *    - Each backward call overlaps the reverse of its forward's transfer (EP call column): the
 *      FC2 backward with a dispatch backward, the FC1 backward with a combine backward.
 *
 *  Requirements (all calls):
 *    - SM 10.0, 10.3 or 10.7; EP within one NVLink domain; num_comm_sms > 0; zero_copy off.
 *    - dispatch_output_per_expert_alignment is 256.
 *    - TE built with NVTE_WITH_CUTEDSL=1, NVTE_ENABLE_CUTEDSL_BACKEND=1 and NVTE_MOE_OVERLAP=1, and
 *      the nvidia-cudnn-frontend package with the EP grouped GEMM kernels.
 *    - recv_tokens_per_expert, expert_token_offsets and total_recv_tokens are int64.
 *    - MXFP8: hidden_dim a multiple of 512, ffn_dim a multiple of 256.
 *    - First call per shape compiles its GEMM: run it at warmup, outside CUDA graph capture.
 *    - A group's calls on one stream, same order on every rank. This is not checked: a call on
 *      another stream, or in another order on some rank, can corrupt data or hang.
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
#include <transformer_engine/activation.h>
#include <transformer_engine/ep.h>
#include <transformer_engine/transformer_engine.h>

#ifdef __cplusplus
extern "C" {
#endif

/*! \brief Dispatch overlapped with the first grouped GEMM and SwiGLU.
 *
 *  Per expert slab e: gemm_out = recv_tokens @ weight[e]^T and
 *  act_out = silu(gate) * up * recv_topk_weights, gate and up being alternating 32-column blocks of
 *  gemm_out. MXFP8 tokens: tokens, recv_tokens, weight and act_out are MXFP8 and act_out is
 *  silu(gate) * up, the routing weights left to nvte_ep_combine_gemm_fwd.
 *
 *  Requirements: see the file overview.
 *
 *  Schedule (dispatch leads, row tiles; dispatch_fwd_num_sms; time --->):
 *      dispatch   |--- deliver tiles ---|
 *      FC1+SwiGLU |--- head ------------|--- tail ---|
 *  Head tiles run beside the EP call on the SMs it leaves; the tail runs the remaining tiles on all
 *  SMs once the EP call has freed its own.
 *
 *  \param[in,out] handle_mem             uint8 routing-state buffer.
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
 *  \param[in,out] recv_tokens_per_expert [num_local_experts] int64 padded counts. Eager mode
 *                                        passes the ones nvte_ep_prepare wrote; capacity mode
 *                                        writes them, from the
 *                                        dispatch when there are no drops and at most 2048 local
 *                                        experts, else from the routing prepare.
 *  \param[in,out] expert_token_offsets   [num_local_experts + 1] int64 expert layout in
 *                                        tokens (rows): expert 0's start (0), then each expert's
 *                                        padded row end, the GEMM operand. expert_token_offsets[1:]
 *                                        must start 16-byte aligned. NCCL EP writes the starts
 *                                        (eager mode: nvte_ep_prepare); the last entry, the final
 *                                        post-drop num total recv tokens, is the dispatch's total
 *                                        or the last start plus the last count.
 *  \param[out]    total_recv_tokens      [1] int64 recv total before any overflow drop, or null.
 *                                        The routing prepare writes it; when the dispatch writes
 *                                        expert_token_offsets instead (no drops), it is
 *                                        expert_token_offsets[-1], the padded total of the kept
 *                                        rows.
 *  \param[in,out] workspace              uint8 scratch of the size nvte_ep_overlap_workspace_size returns.
 *  \param[in]     activation             Activation between the grouped GEMMs; only
 *                                        NVTE_Activation_Type::SWIGLU is supported.
 *  \param[in]     layer_cfg              Per-layer EP configuration.
 *  \param[in]     stream                 CUDA stream.
 */
void nvte_ep_dispatch_gemm_fwd(NVTETensor handle_mem, const NVTETensor topk_idx,
                               const NVTETensor tokens, NVTECommWindow tokens_win,
                               const NVTETensor topk_weights, const NVTETensor weight,
                               NVTETensor recv_tokens, NVTETensor recv_topk_weights,
                               NVTETensor gemm_out, NVTETensor act_out,
                               NVTETensor recv_tokens_per_expert, NVTETensor expert_token_offsets,
                               NVTETensor total_recv_tokens, NVTETensor workspace,
                               NVTE_Activation_Type activation, const NVTEEpLayerConfig* layer_cfg,
                               cudaStream_t stream);

/*! \brief Second grouped GEMM overlapped with the combine.
 *
 *  Per expert slab e: expert_out = (gemm_in @ weight[e]^T) * recv_topk_weights; result is the
 *  unweighted combine of expert_out. BF16 applies the routing weights in the dispatch GEMM's
 *  activation, so recv_topk_weights is null here; MXFP8 leaves them off the activation and applies
 *  them to this FC2 output.
 *
 *  Requirements: see the file overview.
 *
 *  Schedule (FC2 leads, hidden chunks; combine_fwd_num_sms; time --->):
 *      FC2     |--- head ---------------|
 *      combine |--- push chunks -----------|
 *
 *  \param[in,out] handle_mem             uint8 routing-state buffer.
 *  \param[in]     gemm_in                [recv_capacity, ffn_dim] act_out of
 *                                        nvte_ep_dispatch_gemm_fwd, bfloat16 or MXFP8.
 *  \param[in]     recv_topk_weights      [recv_capacity] float32 per-row routing weights; null for
 *                                        unit weights (bfloat16 act_out carries them).
 *  \param[in]     expert_token_offsets   [num_local_experts + 1] int64 expert layout from
 *                                        nvte_ep_dispatch_gemm_fwd (the GEMM reads its row ends);
 *                                        expert_token_offsets[1:] must start 16-byte aligned.
 *  \param[in]     weight                 [num_local_experts, hidden_dim, ffn_dim] weights.
 *  \param[out]    expert_out             [recv_capacity, hidden_dim] GEMM output.
 *  \param[out]    result                 [T, hidden_dim] combined output.
 *  \param[in,out] workspace              uint8 scratch of the size nvte_ep_overlap_workspace_size returns.
 *  \param[in]     layer_cfg              Per-layer EP configuration.
 *  \param[in]     stream                 CUDA stream.
 */
void nvte_ep_combine_gemm_fwd(NVTETensor handle_mem, const NVTETensor gemm_in,
                              const NVTETensor recv_topk_weights,
                              const NVTETensor expert_token_offsets, const NVTETensor weight,
                              NVTETensor expert_out, NVTETensor result, NVTETensor workspace,
                              const NVTEEpLayerConfig* layer_cfg, cudaStream_t stream);

/*! \brief Backward of nvte_ep_combine_gemm_fwd and of the SwiGLU: the second GEMM's data gradient,
 *         SwiGLU backward in its epilogue, overlapped with the backward dispatch.
 *
 *  The backward dispatch scatters grad_result to the expert rows as grad_expert_out (dy). SwiGLU
 *  backward over gemm_out = [gate | up] (gate and up in alternating 32-column blocks) gives
 *  grad_gemm_out, scaled by recv_topk_weights (MXFP8) or carrying it from the activation (BF16).
 *  Over expert e's rows, with W2 its forward weight and wgrad_input the route-weighted activation:
 *
 *      grad_recv_topk_weights = sum((dy @ W2) * (silu(gate) * up), over ffn)   one value per row
 *      weight_grad[e]         = dy^T @ wgrad_input                            [hidden_dim, ffn_dim]
 *
 *  grad_recv_topk_weights uses the unweighted activation silu(gate) * up. weight_grad is written
 *  only when non-null; accumulate_weight_grad adds to it instead of overwriting it.
 *
 *  grad_recv_topk_weights is summed in a fixed order by default (layer_cfg->allow_nondeterministic
 *  == 0): bitwise reproducible, at the cost of workspace for one float per row and 256 ffn columns
 *  and a reduce kernel after the call's GEMMs. Nonzero allow_nondeterministic adds into it
 *  atomically instead.
 *
 *  Requirements: see the file overview.
 *
 *  Schedule (backward dispatch leads, dY tiles; dispatch_bwd_num_sms; time --->):
 *      bwd dispatch |--- deliver tiles ---|
 *      dGLU         |--- head ------------|--- tail ---|
 *
 *  \param[in,out] handle_mem             uint8 routing-state buffer.
 *  \param[in]     grad_result            [T, hidden_dim] gradient of result.
 *  \param[in]     grad_result_win        Optional symm-mem window for grad_result (MXFP8: and,
 *                                        in scale_window, for its scales); NVTECommWindow{}
 *                                        stages them.
 *  \param[in]     gemm_out               [recv_capacity, 2 * ffn_dim] gemm_out of
 *                                        nvte_ep_dispatch_gemm_fwd.
 *  \param[in]     recv_topk_weights      [recv_capacity] float32 per-row routing weights.
 *  \param[in]     expert_token_offsets   [num_local_experts + 1] expert layout of
 *                                        nvte_ep_dispatch_gemm_fwd.
 *  \param[in]     weight                 [num_local_experts, hidden_dim, ffn_dim] forward weights.
 *  \param[in]     wgrad_input            [recv_capacity, ffn_dim] bfloat16 act_out of
 *                                        nvte_ep_dispatch_gemm_fwd, or MXFP8 act_out of this
 *                                        call; with weight_grad only.
 *  \param[out]    grad_expert_out        [recv_capacity, hidden_dim] received gradient of
 *                                        expert_out; MXFP8: rowwise with compact scales and, when
 *                                        its columnwise data is set, also columnwise, its scales
 *                                        GEMM-swizzled per expert slab, for the weight gradient.
 *  \param[out]    grad_gemm_out          [recv_capacity, 2 * ffn_dim] gradient of gemm_out; MXFP8:
 *                                        rowwise and, when its columnwise data is set, also
 *                                        columnwise.
 *  \param[out]    grad_recv_topk_weights [recv_capacity] float32 gradient of recv_topk_weights.
 *  \param[out]    act_out                [recv_capacity, ffn_dim] columnwise MXFP8
 *                                        recv_topk_weights * silu(gate) * up, the input of the
 *                                        second GEMM's weight gradient; MXFP8 only, else null.
 *                                        Null with MXFP8 skips it; weight_grad must be null then.
 *  \param[in,out] weight_grad            [num_local_experts, hidden_dim, ffn_dim] bfloat16 or
 *                                        float32 gradient of weight, or null.
 *  \param[in]     accumulate_weight_grad Add to weight_grad instead of writing it.
 *  \param[in,out] workspace              uint8 scratch of the size nvte_ep_overlap_workspace_size returns.
 *  \param[in]     activation             Activation whose backward runs between the grouped GEMMs;
 *                                        only NVTE_Activation_Type::SWIGLU is supported.
 *  \param[in]     layer_cfg              Per-layer EP configuration.
 *  \param[in]     stream                 CUDA stream.
 */
void nvte_ep_combine_gemm_bwd(
    NVTETensor handle_mem, const NVTETensor grad_result, NVTECommWindow grad_result_win,
    const NVTETensor gemm_out, const NVTETensor recv_topk_weights,
    const NVTETensor expert_token_offsets, const NVTETensor weight, const NVTETensor wgrad_input,
    NVTETensor grad_expert_out, NVTETensor grad_gemm_out, NVTETensor grad_recv_topk_weights,
    NVTETensor act_out, NVTETensor weight_grad, int accumulate_weight_grad, NVTETensor workspace,
    NVTE_Activation_Type activation, const NVTEEpLayerConfig* layer_cfg, cudaStream_t stream);

/*! \brief Backward of nvte_ep_dispatch_gemm_fwd: the first GEMM's data and weight gradients, the
 *         backward combine overlapping the weight gradient.
 *
 *  Over expert e's rows, with W1 its forward weight and wgrad_input the received tokens:
 *
 *      grad_recv_tokens = grad_gemm_out @ W1            [recv_capacity, hidden_dim]
 *      weight_grad[e]   = grad_gemm_out^T @ wgrad_input [2 * ffn_dim, hidden_dim]
 *
 *  The backward combine then returns grad_recv_tokens as grad_tokens and reduces
 *  grad_recv_topk_weights into grad_topk_weights. weight_grad is written only when non-null;
 *  accumulate_weight_grad adds to it instead of overwriting it.
 *
 *  Requirements: see the file overview.
 *
 *  Schedule (FC1 dgrad, then unsignaled combine overlaps wgrad; combine_bwd_num_sms; time --->):
 *      FC1 dgrad |--- all SMs ---|
 *      combine   |               |--- return dX, dprob ---|
 *      FC1 wgrad |               |--- other SMs ----------|
 *
 *  \param[in,out] handle_mem             uint8 routing-state buffer.
 *  \param[in]     grad_gemm_out          [recv_capacity, 2 * ffn_dim] from
 *                                        nvte_ep_combine_gemm_bwd; MXFP8 with weight_grad: also
 *                                        columnwise.
 *  \param[in]     grad_recv_topk_weights [recv_capacity] float32 from nvte_ep_combine_gemm_bwd.
 *  \param[in]     expert_token_offsets   [num_local_experts + 1] expert layout of
 *                                        nvte_ep_dispatch_gemm_fwd.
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
 *                                        float32 gradient of weight, or null.
 *  \param[in]     accumulate_weight_grad Add to weight_grad instead of writing it.
 *  \param[in,out] workspace              uint8 scratch of the size nvte_ep_overlap_workspace_size returns.
 *  \param[in]     layer_cfg              Per-layer EP configuration.
 *  \param[in]     stream                 CUDA stream.
 */
void nvte_ep_dispatch_gemm_bwd(NVTETensor handle_mem, const NVTETensor grad_gemm_out,
                               const NVTETensor grad_recv_topk_weights,
                               const NVTETensor expert_token_offsets, const NVTETensor weight,
                               const NVTETensor wgrad_input, NVTETensor grad_recv_tokens,
                               NVTETensor grad_tokens, NVTETensor grad_topk_weights,
                               NVTETensor weight_grad, int accumulate_weight_grad,
                               NVTETensor workspace, const NVTEEpLayerConfig* layer_cfg,
                               cudaStream_t stream);

/*! \brief Return the byte size of the caller-owned workspace that fits every call of the group.
 *         Queryable once the EP group is bootstrapped. It only queries the GEMM workspace
 *         layouts and compiles nothing: the first call of each op still compiles its GEMM, so run
 *         each at warmup, outside CUDA graph capture.
 *
 *  \param[in] hidden_dim        Hidden size.
 *  \param[in] ffn_dim           Expert FFN size.
 *  \param[in] num_local_experts Experts held by this rank.
 *  \param[in] recv_capacity     Rows of the receive buffers.
 *  \param[in] with_weight_grad  Nonzero to fit the backward weight-gradient workspace.
 *  \param[in] mxfp8             Nonzero for MXFP8 operands instead of bfloat16.
 *  \param[in] layer_cfg         Per-layer EP configuration; allow_nondeterministic selects the GEMM
 *                               kernels sized, and the size fits either mode.
 *  \return Required workspace size in bytes.
 */
size_t nvte_ep_overlap_workspace_size(size_t hidden_dim, size_t ffn_dim, size_t num_local_experts,
                                      size_t recv_capacity, int with_weight_grad, int mxfp8,
                                      const NVTEEpLayerConfig* layer_cfg);

#ifdef __cplusplus
}
#endif

#endif  // TRANSFORMER_ENGINE_EP_GEMM_H_
