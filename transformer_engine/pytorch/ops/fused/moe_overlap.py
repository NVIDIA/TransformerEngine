# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Fused MoE layer with EP dispatch and combine overlapped with the grouped GEMMs."""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from typing import Any, NamedTuple, Optional

import torch

import transformer_engine_torch as tex
from ....common.recipe import Format, MXFP8BlockScaling
from ...constants import DType
from ...cpu_offload import (
    is_cpu_offload_enabled,
    mark_activation_offload,
    mark_not_offload,
    start_offload,
)
from ...ep import (
    EpConfig,
    _deterministic_requested,
    _dispatch_window_view,
    _get_or_create_dispatch_window,
    _group_deterministic,
    _moe_overlap_available,
    _moe_overlap_enabled,
)
from ...distributed_weight import (
    is_distributed_weight,
    materialize_weight_for_backward,
    materialize_weight_for_forward,
)
from ...quantization import Recipe
from ...tensor.grouped_tensor import GroupedTensor
from ...tensor.mxfp8_tensor import MXFP8Quantizer
from ...tensor.storage.mxfp8_tensor_storage import MXFP8TensorStorage
from ...utils import clear_tensor_data, mark_grouped_tensor
from ..basic import (
    GroupedLinear,
    MoeCombine,
    MoeDispatch,
    ScaledClampedQGeGLU,
    ScaledSiTUGLU,
    ScaledSwiGLU,
)
from ..basic.dispatch import _validate_dispatch_input, _validate_routing_inputs
from ..basic.grouped_linear import GRAD_INPUT_BUFFER_KEY, OUTPUT_BUFFER_KEY
from ..fuser import register_forward_backward_fusion
from ..op import FusedOperation, FusibleOperation, OperationContext
from .._common import maybe_dequantize, validate_ep_buffer
from .grouped_mlp import (
    _bf16_packed_weight,
    _postprocess_param_grads,
    _prepare_weight_grad,
    validate_grouped_mlp_dims,
)

# Recv rows are multiples of this tile, as are hidden_dim and the MXFP8 ffn_hidden_size.
_TILE = 256
# Width of the FC1 gate and up blocks of the interleaved GLU layout.
_GLU_BLOCK = 32


class FusedMoE(FusedOperation):
    """MoeDispatch, GroupedLinear, ScaledSwiGLU, GroupedLinear and MoeCombine as one op.

    Pipeline: dispatch -> FC1 -> SwiGLU -> FC2 -> combine, with the dispatch overlapped with FC1
    and the combine overlapped with FC2, forward and backward.

    Requirements:
      - Packed weights (``single_grouped_weight=True``) without bias: BF16 parameters, or MXFP8
        primary weights (``quantized_model_init``) under ``MXFP8BlockScaling``.
      - ``ScaledSwiGLU`` with ``glu_interleave_size`` of 32 (the FC1 gate and up rows in
        alternating blocks of 32) or of ``None`` (the gate rows then the up rows, which needs an
        FFN size multiple of 128).
      - Contiguous forward inputs.
      - EP within one NVLink domain, with ``zero_copy=False``.
      - The FC1 weight frozen on every rank of the EP group or on none.
      - ``EpConfig`` ``alignment`` of 256, with the receive capacity a multiple of 256.
      - Recipe of none or ``MXFP8BlockScaling``, with an EP transport of the same precision.

    Notes:
      - With the overlap enabled (``NVTE_MOE_OVERLAP=1``), a ``Sequential`` of these ops whose
        static settings do not meet the requirements warns once with the reason and runs unfused. A
        noncontiguous input still raises when the op runs, as does deterministic mode on a
        non-deterministic EP group (or warns when ``warn_only=True``).
      - The calls of an EP group must run on one CUDA stream.
      - With a fixed receive capacity the op can be captured in a CUDA graph after a warmup call;
        with eager receive sizing (no ``recv_capacity_per_rank``) it synchronizes the host and
        cannot be captured.
      - Without a recipe the routing weights are applied in the activation. Under
        ``MXFP8BlockScaling`` the GEMMs and the EP transport run in MXFP8 and the routing weights
        scale the second GEMM's output. Their gradient goes to the dispatch's ``topk_weights``
        either way.
      - The weights are prepared for the GEMMs at each forward (under ``MXFP8BlockScaling``, BF16
        weights are quantized and MXFP8 weight scales are swizzled).
    """

    @classmethod
    def is_supported(cls) -> bool:
        """Whether this fused operation can run on the current system."""
        return _moe_overlap_available()

    def __init__(
        self,
        *,
        dispatch: MoeDispatch,
        fc1: GroupedLinear,
        activation: ScaledSwiGLU,
        fc2: GroupedLinear,
        combine: MoeCombine,
        recipe: Optional[Recipe] = None,
        _validated: bool = False,
    ) -> None:
        super().__init__((dispatch, fc1, activation, fc2, combine))
        if not _validated:
            reason = _window_unsupported_reason(
                dispatch, fc1, activation, fc2, combine, recipe=recipe
            )
            if reason is not None:
                raise RuntimeError(f"FusedMoE is not supported: {reason}.")
        self._mxfp8 = recipe is not None
        # BF16 and MXFP8 differ in the EP transport, the GEMM operands, the tensors the backward
        # reads and the buffers it writes. One operands object per precision holds those
        # differences, so the forward and the backward read the same for both.
        self._operands = _MXFP8Operands() if self._mxfp8 else _Bf16Operands()
        # The FC1 gate and up rows are whole halves instead of alternating 32-row blocks.
        self._glu_gate_then_up = activation.glu_interleave_size is None
        self._combine_chunk_hidden = dispatch.config.combine_chunk_hidden
        # The dispatch and combine share one EpBuffer; it is read from basic_ops[0] at each forward.

    def fuser_forward(
        self,
        basic_op_ctxs: list[OperationContext],
        input_: torch.Tensor,
        *,
        basic_op_extra_inputs: list[tuple[torch.Tensor, ...]],
        prev_op_grad_output_quantizer,
        next_op_input_quantizer,
        basic_op_kwargs: list[dict[str, Any]],
    ) -> tuple[torch.Tensor, Sequence[Sequence[torch.Tensor]]]:
        del prev_op_grad_output_quantizer, next_op_input_quantizer
        if any(OUTPUT_BUFFER_KEY in kw or GRAD_INPUT_BUFFER_KEY in kw for kw in basic_op_kwargs):
            raise ValueError("FusedMoE allocates its outputs and gradients; it takes no buffers.")
        topk_idx, topk_weights = basic_op_extra_inputs[0]

        backward = any(ctx.requires_grad for ctx in basic_op_ctxs)
        self._check_runtime_support()
        buffer = validate_ep_buffer("FusedMoE", self.basic_ops[0].config, self.basic_ops[0].buffer)
        input_shape = _validate_dispatch_input(input_, buffer)
        # Making the input contiguous here would hide a copy.
        if not input_.is_contiguous():
            raise ValueError(
                f"FusedMoE requires a contiguous input, got strides {input_.stride()}."
            )
        _validate_routing_inputs(topk_idx, topk_weights, device=buffer.device)
        if topk_idx.dtype not in (torch.int32, torch.int64):
            raise TypeError(f"topk_idx must be int32 or int64, got {topk_idx.dtype}.")
        buffer.num_local_tokens = input_shape[0]
        buffer.topk_idx_dtype = topk_idx.dtype

        operands = self._operands
        device = buffer.device
        hidden = buffer.hidden_dim
        tokens_per_expert = buffer.tokens_per_expert
        # Expert layout the GEMMs read: expert 0's start (0), then each expert's padded row end. One
        # element of front padding keeps the row ends (expert_token_offsets[1:]) 16-byte aligned.
        expert_token_offsets = torch.empty(
            buffer.num_local_experts + 2, dtype=torch.int64, device=device
        )[1:]
        if buffer.eager and torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "Eager FusedMoE reads the recv total on the host and cannot be captured in a"
                " CUDA graph; bootstrap EP with recv_capacity_per_rank."
            )
        counts_ready = None
        if buffer.eager:
            # Exchange the counts first, so the operand quantization below runs on the GPU while the
            # dispatch call waits for the recv total.
            tex.ep_prepare(
                buffer.handle_mem, topk_idx, tokens_per_expert, buffer.top_k, buffer.alignment,
                buffer.total_recv_tokens, expert_token_offsets[:-1],
            )  # fmt: skip
            counts_ready = torch.cuda.Event()
            counts_ready.record()
        is_dist = is_distributed_weight(self.basic_ops[1].weight)
        fc1_weight = self._forward_weight_operands(1, backward and not is_dist, is_dist=is_dist)
        fc2_weight = (
            None if is_dist else self._forward_weight_operands(3, backward, is_dist=False)
        )
        tokens, transport = operands.dispatch_input(input_, device)

        # Eager sizes the recv buffers to this receive; the GEMMs compile once at the dropless ceiling.
        recv_tokens, recv_topk_weights, gemm_out, act_out = tex.ep_dispatch_gemm_fwd(
            buffer.handle_mem, topk_idx, tokens, topk_weights, operands.forward_weight(fc1_weight),
            tokens_per_expert, expert_token_offsets, buffer.top_k, buffer.alignment,
            buffer.total_recv_tokens, None if buffer.eager else buffer.recv_capacity_per_rank,
            *operands.recv_quantizers(), **transport,
            glu_gate_then_up=self._glu_gate_then_up, counts_ready=counts_ready,
            combine_chunk_hidden=self._combine_chunk_hidden,
        )  # fmt: skip
        if is_dist:
            # Defer FC2 materialization until after FC1 so its all-gather overlaps with FC1.
            del fc1_weight
            fc1_weight = None
            fc2_weight = self._forward_weight_operands(3, False, is_dist=True)
        rows = gemm_out.shape[0]
        expert_out = torch.empty(rows, hidden, dtype=torch.bfloat16, device=device)
        result = torch.empty(buffer.num_local_tokens, hidden, dtype=torch.bfloat16, device=device)
        tex.ep_combine_gemm_fwd(
            buffer.handle_mem, act_out, expert_token_offsets, operands.forward_weight(fc2_weight),
            expert_out, result, buffer.top_k, buffer.alignment, buffer.topk_idx_dtype,
            recv_topk_weights if self._mxfp8 else None,
            combine_chunk_hidden=self._combine_chunk_hidden,
        )  # fmt: skip
        if is_dist:
            del fc2_weight
            fc2_weight = None

        if backward:
            row_tensors, other_tensors = operands.saved_tensors(
                recv_tokens, recv_topk_weights, gemm_out, act_out, fc1_weight, fc2_weight
            )
            self._save_for_backward(
                basic_op_ctxs, buffer, row_tensors, other_tensors, topk_weights,
                expert_token_offsets, is_dist=is_dist,
            )  # fmt: skip
        return result, [(tokens_per_expert, recv_topk_weights), (), (), (), ()]

    def _check_runtime_support(self) -> None:
        """Raise for a setting that can change between calls and the GEMMs do not support."""
        _check_deterministic()
        # TODO(phuonguyen): revisit once non-BF16 compute dtypes are supported.
        if torch.is_autocast_enabled() and torch.get_autocast_dtype("cuda") != torch.bfloat16:
            raise RuntimeError("FusedMoE computes in BF16; keep the autocast dtype BF16.")
        _, fc1_op, _, fc2_op, _ = self.basic_ops
        if fc1_op.need_backward_dw() or fc2_op.need_backward_dw():
            raise RuntimeError(
                "FusedMoE does not support delayed weight gradient computation"
                " (delay_wgrad_compute)."
            )

    def _save_for_backward(
        self, basic_op_ctxs, buffer, row_tensors, other_tensors, topk_weights,
        expert_token_offsets, *, is_dist: bool = False,
    ):  # fmt: skip
        """Save the tensors the backward reads. The operands of the weight gradient of a frozen
        weight are not saved."""
        _, fc1_op, _, fc2_op, _ = self.basic_ops
        fc1_ctx, fc2_ctx = basic_op_ctxs[1], basic_op_ctxs[3]
        fc1_ctx.weight_requires_grad = fc1_op.weight.requires_grad
        fc2_ctx.weight_requires_grad = fc2_op.weight.requires_grad
        fc1_ctx.is_distributed_weight = is_dist
        operands = self._operands
        row_tensors = list(row_tensors)
        for ctx, wgrad_inputs in (
            (fc1_ctx, operands.fc1_wgrad_inputs),
            (fc2_ctx, operands.fc2_wgrad_inputs),
        ):
            if not ctx.weight_requires_grad:
                for slot in wgrad_inputs:
                    row_tensors[slot] = None
        # Paged stashing keeps only the received rows of each row-sized tensor.
        mark_grouped_tensor(*(t for t in row_tensors if t is not None))
        # CPU offload takes the activations, as the unfused ops do, not the routing weights.
        # The weight copies saved for backward stay on the GPU, as in TE modules.
        if is_cpu_offload_enabled():
            offloaded, kept = [], []
            for slot, tensor in enumerate(row_tensors):
                if tensor is not None:
                    (offloaded if slot in operands.offload_slots else kept).append(tensor)
            start_offload(*offloaded)
            mark_activation_offload(*offloaded)
            mark_not_offload(*kept, *other_tensors)
        fc1_ctx.save_for_backward(*row_tensors, *other_tensors)
        fc1_ctx.buffer = buffer
        fc1_ctx.topk_weights_shape = topk_weights.shape
        # The backward GEMMs read the forward's expert layout.
        fc1_ctx.expert_token_offsets = expert_token_offsets

    def _forward_weight_operands(self, idx: int, columnwise: bool, *, is_dist: bool):
        """GEMM operands of the weight of the GroupedLinear at ``idx``, as ``_MXFP8WeightOperands``
        or the BF16 weight. Prepared fresh at each forward; distributed weights are materialized
        on demand and re-materialized in backward rather than saved."""
        fc_op = self.basic_ops[idx]
        label = "FC1" if idx == 1 else "FC2"
        weight = (
            _materialize_distributed_weight(fc_op, for_backward=False, label=label)
            if is_dist
            else fc_op.weight
        )
        if self._mxfp8:
            return _mxfp8_weight_operands(fc_op, fc_op.num_groups, columnwise, weight=weight)
        return _bf16_weight_operand(fc_op, fc_op.num_groups, weight=weight)

    def _backward_weight_operand(self, idx: int):
        """Re-materialize a distributed weight for the backward GEMM at ``idx``."""
        fc_op = self.basic_ops[idx]
        label = "FC1" if idx == 1 else "FC2"
        weight = _materialize_distributed_weight(fc_op, for_backward=True, label=label)
        if self._mxfp8:
            return _mxfp8_backward_weight_operand(fc_op, fc_op.num_groups, weight)
        return _bf16_weight_operand(fc_op, fc_op.num_groups, weight=weight)

    def fuser_backward(
        self,
        basic_op_ctxs: list[OperationContext],
        grad_output: torch.Tensor,
        *,
        basic_op_grad_extra_outputs: list[tuple[Optional[torch.Tensor], ...]],
        **_unused,
    ):
        _check_deterministic()
        _, fc1_op, _, fc2_op, _ = self.basic_ops
        dispatch_ctx, fc1_ctx, _, fc2_ctx, _ = basic_op_ctxs
        is_dist = fc1_ctx.is_distributed_weight
        operands = self._operands
        saved = operands.backward_inputs(fc1_ctx.saved_tensors, is_dist=is_dist)
        buffer = fc1_ctx.buffer
        device = buffer.device
        hidden = buffer.hidden_dim
        ffn = fc2_op.in_features
        rows = saved.gemm_out.shape[0]
        expert_token_offsets = fc1_ctx.expert_token_offsets
        grad_result = _bf16_grad_output(grad_output)
        num_tokens = grad_result.shape[0]
        grad_result, transport = operands.grad_input(grad_result, device)

        grad_expert_out, grad_gemm_out, act_columnwise = operands.backward_buffers(
            rows, hidden, ffn, device, fc1_ctx.weight_requires_grad, fc2_ctx.weight_requires_grad
        )
        # A later op that also reads the dispatch's routing weights delivers their gradient here; the
        # GEMM adds onto it, so the dispatch backward scatters the total to topk_weights. The reverse
        # dispatch is a collective: every rank runs it, as a peer may need its gradient.
        grad_recv_topk_weights = basic_op_grad_extra_outputs[0][1]
        if grad_recv_topk_weights is None:
            grad_recv_topk_weights = torch.zeros(rows, dtype=torch.float32, device=device)
        else:
            # The GEMM adds in place: own a contiguous copy, never the consumer's storage.
            grad_recv_topk_weights = grad_recv_topk_weights.to(
                torch.float32, memory_format=torch.contiguous_format, copy=True
            )

        _, fc2_weight_grads, fc2_accumulate = _prepare_weight_grad(
            fc2_op, fc2_ctx, dtype=torch.bfloat16, device=device, label="FC2"
        )
        fc2_wgrad_input = None
        if fc2_ctx.weight_requires_grad:
            fc2_wgrad_input = saved.act_out if act_columnwise is None else act_columnwise
        fc2_weight = self._backward_weight_operand(3) if is_dist else saved.fc2_weight
        tex.ep_combine_gemm_bwd(
            buffer.handle_mem, grad_result, saved.gemm_out, saved.recv_topk_weights,
            expert_token_offsets, fc2_weight, grad_expert_out, grad_gemm_out,
            grad_recv_topk_weights, buffer.top_k, buffer.alignment, buffer.topk_idx_dtype,
            act_out=act_columnwise, **transport,
            glu_gate_then_up=self._glu_gate_then_up,
            wgrad_input=fc2_wgrad_input, weight_grad=fc2_weight_grads[0],
            accumulate_weight_grad=fc2_accumulate, combine_chunk_hidden=self._combine_chunk_hidden,
        )  # fmt: skip
        del fc2_weight
        fc2_grads = _postprocess_param_grads(fc2_op, fc2_ctx, fc2_weight_grads)

        _, fc1_weight_grads, fc1_accumulate = _prepare_weight_grad(
            fc1_op, fc1_ctx, dtype=torch.bfloat16, device=device, label="FC1"
        )
        fc1_wgrad_input = None
        if fc1_ctx.weight_requires_grad:
            fc1_wgrad_input = operands.fc1_wgrad_input(saved.recv_tokens, rows, hidden, device)
        grad_recv_tokens = torch.empty(rows, hidden, dtype=torch.bfloat16, device=device)
        grad_tokens = torch.empty(num_tokens, hidden, dtype=torch.bfloat16, device=device)
        grad_topk_weights = torch.empty(
            fc1_ctx.topk_weights_shape, dtype=torch.float32, device=device
        )
        fc1_weight = self._backward_weight_operand(1) if is_dist else saved.fc1_weight
        tex.ep_dispatch_gemm_bwd(
            buffer.handle_mem, grad_gemm_out, grad_recv_topk_weights, expert_token_offsets,
            fc1_weight, grad_recv_tokens, grad_tokens, grad_topk_weights, buffer.top_k,
            buffer.alignment, buffer.topk_idx_dtype,
            wgrad_input=fc1_wgrad_input, weight_grad=fc1_weight_grads[0],
            accumulate_weight_grad=fc1_accumulate, combine_chunk_hidden=self._combine_chunk_hidden,
        )  # fmt: skip
        del fc1_weight
        fc1_grads = _postprocess_param_grads(fc1_op, fc1_ctx, fc1_weight_grads)
        if not dispatch_ctx.requires_grad:
            grad_tokens = grad_topk_weights = None

        operands.release(saved)
        # The routing-weight gradient is part of the dispatch's ``topk_weights`` gradient.
        return (
            grad_tokens,
            [(), fc1_grads, (), fc2_grads, ()],
            [(None, grad_topk_weights), (None,), (None,), (None,), (None,)],
        )


class _BackwardInputs(NamedTuple):
    """Saved activations, routing weights and expert weights for backward."""

    recv_tokens: Any
    gemm_out: torch.Tensor
    recv_topk_weights: torch.Tensor
    act_out: Optional[torch.Tensor]
    fc1_weight: Any
    fc2_weight: Any


class _Bf16Operands:
    """Forward and backward GEMM and EP transport operands for BF16."""

    # Positions in the saved row tensors: the inputs of the FC1 and FC2 weight gradients, which a
    # frozen weight does not need, and the activations CPU offload takes.
    fc1_wgrad_inputs = (0,)
    fc2_wgrad_inputs = (2,)
    offload_slots = (0, 1, 2)

    @staticmethod
    def dispatch_input(input_, device):
        """Dispatch input and the transport arguments of the dispatch call: none, as the BF16
        transport reads the input as it is."""
        del device
        return input_, {}

    @staticmethod
    def grad_input(grad, device):
        """Backward combine input (the result gradient), as ``dispatch_input``."""
        del device
        return grad, {}

    @staticmethod
    def forward_weight(weight):
        """GEMM operand of a weight."""
        return weight

    @staticmethod
    def recv_quantizers():
        """Quantizers of the recv tokens and the activation output: none, as they are BF16."""
        return None, None

    @staticmethod
    def saved_tensors(recv_tokens, recv_topk_weights, gemm_out, act_out, fc1_weight, fc2_weight):
        """Row-sized tensors and the other tensors saved for the backward."""
        # The BF16 SwiGLU backward GEMM cannot write the SwiGLU output, so the FC2 wgrad reads it.
        other = () if fc1_weight is None else (fc1_weight, fc2_weight)
        return (recv_tokens, gemm_out, act_out, recv_topk_weights), other

    @staticmethod
    def backward_inputs(saved, *, is_dist: bool = False):
        """Backward inputs from the saved tensors."""
        if is_dist:
            recv_tokens, gemm_out, act_out, recv_topk_weights = saved
            fc1_weight = fc2_weight = None
        else:
            recv_tokens, gemm_out, act_out, recv_topk_weights, fc1_weight, fc2_weight = saved
        return _BackwardInputs(
            recv_tokens, gemm_out, recv_topk_weights, act_out, fc1_weight, fc2_weight
        )

    @staticmethod
    def backward_buffers(rows, hidden, ffn, device, fc1_wgrad, fc2_wgrad):
        """Allocate gradients for the FC2 output and FC1 preactivation."""
        del fc1_wgrad, fc2_wgrad
        return (
            torch.empty(rows, hidden, dtype=torch.bfloat16, device=device),
            torch.empty(rows, 2 * ffn, dtype=torch.bfloat16, device=device),
            None,
        )

    @staticmethod
    def fc1_wgrad_input(recv_tokens, rows, hidden, device):
        """Input of the FC1 weight gradient."""
        del rows, hidden, device
        return recv_tokens

    @staticmethod
    def release(saved):
        """Free the saved tensors the backward is done with."""
        clear_tensor_data(saved.recv_tokens, saved.act_out)


class _MXFP8Operands:
    """Forward and backward GEMM and EP transport operands for MXFP8."""

    fc1_wgrad_inputs = (0, 1)
    fc2_wgrad_inputs = ()
    offload_slots = (0, 1, 2)

    def __init__(self) -> None:
        # Transport tensors have compact scales, GEMM operands GEMM-swizzled ones. Each direction
        # has its own transport quantizer, independent of the GEMM operands'.
        self.dispatch_transport = _mxfp8_quantizer(rowwise=True, columnwise=False, swizzled=False)
        self.combine_bwd_transport = _mxfp8_quantizer(
            rowwise=True, columnwise=False, swizzled=False
        )
        self.combine_bwd_transport_columnwise = _mxfp8_quantizer(
            rowwise=True, columnwise=True, swizzled=False
        )
        self.gemm_rowwise = _mxfp8_quantizer(rowwise=True, columnwise=False, swizzled=True)
        self.gemm_both = _mxfp8_quantizer(rowwise=True, columnwise=True, swizzled=True)
        self.gemm_columnwise = _mxfp8_quantizer(rowwise=False, columnwise=True, swizzled=True)

    def dispatch_input(self, input_, device):
        """Forward dispatch input and the transport arguments of the dispatch call, which quantizes
        the input to MXFP8: into the symm-mem window, which the dispatch then reads in place,
        whenever the window exists, alike on every rank."""
        return self._transport_input(input_, self.dispatch_transport, device)

    def grad_input(self, grad, device):
        """Backward combine input (the result gradient), as ``dispatch_input``."""
        return self._transport_input(grad, self.combine_bwd_transport, device)

    @staticmethod
    def _transport_input(input_, quantizer, device):
        out = _get_or_create_dispatch_window(device, quantizer)
        if out is not None:
            out = _dispatch_window_view(input_.shape, input_.dtype, quantizer)
        return input_, {
            "transport_quantizer": quantizer,
            "transport_out": out,
            "symm_input": out is not None,
        }

    @staticmethod
    def forward_weight(weight):
        """Rowwise MXFP8 operand of a weight."""
        return weight.rowwise

    def recv_quantizers(self):
        """Quantizers of the MXFP8 recv tokens and activation output."""
        return self.dispatch_transport, self.gemm_rowwise

    @staticmethod
    def saved_tensors(recv_tokens, recv_topk_weights, gemm_out, act_out, fc1_weight, fc2_weight):
        """Tensors saved for the backward; the FC2 dgrad recomputes the SwiGLU output for the FC2
        wgrad, so it is not saved."""
        del act_out
        other = (
            ()
            if fc1_weight is None
            else (
                fc1_weight.columnwise._columnwise_data,
                fc1_weight.columnwise._columnwise_scale_inv,
                fc2_weight.columnwise._columnwise_data,
                fc2_weight.columnwise._columnwise_scale_inv,
            )
        )
        return (
            recv_tokens._rowwise_data,
            recv_tokens._rowwise_scale_inv,
            gemm_out,
            recv_topk_weights,
        ), other

    @staticmethod
    def backward_inputs(saved, *, is_dist: bool = False):
        """Backward inputs from the saved tensors, which hold the columnwise weights when plain."""
        if is_dist:
            recv_data, recv_scale, gemm_out, recv_topk_weights = saved
            fc1_weight = fc2_weight = None
        else:
            (
                recv_data, recv_scale, gemm_out, recv_topk_weights, fc1_col, fc1_col_scale,
                fc2_col, fc2_col_scale,
            ) = saved  # fmt: skip
            fc1_weight = _make_mxfp8_storage(columnwise=(fc1_col, fc1_col_scale), swizzled=True)
            fc2_weight = _make_mxfp8_storage(columnwise=(fc2_col, fc2_col_scale), swizzled=True)
        return _BackwardInputs(
            _make_mxfp8_storage(recv_data, recv_scale),
            gemm_out,
            recv_topk_weights,
            None,
            fc1_weight,
            fc2_weight,
        )

    def backward_buffers(self, rows, hidden, ffn, device, fc1_wgrad, fc2_wgrad):
        """Allocate gradients for the FC2 output and FC1 preactivation. The columnwise activation
        and gradients are weight-gradient operands, so a frozen weight does not get them."""

        def empty(quantizer, cols):
            return tex.ep_empty_operand(quantizer, rows, cols, device)

        return (
            empty(
                self.combine_bwd_transport_columnwise if fc2_wgrad else self.combine_bwd_transport,
                hidden,
            ),
            empty(self.gemm_both if fc1_wgrad else self.gemm_rowwise, 2 * ffn),
            empty(self.gemm_columnwise, ffn) if fc2_wgrad else None,
        )

    def fc1_wgrad_input(self, recv_tokens, rows, hidden, device):
        """Input of the FC1 weight gradient: the received rows, whose columnwise data the call
        writes from their rowwise copy. The rowwise half keeps compact scales although the storage
        is marked swizzled."""
        x_col = tex.ep_empty_operand(self.gemm_columnwise, rows, hidden, device)
        return _make_mxfp8_storage(
            recv_tokens._rowwise_data,
            recv_tokens._rowwise_scale_inv,
            columnwise=(x_col._columnwise_data, x_col._columnwise_scale_inv),
            swizzled=True,
        )

    @staticmethod
    def release(saved):
        """Free the saved tensors the backward is done with."""
        clear_tensor_data(saved.recv_tokens._rowwise_data, saved.recv_tokens._rowwise_scale_inv)


def _check_deterministic() -> None:
    """Raise (or warn under warn-only) if deterministic mode is enabled on a non-deterministic EP group."""
    if not _deterministic_requested() or _group_deterministic():
        return
    message = (
        "FusedMoE cannot guarantee deterministic results: its weight gradient reduces over the "
        "EP-delivered tokens, whose order is fixed only when EP is bootstrapped with "
        "deterministic=True. Bootstrap EP with deterministic=True for reproducible results."
    )
    if torch.is_deterministic_algorithms_warn_only_enabled():
        warnings.warn(message)
    else:
        raise RuntimeError(message)


def _bf16_grad_output(grad_output) -> torch.Tensor:
    """Contiguous BF16 gradient of the combine output; a quantized gradient is dequantized."""
    return maybe_dequantize(grad_output, torch.bfloat16).contiguous()


class _MXFP8WeightOperands(NamedTuple):
    """MXFP8 operands of a weight [num_groups, out_features, in_features]: rowwise and, when
    prepared for the backward, columnwise."""

    rowwise: MXFP8TensorStorage
    columnwise: Optional[MXFP8TensorStorage] = None


def _mxfp8_quantizer(*, rowwise: bool, columnwise: bool, swizzled: bool) -> MXFP8Quantizer:
    """E4M3 quantizer of the MXFP8 EP transport and GEMM operands; it makes internal storages."""
    quantizer = MXFP8Quantizer(DType.kFloat8E4M3, rowwise=rowwise, columnwise=columnwise)
    quantizer.internal = True
    quantizer.optimize_for_gemm = swizzled
    return quantizer


def _make_mxfp8_storage(
    rowwise: Optional[torch.Tensor] = None,
    rowwise_scale_inv: Optional[torch.Tensor] = None,
    *,
    columnwise: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
    swizzled: bool = False,
) -> MXFP8TensorStorage:
    """MXFP8 storage of rowwise data and scales and, as a (data, scales) pair, columnwise ones."""
    col_data, col_scale = columnwise if columnwise is not None else (None, None)
    return MXFP8TensorStorage(
        rowwise, rowwise_scale_inv, col_data, col_scale, DType.kFloat8E4M3, None, swizzled,
        fake_dtype=torch.bfloat16,
    )  # fmt: skip


def _materialize_distributed_weight(
    fc_op: GroupedLinear, *, for_backward: bool, label: str
) -> GroupedTensor:
    """Materialize a distributed ``single_grouped_weight=True`` weight and validate its layout."""
    materialize = (
        materialize_weight_for_backward if for_backward else materialize_weight_for_forward
    )
    gathered = materialize(fc_op.weight)
    if len(gathered) != 1:
        raise RuntimeError(
            f"FusedMoE {label} distributed weight materialized {len(gathered)} tensors, "
            "but expected 1 GroupedTensor."
        )
    weight = gathered[0]
    expected_shape = (fc_op.num_groups * fc_op.out_features, fc_op.in_features)
    if (
        not isinstance(weight, GroupedTensor)
        or weight.num_tensors != fc_op.num_groups
        or tuple(weight.logical_shape) != expected_shape
    ):
        raise RuntimeError(
            f"FusedMoE {label} distributed weight must materialize a GroupedTensor of "
            f"{fc_op.num_groups} experts with shape ({fc_op.out_features}, {fc_op.in_features})."
        )
    return weight


def _mxfp8_weight_operands(
    fc_op: GroupedLinear,
    num_groups: int,
    columnwise: bool,
    *,
    weight: Optional[GroupedTensor] = None,
) -> _MXFP8WeightOperands:
    """MXFP8 GEMM operands of the weight, with the columnwise ones when asked; data is flat and the
    bindings shape it as [num_groups, out_features, in_features]. BF16 weights are quantized with
    GEMM-swizzled scales by the op's weight quantizer; the scales of MXFP8 weight parameters are
    swizzled into new buffers."""
    if weight is None:
        weight = fc_op.weight
    if weight.quantizer is not None:
        # Only add usages, never drop: later weight updates keep what this op needs.
        weight.quantizer.set_usage(rowwise=True, columnwise=True if columnwise else None)
        if columnwise and weight.columnwise_data is None:
            raise RuntimeError("FusedMoE needs columnwise data in the MXFP8 weight parameters.")
        quantizer = None
    else:
        if weight.rowwise_data is None:
            raise RuntimeError("FusedMoE grouped weight has no rowwise_data to quantize.")
        quantizer = fc_op.get_quantizer("forward", 1)
        quantizer.set_usage(rowwise=True, columnwise=columnwise)
        quantizer.optimize_for_gemm = True
        weight = weight.rowwise_data.view(weight.logical_shape)
    return _MXFP8WeightOperands(
        *tex.ep_mxfp8_weight_operands(weight, quantizer, num_groups, columnwise)
    )


def _mxfp8_backward_weight_operand(
    fc_op: GroupedLinear, num_groups: int, weight: GroupedTensor
) -> MXFP8TensorStorage:
    """Columnwise MXFP8 operand of a materialized distributed weight for backward GEMMs."""
    if weight.quantizer is not None:
        weight.quantizer.set_usage(columnwise=True)
        if weight.columnwise_data is None:
            raise RuntimeError("FusedMoE needs columnwise data in the MXFP8 weight parameters.")
        weight_for_gemm = weight.copy()
        tex.grouped_swizzle_for_gemm(weight_for_gemm, rowwise=False, columnwise=True)
        return _make_mxfp8_storage(
            columnwise=(
                weight_for_gemm.columnwise_data.view(torch.uint8),
                weight_for_gemm.columnwise_scale_inv,
            ),
            swizzled=True,
        )
    if weight.rowwise_data is None:
        raise RuntimeError("FusedMoE grouped weight has no rowwise_data to quantize.")
    quantizer = fc_op.get_quantizer("forward", 1)
    quantizer.set_usage(rowwise=False, columnwise=True)
    quantizer.optimize_for_gemm = True
    quantized = tex.group_quantize(
        weight.rowwise_data.view(weight.logical_shape), quantizer, num_groups, None
    )
    return _make_mxfp8_storage(
        columnwise=(
            quantized.columnwise_data.view(torch.uint8),
            quantized.columnwise_scale_inv,
        ),
        swizzled=True,
    )


def _bf16_weight_operand(
    fc_op: GroupedLinear, num_groups: int, *, weight: Optional[GroupedTensor] = None
) -> torch.Tensor:
    """Expert-major BF16 weight of a packed GroupedLinear weight, cast when its data has another
    dtype, as after ``Module.to(torch.bfloat16)`` on FP32 weights."""
    if weight is None:
        return _bf16_packed_weight(fc_op, num_groups).to(torch.bfloat16)
    data = weight.rowwise_data
    if data is None:
        raise RuntimeError("Grouped weight has no rowwise_data.")
    return data.view(num_groups, fc_op.out_features, fc_op.in_features).to(torch.bfloat16)


def _routing_extras_internal(dispatch, fc1, activation, fc2) -> bool:
    """Whether tokens_per_expert and the routing weights flow from the dispatch to the MLP."""
    channels = dispatch._extra_output_channels
    return (
        not any(dispatch._extra_output_to_caller)
        and channels[0] is not None
        and channels[1] is not None
        and fc1._extra_input_channels[0] == channels[0]
        and fc2._extra_input_channels[0] == channels[0]
        and activation._extra_input_channels[0] == channels[1]
    )


def _moe_overlap_unsupported_reason(
    config: EpConfig,
    ffn_hidden_size: int,
    *,
    num_groups: int,
    params_dtype: torch.dtype,
    activation: str = "swiglu",
    glu_interleave_size: Optional[int] = None,
    bias: bool = False,
    single_grouped_weight: bool = False,
    recipe: Optional[Recipe] = None,
    primary_weights_in_fp8: bool = False,
) -> Optional[str]:
    """Return the first static setting that prevents MoE fusion, or ``None``."""
    if not FusedMoE.is_supported():
        return (
            "needs SM 10.0, 10.3 or 10.7, nvidia-cudnn-frontend 1.35.1 or newer, registered EP "
            "GEMM backends and NVTE_MOE_OVERLAP=1"
        )
    if config.payload_dtype is not torch.bfloat16:
        return "needs a BF16 payload"
    if config.alignment != _TILE:
        return f"the EP alignment must be {_TILE}"
    chunk = config.combine_chunk_hidden
    if chunk and (chunk % _TILE != 0 or chunk > config.hidden_dim):
        return (
            f"combine_chunk_hidden ({chunk}) must be 0 or a multiple of {_TILE} within hidden_dim"
            f" ({config.hidden_dim})"
        )
    if chunk:
        push_tile = min(4, -(-(config.hidden_dim // 8) // 32)) * 256
        if chunk % push_tile != 0 and not (chunk < push_tile and push_tile % chunk == 0):
            return (
                f"combine_chunk_hidden ({chunk}) must be a multiple of the {push_tile}-column "
                "combine push tile or a divisor of it"
            )
    if config.zero_copy:
        return "zero-copy EP is not supported"
    if num_groups != config.num_local_experts:
        return (
            f"the GroupedLinear has {num_groups} experts, the EP config {config.num_local_experts}"
        )
    if recipe is not None:
        if not isinstance(recipe, MXFP8BlockScaling):
            return "quantized GEMMs other than MXFP8BlockScaling are not supported"
        if recipe.fp8_format != Format.E4M3 or recipe.backward_override is not None:
            return "MXFP8 needs fp8_format E4M3 and no backward_override"
        for name in ("dispatch_fwd_quant_recipe", "combine_bwd_quant_recipe"):
            if not isinstance(getattr(config, name), MXFP8BlockScaling):
                return (
                    f"MXFP8 FusedMoE needs {name} to be MXFP8BlockScaling; an EP transport other"
                    " than MXFP8 with MXFP8 GEMMs is not supported yet"
                )
        if config.hidden_dim % 512 != 0 or ffn_hidden_size % _TILE != 0:
            return f"MXFP8 needs hidden_dim a multiple of 512 and ffn_hidden_size of {_TILE}"
    elif (
        config.dispatch_fwd_quant_recipe is not None or config.combine_bwd_quant_recipe is not None
    ):
        return "BF16 FusedMoE cannot use a quantized EP transport recipe"
    if config.hidden_dim % _TILE != 0:
        return f"hidden_dim must be a multiple of {_TILE}"
    capacity = config.recv_capacity_per_rank
    if capacity is not None and capacity % _TILE != 0:
        return f"recv_capacity_per_rank must be a multiple of {_TILE}"
    if ffn_hidden_size % 64 != 0:
        return "ffn_hidden_size must be a multiple of 64"
    if activation != "swiglu":
        return "needs the SwiGLU activation"
    if glu_interleave_size not in (_GLU_BLOCK, None):
        return f"needs glu_interleave_size {_GLU_BLOCK} or None"
    if glu_interleave_size is None and ffn_hidden_size % 128 != 0:
        return "glu_interleave_size None needs ffn_hidden_size to be a multiple of 128"
    if not single_grouped_weight:
        return "needs single_grouped_weight=True"
    if bias:
        return "biases are not supported"
    if params_dtype != torch.bfloat16:
        return "needs BF16 weights"
    if primary_weights_in_fp8 and recipe is None:
        return "quantized weight parameters need the MXFP8BlockScaling recipe"
    return None


def _window_unsupported_reason(
    dispatch, fc1, activation, fc2, combine, recipe=None
) -> Optional[str]:
    """Why a window cannot use the overlapped ops, or ``None`` when it can."""
    config = dispatch.config
    dtypes = {w.dtype for fc in (fc1, fc2) for w in fc._get_weight_tensors()}
    reason = _moe_overlap_unsupported_reason(
        config,
        fc2.in_features,
        num_groups=fc1.num_groups,
        params_dtype=dtypes.pop() if len(dtypes) == 1 else None,
        activation="swiglu" if isinstance(activation, ScaledSwiGLU) else type(activation).__name__,
        glu_interleave_size=activation.glu_interleave_size,
        bias=fc1.has_bias or fc2.has_bias,
        single_grouped_weight=fc1.single_grouped_weight and fc2.single_grouped_weight,
        recipe=recipe,
        primary_weights_in_fp8=any(
            getattr(w, "quantizer", None) is not None
            for fc in (fc1, fc2)
            for w in fc._get_weight_tensors()
        ),
    )
    if reason is not None:
        return reason
    if any(
        not isinstance(getattr(fc.weight, "quantizer", None), (type(None), MXFP8Quantizer))
        for fc in (fc1, fc2)
    ):
        return "quantized weight parameters must be MXFP8"
    if combine.config != config:
        return "dispatch and combine must use the same EpConfig"
    if dispatch.buffer is not combine.buffer:
        return "dispatch and combine must share one EpBuffer"
    if not _routing_extras_internal(dispatch, fc1, activation, fc2):
        return "the dispatch extra outputs must feed the grouped MLP and not the caller"
    if is_distributed_weight(fc1.weight) != is_distributed_weight(fc2.weight):
        return "FC1 and FC2 must both use distributed weights or both use plain weights"
    try:
        validate_grouped_mlp_dims(fc1, activation, fc2, allow_gate_then_up=True)
    except (TypeError, ValueError) as err:
        return str(err)
    if fc1.in_features != config.hidden_dim or fc2.out_features != config.hidden_dim:
        return "the GroupedLinear sizes do not match the EP hidden_dim"
    return None


# The GLU activations of the grouped MLP; the unsupported ones are rejected with a reason.
_WINDOW = (
    MoeDispatch,
    GroupedLinear,
    (ScaledSwiGLU, ScaledClampedQGeGLU, ScaledSiTUGLU),
    GroupedLinear,
    MoeCombine,
)

# Reasons already warned about, so each unsupported reason warns at most once per program.
_warned_unsupported_reasons: set[str] = set()


def fuse_moe_overlap_ops(
    ops: list[FusibleOperation],
    *,
    recipe=None,
    **_unused,
) -> list[FusibleOperation]:
    """Fuse dispatch, grouped MLP and combine when ``NVTE_MOE_OVERLAP=1``. A window that cannot be
    fused keeps the unfused ops with a warning."""
    if not _moe_overlap_enabled():
        return ops
    out = []
    idx = 0
    while idx < len(ops):
        window = ops[idx : idx + 5]
        if len(window) == len(_WINDOW) and all(map(isinstance, window, _WINDOW)):
            reason = _window_unsupported_reason(*window, recipe=recipe)
            if reason is None:
                out.append(FusedMoE(
                    dispatch=window[0], fc1=window[1], activation=window[2],
                    fc2=window[3], combine=window[4], recipe=recipe, _validated=True,
                ))  # fmt: skip
                idx += 5
                continue
            if reason not in _warned_unsupported_reasons:
                _warned_unsupported_reasons.add(reason)
                warnings.warn(f"FusedMoE is not supported, running unfused: {reason}.")
        out.append(ops[idx])
        idx += 1
    return out


register_forward_backward_fusion(fuse_moe_overlap_ops, prepend=True)
