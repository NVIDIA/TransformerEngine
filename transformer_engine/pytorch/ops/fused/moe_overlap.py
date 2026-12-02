# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Fused MoE layer with EP dispatch and combine overlapped with the grouped GEMMs."""

from __future__ import annotations

import functools
from collections.abc import Callable, Sequence
from typing import Any, NamedTuple, Optional

import torch

import transformer_engine_torch as tex
from ....common.recipe import Format, MXFP8BlockScaling
from ...constants import DType, MXFP8_BLOCK_SCALING_SIZE
from ...cpu_offload import (
    is_cpu_offload_enabled,
    mark_activation_offload,
    mark_not_offload,
    start_offload,
)
from ...ep import (
    EpConfig,
    _moe_overlap_available,
    _sym_dispatch_buffers,
    quantize_for_ep,
)
from ...distributed_weight import is_distributed_weight
from ...quantization import Recipe
from ...tensor.grouped_tensor import GroupedTensor
from ...tensor.mxfp8_tensor import MXFP8Quantizer
from ...tensor.storage.grouped_tensor_storage import GroupedTensorStorage
from ...tensor.storage.mxfp8_tensor_storage import MXFP8TensorStorage
from ...utils import clear_tensor_data, get_device_compute_capability, mark_grouped_tensor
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
    GroupedMLP_CuTeGEMMGLU,
    GroupedMLP_CuTeGEMMGLUBf16,
    _bf16_packed_weight,
    _bf16_wgrad_fn_factory,
    _compute_grad_params,
    _deterministic_algorithms_required,
    validate_grouped_mlp_dims,
)

# Recv rows are multiples of this tile, as are hidden_dim and the MXFP8 ffn_hidden_size.
_TILE = 256
# Each distinct recv-row count compiles a new GEMM, so eager rounds the recv rows up to a multiple
# of this to bound how many are compiled.
_EAGER_ROW_BUCKET = 1024
_SF_VEC = MXFP8_BLOCK_SCALING_SIZE
# Width of the alternating FC1 gate and up blocks the GEMMs take.
_GLU_BLOCK = 32


class FusedMoE(FusedOperation):
    """MoeDispatch, GroupedLinear, ScaledSwiGLU, GroupedLinear and MoeCombine as one op.

    Pipeline: dispatch -> FC1 -> SwiGLU -> FC2 -> combine, with the dispatch overlapped with FC1
    and the combine overlapped with FC2, forward and backward.

    Requirements:
      - Packed weights (``single_grouped_weight=True``) without bias: BF16 parameters, or MXFP8
        primary weights (``quantized_model_init``) under ``MXFP8BlockScaling``.
      - ``ScaledSwiGLU`` with ``glu_interleave_size=32``: the FC1 gate and up rows are in
        alternating blocks of 32, the layout the GEMMs take.
      - Contiguous forward inputs.
      - EP within one NVLink domain.
      - ``EpConfig`` ``alignment`` of 256, with the receive capacity a multiple of 256.
      - Recipe of none or ``MXFP8BlockScaling``.

    Notes:
      - With the overlap enabled (``NVTE_MOE_OVERLAP=1``), a ``Sequential`` of these ops that does
        not meet the requirements raises an error naming the reason, instead of running unfused.
      - Each GEMM allocates a small uint8 workspace for its flags and state in the binding, freed
        after the call; the calls of an EP group must run on one CUDA stream.
      - With a fixed receive capacity the op can be captured in a CUDA graph after a warmup call;
        with eager receive sizing (no ``recv_capacity_per_rank``) the host is synchronized and it
        cannot be captured.
      - Without a recipe the routing weights are applied in the activation; under
        ``MXFP8BlockScaling`` the GEMMs and the EP transport run in MXFP8 and the routing weights
        are applied to the second GEMM's output. Either way their gradient goes to the dispatch's
        ``topk_weights``.
      - The weights are prepared for the GEMMs (quantized to MXFP8) at each forward.
    """

    @classmethod
    def is_supported(cls) -> bool:
        """Whether this fused operation can run on the current system."""
        # TODO(phuonguyen): once the kernels and the overlap signals are upstreamed into cuDNN and
        # NCCL EP, gate this on their minimum versions instead of the kernel path and interface
        # check.
        if not _moe_overlap_available() or _gemm_interface_reason() is not None:
            return False
        if get_device_compute_capability() != (10, 7):
            return GroupedMLP_CuTeGEMMGLUBf16.is_supported()
        # SM 10.7 has no BF16 cuDNN GLU kernels; the EP GEMMs replace them, and this op takes only
        # the cuDNN wgrad kernel.
        try:
            kernel = GroupedMLP_CuTeGEMMGLUBf16.grouped_gemm_wgrad_kernel()
        except ImportError:
            return False
        return getattr(kernel, "supports_bf16_canonical_layouts", False)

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
            reason = _unsupported_reason(dispatch, fc1, activation, fc2, combine, recipe=recipe)
            if reason is not None:
                raise RuntimeError(f"FusedMoE is not supported: {reason}.")
        self._mxfp8 = recipe is not None
        self._operands = _Mxfp8Operands() if self._mxfp8 else _Bf16Operands()
        # The dispatch and combine share one EpBuffer (see _unsupported_reason); FusedMoE reads it
        # from self.basic_ops[0].buffer at each forward.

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
        if any(
            key in kwargs
            for kwargs in basic_op_kwargs
            for key in (OUTPUT_BUFFER_KEY, GRAD_INPUT_BUFFER_KEY)
        ):
            raise ValueError("FusedMoE allocates its outputs and gradients; it takes no buffers.")
        fc2_op = self.basic_ops[3]
        topk_idx, topk_weights = basic_op_extra_inputs[0]

        buffer = validate_ep_buffer("FusedMoE", self.basic_ops[0].config, self.basic_ops[0].buffer)
        input_shape = _validate_dispatch_input(input_, buffer)
        _validate_routing_inputs(topk_idx, topk_weights, device=buffer.device)
        if topk_idx.dtype not in (torch.int32, torch.int64):
            raise TypeError(f"topk_idx must be int32 or int64, got {topk_idx.dtype}.")
        if not buffer.eager and buffer.recv_capacity_per_rank % _TILE != 0:
            raise ValueError(
                f"FusedMoE needs the recv rows ({buffer.recv_capacity_per_rank}) to be a"
                f" multiple of {_TILE}."
            )
        buffer.num_local_tokens = input_shape[0]
        buffer.topk_idx_dtype = topk_idx.dtype

        operands = self._operands
        device = buffer.device
        hidden = buffer.hidden_dim
        ffn = fc2_op.in_features
        backward = any(ctx.requires_grad for ctx in basic_op_ctxs)
        self._check_runtime_support(backward)
        topk_idx = _require_contiguous(topk_idx, "topk_idx")
        topk_weights = _require_contiguous(topk_weights, "topk_weights")
        tokens_per_expert = buffer.tokens_per_expert
        # The expert layout the GEMMs read, in the counts' dtype: expert 0's start (0), then each
        # expert's padded row end. Front-pad so the row ends (expert_token_offsets[1:]) start
        # 16-byte aligned.
        pad = 16 // tokens_per_expert.element_size() - 1
        expert_token_offsets = torch.empty(
            buffer.num_local_experts + 1 + pad, dtype=tokens_per_expert.dtype, device=device
        )[pad:]
        if buffer.eager:
            # The prepare writes the recv total to pinned host memory, and the expert starts.
            # Launch it first and mark its completion with an event, so the weight and input
            # preparation below overlaps it; only the total read waits.
            tex.ep_prepare(
                buffer.handle_mem, topk_idx, tokens_per_expert, buffer.top_k, buffer.alignment,
                buffer.total_recv_tokens, expert_token_offsets[:-1],
            )  # fmt: skip
            prepared = torch.cuda.Event()
            prepared.record()
        w1, w2 = (self._weight_operands(idx, backward) for idx in (1, 3))
        tokens, symm_input = operands.dispatch_input(_require_contiguous(input_, "input"), device)

        if buffer.eager:
            # Size the recv rows in whole buckets, so the number of compiled GEMMs stays bounded.
            prepared.synchronize()
            total = int(buffer.total_recv_tokens.item())
            rows = max(-(-total // _EAGER_ROW_BUCKET), 1) * _EAGER_ROW_BUCKET
            total_recv_tokens = None
        else:
            rows = buffer.recv_capacity_per_rank
            total_recv_tokens = buffer.total_recv_tokens
        recv_tokens, gemm_out, act_out = operands.recv_buffers(rows, hidden, ffn, device)
        recv_weights = torch.empty(rows, dtype=torch.float32, device=device)
        tex.ep_dispatch_gemm_fwd(
            buffer.handle_mem, topk_idx, tokens, topk_weights, operands.forward_weight(w1),
            recv_tokens, recv_weights, tokens_per_expert, expert_token_offsets, gemm_out, act_out,
            buffer.top_k, buffer.alignment, total_recv_tokens, symm_input=symm_input,
        )  # fmt: skip
        expert_out = torch.empty(rows, hidden, dtype=torch.bfloat16, device=device)
        result = torch.empty(buffer.num_local_tokens, hidden, dtype=torch.bfloat16, device=device)
        tex.ep_combine_gemm_fwd(
            buffer.handle_mem, act_out, expert_token_offsets, operands.forward_weight(w2),
            expert_out, result, buffer.top_k, buffer.alignment, buffer.topk_idx_dtype,
            operands.combine_recv_weights(recv_weights),
        )  # fmt: skip

        row_tensors, other_tensors = operands.saved_tensors(
            recv_tokens, recv_weights, gemm_out, act_out, w1, w2, backward
        )
        self._save_for_backward(
            basic_op_ctxs, buffer, row_tensors, other_tensors, topk_weights, expert_token_offsets
        )
        return result, [(tokens_per_expert, recv_weights), (), (), (), ()]

    def _check_runtime_support(self, backward: bool) -> None:
        """Raise for a setting that can change between calls and the GEMMs do not support."""
        # TODO(phuonguyen): drop the deterministic gate once the routing-weight gradient is
        # reworked to avoid the atomic reduction, which makes it reproducible.
        if _deterministic_algorithms_required():
            raise RuntimeError(
                "FusedMoE does not support deterministic execution: the routing-weight gradient is"
                " reduced with atomics."
            )
        # TODO(phuonguyen): revisit once non-BF16 compute dtypes are supported.
        if torch.is_autocast_enabled() and torch.get_autocast_dtype("cuda") != torch.bfloat16:
            raise RuntimeError("FusedMoE computes in BF16; keep the autocast dtype BF16.")
        _, fc1_op, _, fc2_op, _ = self.basic_ops
        if fc1_op.need_backward_dw() or fc2_op.need_backward_dw():
            raise RuntimeError(
                "FusedMoE does not support delayed weight gradient computation"
                " (delay_wgrad_compute)."
            )
        config = self.basic_ops[0].config
        if (
            backward
            and self._mxfp8
            and get_device_compute_capability() == (10, 7)
            and config.recv_capacity_per_rank == _TILE
        ):
            # Some SM 10.7 MXFP8 weight gradients need more than one receive tile; one into
            # main_grad counts as added. Only a weight that gets a gradient runs such a kernel.
            for fc in (fc1_op, fc2_op):
                if fc.weight.requires_grad:
                    reason = _mxfp8_wgrad_unsupported_reason(
                        fc.out_features, fc.in_features, config.num_local_experts,
                        fc._accumulate_into_main_grad,
                    )  # fmt: skip
                    if reason is not None:
                        raise RuntimeError(f"FusedMoE is not supported: {reason}.")

    def _save_for_backward(
        self, basic_op_ctxs, buffer, row_tensors, other_tensors, topk_weights, expert_token_offsets
    ):
        """Save the tensors the backward reads, when any output needs a gradient. The operands of
        the weight gradient of a frozen weight are not saved."""
        _, fc1_op, _, fc2_op, _ = self.basic_ops
        fc1_ctx, fc2_ctx = basic_op_ctxs[1], basic_op_ctxs[3]
        if any(ctx.requires_grad for ctx in basic_op_ctxs):
            fc1_ctx.weight_requires_grad = fc1_op.weight.requires_grad
            fc2_ctx.weight_requires_grad = fc2_op.weight.requires_grad
            fc1_ctx.dtype = fc2_ctx.dtype = torch.bfloat16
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
            saved_rows = [t for t in row_tensors if t is not None]
            mark_grouped_tensor(*saved_rows)
            num_tokens = expert_token_offsets[-1:]
            for tensor in saved_rows:
                tensor.grouped_tensor_num_tokens = num_tokens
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

    def _weight_operands(self, idx, columnwise):
        """GEMM operands of the weight of the GroupedLinear at ``idx``, as ``_MxFp8WeightOperands``
        or the BF16 weight. Prepared fresh at each forward."""
        fc_op = self.basic_ops[idx]
        if self._mxfp8:
            return _mxfp8_weight_operands(fc_op, fc_op.num_groups, columnwise)
        return _bf16_weight(fc_op, fc_op.num_groups)

    def fuser_backward(
        self,
        basic_op_ctxs: list[OperationContext],
        grad_output: torch.Tensor,
        *,
        basic_op_grad_extra_outputs: list[tuple[Optional[torch.Tensor], ...]],
        **unused,  # pylint: disable=unused-argument
    ):
        # A later op that also reads the dispatch's routing weights delivers their gradient here;
        # fold it into the routing-weight gradient the dispatch backward scatters to topk_weights.
        grad_recv_weights_extra = basic_op_grad_extra_outputs[0][1]
        if self._mxfp8:
            return self._backward_mxfp8(basic_op_ctxs, grad_output, grad_recv_weights_extra)
        _, fc1_op, _, fc2_op, _ = self.basic_ops
        dispatch_ctx, fc1_ctx, _, fc2_ctx, _ = basic_op_ctxs
        recv_tokens, gemm_out, act_out, recv_weights = fc1_ctx.saved_tensors
        buffer = fc1_ctx.buffer
        device = buffer.device
        num_groups = fc1_op.num_groups
        hidden = buffer.hidden_dim
        ffn = fc2_op.in_features
        rows = gemm_out.shape[0]
        expert_token_offsets = fc1_ctx.expert_token_offsets
        w1 = _bf16_weight(fc1_op, num_groups)
        w2 = _bf16_weight(fc2_op, num_groups)
        grad_result = _bf16_grad_output(grad_output)
        num_tokens = grad_result.shape[0]
        grad_params = functools.partial(
            self._grad_params, device=device, expert_token_offsets=expert_token_offsets
        )

        grad_expert_out = torch.empty(rows, hidden, dtype=torch.bfloat16, device=device)
        grad_gemm = torch.empty(rows, 2 * ffn, dtype=torch.bfloat16, device=device)
        grad_recv_weights = torch.empty(rows, dtype=torch.float32, device=device)
        fc2_grads = None
        fc2_wgrad = _CallWgrad()
        if fc2_ctx.weight_requires_grad:
            fc2_grads = grad_params(fc2_op, fc2_ctx, act_out, None, "FC2", fc2_wgrad)
        tex.ep_combine_gemm_bwd(
            buffer.handle_mem, grad_result, gemm_out, recv_weights, expert_token_offsets, w2,
            grad_expert_out, grad_gemm, grad_recv_weights, buffer.top_k, buffer.alignment,
            buffer.topk_idx_dtype, **fc2_wgrad,
        )  # fmt: skip
        if fc2_grads is None:
            fc2_grads = grad_params(fc2_op, fc2_ctx, act_out, grad_expert_out, "FC2")

        # Neither the input nor the routing weights need a gradient: no dispatch backward.
        grad_tokens = grad_topk = fc1_grads = None
        if dispatch_ctx.requires_grad:
            if grad_recv_weights_extra is not None:
                grad_recv_weights.add_(grad_recv_weights_extra.to(torch.float32))
            fc1_wgrad = _CallWgrad()
            if fc1_ctx.weight_requires_grad:
                fc1_grads = grad_params(fc1_op, fc1_ctx, recv_tokens, None, "FC1", fc1_wgrad)
            grad_recv = torch.empty(rows, hidden, dtype=torch.bfloat16, device=device)
            grad_tokens = torch.empty(num_tokens, hidden, dtype=torch.bfloat16, device=device)
            grad_topk = torch.empty(fc1_ctx.topk_weights_shape, dtype=torch.float32, device=device)
            tex.ep_dispatch_gemm_bwd(
                buffer.handle_mem, grad_gemm, grad_recv_weights, expert_token_offsets, w1,
                grad_recv, grad_tokens, grad_topk, buffer.top_k, buffer.alignment,
                buffer.topk_idx_dtype, **fc1_wgrad,
            )  # fmt: skip

        if fc1_grads is None:
            fc1_grads = grad_params(fc1_op, fc1_ctx, recv_tokens, grad_gemm, "FC1")

        clear_tensor_data(recv_tokens, act_out)
        return self._finish_backward(grad_tokens, grad_topk, fc1_grads, fc2_grads)

    def _grad_params(
        self, fc_op, ctx, grouped_x, grouped_dy, label, wgrad_args=None, *, device,
        expert_token_offsets,
    ):  # fmt: skip
        """Parameter gradients of ``fc_op``, in registration order. With ``wgrad_args`` the weight
        gradient is computed by the backward call, and ``grouped_x`` is its input, recorded there;
        otherwise it is computed here from ``grouped_x`` and ``grouped_dy``. A frozen weight reads
        neither."""
        num_groups = fc_op.num_groups
        shape = (fc_op.out_features, fc_op.in_features)
        mxfp8 = self._mxfp8
        wgrad_kernel_fn = offsets = factory = None
        if ctx.weight_requires_grad:
            kernel_class = GroupedMLP_CuTeGEMMGLU if mxfp8 else GroupedMLP_CuTeGEMMGLUBf16
            wgrad_kernel_fn = kernel_class.grouped_gemm_wgrad_kernel()
            if wgrad_args is not None:
                factory = wgrad_args.gemm_fn_factory(num_groups, shape)
            else:
                offsets = expert_token_offsets[1:]
                if not mxfp8:
                    factory = _bf16_wgrad_fn_factory(
                        weight_shape=shape, offsets=offsets, wgrad_kernel_fn=wgrad_kernel_fn,
                        single_grouped_weight=True, num_groups=num_groups,
                    )  # fmt: skip
        grads = _compute_grad_params(
            fc_op=fc_op, ctx=ctx, num_groups=num_groups, weight_shape=shape,
            grouped_x=grouped_x, grouped_dy=grouped_dy, dtype=torch.bfloat16, device=device,
            bias_grads=None, bias_grad_packed=None, label=label,
            cudnn_wgrad_kernel_fn=wgrad_kernel_fn, use_nvfp4=False,
            data_dtype=torch.float8_e4m3fn if mxfp8 else torch.bfloat16,
            scale_view_dtype=torch.float8_e8m0fnu if mxfp8 else None,
            sf_vec_size=_SF_VEC if mxfp8 else None,
            offsets=offsets, use_dense_single_group=False, wgrad_gemm_fn_factory=factory,
        )  # fmt: skip
        if wgrad_args is not None and ctx.weight_requires_grad:
            wgrad_args.require_recorded()
        return grads

    @staticmethod
    def _finish_backward(grad_tokens, grad_topk, fc1_grads, fc2_grads):
        """Return the gradients; the routing-weight gradient is part of the dispatch's
        ``topk_weights`` gradient."""
        return (
            grad_tokens,
            [(), fc1_grads, (), fc2_grads, ()],
            [(None, grad_topk), (None,), (None,), (None,), (None,)],
        )

    def _backward_mxfp8(self, basic_op_ctxs, grad_output, grad_recv_weights_extra=None):
        """Backward with MXFP8 GEMMs and EP transport."""
        _, fc1_op, _, fc2_op, _ = self.basic_ops
        dispatch_ctx, fc1_ctx, _, fc2_ctx, _ = basic_op_ctxs
        operands = self._operands
        (
            recv_data, recv_scale, gemm_out, recv_weights, w1_col, w1_col_scale, w2_col,
            w2_col_scale,
        ) = fc1_ctx.saved_tensors  # fmt: skip
        recv_tokens = _make_mxfp8_storage(recv_data, recv_scale)
        w1 = _make_mxfp8_storage(columnwise=(w1_col, w1_col_scale), swizzled=True)
        w2 = _make_mxfp8_storage(columnwise=(w2_col, w2_col_scale), swizzled=True)
        buffer = fc1_ctx.buffer
        device = buffer.device
        num_groups = fc1_op.num_groups
        hidden = buffer.hidden_dim
        ffn = fc2_op.in_features
        rows = gemm_out.shape[0]
        first_dims = buffer.tokens_per_expert
        expert_token_offsets = fc1_ctx.expert_token_offsets
        grad_result = _bf16_grad_output(grad_output)
        num_tokens = grad_result.shape[0]
        grad_result, symm_input = operands.dispatch_input(grad_result, device)

        def empty(quantizer, cols):
            return quantizer.make_empty((rows, cols), dtype=torch.bfloat16, device=device)

        # The call writes the columnwise grad_expert_out for the FC2 weight gradient.
        grad_expert_out = empty(
            operands.transport_columnwise if fc2_ctx.weight_requires_grad else operands.transport,
            hidden,
        )
        # The columnwise grad_gemm_out feeds the FC1 weight gradient and act_out the FC2 one, so
        # the call writes neither for a frozen weight (the columnwise grad_gemm_out only where the
        # cuDNN FE dGLU can leave it out).
        grad_gemm_columnwise = fc1_ctx.weight_requires_grad or not _dglu_skips_column_outputs()
        grad_gemm = empty(
            operands.gemm_both if grad_gemm_columnwise else operands.gemm_rowwise, 2 * ffn
        )
        act_col = empty(operands.gemm_columnwise, ffn) if fc2_ctx.weight_requires_grad else None
        grad_recv_weights = torch.empty(rows, dtype=torch.float32, device=device)

        grad_params = functools.partial(
            self._grad_params, device=device, expert_token_offsets=expert_token_offsets
        )

        def grouped(cols, data, scale, col_data, col_scale):
            # Expert slabs of a row-sized MXFP8 tensor with GEMM-swizzled scales.
            return GroupedTensorStorage(
                shape=(rows, cols), dtype=torch.bfloat16, num_tensors=num_groups,
                quantizer=operands.transport, data=data, columnwise_data=col_data.view(-1),
                scale_inv=scale, columnwise_scale_inv=col_scale, first_dims=first_dims,
                tensor_offsets=expert_token_offsets.long() * cols, with_gemm_swizzled_scales=True,
            )  # fmt: skip

        def fc1_grad_params(wgrad_args=None):
            if not fc1_ctx.weight_requires_grad:
                return grad_params(fc1_op, fc1_ctx, None, None, "FC1")
            if wgrad_args is not None:
                # The call writes the columnwise received rows from their rowwise copy.
                x_col = empty(operands.gemm_columnwise, hidden)
                # Its rowwise half keeps compact scales although the storage is marked swizzled.
                wgrad_input = _make_mxfp8_storage(
                    recv_data,
                    recv_scale,
                    columnwise=(x_col._columnwise_data, x_col._columnwise_scale_inv),
                    swizzled=True,
                )
                return grad_params(fc1_op, fc1_ctx, wgrad_input, None, "FC1", wgrad_args)
            grad_gemm_cols = grouped(
                2 * ffn, grad_gemm._rowwise_data.view(-1), grad_gemm._rowwise_scale_inv.view(-1),
                grad_gemm._columnwise_data, grad_gemm._columnwise_scale_inv.view(-1),
            )  # fmt: skip
            return grad_params(
                fc1_op, fc1_ctx,
                _with_columnwise_data(recv_tokens, first_dims, expert_token_offsets, operands),
                grad_gemm_cols, "FC1",
            )  # fmt: skip

        fc2_wgrad = _CallWgrad()
        if fc2_ctx.weight_requires_grad:
            fc2_grads = grad_params(fc2_op, fc2_ctx, act_col, None, "FC2", fc2_wgrad)
        else:
            fc2_grads = grad_params(fc2_op, fc2_ctx, None, None, "FC2")
        tex.ep_combine_gemm_bwd(
            buffer.handle_mem, grad_result, gemm_out, recv_weights, expert_token_offsets, w2,
            grad_expert_out, grad_gemm, grad_recv_weights, buffer.top_k, buffer.alignment,
            buffer.topk_idx_dtype, act_out=act_col, symm_input=symm_input, **fc2_wgrad,
        )  # fmt: skip

        grad_tokens = grad_topk = fc1_grads = None
        if dispatch_ctx.requires_grad:
            if grad_recv_weights_extra is not None:
                grad_recv_weights.add_(grad_recv_weights_extra.to(torch.float32))
            fc1_wgrad = _CallWgrad()
            if fc1_ctx.weight_requires_grad:
                fc1_grads = fc1_grad_params(fc1_wgrad)
            grad_recv = torch.empty(rows, hidden, dtype=torch.bfloat16, device=device)
            grad_tokens = torch.empty(num_tokens, hidden, dtype=torch.bfloat16, device=device)
            grad_topk = torch.empty(fc1_ctx.topk_weights_shape, dtype=torch.float32, device=device)
            # The columnwise grad_gemm_out is read only by the in-call weight gradient.
            tex.ep_dispatch_gemm_bwd(
                buffer.handle_mem, grad_gemm if fc1_wgrad else _rowwise_only(grad_gemm),
                grad_recv_weights, expert_token_offsets, w1, grad_recv, grad_tokens, grad_topk,
                buffer.top_k, buffer.alignment, buffer.topk_idx_dtype, **fc1_wgrad,
            )  # fmt: skip

        if fc1_grads is None:
            fc1_grads = fc1_grad_params()

        clear_tensor_data(recv_data, recv_scale)
        return self._finish_backward(grad_tokens, grad_topk, fc1_grads, fc2_grads)


class _Bf16Operands:
    """Operands of the forward GEMM calls with BF16 GEMMs and EP transport."""

    # Positions in the saved row tensors: the inputs of the FC1 and FC2 weight gradients, which a
    # frozen weight does not need, and the activations CPU offload takes.
    fc1_wgrad_inputs = (0,)
    fc2_wgrad_inputs = (2,)
    offload_slots = (0, 1, 2)

    @staticmethod
    def dispatch_input(input_, device):
        """Dispatch input and whether the dispatch reads it in place from a symm-mem window."""
        del device
        return input_, False

    @staticmethod
    def forward_weight(weight):
        """GEMM operand of a weight."""
        return weight

    @staticmethod
    def recv_buffers(rows, hidden, ffn, device):
        """Receive buffers of a fixed capacity: recv tokens, GEMM output and activation output."""
        return (
            torch.empty(rows, hidden, dtype=torch.bfloat16, device=device),
            torch.empty(rows, 2 * ffn, dtype=torch.bfloat16, device=device),
            torch.empty(rows, ffn, dtype=torch.bfloat16, device=device),
        )

    @staticmethod
    def combine_recv_weights(recv_weights):
        """Routing weights the combine GEMM call scales its output rows with: none, as the
        activation applies them."""
        del recv_weights

    @staticmethod
    def saved_tensors(recv_tokens, recv_weights, gemm_out, act_out, w1, w2, backward):
        """Row-sized tensors and the other tensors saved for the backward."""
        del w1, w2, backward
        # The BF16 SwiGLU backward GEMM cannot write the SwiGLU output, so the FC2 wgrad reads it.
        return (recv_tokens, gemm_out, act_out, recv_weights), ()


class _Mxfp8Operands:
    """Operands of the forward GEMM calls with MXFP8 GEMMs and EP transport."""

    fc1_wgrad_inputs = (0, 1)
    fc2_wgrad_inputs = ()
    offload_slots = (0, 1, 2)

    def __init__(self) -> None:
        # Transport tensors have compact scales, GEMM operands GEMM-swizzled ones.
        self.transport = _mxfp8_quantizer(rowwise=True, columnwise=False, swizzled=False)
        self.transport_columnwise = _mxfp8_quantizer(rowwise=True, columnwise=True, swizzled=False)
        self.gemm_rowwise = _mxfp8_quantizer(rowwise=True, columnwise=False, swizzled=True)
        self.gemm_both = _mxfp8_quantizer(rowwise=True, columnwise=True, swizzled=True)
        self.gemm_columnwise = _mxfp8_quantizer(rowwise=False, columnwise=True, swizzled=True)

    def dispatch_input(self, input_, device):
        """Dispatch input quantized to MXFP8, and whether the dispatch reads it in place from a
        symm-mem window: the quantized rows are in the window whenever it exists, alike on every
        rank."""
        window = _sym_dispatch_buffers(device, self.transport)
        quantized, _ = quantize_for_ep(input_, self.transport, window)
        return quantized, window is not None

    @staticmethod
    def forward_weight(weight):
        """Rowwise MXFP8 operand of a weight."""
        return weight.rowwise

    def recv_buffers(self, rows, hidden, ffn, device):
        """MXFP8 recv tokens, BF16 GEMM output and MXFP8 activation output."""
        return (
            self.transport.make_empty((rows, hidden), dtype=torch.bfloat16, device=device),
            torch.empty(rows, 2 * ffn, dtype=torch.bfloat16, device=device),
            self.gemm_rowwise.make_empty((rows, ffn), dtype=torch.bfloat16, device=device),
        )

    @staticmethod
    def combine_recv_weights(recv_weights):
        """The routing weights scale the second GEMM's output rows."""
        return recv_weights

    @staticmethod
    def saved_tensors(recv_tokens, recv_weights, gemm_out, act_out, w1, w2, backward):
        """Tensors saved for the backward; the FC2 dgrad recomputes the SwiGLU output for the FC2
        wgrad, so it is not saved."""
        del act_out
        return (
            recv_tokens._rowwise_data,
            recv_tokens._rowwise_scale_inv,
            gemm_out,
            recv_weights,
        ), (
            (
                w1.columnwise._columnwise_data,
                w1.columnwise._columnwise_scale_inv,
                w2.columnwise._columnwise_data,
                w2.columnwise._columnwise_scale_inv,
            )
            if backward
            else ()
        )


def _require_contiguous(tensor: torch.Tensor, name: str) -> torch.Tensor:
    """Forward inputs must already be contiguous; making them contiguous here would hide a copy."""
    if not tensor.is_contiguous():
        raise ValueError(f"FusedMoE requires a contiguous {name}, got strides {tensor.stride()}.")
    return tensor


def _bf16_grad_output(grad_output) -> torch.Tensor:
    """Contiguous BF16 gradient of the combine output."""
    if isinstance(grad_output, GroupedTensor):
        raise RuntimeError("FusedMoE does not accept a quantized grad output.")
    return maybe_dequantize(grad_output, torch.bfloat16).contiguous()


class _CallWgrad(dict):
    """Keyword arguments of a weight gradient computed inside a backward call, passed as
    ``**wgrad``. Its wgrad factory only records the input and the output; the call runs the kernel
    later, so distributed weights, which FusedMoE rejects, do not fit."""

    def gemm_fn_factory(self, num_groups: int, weight_shape) -> Callable:
        """Wgrad factory that records the operands of a weight of shape ``weight_shape``."""

        def factory(accumulate: bool) -> Callable:
            def gemm_fn(wgrad_input, grouped_dy, wgrad_output):
                del grouped_dy
                self.update(
                    wgrad_input=wgrad_input,
                    weight_grad=wgrad_output.rowwise_data.view(num_groups, *weight_shape),
                    accumulate_weight_grad=accumulate,
                )

            return gemm_fn

        return factory

    def require_recorded(self) -> None:
        """Raise unless the GEMM function ran: the call would otherwise skip the gradient."""
        if "weight_grad" not in self:
            raise RuntimeError("FusedMoE: the weight-gradient GEMM function was not called.")


class _MxFp8WeightOperands(NamedTuple):
    """MXFP8 operands of a weight [num_groups, out_features, in_features]: rowwise and, when
    prepared for the backward, columnwise."""

    rowwise: MXFP8TensorStorage
    columnwise: Optional[MXFP8TensorStorage] = None


def _gemm_interface_reason(mxfp8: bool = False) -> Optional[str]:
    """Why the EP grouped GEMM kernel tree does not match Transformer Engine, or ``None``."""
    try:
        from ....common.CuTeDSL.ep_gemm._loader import (  # pylint: disable=import-outside-toplevel
            gemm_interface_reason,
        )
    except ImportError as err:
        return f"the CuTeDSL EP grouped GEMMs cannot be imported: {err}"
    # PyTorch passes int64 expert counts and offsets.
    return gemm_interface_reason(mxfp8, int64_offsets=True)


def _dglu_skips_column_outputs() -> bool:
    """Whether the cuDNN FE MXFP8 dGLU can leave out the columnwise grad_gemm_out."""
    from ....common.CuTeDSL.ep_gemm._loader import (  # pylint: disable=import-outside-toplevel
        dglu_skips_column_outputs,
    )

    return dglu_skips_column_outputs()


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


def _rowwise_only(tensor: MXFP8TensorStorage) -> MXFP8TensorStorage:
    """The rowwise part of an MXFP8 storage."""
    return MXFP8TensorStorage(
        tensor._rowwise_data, tensor._rowwise_scale_inv, None, None, tensor._fp8_dtype, None,
        tensor._with_gemm_swizzled_scales, fake_dtype=torch.bfloat16,
    )  # fmt: skip


def _with_columnwise_data(recv_tokens, first_dims, expert_token_offsets, operands):
    """Expert slabs of received MXFP8 rows with compact scales, given the columnwise data and
    GEMM-swizzled scales of the weight gradient."""
    rows, hidden = recv_tokens._rowwise_data.shape
    grouped = GroupedTensorStorage(
        shape=(rows, hidden), dtype=torch.bfloat16, num_tensors=first_dims.numel(),
        quantizer=operands.transport, data=recv_tokens._rowwise_data.view(-1),
        scale_inv=recv_tokens._rowwise_scale_inv.view(-1), first_dims=first_dims,
        tensor_offsets=expert_token_offsets.long() * hidden,
    )  # fmt: skip
    tex.group_requantize_inplace(
        grouped, operands.gemm_both, first_dims.numel(), first_dims, DType.kBFloat16,
        tensor_offsets=grouped.tensor_offsets,
    )  # fmt: skip
    return grouped


def _mxfp8_weight_operands(
    fc_op: GroupedLinear, num_groups: int, columnwise: bool
) -> _MxFp8WeightOperands:
    """GEMM operands of the weight quantized to MXFP8, with the columnwise ones when asked; data
    is flat; the bindings shape it as [num_groups, out_features, in_features].
    BF16 weights are quantized with GEMM-swizzled scales; the scales of MXFP8 weight parameters
    are swizzled into a copy. Each direction is swizzled along its own scaling axis."""
    weight = fc_op.weight
    if weight.quantizer is not None:
        # Only add usages, never drop: later weight updates keep what this op needs.
        weight.quantizer.set_usage(rowwise=True, columnwise=True if columnwise else None)
        if columnwise and weight.columnwise_data is None:
            raise RuntimeError("FusedMoE needs columnwise data in the MXFP8 weight parameters.")
        weight = weight.copy()
        tex.grouped_swizzle_for_gemm(weight, rowwise=True, columnwise=columnwise)
    else:
        quantizer = fc_op.get_quantizer("forward", 1).copy()
        quantizer.set_usage(rowwise=True, columnwise=columnwise)
        quantizer.optimize_for_gemm = True
        weight = tex.group_quantize(
            weight.rowwise_data.view(weight.logical_shape), quantizer, num_groups, None
        )
    uint8 = torch.uint8
    return _MxFp8WeightOperands(
        _make_mxfp8_storage(weight.rowwise_data.view(uint8), weight.scale_inv, swizzled=True),
        (
            _make_mxfp8_storage(
                columnwise=(
                    weight.columnwise_data.view(uint8),
                    weight.columnwise_scale_inv,
                ),
                swizzled=True,
            )
            if columnwise
            else None
        ),
    )


def _bf16_weight(fc_op: GroupedLinear, num_groups: int) -> torch.Tensor:
    """Expert-major BF16 weight of a packed GroupedLinear weight, cast when its data has another
    dtype, as after ``Module.to(torch.bfloat16)`` on FP32 weights."""
    return _bf16_packed_weight(fc_op, num_groups).to(torch.bfloat16)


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
    params_dtype: torch.dtype,
    activation: str = "swiglu",
    glu_interleave_size: Optional[int] = None,
    bias: bool = False,
    single_grouped_weight: bool = False,
    recipe: Optional[Recipe] = None,
    primary_weights_in_fp8: bool = False,
) -> Optional[str]:
    """Why a ``Sequential`` of ``MoeDispatch``, ``GroupedLinear``, ``ScaledSwiGLU``,
    ``GroupedLinear`` and ``MoeCombine`` built with these settings does not run as one
    ``FusedMoE``, or ``None`` when it does. The reason names an unsupported setting or the
    grouped GEMM backend failing to load on this device. It only queries the device and the
    static settings; those that can change between calls are checked when the op runs.

    Parameters
    ----------
    config : EpConfig
        EP configuration shared by the dispatch and the combine.
    ffn_hidden_size : int
        Output features of the activation, input features of the second GroupedLinear.
    params_dtype : torch.dtype
        Dtype of the GroupedLinear weights.
    activation : str, default = "swiglu"
        Activation between the GroupedLinear ops.
    glu_interleave_size : int, optional
        ``glu_interleave_size`` of the ``ScaledSwiGLU``; must be 32.
    bias : bool, default = ``False``
        Whether the GroupedLinear ops have biases.
    single_grouped_weight : bool, default = ``False``
        ``single_grouped_weight`` of the GroupedLinear ops.
    recipe : Recipe, optional
        Quantization recipe the ops run under, ``None`` for BF16. Under ``MXFP8BlockScaling`` the
        EP transport is MXFP8; ``config``'s transport recipes must be MXFP8BlockScaling or unset.
    primary_weights_in_fp8 : bool, default = ``False``
        Whether the GroupedLinear weights are quantized parameters (``quantized_model_init``).
        They must be MXFP8 and need the ``MXFP8BlockScaling`` recipe.
    """
    if not FusedMoE.is_supported():
        reason = (
            "needs SM 10.0, 10.3 or 10.7, NVTE_ENABLE_CUTEDSL_BACKEND=1, NVTE_MOE_OVERLAP=1 and"
            " the BF16 cuDNN grouped GEMM kernels"
        )
        mismatch = _gemm_interface_reason() if _moe_overlap_available() else None
        return f"{reason}: {mismatch}" if mismatch else reason
    if config.payload_dtype is not torch.bfloat16:
        return "needs a BF16 payload"
    # TODO(phuonguyen): the cuDNN FE grouped GEMMs have no tail-tile kernels, so every expert must
    # pad to a full 256-row tile. Accept 64/128 alignment again once tail-tiles land.
    if config.alignment != _TILE:
        return f"the EP alignment must be {_TILE}"
    if config.zero_copy:
        return "zero-copy EP is not supported"
    if recipe is not None:
        if not isinstance(recipe, MXFP8BlockScaling):
            return "quantized GEMMs other than MXFP8BlockScaling are not supported"
        if not GroupedMLP_CuTeGEMMGLU.is_supported():
            return "MXFP8 needs the MXFP8 cuDNN grouped GEMM kernels"
        mismatch = _gemm_interface_reason(mxfp8=True)
        if mismatch:
            return mismatch
        if recipe.fp8_format != Format.E4M3 or recipe.backward_override is not None:
            return "MXFP8 needs fp8_format E4M3 and no backward_override"
        # MXFP8 FusedMoE quantizes the EP transport itself, so the transport recipes need not be
        # set; if set they must be MXFP8, not a different recipe.
        if any(
            r is not None and not isinstance(r, MXFP8BlockScaling)
            for r in (config.dispatch_fwd_quant_recipe, config.combine_bwd_quant_recipe)
        ):
            return (
                "MXFP8 FusedMoE uses MXFP8 EP transport; dispatch_fwd_quant_recipe and"
                " combine_bwd_quant_recipe must be MXFP8BlockScaling or unset"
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
    if glu_interleave_size != _GLU_BLOCK:
        return f"needs glu_interleave_size {_GLU_BLOCK}"
    if not single_grouped_weight:
        return "needs single_grouped_weight=True"
    if bias:
        return "biases are not supported"
    if params_dtype != torch.bfloat16:
        return "needs BF16 weights"
    if primary_weights_in_fp8 and recipe is None:
        return "quantized weight parameters need the MXFP8BlockScaling recipe"
    return None


@functools.lru_cache(maxsize=None)
def _mxfp8_wgrad_unsupported_reason(
    out_features: int, in_features: int, num_local_experts: int, accumulate: bool
) -> Optional[str]:
    """Why the MXFP8 weight-gradient kernel of one receive tile does not build, or ``None``."""
    from ....common.CuTeDSL.ep_gemm import wgrad_gemm  # pylint: disable=import-outside-toplevel

    cfg = wgrad_gemm.WgradConfig(
        _TILE, out_features, in_features, num_local_experts, 1,
        accumulate=accumulate, scaling_mode=wgrad_gemm.MXFP8_1D_SCALING,
    )  # fmt: skip
    try:
        wgrad_gemm.build_kernel(cfg)
    except ValueError as err:
        return str(err)
    return None


def _unsupported_reason(dispatch, fc1, activation, fc2, combine, recipe=None) -> Optional[str]:
    """Why a window cannot use the overlapped ops, or ``None`` when it can."""
    config = dispatch.config
    dtypes = {w.dtype for fc in (fc1, fc2) for w in fc._get_weight_tensors()}
    reason = _moe_overlap_unsupported_reason(
        config,
        fc2.in_features,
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
    if any(is_distributed_weight(fc.weight) for fc in (fc1, fc2)):
        return "distributed (sharded) weights are not supported"
    try:
        # The GLU layout is checked above.
        validate_grouped_mlp_dims(fc1, ScaledSwiGLU(glu_interleave_size=_GLU_BLOCK), fc2)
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


def fuse_moe_overlap_ops(
    ops: list[FusibleOperation],
    *,
    recipe=None,
    **unused,  # pylint: disable=unused-argument
) -> list[FusibleOperation]:
    """Fuse dispatch, grouped MLP and combine. A window that cannot be fused raises when the
    overlap is enabled and keeps the unfused ops otherwise."""
    out = []
    idx = 0
    while idx < len(ops):
        window = ops[idx : idx + 5]
        if len(window) == len(_WINDOW) and all(map(isinstance, window, _WINDOW)):
            reason = _unsupported_reason(*window, recipe=recipe)
            if reason is None:
                out.append(FusedMoE(
                    dispatch=window[0], fc1=window[1], activation=window[2],
                    fc2=window[3], combine=window[4], recipe=recipe, _validated=True,
                ))  # fmt: skip
                idx += 5
                continue
            # Without the overlap enabled the unfused ops are the expected ones.
            if _moe_overlap_available():
                raise RuntimeError(f"FusedMoE is not supported: {reason}.")
        out.append(ops[idx])
        idx += 1
    return out


register_forward_backward_fusion(fuse_moe_overlap_ops, prepend=True)
