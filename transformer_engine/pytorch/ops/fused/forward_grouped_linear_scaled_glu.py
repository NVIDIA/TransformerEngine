# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Fused operation for forward grouped GEMM + row-scaled GLU activation."""

from __future__ import annotations
from collections.abc import Sequence
from typing import Any, Optional

import torch

from ...tensor import Quantizer
from ..basic import GroupedLinear
from ..basic.swiglu import _ScaledGLU
from ..op import FusedOperation, FusibleOperation, OperationContext


class ForwardGroupedLinearScaledGLU(FusedOperation):
    """Forward grouped GEMM + row-scaled GLU activation

    The activation runs on the rows of the grouped GEMM's groups only. A grouped
    input may be allocated with more rows than its groups hold (e.g. an
    expert-parallel receive buffer sized for the worst case); the rows past the
    last group are not computed, as in the grouped GEMMs and casts.

    """

    def __init__(self, *, linear: GroupedLinear, activation: _ScaledGLU) -> None:
        super().__init__((linear, activation))

    def fuser_forward(
        self,
        basic_op_ctxs: list[OperationContext],
        input_: torch.Tensor,
        *,
        basic_op_extra_inputs: list[tuple[torch.Tensor, ...]],
        prev_op_grad_output_quantizer: Optional[Quantizer],
        next_op_input_quantizer: Optional[Quantizer],
        basic_op_kwargs: list[dict[str, Any]],
    ) -> tuple[torch.Tensor, Sequence[Sequence[torch.Tensor]]]:
        linear, activation = self.basic_ops
        x, _ = linear.fuser_forward(
            basic_op_ctxs[:1],
            input_,
            basic_op_extra_inputs=basic_op_extra_inputs[:1],
            prev_op_grad_output_quantizer=prev_op_grad_output_quantizer,
            next_op_input_quantizer=activation.get_input_quantizer(),
            basic_op_kwargs=basic_op_kwargs[:1],
        )
        split_sizes = basic_op_extra_inputs[0][0]
        y, _ = activation.fuser_forward(
            basic_op_ctxs[1:],
            x,
            basic_op_extra_inputs=basic_op_extra_inputs[1:],
            prev_op_grad_output_quantizer=linear.get_grad_output_quantizer(),
            next_op_input_quantizer=next_op_input_quantizer,
            basic_op_kwargs=basic_op_kwargs[1:],
            group_splits=(linear.num_groups, split_sizes),
        )
        return y, [(), ()]

    @staticmethod
    def fuse_forward_ops(
        ops: list[FusibleOperation],
        **unused,  # pylint: disable=unused-argument
    ) -> list[FusibleOperation]:
        """Apply operation fusion for forward pass.

        Parameters
        ----------
        ops : list of FusibleOperation
            Forward pass operations.

        Returns
        -------
        ops : list of FusibleOperation
            Updated forward pass operations

        """

        # Scan through ops, fusing if possible
        out = []
        window, ops = ops[:2], ops[2:]
        while len(window) == 2:

            # Check if window matches pattern
            matches_pattern = (
                isinstance(window[0], GroupedLinear)
                and isinstance(window[1], _ScaledGLU)
                and window[1].supports_group_splits()
            )

            if matches_pattern:
                # Construct fused op if window matches pattern
                op = ForwardGroupedLinearScaledGLU(linear=window[0], activation=window[1])
                window = [op]
            else:
                # Shift window if window doesn't match pattern
                out.extend(window[:-1])
                window = window[-1:]

            # Adjust window to expected size
            out.extend(window[:-2])
            window = window[-2:]
            while ops and len(window) < 2:
                window.append(ops[0])
                ops = ops[1:]

        # Return list of ops
        out.extend(window)
        return out
