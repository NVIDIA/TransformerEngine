# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Fusible operation for swapping the main tensor with an extra input."""

from __future__ import annotations
from collections.abc import Iterable, Sequence
from typing import Any, Optional

import torch

from ...tensor import Quantizer
from ..op import BasicOperation, OperationContext


class SwapMainWithExtra(BasicOperation):
    """Swap the main tensor with an extra input

    This operation takes one extra tensor input and produces one extra
    tensor output. It returns the extra input as its main output and
    the main input as its extra output. In the backward pass, the
    gradients are swapped in the same way.

    It lets a second branch run on the same tensor as the main branch
    inside one operation fuser, for example a shared expert. The branch
    result goes through the swap, and the main ops then see the forked
    tensor. Channel names link the ops, and the channels must be bound
    before the ``Sequential`` is built:

    .. code-block:: python

        fork = MakeExtraOutput()
        fork.set_extra_output_channel(0, "fork_out", output_to_caller=False)
        swap = SwapMainWithExtra()
        swap.set_extra_input_channel(0, "fork_out")
        swap.set_extra_output_channel(0, "branch_out", output_to_caller=False)
        add = AddExtraInput()
        add.set_extra_input_channel(0, "branch_out")
        model = Sequential(fork, *branch_ops, swap, *main_ops, add)

    The output is the main ops applied to the input plus the branch ops
    applied to the input.

    Compare to ``MakeExtraOutput`` and ``AddExtraInput``, which are used
    with this operation.

    """

    # Operation expects buffer for input tensor
    num_extra_inputs: int = 1
    # Operation expects buffer for output tensor
    num_extra_outputs: int = 1

    def op_forward(self, *args, **kwargs) -> None:
        raise RuntimeError(
            f"{self.__class__.__name__} operation has "
            f"{self.num_extra_inputs} extra tensor inputs "
            f"and {self.num_extra_outputs} extra tensor outputs. "
            "It overrides `fuser_forward` instead of `op_forward`."
        )

    def op_backward(self, *args, **kwargs) -> None:
        raise RuntimeError(
            f"{self.__class__.__name__} operation has "
            f"{self.num_extra_inputs} extra tensor inputs "
            f"and {self.num_extra_outputs} extra tensor outputs. "
            "It overrides `fuser_backward` instead of `op_backward`."
        )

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
        return basic_op_extra_inputs[0][0], [(input_,)]

    def fuser_backward(
        self,
        basic_op_ctxs: list[OperationContext],
        grad_output: torch.Tensor,
        *,
        basic_op_grad_extra_outputs: list[tuple[torch.Tensor, ...]],
    ) -> tuple[
        torch.Tensor,
        Iterable[Iterable[Optional[torch.Tensor]]],
        Iterable[Iterable[Optional[torch.Tensor]]],
    ]:
        grad_extra_output = basic_op_grad_extra_outputs[0][0]
        if grad_extra_output is None:
            raise RuntimeError(
                f"{self.__class__.__name__} requires a gradient for its extra output, "
                "which the consumer of that channel did not provide"
            )
        return grad_extra_output, [()], [(grad_output,)]
