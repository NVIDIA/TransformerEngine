# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Fusible operation for bias."""

from __future__ import annotations
from dataclasses import dataclass
from typing import Optional

import torch

import transformer_engine_torch as tex
from transformer_engine.pytorch.device import te_device_type
from ...dynamo import TensorOrQuantized, TensorSpec
from ...dynamo.fake import fake_bgrad
from ...quantization import FP8GlobalStateManager
from .._common import is_quantized_tensor
from ..op import BasicOperation
from ...utils import canonicalize_device, canonicalize_dtype, is_meta_device
from ...tensor import Quantizer


@dataclass(slots=True)
class BiasFwdArgs:
    """Tensor inputs and backward quantizer for the bias forward custom op."""

    input_: TensorOrQuantized
    bias: torch.Tensor
    grad_input_quantizer: Optional[Quantizer]


@dataclass(slots=True)
class BiasBwdArgs:
    """Output gradient and optional quantizer for the bias backward custom op."""

    grad_output: TensorOrQuantized
    grad_input_quantizer: Optional[Quantizer]


class Bias(BasicOperation):
    """Apply additive bias

    This is equivalent to the additive bias in ``torch.nn.Linear``.

    Parameters
    ----------
    size : int
        Inner dimension of input tensor
    device : torch.device, default = default CUDA device
        Tensor device. If ``None`` and PyTorch's default device is meta,
        parameters are created on the meta device.
    dtype : torch.dtype, default = default dtype
        Tensor datatype
    tensor_parallel : bool, default = False
        Whether to distribute input tensor and bias tensors along
        inner dimension
    tensor_parallel_group : torch.distributed.ProcessGroup, default = world group
        Process group for tensor parallelism

    """

    def __init__(
        self,
        size: int,
        *,
        device: Optional[torch.device | str] = None,
        dtype: Optional[torch.dtype] = None,
        tensor_parallel: bool = False,
        tensor_parallel_group: Optional[torch.distributed.ProcessGroup] = None,
    ) -> None:
        super().__init__()

        # Bias size
        self._size = size

        # Bias tensor device
        defer_param_init = False
        device = torch.device("meta") if is_meta_device(device) else canonicalize_device(device)
        if device.type == "meta":
            defer_param_init = True
            device = canonicalize_device(None)
        self.device: torch.device = device

        # Tensor parallel configuration
        tensor_parallel_size = 1
        local_size = size
        if tensor_parallel:
            tensor_parallel_size = torch.distributed.get_world_size(tensor_parallel_group)
            tensor_parallel = tensor_parallel_size > 1
            if size % tensor_parallel_size != 0:
                raise ValueError(
                    "Invalid configuration for tensor parallelism "
                    f"({size=}, {tensor_parallel_size=})"
                )
            local_size //= tensor_parallel_size
        else:
            tensor_parallel_group = None
        self.tensor_parallel: bool = tensor_parallel
        self.tensor_parallel_group: Optional[torch.distributed.ProcessGroup] = tensor_parallel_group
        self.tensor_parallel_size: int = tensor_parallel_size
        self.local_size: int = local_size

        # Initialize parameters if needed
        bias = torch.empty(
            local_size,
            device="meta",
            dtype=canonicalize_dtype(dtype),
        )
        bias = torch.nn.Parameter(bias)
        self.bias: torch.nn.Parameter
        self.register_parameter("bias", bias)
        if not defer_param_init:
            self.reset_parameters()

    def reset_parameters(self) -> None:
        """Initialize parameter buffers and values"""

        # Make sure parameter is initialized
        bias = self.bias
        if bias.device.type != te_device_type():
            bias = torch.empty_like(bias, device=self.device)
        else:
            bias = bias.to(device=self.device)

        # Initialize values
        torch.nn.init.zeros_(bias)

        # Save updated parameter
        if not isinstance(bias, torch.nn.Parameter):
            bias = torch.nn.Parameter(bias)
        self.bias = bias

    fwd_args_type = BiasFwdArgs
    bwd_args_type = BiasBwdArgs

    def pack_forward_args(
        self,
        basic_op_ctxs,
        input_,
        *,
        prev_op_grad_output_quantizer,
        basic_op_kwargs,
        **_unused,
    ) -> BiasFwdArgs:
        if basic_op_kwargs[0]:
            raise ValueError("Bias forward does not expect keyword arguments")
        if torch.compiler.is_compiling() and (
            (not is_quantized_tensor(input_) and not input_.is_contiguous())
            or not self.bias.is_contiguous()
        ):
            raise RuntimeError(
                "Bias forward requires contiguous inputs and bias under torch.compile"
            )
        quantizer = prev_op_grad_output_quantizer
        if FP8GlobalStateManager.is_fp8_enabled():
            if FP8GlobalStateManager.get_fp8_recipe().backward_override is not None:
                quantizer = None
        return BiasFwdArgs(input_, self.bias, quantizer)

    @classmethod
    def forward_compute(
        cls, args: BiasFwdArgs, *, in_custom_op: bool = False
    ):  # pylint: disable=unused-argument
        return args.input_ + args.bias, [()], ()

    @classmethod
    def forward_compute_fake(cls, args: BiasFwdArgs):
        return (
            TensorSpec(
                shape=args.input_.shape,
                dtype=torch.promote_types(args.input_.dtype, args.bias.dtype),
                device=args.input_.device,
            ),
            [()],
            (),
        )

    def forward_setup_context(self, basic_op_ctxs, args, aux) -> None:
        basic_op_ctxs[0].grad_input_quantizer = args.grad_input_quantizer

    def pack_backward_args(
        self, basic_op_ctxs, grad_output, **unused  # pylint: disable=unused-argument
    ) -> BiasBwdArgs:
        quantizer = basic_op_ctxs[0].grad_input_quantizer if len(grad_output.shape) > 1 else None
        return BiasBwdArgs(grad_output, quantizer)

    @classmethod
    def backward_compute(
        cls, args: BiasBwdArgs, *, in_custom_op: bool = False
    ):  # pylint: disable=unused-argument
        dy = args.grad_output
        if dy.dim() == 1:
            return None, [(dy.clone(),)], [()]
        if args.grad_input_quantizer is None:
            return None, [(dy.sum(tuple(range(dy.dim() - 1))),)], [()]
        db, dx = tex.bgrad_quantize(dy, args.grad_input_quantizer)
        return dx, [(db,)], [()]

    @classmethod
    def backward_compute_fake(cls, args: BiasBwdArgs):
        dy = args.grad_output
        quantizer = args.grad_input_quantizer if len(dy.shape) > 1 else None
        db, dx = fake_bgrad(dy, quantizer)
        if quantizer is None:
            dx = None
        return dx, [(db,)], [()]
