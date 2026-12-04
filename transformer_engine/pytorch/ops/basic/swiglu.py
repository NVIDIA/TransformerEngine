# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Fusible operation for SwiGLU and variants."""

from __future__ import annotations
from collections.abc import Iterable, Sequence
import math
from dataclasses import dataclass
from typing import Any, Optional

import torch

import transformer_engine_torch as tex
from ...cpu_offload import is_cpu_offload_enabled, mark_activation_offload
from ...tensor import Quantizer
from ...utils import clear_tensor_data
from ..op import BasicOperation, OperationContext
from .._common import maybe_autocast_dtype, maybe_dequantize
from .activation import _ActivationOperation, ActivationFwdArgs, ActivationBwdArgs

__all__ = [
    "SwiGLU",
    "SiTUGLU",
    "ClampedSwiGLU",
    "ScaledSwiGLU",
    "ScaledSiTUGLU",
    "ScaledClampedQGeGLU",
]


@dataclass(slots=True)
class SwiGLUFwdArgs(ActivationFwdArgs):
    """Activation configuration with the GLU input layout."""

    glu_interleave_size: Optional[int] = None


@dataclass(slots=True)
class SwiGLUBwdArgs(ActivationBwdArgs):
    """Activation gradient with the GLU input layout."""

    glu_interleave_size: Optional[int] = None


@dataclass(slots=True)
class SiTUGLUFwdArgs(SwiGLUFwdArgs):
    """SwiGLU inputs with gate and up-branch soft caps."""

    beta1: float = 4.0
    beta2: float = 25.0


@dataclass(slots=True)
class SiTUGLUBwdArgs(SwiGLUBwdArgs):
    """SwiGLU gradients with gate and up-branch soft caps."""

    beta1: float = 4.0
    beta2: float = 25.0


@dataclass(slots=True)
class ClampedSwiGLUFwdArgs(SwiGLUFwdArgs):
    """SwiGLU inputs with clipping and gate parameters."""

    limit: float = 7.0
    alpha: float = 1.702
    glu_linear_offset: float = 1.0


@dataclass(slots=True)
class ClampedSwiGLUBwdArgs(SwiGLUBwdArgs):
    """SwiGLU gradients with clipping and gate parameters."""

    limit: float = 7.0
    alpha: float = 1.702
    glu_linear_offset: float = 1.0


def _interleave_glu(tensor: torch.Tensor, size: int, *, reverse: bool = False) -> torch.Tensor:
    shape = tensor.shape
    blocks = shape[-1] // (2 * size)
    middle = (blocks, 2) if reverse else (2, blocks)
    return tensor.reshape(-1, *middle, size).transpose(1, 2).contiguous().view(shape)


class SwiGLU(_ActivationOperation):
    r"""Swish gated linear unit

    The input tensor is split into chunks :math:``a`` and :math:``b``
    along the last dimension and the following is computed:

    .. math::

       \text{SwiGLU}(a,b) = \text{SiLU}(a) * b

    where

    .. math::

       \text{SiLU}(x) = x \sigma(x) = \frac{x}{1+\exp(-x)}

    .. warning::

       Transformer Engine's gated activations and PyTorch's GLU
       activation follow opposite conventions for :math:``a`` and
       :math:``b``. Transformer Engine applies the gating function to
       the first half of the input tensor, while PyTorch applies it to
       the second half.

    The Sigmoid Linear Unit (SiLU) gating function is also known as
    the swish function. See
    `GLU Variants Improve Transformer <https://arxiv.org/abs/2002.05202>`__.

    Parameters
    ----------
    cache_quantized_input : bool, default = False
        Quantize input tensor when caching for use in the backward
        pass. This will typically reduce memory usage but require
        extra compute and increase numerical error. This feature is
        highly experimental.
    glu_interleave_size : int, optional
        When set, the GLU activations will use a block interleaved
        format. Instead of interpreting the input tensor as a
        concatenation of gates and linear units (e.g.
        :math:``[a_1, a_2, a_3, a_4, b_1, b_2, b_3, b_4]``
        in the above notation), it will be interpreted
        as alternating blocks of gates and linear units (e.g.
        :math:``[a_1, a_2, b_1, b_2, a_3, a_4, b_3, b_4]``
        when the interleave size is 2). This data format is highly
        experiental and is primarily intended to support some advanced
        fused kernels.

    """

    def __init__(
        self,
        *,
        cache_quantized_input: bool = False,
        glu_interleave_size: Optional[int] = None,
    ):
        super().__init__()
        self.cache_quantized_input: bool = cache_quantized_input
        self.glu_interleave_size: Optional[int] = glu_interleave_size

    fwd_args_type = SwiGLUFwdArgs
    bwd_args_type = SwiGLUBwdArgs
    _output_halves_last_dim = True

    @staticmethod
    def _activation_forward_impl(input_, quantizer, **_kwargs) -> torch.Tensor:
        return tex.swiglu(input_, quantizer)

    @staticmethod
    def _activation_backward_impl(grad_output, input_, quantizer, **_kwargs) -> torch.Tensor:
        return tex.dswiglu(grad_output, input_, quantizer)

    def pack_forward_args(self, *args, **kwargs) -> SwiGLUFwdArgs:
        args = super().pack_forward_args(*args, **kwargs)
        args.glu_interleave_size = self.glu_interleave_size
        return args

    @classmethod
    def forward_compute(
        cls, args: SwiGLUFwdArgs, *, in_custom_op: bool = False
    ):  # pylint: disable=unused-argument
        x = maybe_dequantize(args.input_, args.dtype).contiguous()
        swiglu_in = x
        if args.glu_interleave_size is not None:
            swiglu_in = _interleave_glu(x, args.glu_interleave_size, reverse=True)
        out = cls._activation_forward_impl(swiglu_in, args.output_quantizer, args=args)
        if args.input_quantizer is not None:
            x = args.input_quantizer(x)
        return out, [()], (x,) if args.requires_grad and x is not args.input_ else ()

    def pack_backward_args(self, *args, **kwargs) -> SwiGLUBwdArgs:
        args = super().pack_backward_args(*args, **kwargs)
        args.glu_interleave_size = self.glu_interleave_size
        return args

    @classmethod
    def backward_compute(cls, args: SwiGLUBwdArgs, *, in_custom_op: bool = False):
        x = maybe_dequantize(args.input_, args.dtype).contiguous()
        dy = maybe_dequantize(args.grad_output, args.dtype).contiguous()
        quantizer = args.grad_input_quantizer
        if args.glu_interleave_size is not None:
            x = _interleave_glu(x, args.glu_interleave_size, reverse=True)
            quantizer = None
        dx = cls._activation_backward_impl(dy, x, quantizer, args=args)
        if args.glu_interleave_size is not None:
            dx = _interleave_glu(dx, args.glu_interleave_size)
        if not in_custom_op:
            clear_tensor_data(args.input_)
        return dx, [()], [()]

    @classmethod
    def backward_compute_fake(cls, args: SwiGLUBwdArgs):
        dx, params, extras = super().backward_compute_fake(args)
        if args.glu_interleave_size is not None:
            dx.quantizer = None
        return dx, params, extras


class SiTUGLU(SwiGLU):
    r"""Soft-capped SiLU gated linear unit used by Kimi K3.

    See the `Kimi K3 technical report
    <https://github.com/MoonshotAI/Kimi-K3/blob/main/k3_tech_report.pdf>`__.

    The input is split into gate and up-projection halves and computes

    .. math::

       \beta_1 \tanh(a / \beta_1) \sigma(a)
       \; \beta_2 \tanh(b / \beta_2).

    Parameters
    ----------
    beta1 : float, default = 4.0
        Positive gate soft-cap parameter.
    beta2 : float, default = 25.0
        Positive up-branch soft-cap parameter.
    cache_quantized_input : bool, default = False
        Quantize the saved input for backward, as in :class:`SwiGLU`.
    glu_interleave_size : int, optional
        Block-interleaved GLU layout, as in :class:`SwiGLU`.
    """

    fwd_args_type = SiTUGLUFwdArgs
    bwd_args_type = SiTUGLUBwdArgs

    def __init__(
        self,
        *,
        beta1: float = 4.0,
        beta2: float = 25.0,
        cache_quantized_input: bool = False,
        glu_interleave_size: Optional[int] = None,
    ) -> None:
        super().__init__(
            cache_quantized_input=cache_quantized_input,
            glu_interleave_size=glu_interleave_size,
        )
        self.beta1 = float(beta1)
        self.beta2 = float(beta2)
        if not math.isfinite(self.beta1) or self.beta1 <= 0.0:
            raise ValueError(f"beta1 must be finite and positive, got {self.beta1}")
        if not math.isfinite(self.beta2) or self.beta2 <= 0.0:
            raise ValueError(f"beta2 must be finite and positive, got {self.beta2}")

    @staticmethod
    def _activation_forward_impl(
        input_: torch.Tensor,
        quantizer: Optional[Quantizer],
        *,
        args: SiTUGLUFwdArgs,
    ) -> torch.Tensor:
        return tex.situglu(input_, quantizer, args.beta1, args.beta2)

    @staticmethod
    def _activation_backward_impl(
        grad_output: torch.Tensor,
        input_: torch.Tensor,
        quantizer: Optional[Quantizer],
        *,
        args: SiTUGLUBwdArgs,
    ) -> torch.Tensor:
        return tex.dsituglu(grad_output, input_, quantizer, args.beta1, args.beta2)

    def pack_forward_args(self, *args, **kwargs) -> SiTUGLUFwdArgs:
        args = super().pack_forward_args(*args, **kwargs)
        args.beta1 = self.beta1
        args.beta2 = self.beta2
        return args

    def pack_backward_args(self, *args, **kwargs) -> SiTUGLUBwdArgs:
        args = super().pack_backward_args(*args, **kwargs)
        args.beta1 = self.beta1
        args.beta2 = self.beta2
        return args


class ClampedSwiGLU(SwiGLU):
    r"""GPT-OSS
    Implementation based on `GPT-OSS <https://github.com/openai/gpt-oss/blob/a0a84273e9e0c14a233cb9befdfd159c2bcfa6cd/gpt_oss/torch/model.py#L250>`__.

    This activation has two differences compared to the original SwiGLU
       1. Both gate and pre-activations are clipped based on parameter limit.
       2. Activation uses sigmoid(alpha * x) instead of sigmoid(x) used in Swish activation.

    .. warning::

       The input tensor is chunked along the last dimension to get
       gates/pre-activations which is different from GPT OSS
       implementation where the gates/pre-activations are assumed to
       be interleaved in the input tensor.

    Parameters
    ----------
    limit : float
        The clamp limit.
    alpha : float
        The scaling factor for the sigmoid function used in the activation.
    glu_linear_offset : float
        Offset added to the linear (gate) component after clamping.
        Set to ``0.0`` to disable the offset.
    cache_quantized_input : bool, default = ``False``
        Quantize input tensor when caching for use in the backward pass.
    glu_interleave_size : int, optional
        When set, the GLU activations will use an experimental block
        interleaved format. See the corresponding option in the SwiGLU
        operation for more details.

    """

    fwd_args_type = ClampedSwiGLUFwdArgs
    bwd_args_type = ClampedSwiGLUBwdArgs

    def __init__(
        self,
        *,
        limit: float = 7.0,
        alpha: float = 1.702,
        glu_linear_offset: float = 1.0,
        cache_quantized_input: bool = False,
        glu_interleave_size: Optional[int] = None,
    ):
        super().__init__(
            cache_quantized_input=cache_quantized_input,
            glu_interleave_size=glu_interleave_size,
        )
        self.limit: float = limit
        self.alpha: float = alpha
        self.glu_linear_offset: float = glu_linear_offset

    @staticmethod
    def _activation_forward_impl(
        input_: torch.Tensor,
        quantizer: Optional[Quantizer],
        *,
        args: ClampedSwiGLUFwdArgs,
    ) -> torch.Tensor:
        return tex.clamped_swiglu(input_, quantizer, args.limit, args.alpha, args.glu_linear_offset)

    @staticmethod
    def _activation_backward_impl(
        grad_output: torch.Tensor,
        input_: torch.Tensor,
        quantizer: Optional[Quantizer],
        *,
        args: ClampedSwiGLUBwdArgs,
    ) -> torch.Tensor:
        return tex.clamped_dswiglu(
            grad_output, input_, quantizer, args.limit, args.alpha, args.glu_linear_offset
        )

    def pack_forward_args(self, *args, **kwargs) -> ClampedSwiGLUFwdArgs:
        args = super().pack_forward_args(*args, **kwargs)
        args.limit = self.limit
        args.alpha = self.alpha
        args.glu_linear_offset = self.glu_linear_offset
        return args

    def pack_backward_args(self, *args, **kwargs) -> ClampedSwiGLUBwdArgs:
        args = super().pack_backward_args(*args, **kwargs)
        args.limit = self.limit
        args.alpha = self.alpha
        args.glu_linear_offset = self.glu_linear_offset
        return args


class _ScaledGLU(BasicOperation):
    """SwiGLU-family activation with per-row scales (fused grouped MLP middle op)."""

    num_extra_inputs: int = 1

    def __init__(
        self,
        glu_interleave_size: Optional[int] = None,
        *,
        activation_recompute_in_mlp: bool = False,
    ) -> None:
        super().__init__()
        self.glu_interleave_size: Optional[int] = glu_interleave_size
        if activation_recompute_in_mlp:
            raise ValueError(
                f"{self.__class__.__name__} does not support activation recomputation "
                "in the fused grouped MLP"
            )
        self.activation_recompute_in_mlp: bool = activation_recompute_in_mlp

    def _scaled_glu_forward(
        self,
        input_: torch.Tensor,
        scales: torch.Tensor,
    ) -> torch.Tensor:
        raise NotImplementedError

    def _scaled_glu_backward(
        self,
        grad_output: torch.Tensor,
        input_: torch.Tensor,
        scales: torch.Tensor,
        *,
        compute_scale_grad: bool,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        raise NotImplementedError

    def supports_group_splits(self) -> bool:
        """Whether ``fuser_forward`` can take the row groups of its input.

        With them, the rows past the last group (e.g. the unused capacity of an
        expert-parallel receive buffer) are neither computed in the forward nor in the
        backward, and their output and gradient values are undefined.

        """
        return False

    def _group_scaled_glu_forward(
        self,
        input_: torch.Tensor,
        scales: torch.Tensor,
        num_groups: int,
        split_sizes: torch.Tensor,
        output_offsets: torch.Tensor,
    ) -> torch.Tensor:
        raise NotImplementedError

    def _group_scaled_glu_backward(
        self,
        grad_output: torch.Tensor,
        input_: torch.Tensor,
        scales: torch.Tensor,
        num_groups: int,
        split_sizes: torch.Tensor,
        grad_input_offsets: torch.Tensor,
        *,
        compute_scale_grad: bool,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        raise NotImplementedError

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
        group_splits: Optional[tuple[int, torch.Tensor]] = None,
    ) -> tuple[torch.Tensor, Sequence[Sequence[torch.Tensor]]]:
        """Forward pass

        ``group_splits`` is ``(num_groups, split_sizes)``, the row groups of a 2D input
        (see ``supports_group_splits``). ``split_sizes`` is an integer tensor; on the
        input's device, the groups are read without a host sync.

        """
        if self.activation_recompute_in_mlp:
            raise RuntimeError(
                f"{self.__class__.__name__}(activation_recompute_in_mlp=True) requires the "
                "fused grouped MLP path."
            )

        extra_input = basic_op_extra_inputs[0][0]
        # Determine compute dtype
        dtype = maybe_autocast_dtype(default_dtype=input_.dtype)
        extra_input_dtype = maybe_autocast_dtype(default_dtype=extra_input.dtype)

        # Prepare the activation input in the compute dtype.
        input_ = maybe_dequantize(input_, dtype)
        scales = maybe_dequantize(extra_input, extra_input_dtype)
        num_groups, split_sizes, grad_input_offsets = None, None, None
        if group_splits is not None and input_.dim() == 2 and input_.is_contiguous():
            num_groups, split_sizes = group_splits
            hidden = input_.size(-1) // 2
            split_sizes, (output_offsets, grad_input_offsets) = tex.splits_to_offsets_multi(
                split_sizes,
                input_.device,
                strides=[hidden, 2 * hidden],
                include_leading_zero=[True, True],
                dtypes=[torch.int64, torch.int64],
                bulk_allocate=True,
                split_alignment=1,
            )
            scales = scales.reshape(-1).contiguous()
            out = self._group_scaled_glu_forward(
                input_, scales, num_groups, split_sizes, output_offsets
            )
        else:
            out = self._scaled_glu_forward(input_, scales)

        # Save state for backward pass
        ctx = basic_op_ctxs[0]
        if ctx.requires_grad:
            if is_cpu_offload_enabled():
                mark_activation_offload(input_)
            ctx.input_requires_grad = True
            ctx.extra_input_dtype = extra_input_dtype
            ctx.extra_input_requires_grad = extra_input.requires_grad
            ctx.extra_input_shape = extra_input.shape
            ctx.dtype = dtype
            ctx.num_groups = num_groups
            ctx.save_for_backward(
                input_,
                scales if ctx.input_requires_grad or ctx.extra_input_requires_grad else None,
                split_sizes,
                grad_input_offsets,
            )

        return out, [()]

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
        if self.activation_recompute_in_mlp:
            raise RuntimeError(
                f"{self.__class__.__name__}(activation_recompute_in_mlp=True) requires the "
                "fused grouped MLP path."
            )

        ctx = basic_op_ctxs[0]
        input_, scales, split_sizes, grad_input_offsets = ctx.saved_tensors
        input_ = maybe_dequantize(input_, ctx.dtype)
        if scales is not None:
            scales = maybe_dequantize(scales, ctx.extra_input_dtype)
        grad_output = maybe_dequantize(grad_output, ctx.dtype)

        if split_sizes is not None:
            grad_input, grad_extra_input = self._group_scaled_glu_backward(
                grad_output.contiguous(),
                input_,
                scales,
                ctx.num_groups,
                split_sizes,
                grad_input_offsets,
                compute_scale_grad=ctx.extra_input_requires_grad,
            )
            if grad_extra_input is not None:
                grad_extra_input = grad_extra_input.view(ctx.extra_input_shape)
        else:
            grad_input, grad_extra_input = self._scaled_glu_backward(
                grad_output,
                input_,
                scales,
                compute_scale_grad=ctx.extra_input_requires_grad,
            )
        if not ctx.input_requires_grad:
            grad_input = None

        # Clear input tensor if possible
        clear_tensor_data(ctx.saved_tensors[0])  # input_

        return grad_input, [()], [(grad_extra_input,)]


class ScaledSwiGLU(_ScaledGLU):
    r"""SwiGLU with post-scaling (matches cuDNN grouped GEMM ``act_func="swiglu"``).

    If the GLU output has shape ``(d_1, ..., d_n)``, it is multiplied
    with an extra input tensor of shape ``(d_1, ..., d_{n-1})``.

    Parameters
    ----------
    glu_interleave_size : int, optional
        When set, the GLU activations will use an experimental block
        interleaved format. See the corresponding option in the SwiGLU
        operation for more details.
    activation_recompute_in_mlp : bool, default = ``False``
        Must be ``False``. Fused grouped-MLP activation recomputation is not
        implemented for SwiGLU.

    Directly after a ``GroupedLinear``, without GLU interleaving, the operation
    computes only the rows of the GroupedLinear's groups. Rows past the last group
    (which the GroupedLinear does not write either) have undefined outputs and
    gradients, including the gradient of the extra input.

    """

    def _scaled_glu_forward(
        self,
        input_: torch.Tensor,
        scales: torch.Tensor,
    ) -> torch.Tensor:
        return tex.scaled_swiglu(
            input_,
            scales,
            None,
            int(self.glu_interleave_size or 0),
        )

    def _scaled_glu_backward(
        self,
        grad_output: torch.Tensor,
        input_: torch.Tensor,
        scales: torch.Tensor,
        *,
        compute_scale_grad: bool,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        return tex.scaled_dswiglu(
            grad_output,
            input_,
            scales,
            None,
            int(self.glu_interleave_size or 0),
            compute_scale_grad,
        )

    def supports_group_splits(self) -> bool:
        return not self.glu_interleave_size

    def _group_scaled_glu_forward(
        self,
        input_: torch.Tensor,
        scales: torch.Tensor,
        num_groups: int,
        split_sizes: torch.Tensor,
        output_offsets: torch.Tensor,
    ) -> torch.Tensor:
        return tex.group_scaled_swiglu(
            input_,
            scales,
            None,
            num_groups,
            first_dims=split_sizes,
            tensor_offsets=output_offsets,
        )

    def _group_scaled_glu_backward(
        self,
        grad_output: torch.Tensor,
        input_: torch.Tensor,
        scales: torch.Tensor,
        num_groups: int,
        split_sizes: torch.Tensor,
        grad_input_offsets: torch.Tensor,
        *,
        compute_scale_grad: bool,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        return tex.group_scaled_dswiglu(
            grad_output,
            input_,
            scales,
            num_groups,
            first_dims=split_sizes,
            tensor_offsets=grad_input_offsets,
            compute_prob_grad=compute_scale_grad,
        )


class ScaledSiTUGLU(_ScaledGLU):
    r"""SiTU-GLU with a row-wise post-activation scale.

    This is the native fallback and the pattern marker for cuDNN-frontend's
    block-scaled grouped-MLP SiTU-GLU fusion.

    Parameters
    ----------
    beta1 : float, default = 4.0
        Positive gate soft-cap parameter.
    beta2 : float, default = 25.0
        Positive up-branch soft-cap parameter.
    glu_interleave_size : int, optional
        Block-interleaved GLU layout, as in :class:`ScaledSwiGLU`.
    activation_recompute_in_mlp : bool, default = ``False``
        Must be ``False``. Fused grouped-MLP activation recomputation is not
        implemented for SiTU-GLU.
    """

    def __init__(
        self,
        glu_interleave_size: Optional[int] = None,
        *,
        activation_recompute_in_mlp: bool = False,
        beta1: float = 4.0,
        beta2: float = 25.0,
    ) -> None:
        super().__init__(
            glu_interleave_size,
            activation_recompute_in_mlp=activation_recompute_in_mlp,
        )
        self.beta1 = float(beta1)
        self.beta2 = float(beta2)
        if not math.isfinite(self.beta1) or self.beta1 <= 0.0:
            raise ValueError(f"beta1 must be finite and positive, got {self.beta1}")
        if not math.isfinite(self.beta2) or self.beta2 <= 0.0:
            raise ValueError(f"beta2 must be finite and positive, got {self.beta2}")

    def _scaled_glu_forward(
        self,
        input_: torch.Tensor,
        scales: torch.Tensor,
    ) -> torch.Tensor:
        return tex.scaled_situglu(
            input_,
            scales,
            None,
            self.beta1,
            self.beta2,
            int(self.glu_interleave_size or 0),
        )

    def _scaled_glu_backward(
        self,
        grad_output: torch.Tensor,
        input_: torch.Tensor,
        scales: torch.Tensor,
        *,
        compute_scale_grad: bool,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        return tex.scaled_dsituglu(
            grad_output,
            input_,
            scales,
            None,
            self.beta1,
            self.beta2,
            int(self.glu_interleave_size or 0),
            compute_scale_grad,
        )


class ScaledClampedQGeGLU(_ScaledGLU):
    r"""Clamped QGeGLU with post-scaling
    (matches cuDNN grouped GEMM ``act_func="geglu"``).

    Same layout and scaling contract as :class:`ScaledSwiGLU`, but the GLU
    uses :class:`ClampedSwiGLU` numerics (default ``limit`` / ``alpha`` match
    cuDNN).

    Parameters
    ----------
    glu_interleave_size : int, optional
        When set, the GLU activations will use an experimental block
        interleaved format. See :class:`ClampedSwiGLU`.
    activation_recompute_in_mlp : bool, default = ``False``
        Must be ``False``. Fused grouped-MLP activation recomputation is not
        implemented for clamped QGeGLU.
    limit : float, default ``7.0``
        Clamp limit (see :class:`ClampedSwiGLU`).
    alpha : float, default ``1.702``
        Sigmoid scale (see :class:`ClampedSwiGLU`).
    glu_linear_offset : float, default ``1.0``
        Offset added to the linear component after clamping
        (see :class:`ClampedSwiGLU`).

    """

    def __init__(
        self,
        glu_interleave_size: Optional[int] = None,
        *,
        activation_recompute_in_mlp: bool = False,
        limit: float = 7.0,
        alpha: float = 1.702,
        glu_linear_offset: float = 1.0,
    ) -> None:
        super().__init__(
            glu_interleave_size,
            activation_recompute_in_mlp=activation_recompute_in_mlp,
        )
        self._clamped: ClampedSwiGLU = ClampedSwiGLU(
            limit=limit,
            alpha=alpha,
            glu_linear_offset=glu_linear_offset,
        )

    def _scaled_glu_forward(
        self,
        input_: torch.Tensor,
        scales: torch.Tensor,
    ) -> torch.Tensor:
        clamped = self._clamped
        return tex.scaled_clamped_swiglu(
            input_,
            scales,
            None,
            clamped.limit,
            clamped.alpha,
            clamped.glu_linear_offset,
            int(self.glu_interleave_size or 0),
        )

    def _scaled_glu_backward(
        self,
        grad_output: torch.Tensor,
        input_: torch.Tensor,
        scales: torch.Tensor,
        *,
        compute_scale_grad: bool,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        clamped = self._clamped
        return tex.scaled_clamped_dswiglu(
            grad_output,
            input_,
            scales,
            None,
            clamped.limit,
            clamped.alpha,
            clamped.glu_linear_offset,
            int(self.glu_interleave_size or 0),
            compute_scale_grad,
        )
