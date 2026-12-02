# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Cross Entropy Loss API"""

import copy
from typing import Optional, Tuple, Union
import warnings

import torch

from transformer_engine.common.recipe import Recipe
import transformer_engine.pytorch.triton.cross_entropy as triton_cross_entropy
from transformer_engine.pytorch.device import te_device_type
from transformer_engine.pytorch.jit import no_torch_dynamo
from transformer_engine.pytorch.quantization import QuantizerRole, RecipeState
from transformer_engine.pytorch.tensor.mxfp8_tensor import MXFP8Quantizer

__all__ = ["parallel_cross_entropy", "get_cross_entropy_grad_quantizer"]


def get_cross_entropy_grad_quantizer(
    recipe: Optional[Recipe],
    *,
    name: str = "",
) -> Optional[MXFP8Quantizer]:
    """Quantizer for the ``grad_quantizer`` of :func:`parallel_cross_entropy`.

    Returns the quantizer that a linear layer (for example an LM head) running under
    ``recipe`` applies to its output gradient, if the cross entropy backward can write the
    gradient in that format directly, and None otherwise. Pass the recipe that the linear
    layer whose output is ``inp`` runs under; it need not be active when this is called.

    Currently a quantizer is returned for MXFP8 gradients (``MXFP8BlockScaling``, or a
    ``CustomRecipe`` whose factory gives an ``MXFP8Quantizer`` for the role below). None is
    returned without a recipe, with ``backward_override`` (the layer's backward then wants a
    high-precision gradient) and for other formats, where quantizing in the loss would not
    save any work.

    The quantizer writes both usages with GEMM-swizzled scales. A row-parallel layer with
    sequence parallelism all-gathers its output gradient with compact scales instead, so it
    dequantizes this gradient with a warning and quantizing in the loss saves no work.

    Parameters
    ----------
    recipe : Recipe, optional
        Quantization recipe of the linear layer that consumes the gradient.
    name : str, default = ""
        Name of that linear layer, passed to ``CustomRecipe`` factories in the
        :class:`QuantizerRole` ``(module_type="linear", tensor_type="grad_output")``.
    """

    if recipe is None or recipe.backward_override is not None:
        return None
    if not (recipe.mxfp8() or recipe.custom()):
        return None
    role = QuantizerRole(module_type="linear", tensor_type="grad_output", name=name)
    (quantizer,) = RecipeState.create(recipe, mode="backward", roles=[role]).make_quantizers()
    if type(quantizer) is not MXFP8Quantizer:  # pylint: disable=unidiomatic-typecheck
        return None
    # Both usages and GEMM-ready scales, as a linear layer quantizes its own output gradient
    quantizer.set_usage(rowwise=True, columnwise=True)
    quantizer.optimize_for_gemm = True
    return quantizer


class CrossEntropyFunction(torch.autograd.Function):
    """
    This class implements a custom autograd function for the Cross Entropy loss. The input
    tensor can be in BF16/FP32, and loss and gradient calculations happen in FP32. The
    returned loss is always in FP32.
    """

    @staticmethod
    def forward(
        ctx,
        inp,
        target,
        label_smoothing=0.0,
        reduce_loss=False,
        dist_process_group=None,
        ignore_idx=-100,
        overwrite_input=False,
        return_argmax=False,
        grad_quantizer=None,
        stable=False,
    ):
        """Compute the loss and save the input and softmax statistics for backward."""

        if grad_quantizer is not None:
            # Backward uses a snapshot, since the caller may reconfigure its quantizer, and
            # returns a QuantizedTensor, since the gradient goes through autograd.
            grad_quantizer = copy.copy(grad_quantizer)
            grad_quantizer.internal = False

        (
            loss,
            saved_input,
            stats,
            target,
            n_non_ignore,
            rank,
            world_size,
            argmax,
        ) = triton_cross_entropy.cross_entropy_forward(
            inp,
            target,
            label_smoothing,
            reduce_loss,
            dist_process_group,
            ignore_idx,
            overwrite_input,
            return_argmax,
            stable,
        )
        tensors_to_save = (saved_input.detach(), stats, target)
        if reduce_loss:
            tensors_to_save += (n_non_ignore,)
        ctx.save_for_backward(*tensors_to_save)
        ctx.stable = stable
        ctx.label_smoothing = label_smoothing
        ctx.reduce_loss = reduce_loss
        ctx.rank = rank
        ctx.world_size = world_size
        ctx.ignore_idx = ignore_idx
        ctx.overwrite_input = overwrite_input
        ctx.grad_quantizer = grad_quantizer
        ctx.did_backward = False
        if return_argmax:
            ctx.mark_non_differentiable(argmax)
            return loss, argmax
        return loss

    @staticmethod
    def backward(ctx, grad_output, *_):
        """Reconstruct the input gradient from the tensors saved during forward."""

        if ctx.did_backward:
            raise RuntimeError(
                "parallel_cross_entropy does not support repeated backward passes "
                "because backward reuses its saved input buffer"
            )
        ctx.did_backward = True
        saved_input, stats, target, *optional_tensors = ctx.saved_tensors
        n_non_ignore = optional_tensors[0] if ctx.reduce_loss else None
        grad_input = triton_cross_entropy.cross_entropy_backward(
            saved_input,
            stats,
            target,
            n_non_ignore,
            grad_output,
            ctx.label_smoothing,
            ctx.reduce_loss,
            ctx.rank,
            ctx.world_size,
            ctx.ignore_idx,
            ctx.grad_quantizer,
            ctx.stable,
        )
        if ctx.overwrite_input:
            torch.autograd.graph.increment_version(saved_input)
        return grad_input, None, None, None, None, None, None, None, None, None


def _validate_inputs(
    inp: torch.Tensor,
    target: torch.Tensor,
    label_smoothing: float,
    overwrite_input: bool,
    grad_quantizer: Optional[MXFP8Quantizer] = None,
) -> None:
    """Validate assumptions made by the cross entropy Triton kernels."""

    if inp.ndim != 3:
        raise ValueError(f"inp must be a 3D tensor, but got shape {tuple(inp.shape)}")
    if any(size == 0 for size in inp.shape):
        raise ValueError(f"inp dimensions must be non-zero, but got shape {tuple(inp.shape)}")
    if inp.dtype not in (torch.bfloat16, torch.float32):
        raise TypeError(f"inp must have BF16 or FP32 dtype, but got {inp.dtype}")
    if inp.device.type != te_device_type():
        raise ValueError(f"inp must be a {te_device_type()} tensor, but got {inp.device}")
    if target.device != inp.device:
        raise ValueError(f"target must be on the same {te_device_type()} device as inp")
    if target.dtype != torch.int64:
        raise TypeError(f"target must have torch.int64 dtype, but got {target.dtype}")
    if target.numel() != inp.shape[0] * inp.shape[1]:
        raise ValueError(
            "Each input row needs one target token ID: "
            f"expected {inp.shape[0] * inp.shape[1]}, got {target.numel()}"
        )
    if not 0.0 <= label_smoothing <= 1.0:
        raise ValueError(f"label_smoothing must be in [0, 1], but got {label_smoothing}")
    if overwrite_input and not inp.is_contiguous():
        raise ValueError("overwrite_input=True requires a contiguous input")
    if grad_quantizer is not None and not isinstance(grad_quantizer, MXFP8Quantizer):
        raise TypeError(
            f"grad_quantizer must be an MXFP8Quantizer, but got {type(grad_quantizer).__name__}"
        )


@no_torch_dynamo()
def _parallel_cross_entropy_overwrite_input(
    inp: torch.Tensor,
    target: torch.Tensor,
    label_smoothing: float,
    reduce_loss: bool,
    dist_process_group: Optional[torch.distributed.ProcessGroup],
    ignore_idx: int,
    return_argmax: bool,
    grad_quantizer: Optional[MXFP8Quantizer],
    stable: bool,
) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
    """Run destructive cross entropy outside Torch Dynamo's compiled graph."""

    return CrossEntropyFunction.apply(
        inp,
        target,
        label_smoothing,
        reduce_loss,
        dist_process_group,
        ignore_idx,
        True,
        return_argmax,
        grad_quantizer,
        stable,
    )


def parallel_cross_entropy(
    inp: torch.Tensor,
    target: torch.Tensor,
    label_smoothing: float = 0.0,
    reduce_loss: bool = False,
    dist_process_group: Optional[torch.distributed.ProcessGroup] = None,
    ignore_idx: int = -100,
    is_cg_capturable: bool = False,
    *,
    overwrite_input: bool = False,
    return_argmax: bool = False,
    grad_quantizer: Optional[MXFP8Quantizer] = None,
    stable: bool = False,
    _input: Optional[torch.Tensor] = None,
) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
    """Cross entropy loss with optional distributed reduction.

    Loss and derivative calculations use FP32 arithmetic for BF16 and FP32
    inputs. The returned loss is FP32. Input gradients use the input dtype unless
    ``grad_quantizer`` is specified.

    By default, ``inp`` is preserved. With ``overwrite_input=True``, ``inp``
    must be contiguous and its storage is overwritten during backward. Callers
    must not read or reuse it after starting backward. Only one backward pass
    is supported for each loss result.

    With ``return_argmax=True``, the forward pass also finds the index of the
    largest logit of each row while it scans the row for the softmax maximum,
    so callers that need the predicted tokens (for example an accuracy metric)
    do not have to read the logits again.

    Parameters
    ----------
    inp : torch.Tensor
        Input logits with shape ``(B, SQ, V)`` or ``(SQ, B, V)``.
    target : torch.Tensor
        Target token IDs with one value for each input row.
    label_smoothing : float, default = 0.0
        Amount of label smoothing.
    reduce_loss : bool, default = False
        Return the mean loss over non-ignored targets when True.
    dist_process_group : torch.distributed.ProcessGroup, default = None
        Tensor-parallel process group, or None for a single device. Every rank
        must provide an equally sized vocabulary shard, and shards must be
        ordered by process-group rank.
    ignore_idx : int, default = -100
        Target value for ignored rows.
    is_cg_capturable : bool, default = False
        Deprecated and unused. The operation is always CUDA graph capturable.
    overwrite_input : bool, default = False
        Allow ``inp`` to be overwritten during backward. The input must be
        contiguous and cannot be reused afterward. This mode is incompatible with
        ``torch.compile`` and will result in a graph break if used in that context.
    return_argmax : bool, default = False
        Also return the index of each row's largest logit in the full vocabulary,
        as ``torch.argmax`` over the unsharded logits returns it: the first index
        if several logits are equal. Rows with an ignored target get one too.
        As with ``torch.argmax``, a NaN logit counts as the maximum: a row with
        NaN logits gets the index of its first NaN (and a NaN loss).
    grad_quantizer : MXFP8Quantizer, default = None
        Return the gradient of ``inp`` quantized with this quantizer, for the MXFP8 linear
        layer that produced ``inp`` (for example an LM head), which then uses it instead of
        quantizing the gradient itself. Get it with :func:`get_cross_entropy_grad_quantizer`
        from that layer's recipe. The quantizer is copied when the loss is computed, and its
        ``internal`` setting is ignored.
        With E4M3 or E5M2 and 1D blocks, a BF16 ``inp``, a row count that is a multiple of
        128 and a vocabulary (per rank, with ``dist_process_group``) that is a multiple of
        128, backward writes the MXFP8 gradient directly, bit-identical to
        quantizing the BF16 gradient with ``grad_quantizer`` (for finite gradients), with
        GEMM-swizzled scales if ``grad_quantizer.optimize_for_gemm`` is set. In all other cases
        the gradient is computed as usual and then quantized.
        This only saves work if ``inp`` is the output of that layer with no operation in
        between and no other use that is differentiated; otherwise autograd dequantizes the
        gradient and the layer quantizes it again. A layer that cannot use the gradient as
        is dequantizes it with a warning: one whose backward is not quantized (for example
        with ``backward_override``), or that quantizes its output gradient in a different
        format, with a usage the gradient lacks, or with compact scales where the gradient
        has GEMM-swizzled ones (a row-parallel layer with sequence parallelism).

    stable : bool, default = False
        Preserve small losses and target gradients for highly confident predictions
        by avoiding rounding the target probability to one (softmax collapse; see
        `arXiv:2610.31642 <https://arxiv.org/abs/2610.31642>`_). Works with label
        smoothing, vocabulary sharding, argmax output, and input-buffer reuse.
        Saves one additional FP32 value per input row for backward. Gradients can
        still underflow if they are too small to represent in the input dtype.

    Returns
    -------
    torch.Tensor or tuple of torch.Tensor
        The computed loss. With ``return_argmax=True``, the tuple ``(loss, argmax)``,
        where ``argmax`` is an int64 tensor with the shape ``inp.shape[:-1]``.
    """

    if _input is not None:
        warnings.warn(
            "The '_input' parameter is deprecated. Please use 'inp' instead.",
            FutureWarning,
        )
        inp = _input

    if is_cg_capturable:
        warnings.warn(
            "The 'is_cg_capturable' parameter is deprecated and has no effect. "
            "The operation is always CUDA graph capturable.",
            FutureWarning,
        )

    _validate_inputs(inp, target, label_smoothing, overwrite_input, grad_quantizer)
    if overwrite_input:
        return _parallel_cross_entropy_overwrite_input(
            inp,
            target,
            label_smoothing,
            reduce_loss,
            dist_process_group,
            ignore_idx,
            return_argmax,
            grad_quantizer,
            stable,
        )
    return CrossEntropyFunction.apply(
        inp,
        target,
        label_smoothing,
        reduce_loss,
        dist_process_group,
        ignore_idx,
        overwrite_input,
        return_argmax,
        grad_quantizer,
        stable,
    )
