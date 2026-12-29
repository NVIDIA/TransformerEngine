# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Helper functions used in fusible operations."""

from __future__ import annotations
import math
from typing import Optional

import torch

from transformer_engine_torch import FP8TensorMeta
from transformer_engine.pytorch.device import te_device_type
from ..distributed_weight import is_distributed_weight
from ..dynamo.tensor_spec import TensorSpec
from ..ep import (
    EpBuffer,
    EpConfig,
    get_ep_drop_on_overflow,
    get_ep_group,
)
from ..quantization import FP8GlobalStateManager
from ..quantized_tensor import QuantizedTensorStorage, Quantizer
from ..tensor import (
    Float8BlockQuantizer,
    Float8CurrentScalingQuantizer,
    Float8Quantizer,
    MXFP8Quantizer,
    NVFP4Quantizer,
)
from ..tensor.float8_tensor import Float8Tensor
from ..utils import canonicalize_dtype


def get_fused_normalization_quantizer(
    quantizer: Optional[Quantizer],
) -> Optional[Quantizer]:
    """Return a quantizer supported by fused normalization kernels."""
    if isinstance(
        quantizer,
        (
            Float8Quantizer,
            Float8CurrentScalingQuantizer,
            MXFP8Quantizer,
            Float8BlockQuantizer,
            NVFP4Quantizer,
        ),
    ):
        return quantizer
    return None


def validate_buffer(
    name: str,
    buffer: Optional[torch.Tensor],
    *,
    shape: Optional[tuple[int, ...] | list[int]] = None,
    dtype: Optional[torch.dtype] = None,
    device: Optional[torch.device] = None,
    contiguous: Optional[bool] = None,
) -> Optional[torch.Tensor]:
    """Validate requested buffer properties and return detached storage."""
    if buffer is None:
        return None
    if shape is not None and tuple(buffer.shape) != tuple(shape):
        raise ValueError(f"{name} shape {tuple(buffer.shape)} does not match {tuple(shape)}.")
    if dtype is not None and buffer.dtype is not dtype:
        raise TypeError(f"{name} must have dtype {dtype}, got {buffer.dtype}.")
    if device is not None and buffer.device != device:
        raise ValueError(f"{name} must be on {device}, got {buffer.device}.")
    if contiguous and not buffer.is_contiguous():
        raise ValueError(f"{name} must be contiguous")
    return buffer.detach()


def validate_ep_buffer(
    op_name: str,
    expected_config: EpConfig,
    buffer: object,
) -> EpBuffer:
    """Validate an operation-owned EP buffer against its immutable config. Needed by
    MoeDispatch and MoeCombine basic ops which use NCCL EP."""
    if not isinstance(buffer, EpBuffer):
        raise TypeError(
            f"{op_name} requires an EpBuffer passed to its constructor, "
            f"got {type(buffer).__name__}."
        )

    if buffer.tokens_per_expert.is_cpu:
        raise ValueError(
            f"{op_name} requires device expert counts. Construct EpBuffer with "
            "host_expert_counts=False or use the functional ep_dispatch/ep_combine API."
        )

    mismatches = {
        name: (getattr(buffer, name), getattr(expected_config, name))
        for name in (
            "top_k",
            "hidden_dim",
            "num_local_experts",
            "max_tokens_per_rank",
            "recv_capacity_per_rank",
            "alignment",
            "payload_dtype",
            "zero_copy",
        )
        if getattr(buffer, name) != getattr(expected_config, name)
    }
    # The communication recipes are backend configuration, so compare the format
    # they select rather than the recipe instances themselves.
    for name in ("dispatch_fwd_quant_recipe", "combine_bwd_quant_recipe"):
        buffer_recipe = getattr(buffer, name)
        config_recipe = getattr(expected_config, name)
        if type(buffer_recipe) is not type(config_recipe):
            mismatches[name] = (buffer_recipe, config_recipe)
    ep_group = get_ep_group()
    if expected_config.ep_group is not ep_group:
        mismatches["ep_group"] = (ep_group, expected_config.ep_group)
    drop_on_overflow = get_ep_drop_on_overflow()
    if expected_config.drop_on_overflow != drop_on_overflow:
        mismatches["drop_on_overflow"] = (
            drop_on_overflow,
            expected_config.drop_on_overflow,
        )
    if mismatches:
        details = ", ".join(
            f"{name}={actual!r} (expected {expected!r})"
            for name, (actual, expected) in mismatches.items()
        )
        raise ValueError(
            f"{op_name} buffer config does not match its initialized config: {details}."
        )
    return buffer


def validate_or_alloc_output(
    buffer: Optional[torch.Tensor],
    shape: tuple[int, ...] | list[int],
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    """Return the caller's output buffer, or allocate one if it is None.

    The buffer must be a contiguous, non-grad tensor matching the required
    shape, dtype, and device. Validation reads host-side metadata only. If the
    buffer is reused across iterations, pass ``buffer.detach()`` so autograd does
    not set its ``requires_grad`` (which would trip the non-grad check here on the
    next call).
    """
    shape = tuple(shape)
    if buffer is None:
        return torch.empty(shape, dtype=dtype, device=device)
    if tuple(buffer.shape) != shape:
        raise ValueError(f"Output buffer shape {tuple(buffer.shape)} does not match {shape}.")
    if buffer.dtype != dtype:
        raise ValueError(f"Output buffer dtype {buffer.dtype} does not match {dtype}.")
    if buffer.device != device:
        raise ValueError(f"Output buffer device {buffer.device} does not match {device}.")
    if not buffer.is_contiguous():
        raise ValueError("Output buffer must be contiguous.")
    if buffer.requires_grad:
        raise ValueError("Output buffer must not require gradient.")
    return buffer


def is_quantized_tensor(tensor: torch.Tensor | QuantizedTensorStorage | TensorSpec) -> bool:
    """Check whether a tensor or tensor spec represents quantized data."""
    if isinstance(tensor, TensorSpec):
        return tensor.is_quantized
    return isinstance(tensor, QuantizedTensorStorage)


def maybe_dequantize(
    tensor: torch.Tensor | QuantizedTensorStorage, dtype: torch.dtype | None = None
) -> torch.Tensor:
    """Dequantize tensor to given dtype or just convert if not a quantized tensor"""
    if is_quantized_tensor(tensor):
        return tensor.dequantize(dtype=dtype)
    if dtype is not None and tensor.dtype != dtype:
        tensor = tensor.to(dtype)
    if not tensor.is_contiguous():
        tensor = tensor.contiguous()
    return tensor


def maybe_autocast_dtype(
    *,
    device_type: str = te_device_type(),
    default_dtype: Optional[torch.dtype] = None,
) -> torch.dtype:
    """Get autocast dtype if enabled"""

    if torch.is_autocast_enabled(device_type):
        return torch.get_autocast_dtype(device_type)
    return canonicalize_dtype(default_dtype)


def get_fp8_meta_from_fp8_tensor(tensor: Float8Tensor) -> tuple[FP8TensorMeta, int]:
    """Get FP8TensorMeta object and index corresponding to Float8Tensor

    Constructs FP8TensorMeta if needed.

    """

    # Check if tensor already has FP8 metadata
    if tensor._fp8_meta is not None:
        key = FP8GlobalStateManager.get_meta_tensor_key(
            forward=tensor._fp8_meta_forward,
        )
        return tensor._fp8_meta[key], tensor._fp8_meta_index

    # Create FP8TensorMeta class
    fp8_meta = FP8TensorMeta()
    fp8_meta.scale = tensor._scale_inv.reciprocal()
    fp8_meta.amax_history = torch.empty(1, 1, dtype=torch.float32, device=tensor.device)
    fp8_meta.scale_inv = tensor._scale_inv
    return fp8_meta, 0


def get_main_grad_from_param(
    weight_param: torch.nn.Parameter,
    *,
    op_label: str = "",
) -> torch.Tensor:
    """Return the destination buffer for a fused wgrad GEMM.

    Used by Megatron-LM-style wgrad fusion paths
    (``accumulate_into_main_grad=True``) to obtain the buffer the wgrad GEMM
    will write into:
    - Distributed weights (e.g. GTP / MoonEP): ``weight_param.grad_buffer()``
      (transient unsharded buffer reduced into ``main_grad`` during finalization).
    - Megatron-FSDP (``__fsdp_param__``): refreshes ``weight_param.main_grad``
      from ``weight_param.get_main_grad()``.
    - Standard DDP: ``weight_param.main_grad``.

    Raises if the resolved buffer is missing or ``None``.
    """
    if is_distributed_weight(weight_param):
        grad_buffer_fn = getattr(weight_param, "grad_buffer", None)
        if callable(grad_buffer_fn):
            grad_buf = grad_buffer_fn()
            if grad_buf is not None:
                return grad_buf
        prefix = f"{op_label} " if op_label else ""
        raise RuntimeError(
            f"{prefix}operation is configured with accumulate_into_main_grad=True "
            "for a distributed weight, but weight parameter does not provide a "
            "valid grad_buffer() tensor"
        )
    if hasattr(weight_param, "__fsdp_param__"):
        weight_param.main_grad = weight_param.get_main_grad()
    if not hasattr(weight_param, "main_grad") or weight_param.main_grad is None:
        prefix = f"{op_label} " if op_label else ""
        raise RuntimeError(
            f"{prefix}operation is configured with accumulate_into_main_grad=True, "
            "but weight parameter does not have a valid main_grad attribute"
        )
    return weight_param.main_grad


def get_main_grad_buffers_for_group(
    weights: list[torch.nn.Parameter],
    *,
    op_label: str = "",
    is_dist_weight: Optional[bool] = None,
) -> Optional[list[torch.Tensor]]:
    """Return destination wgrad buffers for a weight group under ``accumulate_into_main_grad=True``.

    For distributed weights, returns ``[w.grad_buffer() for w in weights]`` when every member
    provides a callable ``grad_buffer()`` returning a tensor, or ``None`` to fall back to a
    full-sized scratch allocation (e.g. for leader-only groups whose followers do not bind
    ``grad_buffer()``). For non-distributed weights (DDP / Megatron-FSDP), delegates to
    :func:`get_main_grad_from_param` for every member.
    """
    if is_dist_weight is None:
        is_dist_weight = is_distributed_weight(weights[0])
    if is_dist_weight:
        if not all(callable(getattr(w, "grad_buffer", None)) for w in weights):
            return None
        grad_bufs = [w.grad_buffer() for w in weights]
        if any(buf is None for buf in grad_bufs):
            return None
        return grad_bufs
    return [get_main_grad_from_param(w, op_label=op_label) for w in weights]


def get_accumulate_flag_in_param(weight_param: torch.nn.Parameter) -> bool:
    """Return whether the wgrad GEMM should accumulate into the target grad buffer.

    Returns ``False`` (i.e. overwrite) for distributed weights (whose
    ``grad_buffer()`` is a recycled unsharded buffer reduced into ``main_grad``
    during finalization) and when ``overwrite_main_grad=True`` (used in
    Megatron-FSDP), and ``True`` otherwise.
    """
    if is_distributed_weight(weight_param):
        return False
    return not getattr(weight_param, "overwrite_main_grad", False)


def view_main_grad_as_grouped_buffer(
    main_grad: torch.Tensor,
    num_groups: int,
    weight_shape: tuple[int, ...],
    *,
    label: str = "",
) -> torch.Tensor:
    """Return ``main_grad`` viewed as ``(num_groups, *weight_shape)`` without copy.
    Raises if ``main_grad`` is not contiguous or its numel doesn't match.
    """
    grouped_shape = (num_groups, *weight_shape)
    prefix = f"{label} " if label else "Grouped weight "
    if not main_grad.is_contiguous():
        raise RuntimeError(
            f"{prefix}main_grad must be contiguous, but got stride {tuple(main_grad.stride())}"
        )
    if tuple(main_grad.shape) == grouped_shape:
        return main_grad
    if main_grad.numel() != math.prod(grouped_shape):
        raise RuntimeError(
            f"{prefix}main_grad expected shape {grouped_shape} or matching numel, "
            f"but got shape {tuple(main_grad.shape)}"
        )
    return main_grad.view(grouped_shape)


def mark_wgrads_accumulated(
    weight_params: list[torch.nn.Parameter],
) -> list[Optional[torch.Tensor]]:
    """Mark fused wgrads as written to main_grad and return autograd placeholders."""
    for weight in weight_params:
        if hasattr(weight, "grad_added_to_main_grad"):
            weight.grad_added_to_main_grad = True
    return [None] * len(weight_params)
