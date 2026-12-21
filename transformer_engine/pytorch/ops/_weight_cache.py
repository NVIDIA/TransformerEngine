# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Microbatch reuse of GEMM operands by fusible operations."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Optional, TypeVar

import torch

from ..quantization import FP8GlobalStateManager
from ..tensor import GroupedTensor, MXFP8Tensor, NVFP4Tensor

_T = TypeVar("_T")


def _buffer_key(tensor: Optional[torch.Tensor]) -> tuple:
    """Catch replacement, storage rebinding and tracked in-place writes."""
    if tensor is None:
        return ()
    return (
        id(tensor),
        tensor.data_ptr(),
        tensor._version,
        tensor.shape,
        tensor.stride(),
        tensor.dtype,
        tensor.device,
    )


def _weight_key(weight: torch.Tensor) -> tuple:
    # Wrapper subclasses have no storage of their own. Their data and compact
    # scale buffers can change independently of the parameter's version.
    if isinstance(weight, GroupedTensor):
        layout = (
            weight.num_tensors,
            tuple(weight.logical_shape),
            weight.quantizer.dtype if weight.quantizer is not None else None,
            getattr(weight.quantizer, "scale_dtype", None),
        )
        buffers = (
            weight.rowwise_data,
            weight.columnwise_data,
            weight.scale_inv,
            weight.columnwise_scale_inv,
        )
        if weight.amax is not None or weight.columnwise_amax is not None:
            buffers += (weight.amax, weight.columnwise_amax)
    elif isinstance(weight, (MXFP8Tensor, NVFP4Tensor)):
        layout = (
            (weight._fp4_dtype, weight._scale_dtype)
            if isinstance(weight, NVFP4Tensor)
            else weight._fp8_dtype
        )
        buffers = (
            weight._rowwise_data,
            weight._columnwise_data,
            weight._rowwise_scale_inv,
            weight._columnwise_scale_inv,
        )
        if isinstance(weight, NVFP4Tensor):
            buffers += (weight._amax_rowwise, weight._amax_columnwise)
    else:
        return _buffer_key(weight)
    return (
        id(weight),
        weight._version,
        weight.dtype,
        weight.shape,
        layout,
        weight._with_gemm_swizzled_scales,
        tuple(map(_buffer_key, buffers)),
    )


class WeightCache:
    """One disposable entry owned by a basic op, shared with its fused implementations.

    The caller signals writes invisible to PyTorch (e.g. an optimizer writing
    through a separate flat buffer) with True. Never overwrite a returned
    operand on refresh: a pending backward may still be reading that generation.
    """

    def __init__(self) -> None:
        self.clear()

    def __getstate__(self) -> dict:
        # Deep copies and pickled models must not retain derived GPU buffers.
        return {"_key": None, "_value": None}

    def clear(self) -> None:
        """Discard the current generation, if any."""
        self._key = None
        self._value = None

    def get_or_create(
        self,
        is_first_microbatch: Optional[bool],
        weights: Sequence[torch.Tensor],
        usage: tuple,
        prepare: Callable[[], _T],
    ) -> Optional[_T]:
        """Return compatible operands, or None to use ordinary uncached preparation."""
        # A captured graph must replay preparation after an optimizer step,
        # even if capture itself happened on a cache hit. Keep graph allocations
        # out of the eager cache. Never cache transient gathered parameters.
        if (
            is_first_microbatch is None
            or torch.compiler.is_compiling()
            or torch.cuda.is_current_stream_capturing()
            or torch.is_inference_mode_enabled()
            or any(
                getattr(w, "__fsdp_param__", False)
                or getattr(w, "_mfsdp_parameter_group", None) is not None
                or w.is_inference()
                for w in weights
            )
        ):
            self.clear()
            return None

        # Confine reuse to the producing stream. A different stream builds its
        # own operands after the caller's usual parameter synchronization.
        key = (
            usage,
            str(FP8GlobalStateManager.get_fp8_recipe()),
            torch.cuda.current_stream(weights[0].device.index).cuda_stream,
            tuple(map(_weight_key, weights)),
        )
        if is_first_microbatch is False and key == self._key:
            return self._value
        self.clear()
        self._value = prepare()
        self._key = key
        return self._value
