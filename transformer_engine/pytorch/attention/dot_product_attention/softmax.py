# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Fused scaled masked softmax functions"""

# pylint: disable=unidiomatic-typecheck

from collections import OrderedDict
import os
from threading import Lock
from typing import Callable, Optional
import torch
from torch import nn
from torch.nn.modules import module as nn_module
import transformer_engine_torch as tex
from transformer_engine.pytorch.export import is_in_onnx_export_mode
from transformer_engine.pytorch.device import te_device_type

THREADS_PER_WARP = 32
THREADS_PER_BLOCK = 128


def _softmax_backward(
    output_grads: torch.Tensor,
    softmax_results: torch.Tensor,
    scale: float,
    native_op: Callable,
    functional_op: Callable,
    *,
    overwrite_output_grads: bool = False,
) -> torch.Tensor:
    """Run functional backward unless private output gradients may be overwritten."""
    if (
        overwrite_output_grads
        and not torch.compiler.is_compiling()
        and not torch.is_grad_enabled()
        and type(output_grads) is torch.Tensor
        and type(softmax_results) is torch.Tensor
    ):
        return native_op(output_grads, softmax_results, scale, overwrite_output_grads=True)
    return functional_op(output_grads, softmax_results, scale)


# ----------------------------- ScaledSoftmax -------------------------------


@torch.library.custom_op("te_softmax::scaled_softmax_fwd", mutates_args=())
def scaled_softmax_forward(
    inputs: torch.Tensor, scale: float, overwrite_output_grads: bool = False
) -> torch.Tensor:
    """Forward pass for ScaledSoftmax."""
    del overwrite_output_grads
    return tex.scaled_softmax_forward(inputs, scale)


@scaled_softmax_forward.register_fake
def _scaled_softmax_forward_fake(
    inputs: torch.Tensor, scale: float, overwrite_output_grads: bool = False
) -> torch.Tensor:
    del scale, overwrite_output_grads
    return torch.empty_like(inputs)


@torch.library.custom_op("te_softmax::scaled_softmax_bwd", mutates_args=())
def scaled_softmax_backward(
    output_grads: torch.Tensor, softmax_results: torch.Tensor, scale: float
) -> torch.Tensor:
    """Backward pass for ScaledSoftmax."""
    return tex.scaled_softmax_backward(
        output_grads, softmax_results, scale, overwrite_output_grads=False
    )


@scaled_softmax_backward.register_fake
def _scaled_softmax_backward_fake(
    output_grads: torch.Tensor, softmax_results: torch.Tensor, scale: float
) -> torch.Tensor:
    del softmax_results, scale
    return torch.empty_like(output_grads, memory_format=torch.contiguous_format)


def _scaled_softmax_setup_context(ctx, inputs, output):
    _inp, scale, overwrite_output_grads = inputs
    ctx.scale = scale
    ctx.overwrite_output_grads = overwrite_output_grads
    ctx.save_for_backward(output)


def _scaled_softmax_backward_wrapper(ctx, grad_output):
    (softmax_results,) = ctx.saved_tensors
    grad_inputs = _softmax_backward(
        grad_output,
        softmax_results,
        ctx.scale,
        tex.scaled_softmax_backward,
        torch.ops.te_softmax.scaled_softmax_bwd,
        overwrite_output_grads=ctx.overwrite_output_grads,
    )
    return grad_inputs, None, None


scaled_softmax_forward.register_autograd(
    _scaled_softmax_backward_wrapper,
    setup_context=_scaled_softmax_setup_context,
)


# --------------------------- ScaledMaskedSoftmax ---------------------------


@torch.library.custom_op("te_softmax::scaled_masked_softmax_fwd", mutates_args=())
def scaled_masked_softmax_forward(
    inputs: torch.Tensor, mask: torch.Tensor, scale: float, overwrite_output_grads: bool = False
) -> torch.Tensor:
    """Forward pass for ScaledMaskedSoftmax."""
    del overwrite_output_grads
    return tex.scaled_masked_softmax_forward(inputs, mask, scale)


@scaled_masked_softmax_forward.register_fake
def _scaled_masked_softmax_forward_fake(
    inputs: torch.Tensor, mask: torch.Tensor, scale: float, overwrite_output_grads: bool = False
) -> torch.Tensor:
    del mask, scale, overwrite_output_grads
    return torch.empty_like(inputs)


@torch.library.custom_op("te_softmax::scaled_masked_softmax_bwd", mutates_args=())
def scaled_masked_softmax_backward(
    output_grads: torch.Tensor, softmax_results: torch.Tensor, scale: float
) -> torch.Tensor:
    """Backward pass for ScaledMaskedSoftmax."""
    return tex.scaled_masked_softmax_backward(
        output_grads, softmax_results, scale, overwrite_output_grads=False
    )


@scaled_masked_softmax_backward.register_fake
def _scaled_masked_softmax_backward_fake(
    output_grads: torch.Tensor, softmax_results: torch.Tensor, scale: float
) -> torch.Tensor:
    del softmax_results, scale
    return torch.empty_like(output_grads, memory_format=torch.contiguous_format)


def _scaled_masked_softmax_setup_context(ctx, inputs, output):
    _inp, _mask, scale, overwrite_output_grads = inputs
    ctx.scale = scale
    ctx.overwrite_output_grads = overwrite_output_grads
    ctx.save_for_backward(output)


def _scaled_masked_softmax_backward_wrapper(ctx, grad_output):
    (softmax_results,) = ctx.saved_tensors
    grad_inputs = _softmax_backward(
        grad_output,
        softmax_results,
        ctx.scale,
        tex.scaled_masked_softmax_backward,
        torch.ops.te_softmax.scaled_masked_softmax_bwd,
        overwrite_output_grads=ctx.overwrite_output_grads,
    )
    return grad_inputs, None, None, None


scaled_masked_softmax_forward.register_autograd(
    _scaled_masked_softmax_backward_wrapper,
    setup_context=_scaled_masked_softmax_setup_context,
)


# ---------------------- ScaledUpperTriangMaskedSoftmax ----------------------


@torch.library.custom_op("te_softmax::scaled_upper_triang_masked_softmax_fwd", mutates_args=())
def scaled_upper_triang_masked_softmax_forward(
    inputs: torch.Tensor, scale: float, overwrite_output_grads: bool = False
) -> torch.Tensor:
    """Forward pass for ScaledUpperTriangMaskedSoftmax."""
    del overwrite_output_grads
    return tex.scaled_upper_triang_masked_softmax_forward(inputs, scale)


@scaled_upper_triang_masked_softmax_forward.register_fake
def _scaled_upper_triang_masked_softmax_forward_fake(
    inputs: torch.Tensor, scale: float, overwrite_output_grads: bool = False
) -> torch.Tensor:
    del scale, overwrite_output_grads
    return torch.empty_like(inputs)


@torch.library.custom_op("te_softmax::scaled_upper_triang_masked_softmax_bwd", mutates_args=())
def scaled_upper_triang_masked_softmax_backward(
    output_grads: torch.Tensor, softmax_results: torch.Tensor, scale: float
) -> torch.Tensor:
    """Backward pass for ScaledUpperTriangMaskedSoftmax."""
    return tex.scaled_upper_triang_masked_softmax_backward(
        output_grads, softmax_results, scale, overwrite_output_grads=False
    )


@scaled_upper_triang_masked_softmax_backward.register_fake
def _scaled_upper_triang_masked_softmax_backward_fake(
    output_grads: torch.Tensor, softmax_results: torch.Tensor, scale: float
) -> torch.Tensor:
    del softmax_results, scale
    return torch.empty_like(output_grads, memory_format=torch.contiguous_format)


def _scaled_upper_triang_masked_softmax_setup_context(ctx, inputs, output):
    _inp, scale, overwrite_output_grads = inputs
    ctx.scale = scale
    ctx.overwrite_output_grads = overwrite_output_grads
    ctx.save_for_backward(output)


def _scaled_upper_triang_masked_softmax_backward_wrapper(ctx, grad_output):
    (softmax_results,) = ctx.saved_tensors
    grad_inputs = _softmax_backward(
        grad_output,
        softmax_results,
        ctx.scale,
        tex.scaled_upper_triang_masked_softmax_backward,
        torch.ops.te_softmax.scaled_upper_triang_masked_softmax_bwd,
        overwrite_output_grads=ctx.overwrite_output_grads,
    )
    return grad_inputs, None, None


scaled_upper_triang_masked_softmax_forward.register_autograd(
    _scaled_upper_triang_masked_softmax_backward_wrapper,
    setup_context=_scaled_upper_triang_masked_softmax_setup_context,
)


# -------------------- ScaledAlignedCausalMaskedSoftmax ---------------------


@torch.library.custom_op("te_softmax::scaled_aligned_causal_masked_softmax_fwd", mutates_args=())
def scaled_aligned_causal_masked_softmax_forward(
    inputs: torch.Tensor, scale: float, overwrite_output_grads: bool = False
) -> torch.Tensor:
    """Forward pass for ScaledAlignedCausalMaskedSoftmax."""
    del overwrite_output_grads
    return tex.scaled_aligned_causal_masked_softmax_forward(inputs, scale)


@scaled_aligned_causal_masked_softmax_forward.register_fake
def _scaled_aligned_causal_masked_softmax_forward_fake(
    inputs: torch.Tensor, scale: float, overwrite_output_grads: bool = False
) -> torch.Tensor:
    del scale, overwrite_output_grads
    return torch.empty_like(inputs)


@torch.library.custom_op("te_softmax::scaled_aligned_causal_masked_softmax_bwd", mutates_args=())
def scaled_aligned_causal_masked_softmax_backward(
    output_grads: torch.Tensor, softmax_results: torch.Tensor, scale: float
) -> torch.Tensor:
    """Backward pass for ScaledAlignedCausalMaskedSoftmax."""
    return tex.scaled_aligned_causal_masked_softmax_backward(
        output_grads, softmax_results, scale, overwrite_output_grads=False
    )


@scaled_aligned_causal_masked_softmax_backward.register_fake
def _scaled_aligned_causal_masked_softmax_backward_fake(
    output_grads: torch.Tensor, softmax_results: torch.Tensor, scale: float
) -> torch.Tensor:
    del softmax_results, scale
    return torch.empty_like(output_grads, memory_format=torch.contiguous_format)


def _scaled_aligned_causal_masked_softmax_setup_context(ctx, inputs, output):
    _inp, scale, overwrite_output_grads = inputs
    ctx.scale = scale
    ctx.overwrite_output_grads = overwrite_output_grads
    ctx.save_for_backward(output)


def _scaled_aligned_causal_masked_softmax_backward_wrapper(ctx, grad_output):
    (softmax_results,) = ctx.saved_tensors
    grad_inputs = _softmax_backward(
        grad_output,
        softmax_results,
        ctx.scale,
        tex.scaled_aligned_causal_masked_softmax_backward,
        torch.ops.te_softmax.scaled_aligned_causal_masked_softmax_bwd,
        overwrite_output_grads=ctx.overwrite_output_grads,
    )
    return grad_inputs, None, None


scaled_aligned_causal_masked_softmax_forward.register_autograd(
    _scaled_aligned_causal_masked_softmax_backward_wrapper,
    setup_context=_scaled_aligned_causal_masked_softmax_setup_context,
)


# Bound both storage and metadata retained by the process-wide eager mask cache.
_DEFAULT_CAUSAL_MASK_CACHE_BYTES = 256 * 1024**2
_DEFAULT_CAUSAL_MASK_CACHE_ENTRIES = 64
_default_causal_mask = OrderedDict()
_default_causal_mask_lock = Lock()


def _get_default_causal_mask(
    mask_type: str, sq: int, sk: int, device: Optional[torch.device] = None
) -> torch.Tensor:
    """Return the causal upper triangular mask for softmax input."""
    if device is None:
        device = torch.device(te_device_type())

    def _get_mask():
        diagonal_offset = sk - sq + 1 if "bottom_right" in mask_type else 1
        return torch.triu(
            torch.ones(sq, sk, dtype=torch.bool, device=device), diagonal=diagonal_offset
        )

    if is_in_onnx_export_mode() or torch.compiler.is_compiling() or device.type != "cuda":
        return _get_mask()

    if device.index is None:
        device = torch.device(device.type, torch.cuda.current_device())
    with torch.cuda.device(device):
        # A captured graph must not depend on an evictable external tensor.
        if torch.cuda.is_current_stream_capturing():
            return _get_mask()
        stream = torch.cuda.current_stream(device)

    # Boolean masks occupy one byte per element. Do not evict smaller, reusable
    # masks for a request that cannot fit in the cache.
    mask_bytes = sq * sk
    if mask_bytes > _DEFAULT_CAUSAL_MASK_CACHE_BYTES:
        return _get_mask()

    # Stream identity prevents an evicted tensor from being reused before work
    # on a different stream has completed. Inference tensors cannot be saved for backward.
    key = (mask_type, sq, sk, device, stream, torch.is_inference_mode_enabled())
    with _default_causal_mask_lock:
        mask = _default_causal_mask.get(key)
        if mask is not None:
            _default_causal_mask.move_to_end(key)
            return mask

        cached_bytes = sum(t.numel() * t.element_size() for t in _default_causal_mask.values())
        while (
            len(_default_causal_mask) >= _DEFAULT_CAUSAL_MASK_CACHE_ENTRIES
            or cached_bytes + mask_bytes > _DEFAULT_CAUSAL_MASK_CACHE_BYTES
        ):
            _, evicted = _default_causal_mask.popitem(last=False)
            cached_bytes -= evicted.numel() * evicted.element_size()
            del evicted

        mask = _get_mask()
        _default_causal_mask[key] = mask
        return mask


class FusedScaleMaskSoftmax(nn.Module):
    """
    fused operation: scaling + mask + softmax

    Softmax backward produces a separate gradient buffer by default. The unfused
    attention backend sets ``overwrite_output_grads=True`` to reuse its private gradient
    in eager training to reduce peak memory. Softmax or dropout module hooks,
    ``torch.compile``, tensor subclasses, and backward with grad mode enabled retain
    the functional path without overwriting the incoming gradient.

    Arguments:
        mask_func: mask function to be applied.
        softmax_in_fp32: if true, softmax in performed at fp32 precision.
    """

    def __init__(
        self,
        mask_func: Callable,
        softmax_in_fp32: bool = True,
    ) -> None:
        super().__init__()
        self.scaled_masked_softmax_fusion_type = bool(
            int(os.getenv("NVTE_MASKED_SOFTMAX_FUSION", "1"))
        )
        self.mask_func = mask_func
        self.softmax_in_fp32 = softmax_in_fp32

    def forward(
        self,
        inp: torch.Tensor,
        mask: torch.Tensor,
        attn_mask_type: str,
        scale: Optional[float] = None,
        overwrite_output_grads: bool = False,
    ) -> torch.Tensor:
        """Fprop; overwrite_output_grads permits reusing a private gradient during eager backward."""
        # [b, np, sq, sk]
        assert inp.dim() == 4
        self.input_in_fp16 = inp.dtype == torch.float16
        self.input_in_bf16 = inp.dtype == torch.bfloat16
        self.input_in_float16 = self.input_in_fp16 or self.input_in_bf16
        self.attn_mask_type = attn_mask_type

        assert scale is None or self.softmax_in_fp32, "softmax should be in fp32 when scaled"
        if is_in_onnx_export_mode():
            return self.forward_torch_softmax(inp, mask, scale)

        # We do not want to connect this if with previous if,
        # because we want to avoid calling is_kernel_available() in ONNX mode.
        if self.is_kernel_available(mask, *inp.size()):
            # Hooks can retain the incoming gradient beyond softmax backward.
            overwrite_output_grads = (
                overwrite_output_grads
                and not torch.compiler.is_compiling()
                and not any(
                    (
                        self._forward_hooks,
                        self._forward_pre_hooks,
                        self._backward_hooks,
                        self._backward_pre_hooks,
                        nn_module._global_forward_hooks,
                        nn_module._global_forward_pre_hooks,
                        nn_module._global_backward_hooks,
                        nn_module._global_backward_pre_hooks,
                    )
                )
            )
            return self.forward_fused_softmax(
                inp, mask, scale, overwrite_output_grads=overwrite_output_grads
            )
        return self.forward_torch_softmax(inp, mask, scale)

    def is_kernel_available(self, mask: torch.Tensor, b: int, np: int, sq: int, sk: int) -> bool:
        """Check FusedScaleMaskSoftmax kernel availability based on size"""
        attn_batches = b * np

        if not self.scaled_masked_softmax_fusion_type:
            return False  # user doesn't want to fuse
        if not self.input_in_float16:
            return False  # input must be fp16
        if not 16 < sk < 16384:
            return False  # sk must be 16 ~ 16384
        if sk % 8 != 0:
            return False  # sk must be divisor of 8
        if sq == 1:
            return False  # sq must be > 1
        if self.attn_mask_type == "causal" and sq != sk:
            return False  # Fused causal kernel only support causal_bottom_right

        if (
            sq % 4 == 0  # sq must be divisor of 4
            and attn_batches % 4 == 0  # np * b must be divisor of 4
        ):
            batch_per_block = self.get_batch_per_block(int(sk))
            if "padding" in self.attn_mask_type or self.attn_mask_type == "arbitrary":
                if (
                    mask is not None
                    and sq % batch_per_block == 0
                    and mask.shape[0] in [1, b]
                    and mask.shape[1:] == (1, sq, sk)
                ):
                    return True
            else:
                if sq % batch_per_block == 0:
                    return True
        return False

    def forward_fused_softmax(
        self,
        inp: torch.Tensor,
        mask: torch.Tensor,
        scale: Optional[float] = None,
        overwrite_output_grads: bool = False,
    ) -> torch.Tensor:
        """
        Fused masked softmax path.
          attn_mask_type                                       | module
        -----------------------------------------------------------------------------------------
          no_mask                                              | ScaledSoftmax
          causal (self-attention), causal_bottom_right         | ScaledAlignedCausalMaskedSoftmax
          padding, padding_causal, padding_causal_bottom_right | ScaledMaskedSoftmax
          arbitrary ([1, 1, sq, sk] or [b, 1, sq, sk])         | ScaledMaskedSoftmax
        """
        scale = 1.0 if scale is None else float(scale)

        # Disable for now until unalignment bug is fixed.
        # if self.attn_mask_type in ["causal", "causal_bottom_right"]:
        #    return torch.ops.te_softmax.scaled_aligned_causal_masked_softmax_fwd(inp, scale)

        # input is 4D tensor (1, 1, sq, sk) or (b, 1, sq, sk)
        if mask is not None and self.attn_mask_type != "no_mask":
            return torch.ops.te_softmax.scaled_masked_softmax_fwd(
                inp, mask, scale, overwrite_output_grads
            )
        return torch.ops.te_softmax.scaled_softmax_fwd(inp, scale, overwrite_output_grads)

    def forward_torch_softmax(
        self, inp: torch.Tensor, mask: torch.Tensor, scale: Optional[float] = None
    ) -> torch.Tensor:
        """Framework softmax"""
        if self.input_in_float16 and self.softmax_in_fp32:
            inp = inp.float()

        if scale is not None:
            inp = inp * scale

        if self.attn_mask_type in ["causal", "causal_bottom_right"]:
            seq_len_q, seq_len_k = inp.size(2), inp.size(3)
            causal_mask = _get_default_causal_mask(
                self.attn_mask_type, seq_len_q, seq_len_k, inp.device
            )

            if mask is None:
                mask = causal_mask
            else:
                mask = torch.logical_or(mask, causal_mask)
        mask_output = inp
        if mask is not None and self.attn_mask_type != "no_mask":
            mask_output = self.mask_func(inp, mask)
        probs = torch.nn.functional.softmax(mask_output, dim=-1)

        if self.input_in_float16 and self.softmax_in_fp32:
            if self.input_in_fp16:
                probs = probs.half()
            else:
                probs = probs.bfloat16()

        return probs

    @staticmethod
    def get_batch_per_block(key_seq_len: int) -> int:
        """Softmax utility"""
        pow2 = 1 << (key_seq_len - 1).bit_length()
        warp_size = pow2 if pow2 < THREADS_PER_WARP else THREADS_PER_WARP
        batches_per_warp = 2 if pow2 <= 128 else 1
        warps_per_block = THREADS_PER_BLOCK // warp_size
        batches_per_block = warps_per_block * batches_per_warp
        return batches_per_block
