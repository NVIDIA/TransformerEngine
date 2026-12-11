# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Attention Backends."""

from contextlib import nullcontext
from dataclasses import dataclass
from importlib.metadata import version as get_pkg_version
from importlib.metadata import PackageNotFoundError
import functools
import inspect
import os
from typing import Any, Callable, Dict, List, Optional, Tuple, Union
import warnings
import logging
from packaging.version import Version as PkgVersion

import torch
import torch.nn.functional as F
from transformer_engine.common.cudnn.graph import uses_ragged_attention_graph
from transformer_engine.common.cudnn.mxfp8_utils import OWN_BLOCK as MXFP8_OWN_BLOCK

from transformer_engine.pytorch.device import te_device_type
from transformer_engine.pytorch.utils import (
    get_device_compute_capability,
    split_tensor_along_dim,
)
from transformer_engine.pytorch.utils import (
    attention_mask_func,
    nvtx_range_push,
    nvtx_range_pop,
    get_nvtx_range_context,
)
from transformer_engine.pytorch.tensor.float8_tensor import (
    Float8Quantizer,
    Float8CurrentScalingQuantizer,
)
from transformer_engine.pytorch.tensor.mxfp8_tensor import MXFP8Quantizer
from transformer_engine.pytorch.quantized_tensor import (
    QuantizedTensorStorage,
    prepare_for_saving,
    restore_from_func_ctx,
)
from transformer_engine.pytorch.tensor.float8_tensor import Float8Tensor
from transformer_engine.pytorch.constants import (
    CPLoadBalancingStrategy,
    QKVLayouts,
    dist_group_type,
    FusedAttnBackend,
    META_O,
    META_QKV,
)
from transformer_engine.pytorch.cpp_extensions.fused_attn import (
    fused_attn_fwd,
    fused_attn_bwd,
)
from transformer_engine.pytorch.quantization import get_fp8_torch_dtype, FP8GlobalStateManager
from transformer_engine.pytorch.distributed import get_distributed_world_size
from transformer_engine.pytorch.attention.custom_ops import (
    convert_bshd_to_thd,
    convert_thd_to_bshd,
    fa_prepare_bwd,
    fa_prepare_fwd,
)
from transformer_engine.pytorch.jit import no_torch_dynamo
from transformer_engine.pytorch.dynamo.custom_op import (
    TensorOrQuantized,
    register_custom_op_with_autograd,
)
from transformer_engine.pytorch.dynamo.tensor_spec import TensorSpec
from transformer_engine.pytorch.attention.dot_product_attention.context_parallel import (
    attn_forward_func_with_cp,
)
from transformer_engine.pytorch.attention.dot_product_attention.flex_attention import (
    FusedAttentionWithScoreModFunc,
)
from transformer_engine.pytorch.attention.dot_product_attention.softmax import FusedScaleMaskSoftmax
from transformer_engine.pytorch.attention.inference import InferenceParams
from transformer_engine.pytorch.cpu_offload import (
    is_cpu_offload_enabled,
    start_offload,
    mark_activation_offload,
    NVTE_CPU_OFFLOAD_V1,
)
from transformer_engine.pytorch.cpu_offload_v1 import is_current_layer_offloaded

# Import attention utils
import transformer_engine.pytorch.attention.dot_product_attention.utils as dpa_utils
from transformer_engine.pytorch.attention.dot_product_attention.utils import (
    FlashAttentionUtils as fa_utils,
    combine_and_quantize,
    combine_and_dequantize,
    print_quantizers,
    ConvertTHDtoBSHD,
    ConvertBSHDtoTHD,
    mxfp8_quantize_fast_path,
)
from transformer_engine.pytorch.attention.dot_product_attention.utils import (
    AttentionLogging as attn_log,
)
from transformer_engine.pytorch import export
from transformer_engine.pytorch.export import is_in_onnx_export_mode
from transformer_engine.pytorch.graph import is_graph_capturing

# Global vars for flash attn v2
flash_attn_cuda_bwd = None
flash_attn_func = None
flash_attn_varlen_func = None
_flash_attn_fwd = None
_flash_attn_bwd = None
_flash_attn_varlen_fwd = None
_flash_attn_varlen_bwd = None
# Try to import Flash Attention v2
try:
    fa_utils.version = PkgVersion(get_pkg_version("flash-attn"))
except PackageNotFoundError:
    pass  # only print warning if use_flash_attention_2 = True in get_attention_backend
else:
    if torch.cuda.is_available() and get_device_compute_capability() >= (10, 0):
        if fa_utils.is_version_supported(fa_utils.version, fa_utils.version_required_blackwell):
            fa_utils.is_installed = True
    elif fa_utils.is_version_supported(fa_utils.version, fa_utils.version_required):
        fa_utils.is_installed = True

    if fa_utils.is_installed:
        # The distribution metadata can resolve to a supported version while the
        # extension itself still fails to load (missing CUDA dependency, ABI
        # mismatch, ...). Until every required symbol is bound, this backend must
        # not be advertised as available: flip the flag back and leave the module
        # aliases at their ``None`` defaults so an unusable FlashAttention 2
        # cannot break the rest of the PyTorch interface.
        try:
            from flash_attn_2_cuda import varlen_bwd as flash_attn_cuda_bwd
            from flash_attn.flash_attn_interface import flash_attn_func, flash_attn_varlen_func
            from flash_attn.flash_attn_interface import _flash_attn_forward as _flash_attn_fwd
            from flash_attn.flash_attn_interface import _flash_attn_backward as _flash_attn_bwd
            from flash_attn.flash_attn_interface import (
                _flash_attn_varlen_forward as _flash_attn_varlen_fwd,
            )
            from flash_attn.flash_attn_interface import (
                _flash_attn_varlen_backward as _flash_attn_varlen_bwd,
            )
        except ImportError as exc:
            flash_attn_cuda_bwd = None
            flash_attn_func = None
            flash_attn_varlen_func = None
            _flash_attn_fwd = None
            _flash_attn_bwd = None
            _flash_attn_varlen_fwd = None
            _flash_attn_varlen_bwd = None
            fa_utils.is_installed = False
            warnings.warn(
                f"FlashAttention 2 is installed (version {fa_utils.version}) but cannot be "
                f"loaded: {exc}",
                RuntimeWarning,
                stacklevel=2,
            )
        else:
            # Setup Flash attention utils
            fa_utils.set_flash_attention_version()
    elif (
        torch.cuda.is_available()
        and get_device_compute_capability() >= (8, 0)
        and dpa_utils._NVTE_FLASH_ATTN
    ):
        attn_log.fa_logger.warning(
            "Supported flash-attn versions are %s. Found flash-attn %s.",
            dpa_utils._get_supported_versions(
                (
                    fa_utils.version_required
                    if get_device_compute_capability() < (10, 0)
                    else fa_utils.version_required_blackwell
                ),
                fa_utils.max_version,
            ),
            fa_utils.version,
        )

# Try to import Flash Attention v3
try:
    fa_utils.fa3_version = PkgVersion(PkgVersion(get_pkg_version("flash-attn-3")).public)
except PackageNotFoundError:
    flash_attn_func_v3 = None
    flash_attn_varlen_func_v3 = None
    flash_attn_with_kvcache_v3 = None
    _flash_attn_fwd_v3 = None
    _flash_attn_bwd_v3 = None
    # pass  # only print warning if use_flash_attention_3 = True in get_attention_backend
else:
    # Same isolation as FlashAttention 2 above: an importable-but-unusable FA3
    # must degrade to "unavailable", not take down the module import.
    try:
        from flash_attn_interface import flash_attn_func as flash_attn_func_v3
        from flash_attn_interface import (
            flash_attn_varlen_func as flash_attn_varlen_func_v3,
        )
        from flash_attn_interface import (
            flash_attn_with_kvcache as flash_attn_with_kvcache_v3,
        )
        from flash_attn_interface import _flash_attn_forward as _flash_attn_fwd_v3
        from flash_attn_interface import _flash_attn_backward as _flash_attn_bwd_v3
    except ImportError as exc:
        flash_attn_func_v3 = None
        flash_attn_varlen_func_v3 = None
        flash_attn_with_kvcache_v3 = None
        _flash_attn_fwd_v3 = None
        _flash_attn_bwd_v3 = None
        warnings.warn(
            f"FlashAttention 3 is installed (version {fa_utils.fa3_version}) but cannot be "
            f"loaded: {exc}",
            RuntimeWarning,
            stacklevel=2,
        )
    else:
        fa_utils.set_flash_attention_3_params()

        # Older FA3 releases expose no `softcap` kwarg, so probe the API rather than the version.
        # This cannot see a FLASHATTENTION_DISABLE_SOFTCAP build: that still exposes the kwarg and
        # rejects a nonzero cap at dispatch.
        try:
            fa_utils.fa3_supports_softcap = (
                "softcap" in inspect.signature(flash_attn_func_v3).parameters
                and "softcap" in inspect.signature(flash_attn_varlen_func_v3).parameters
                and "softcap" in inspect.signature(flash_attn_with_kvcache_v3).parameters
            )
        except (ValueError, TypeError):
            fa_utils.fa3_supports_softcap = False


def _fa4_with_none_window_sentinel(func: Callable) -> Callable:
    """Translate TE's ``-1`` unbounded-window sentinel to FA4's ``None``.

    Preserve other negative offsets, which can represent empty windows. Adapt the FA4 entry
    points because shared FA2/FA3 callers still use ``-1``.
    """

    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        window = kwargs.get("window_size")
        if window is not None:
            kwargs["window_size"] = tuple(None if bound == -1 else bound for bound in window)
        for bound_name in ("window_size_left", "window_size_right"):
            if kwargs.get(bound_name) == -1:
                kwargs[bound_name] = None
        return func(*args, **kwargs)

    return wrapper


# Try to import Flash Attention v4
try:
    fa_utils.fa4_version = PkgVersion(get_pkg_version("flash-attn-4"))
except PackageNotFoundError:
    flash_attn_func_v4 = None
    flash_attn_varlen_func_v4 = None
    _flash_attn_fwd_v4 = None
    _flash_attn_bwd_v4 = None
else:
    try:
        if fa_utils.fa4_version < fa_utils.v4_version_required:
            raise ImportError(
                f"flash-attn-4>={fa_utils.v4_version_required} is required; "
                f"found {fa_utils.fa4_version}"
            )
        cutlass_dsl_version = PkgVersion(get_pkg_version("nvidia-cutlass-dsl"))
        from flash_attn.cute.interface import (  # pylint: disable=ungrouped-imports,no-name-in-module
            flash_attn_func as _flash_attn_func_v4,
            flash_attn_varlen_func as _flash_attn_varlen_func_v4,
            _validate_head_dims as _fa4_validate_head_dims,
            _flash_attn_fwd as _flash_attn_fwd_v4,
            _flash_attn_bwd as _flash_attn_bwd_v4,
        )
    except ImportError as exc:
        flash_attn_func_v4 = None
        flash_attn_varlen_func_v4 = None
        _flash_attn_fwd_v4 = None
        _flash_attn_bwd_v4 = None
        warnings.warn(
            f"FlashAttention 4 is installed but cannot be loaded: {exc}",
            RuntimeWarning,
            stacklevel=2,
        )
    else:
        # Unlike versions 2 and 3, FlashAttention 4 registers no custom ops: it builds
        # its kernels through the CUTLASS DSL as it runs. Keep it an eager island.
        flash_attn_func_v4 = no_torch_dynamo()(_fa4_with_none_window_sentinel(_flash_attn_func_v4))
        flash_attn_varlen_func_v4 = no_torch_dynamo()(
            _fa4_with_none_window_sentinel(_flash_attn_varlen_func_v4)
        )
        _flash_attn_fwd_v4 = no_torch_dynamo()(_fa4_with_none_window_sentinel(_flash_attn_fwd_v4))
        _flash_attn_bwd_v4 = no_torch_dynamo()(_fa4_with_none_window_sentinel(_flash_attn_bwd_v4))

        fa_utils.v4_validate_head_dims = _fa4_validate_head_dims
        fa_utils.cutlass_dsl_version = cutlass_dsl_version
        try:
            fa_utils.quack_version = PkgVersion(get_pkg_version("quack-kernels"))
        except PackageNotFoundError:
            fa_utils.quack_version = None
        fa_utils.set_flash_attention_4_params()

# Float8CurrentScaling: fused_attn_bwd takes O in FP8 by default, this flag allows it in F16
_dpa_fp8_cs_o_in_f16 = os.getenv("NVTE_DPA_FP8CS_O_in_F16", "1") == "1"


def _qkv_quantizer_type(qkv_quantizer):
    """Map a DPA QKV quantizer instance to its kernel-facing FP8 sub-recipe label.

    Returns one of ``'delayed'`` / ``'current'`` / ``'mxfp8'``. Used by FP8
    attention forward/backward to dispatch save-for-backward and
    re-quantization decisions from the *quantizer instance* rather than
    the top-level ``Recipe`` type, so that ``CustomRecipe``
    is handled correctly. Built-in recipes already
    produce the matching quantizer instances, so behavior is preserved.
    """
    if isinstance(qkv_quantizer, Float8Quantizer):
        return "delayed"
    if isinstance(qkv_quantizer, Float8CurrentScalingQuantizer):
        return "current"
    if isinstance(qkv_quantizer, MXFP8Quantizer):
        return "mxfp8"
    raise TypeError(f"Unsupported FP8 attention QKV quantizer: {type(qkv_quantizer).__name__}")


class FP8EmulationFunc(torch.autograd.Function):
    """
    Emulate the effects of FP8 quantization on tensors. Used in UnfusedDotProductAttention as follows:
    - forward : QKV (quantize+dequantize),  P (pass-through),  S (quantize+dequantize),    O (pass-through)
    - backward:  dO (quantize+dequantize), dS (pass-through), dP (quantize+dequantize), dQKV (pass-through)
    """

    @staticmethod
    def forward(ctx, tensor1, tensor2, tensor3, quantizer, quantizer_name, qkv_layout):
        # pylint: disable=missing-function-docstring
        if is_in_onnx_export_mode():
            return FP8EmulationFunc.onnx_forward(
                tensor1, tensor2, tensor3, quantizer, quantizer_name, qkv_layout
            )

        if quantizer_name == "QKV_quantizer":
            query_layer, key_layer, value_layer = [
                x.contiguous() for x in [tensor1, tensor2, tensor3]
            ]
            # always in sbhd_sbhd_sbhd shape at this point
            q_fp8, k_fp8, v_fp8, qkv_layout, _ = combine_and_quantize(
                qkv_layout,
                query_layer,
                key_layer,
                value_layer,
                quantizer,
                keep_same_data_and_scale_inv_format=True,
            )
            tensors = combine_and_dequantize(
                qkv_layout, q_fp8, k_fp8, v_fp8, src_nominal_dtype=query_layer.dtype
            )
            if isinstance(quantizer, MXFP8Quantizer):
                # bhsd_bhsd_bhsd after combine_and_quantize; permute back to sbhd_sbhd_sbhd
                tensors = [x.permute(2, 0, 1, 3).contiguous() for x in tensors]
        elif quantizer_name in ["S_quantizer", "O_quantizer"]:
            if quantizer is not None:
                t_fp8 = quantizer(tensor1)
                tensors = (t_fp8.dequantize(dtype=tensor1.dtype), tensor2, tensor3)
            else:
                tensors = (tensor1, tensor2, tensor3)
        else:
            tensors = (tensor1, tensor2, tensor3)
        ctx.quantizer = quantizer
        ctx.quantizer_name = quantizer_name
        ctx.qkv_layout = qkv_layout
        return tensors[0], tensors[1], tensors[2]

    @staticmethod
    def backward(ctx, grad1, grad2, grad3):
        # pylint: disable=missing-function-docstring
        if ctx.quantizer_name in ["dO_quantizer", "dP_quantizer"]:
            if ctx.quantizer is not None:
                dt_fp8 = ctx.quantizer(grad1)
                tensors = dt_fp8.dequantize(dtype=grad1.dtype), grad2, grad3
            else:
                tensors = grad1, grad2, grad3
        elif ctx.quantizer_name == "dQKV_quantizer":
            query_grad, key_grad, value_grad = [x.contiguous() for x in [grad1, grad2, grad3]]
            # always in sbhd_sbhd_sbhd shape at this point
            dq_fp8, dk_fp8, dv_fp8, new_qkv_layout, _ = combine_and_quantize(
                ctx.qkv_layout,
                query_grad,
                key_grad,
                value_grad,
                ctx.quantizer,
                keep_same_data_and_scale_inv_format=True,
            )
            tensors = combine_and_dequantize(
                new_qkv_layout, dq_fp8, dk_fp8, dv_fp8, src_nominal_dtype=query_grad.dtype
            )
            if isinstance(ctx.quantizer, MXFP8Quantizer):
                # bhsd_bhsd_bhsd after combine_and_quantize; permute back to sbhd_sbhd_sbhd
                tensors = [x.permute(2, 0, 1, 3).contiguous() for x in tensors]
        else:
            tensors = grad1, grad2, grad3
        return tensors[0], tensors[1], tensors[2], None, None, None

    @staticmethod
    def onnx_forward(tensor1, tensor2, tensor3, quantizer, quantizer_name, qkv_layout=None):
        """
        ONNX-compatible forward for FP8 emulation using operations with defined ONNX translations.
        """
        # pylint: disable=unused-argument
        is_qkv_quantizer = quantizer_name == "QKV_quantizer"
        assert isinstance(
            quantizer, (Float8Quantizer, Float8CurrentScalingQuantizer)
        ), "ONNX FP8 emulation path supports only Float8 quantizers."

        if is_qkv_quantizer:
            # Flatten + concatenate + quantize + split. Equivalent to combine_and_quantize Case 3.
            orig_dtype = tensor1.dtype
            shapes = [tensor1.shape, tensor2.shape, tensor3.shape]
            numels = [tensor1.numel(), tensor2.numel(), tensor3.numel()]

            # Flatten and concatenate
            combined = torch.cat(
                [tensor1.reshape(-1), tensor2.reshape(-1), tensor3.reshape(-1)], dim=0
            )

            # Quantize + dequantize combined tensor using quantizer's ONNX methods
            combined_fp8 = quantizer.onnx_quantize(combined)
            out = quantizer.onnx_dequantize(combined_fp8).to(orig_dtype)

            # Split back
            out1 = out[: numels[0]].reshape(shapes[0])
            out2 = out[numels[0] : numels[0] + numels[1]].reshape(shapes[1])
            out3 = out[numels[0] + numels[1] :].reshape(shapes[2])

            return out1, out2, out3
        if quantizer_name in ["S_quantizer", "O_quantizer"]:
            # Emulate FP8 on single tensor using quantizer's ONNX methods
            orig_dtype = tensor1.dtype
            t_fp8 = quantizer.onnx_quantize(tensor1)
            out = quantizer.onnx_dequantize(t_fp8).to(orig_dtype)
            return out, tensor2, tensor3
        # Pass-through
        return tensor1, tensor2, tensor3


class UnfusedDotProductAttention(torch.nn.Module):
    """Parallel attention w/o QKV and Proj Gemms
    BMM1 -> softmax + dropout -> BMM2
    """

    def __init__(
        self,
        softmax_scale: float,
        attention_type: str = "self",
        attention_dropout: float = 0.0,
        attention_dropout_ctx: Optional[Callable] = nullcontext,
        layer_number: Optional[int] = None,
        softmax_type: str = "vanilla",
        return_max_logit: Optional[bool] = False,
    ) -> None:
        super().__init__()

        self.softmax_scale = softmax_scale
        self.attention_type = attention_type
        self.attention_dropout_ctx = attention_dropout_ctx
        self.layer_number = layer_number
        self.softmax_type = softmax_type
        self.return_max_logit = return_max_logit

        def mask_func(x, y):
            return (
                export.onnx_attention_mask_func(x, y)
                if is_in_onnx_export_mode()
                else attention_mask_func(x, y)
            )

        self.mask_func = mask_func
        self.scale_mask_softmax = FusedScaleMaskSoftmax(mask_func)

        # Dropout. Note that for a single iteration, this layer will generate
        # different outputs on different number of parallel partitions but
        # on average it should not be partition dependent.
        self.attention_dropout = torch.nn.Dropout(attention_dropout)

        # An FP16 training trick required for certain GPT-like models.
        self.apply_qk_layer_scaling = (
            bool(int(os.getenv("NVTE_APPLY_QK_LAYER_SCALING", "0"))) and layer_number is not None
        )

    def fast_setattr(self, name: str, value: Any) -> None:
        """Fast attribute set for non-parameter fields."""
        self.__dict__[name] = value

    def forward(self, *args, fp8: bool = False, fp8_output: bool = False, **kwargs) -> torch.Tensor:
        """Unfused attention fprop; see `_forward` for the argument list.

        FP8 (emulation and/or Float8Tensor output) is not supported under
        torch.compile -- run the backend as an eager island in that case.
        """
        if fp8 or fp8_output:
            return self._forward_eager(*args, fp8=fp8, fp8_output=fp8_output, **kwargs)
        return self._forward(*args, fp8=False, fp8_output=False, **kwargs)

    @no_torch_dynamo()
    def _forward_eager(self, *args, **kwargs) -> torch.Tensor:
        """Eager-only (dynamo-disabled) wrapper around `_forward`."""
        return self._forward(*args, **kwargs)

    def _forward(
        self,
        _alibi_cache: Dict[str, Any],
        query_layer: torch.Tensor,
        key_layer: torch.Tensor,
        value_layer: torch.Tensor,
        qkv_layout: str = "sbh3d",
        cu_seqlens_q: Optional[torch.Tensor] = None,  # pylint: disable=unused-argument
        cu_seqlens_kv: Optional[torch.Tensor] = None,  # pylint: disable=unused-argument
        max_seqlen_q: Optional[torch.Tensor] = None,  # pylint: disable=unused-argument
        max_seqlen_kv: Optional[torch.Tensor] = None,  # pylint: disable=unused-argument
        attn_mask_type: str = "causal",
        attention_mask: Optional[Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]] = None,
        window_size: Optional[Tuple[int, int]] = None,
        bottom_right_diagonal: Optional[bool] = None,
        softcap: float = 0.0,
        core_attention_bias_type: str = "no_bias",
        core_attention_bias: Optional[torch.Tensor] = None,
        alibi_slopes: Optional[torch.Tensor] = None,
        inference_params: Optional[InferenceParams] = None,
        softmax_offset: torch.Tensor = None,
        fp8: bool = False,
        fp8_meta: Optional[Dict[str, Any]] = None,
        quantizers=None,
        fp8_output: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """Unfused attention fprop"""
        assert (
            qkv_layout in QKVLayouts
        ), f"UnfusedDotProductAttention does not support qkv_layout = {qkv_layout}!"

        # get q_format and kv_format for training and inference
        qkv_format, q_format, _ = dpa_utils.get_qkv_format(qkv_layout, inference_params)
        if inference_params is not None and inference_params.is_paged:
            key_layer, value_layer = inference_params.convert_paged_to_nonpaged(self.layer_number)

        # Token count for the thd output conversion (ConvertBSHDtoTHD) below.
        # Captured here, before any layout conversion, because when the query
        # enters in thd layout (qkv_format "thd" for training or "thd_2bshd" for
        # inference) shape[0] is the total query token count. Deriving it later
        # via cu_seqlens_q[-1].item() would sync with the GPU and break
        # torch.compile + cudagraphs (unbacked SymInt).
        total_tokens_q = query_layer.shape[0] if q_format == "thd" else None

        # convert to sbhd
        # training: bshd, thd
        # inference: bshd, sbhd_2bshd, thd_2bshd
        if qkv_format == "bshd":
            # convert to sbhd and use sbhd implementation for now
            query_layer, key_layer, value_layer = [
                x.transpose(0, 1) for x in [query_layer, key_layer, value_layer]
            ]
        if qkv_format == "sbhd_2bshd":
            key_layer, value_layer = [x.transpose(0, 1) for x in [key_layer, value_layer]]

        if qkv_format == "thd_2bshd":
            batch_size = key_layer.shape[0]
            query_layer = convert_thd_to_bshd(
                query_layer,
                cu_seqlens_q,
                batch_size,
                inference_params.max_ctx_len,
            )
            query_layer, key_layer, value_layer = [
                x.transpose(0, 1) for x in [query_layer, key_layer, value_layer]
            ]
        if qkv_format == "thd":
            assert cu_seqlens_q is not None and cu_seqlens_kv is not None
            assert max_seqlen_q is not None and max_seqlen_kv is not None
            query_layer = ConvertTHDtoBSHD.apply(
                query_layer,
                cu_seqlens_q,
                max_seqlen_q,
            )
            key_layer, value_layer = [
                ConvertTHDtoBSHD.apply(
                    x,
                    cu_seqlens_kv,
                    max_seqlen_kv,
                )
                for x in [key_layer, value_layer]
            ]
            query_layer, key_layer, value_layer = [
                x.transpose(0, 1).contiguous() for x in [query_layer, key_layer, value_layer]
            ]

        batch_size, max_seqlen_q, max_seqlen_kv = (
            query_layer.shape[1],
            query_layer.shape[0],
            key_layer.shape[0],
        )

        if "padding" in attn_mask_type and attention_mask is None:
            attention_mask = dpa_utils.get_padding_mask(
                batch_size,
                cu_seqlens_q,
                cu_seqlens_kv,
                max_seqlen_q,
                max_seqlen_kv,
                self.attention_type,
            )
        attn_mask_type, attention_mask, actual_seqlens_q, actual_seqlens_kv = (
            dpa_utils.get_full_mask(
                max_seqlen_q,
                max_seqlen_kv,
                attn_mask_type=attn_mask_type,
                attention_mask=attention_mask,
                window_size=window_size,
                attention_type=self.attention_type,
                bottom_right_alignment=(
                    attn_mask_type not in ["causal", "padding_causal"]
                    if bottom_right_diagonal is None
                    else bottom_right_diagonal
                ),
            )
        )

        apply_qk_layer_scaling = self.apply_qk_layer_scaling and key_layer.dtype == torch.float16

        # [b, h, sq, sk]
        output_size = (
            query_layer.size(1),
            query_layer.size(2),
            query_layer.size(0),
            key_layer.size(0),
        )

        if key_layer.shape[2] != query_layer.shape[2]:
            assert (
                query_layer.shape[2] % key_layer.shape[2] == 0
            ), "The number of attention heads must be divisible by the number of GQA groups!"
            key_layer = key_layer.repeat_interleave(
                int(query_layer.shape[2] / key_layer.shape[2]), dim=2
            )
            value_layer = value_layer.repeat_interleave(
                int(query_layer.shape[2] / value_layer.shape[2]), dim=2
            )

        # preallocting result tensor: [b * h, sq, sk]
        matmul_result = torch.empty(
            output_size[0] * output_size[1],
            output_size[2],
            output_size[3],
            dtype=query_layer.dtype,
            device=torch.cuda.current_device(),
        )

        scale = self.softmax_scale
        if apply_qk_layer_scaling:
            scale /= self.layer_number

        if fp8:
            # get fp8 recipe for DPA
            fp8_recipe = FP8GlobalStateManager.get_fp8_recipe()
            if fp8_meta is not None and fp8_meta.get("local_recipes", None) is not None:
                fp8_recipe = fp8_meta["local_recipes"][0]
            # get quantizers from DPA; all Nones if not fp8
            QKV_quantizer, O_quantizer, S_quantizer, dQKV_quantizer, dO_quantizer, dP_quantizer = (
                dpa_utils.get_attention_quantizers(fp8, quantizers)
            )
            # S/dP are forced to use DS quantizers in DPA.init_fp8_metadata; revert them here for true CS emulation
            if fp8_recipe.float8_current_scaling():
                S_quantizer = Float8CurrentScalingQuantizer(
                    fp8_dtype=S_quantizer.dtype, device=te_device_type()
                )
                dP_quantizer = Float8CurrentScalingQuantizer(
                    fp8_dtype=dP_quantizer.dtype, device=te_device_type()
                )
            # disable swizzle for MXFP8Quantizer
            for quantizer in [
                QKV_quantizer,
                O_quantizer,
                S_quantizer,
                dQKV_quantizer,
                dO_quantizer,
                dP_quantizer,
            ]:
                if isinstance(quantizer, MXFP8Quantizer):
                    quantizer.optimize_for_gemm = False
                    quantizer.internal = False

            # q, k, v are in sbhd after previous reshaping
            # quantize and dequantize QKV to emulate FP8
            query_layer, key_layer, value_layer = FP8EmulationFunc.apply(
                query_layer,
                key_layer,
                value_layer,
                QKV_quantizer,
                "QKV_quantizer",
                "sbhd_sbhd_sbhd",
            )
            # quantize and dequantize dQKV to emulate FP8
            query_layer, key_layer, value_layer = FP8EmulationFunc.apply(
                query_layer,
                key_layer,
                value_layer,
                dQKV_quantizer,
                "dQKV_quantizer",
                "sbhd_sbhd_sbhd",
            )

        # [sq, b, h, d] -> [sq, b * h, d]
        query_layer = query_layer.reshape(output_size[2], output_size[0] * output_size[1], -1)
        # [sk, b, h, d] -> [sk, b * h, d]
        key_layer = key_layer.reshape(output_size[3], output_size[0] * output_size[1], -1)

        # Raw attention scores. [b * h, sq, sk]
        # `post_scale_bias`/ALiBi are deferred until after the softcap below; see the cap.
        deferred_bias = None
        if core_attention_bias_type == "no_bias":
            matmul_result = torch.baddbmm(
                matmul_result,
                query_layer.transpose(0, 1),  # [b * h, sq, d]
                key_layer.transpose(0, 1).transpose(1, 2),  # [b * h, d, sk]
                beta=0.0,
                alpha=scale,
            ).view(*output_size)

        elif core_attention_bias_type == "pre_scale_bias":
            assert core_attention_bias is not None, "core_attention_bias should not be None!"
            matmul_result = torch.bmm(
                query_layer.transpose(0, 1),  # [b * h, sq, d]
                key_layer.transpose(0, 1).transpose(1, 2),  # [b * h, d, sk]
            )
            matmul_result = matmul_result.view(*output_size) + core_attention_bias
            matmul_result *= scale

        elif core_attention_bias_type in ["post_scale_bias", "alibi"]:
            if core_attention_bias_type == "post_scale_bias":
                assert core_attention_bias is not None, "core_attention_bias should not be None!"
            if core_attention_bias_type == "alibi":
                _, core_attention_bias = dpa_utils.get_alibi(
                    _alibi_cache,
                    output_size[1],
                    output_size[2],
                    output_size[3],
                    actual_seqlens_q=actual_seqlens_q if "padding" in attn_mask_type else None,
                    actual_seqlens_kv=actual_seqlens_kv if "padding" in attn_mask_type else None,
                    alibi_slopes=alibi_slopes,
                    bottom_right_alignment=(
                        attn_mask_type not in ["causal", "padding_causal"]
                        if bottom_right_diagonal is None
                        else bottom_right_diagonal
                    ),
                )
            matmul_result = torch.baddbmm(
                matmul_result,
                query_layer.transpose(0, 1),  # [b * h, sq, d]
                key_layer.transpose(0, 1).transpose(1, 2),  # [b * h, d, sk]
                beta=0.0,
                alpha=scale,
            )
            matmul_result = matmul_result.view(*output_size)
            deferred_bias = core_attention_bias

        # The cap lands on the scaled logits before `post_scale_bias`/ALiBi: FA2 caps right
        # after the QK^T gemm and adds ALiBi afterwards, so capping those would diverge from it.
        # `pre_scale_bias` is folded in before the scaling, so it stays inside the cap. qk layer
        # scaling defers the layer_number factor to the softmax below, so divide it out here.
        if softcap != 0.0:
            cap = softcap / self.layer_number if apply_qk_layer_scaling else softcap
            matmul_result = cap * torch.tanh(matmul_result / cap)

        if deferred_bias is not None:
            matmul_result = (matmul_result + deferred_bias).to(dtype=query_layer.dtype)

        if fp8:
            # quantize and dequantize dP to emulate FP8
            matmul_result, *_ = FP8EmulationFunc.apply(
                matmul_result, None, None, dP_quantizer, "dP_quantizer", None
            )

        # max attention score
        max_logit = None
        if self.return_max_logit:
            # matmul_result [b, h, sq, dk], max_logit [h]
            max_logit = matmul_result
            if attn_mask_type != "no_mask":
                max_logit = self.mask_func(matmul_result, attention_mask)
            max_logit = torch.amax(max_logit, dim=(0, 2, 3))

        # add attention sink to the last column: [b, h, sq, sk+1]
        if self.softmax_type != "vanilla":
            matmul_result = torch.cat(
                [
                    matmul_result,
                    softmax_offset.to(dtype=matmul_result.dtype).expand(
                        matmul_result.size(0), -1, matmul_result.size(2), -1
                    ),
                ],
                dim=-1,
            )
            attention_mask = F.pad(attention_mask, (0, 1), mode="constant", value=False)
            attn_mask_type = "arbitrary"

        # attention scores and attention mask
        softmax_scale = self.layer_number if apply_qk_layer_scaling else None
        attention_probs = self.scale_mask_softmax(
            matmul_result,
            attention_mask,
            attn_mask_type,
            softmax_scale,
            overwrite_output_grads=not any(
                (
                    self.attention_dropout._forward_hooks,
                    self.attention_dropout._forward_pre_hooks,
                    self.attention_dropout._backward_hooks,
                    self.attention_dropout._backward_pre_hooks,
                )
            ),
        )

        # mask out the pad positions in softmax results, mostly for the rows (pad tokens from q)
        # the columns (pad tokens from k) are already zeroed out during softmax
        if "padding" in attn_mask_type:
            attention_probs = attention_probs.masked_fill(attention_mask, 0)

        # remove attention sink: [b, h, sq, sk]
        if self.softmax_type != "vanilla":
            attention_probs = attention_probs[..., :-1]

        # This is actually dropping out entire tokens to attend to, which might
        # seem a bit unusual, but is taken from the original Transformer paper.
        with self.attention_dropout_ctx():
            attention_probs = self.attention_dropout(attention_probs)

        # value_layer -> context layer.
        # [sk, b, h, d] --> [b, h, sq, d]
        output_size = (
            value_layer.size(1),
            value_layer.size(2),
            query_layer.size(0),
            value_layer.size(3),
        )

        # change view [sk, b * h, d]
        value_layer = value_layer.reshape(value_layer.size(0), output_size[0] * output_size[1], -1)

        # change view [b * h, sq, sk]
        attention_probs = attention_probs.view(output_size[0] * output_size[1], output_size[2], -1)

        if fp8:
            # quantize and dequantize S to emulate FP8
            attention_probs, *_ = FP8EmulationFunc.apply(
                attention_probs, None, None, S_quantizer, "S_quantizer", None
            )

        # matmul: [b * h, sq, d]
        context_layer = torch.bmm(attention_probs, value_layer.transpose(0, 1))

        # change view [b, h, sq, d]
        context_layer = context_layer.view(*output_size)

        if q_format == "sbhd":
            # [b, h, sq, d] --> [sq, b, h, d]
            context_layer = context_layer.permute(2, 0, 1, 3).contiguous()

            # [sq, b, h, d] --> [sq, b, hd]
            context_layer = context_layer.view(max_seqlen_q, batch_size, -1)

        if q_format == "bshd":
            # [b, h, sq, d] --> [b, sq, h, d]
            context_layer = context_layer.permute(0, 2, 1, 3).contiguous()

            # [b, sq, h, d] --> [b, sq, hd]
            context_layer = context_layer.view(batch_size, max_seqlen_q, -1)

        if q_format == "thd":
            # [b, h, sq, d] --> [b, sq, h, d]
            context_layer = context_layer.permute(0, 2, 1, 3).contiguous()

            # [b, sq, h, d] --> [tq, h, d]
            context_layer = ConvertBSHDtoTHD.apply(
                context_layer,
                cu_seqlens_q,
                total_tokens_q,
            )

            # [tq, h, d] --> [tq, hd]
            context_layer = context_layer.view(context_layer.shape[0], -1)

        if fp8:
            # quantize and dequantize O to emulate FP8
            context_layer, *_ = FP8EmulationFunc.apply(
                context_layer, None, None, O_quantizer, "O_quantizer", None
            )
            # quantize and dequantize dO to emulate FP8
            context_layer, *_ = FP8EmulationFunc.apply(
                context_layer, None, None, dO_quantizer, "dO_quantizer", None
            )

            # quantize O
            if fp8_output:
                context_layer = O_quantizer(context_layer)

        if self.return_max_logit:
            return context_layer, max_logit

        return context_layer


class _PrepareQKVForFA(torch.autograd.Function):
    """This class converts QKV from interleaved (s, b, ...) layout
    to separate contiguous q, k, v tensors in (b, s, ...) layout."""

    @staticmethod
    def forward(
        _ctx: torch.autograd.function.FunctionCtx,  # unused
        query_layer: torch.Tensor,
        key_layer: torch.Tensor,
        value_layer: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # pylint: disable=missing-function-docstring
        # All inputs received are non-contiguous tensors.
        # The `query_layer` tensor is used to access the
        # full memory region of the QKV tensor.
        qkv = fa_prepare_fwd(query_layer)
        q, k, v = split_tensor_along_dim(qkv, 0, 3)
        query_layer = torch.squeeze(q, 0)
        key_layer = torch.squeeze(k, 0)
        value_layer = torch.squeeze(v, 0)
        return query_layer, key_layer, value_layer

    @staticmethod
    def backward(
        _ctx: torch.autograd.function.FunctionCtx,  # unused
        dq: torch.Tensor,
        dk: torch.Tensor,
        dv: torch.Tensor,
    ) -> Tuple[Union[torch.Tensor, None], ...]:
        # pylint: disable=missing-function-docstring
        dqkv = fa_prepare_bwd(dq, dk, dv)
        dq, dk, dv = split_tensor_along_dim(dqkv, -1, 3)
        return dq, dk, dv


def _unalias_cu_seqlens(cu_q: torch.Tensor, cu_kv: torch.Tensor):
    """Copy kv's cumulative sequence lengths when they are q's as well.

    Self attention passes one tensor for both, and flash-attn forwards them to
    two inputs of the same autograd.Function -- which dynamo cannot trace. In
    eager the duplicate is harmless, so nothing is copied there.
    """
    if cu_q is cu_kv and torch.compiler.is_compiling():
        return cu_q, cu_kv.clone()
    return cu_q, cu_kv


def _mask_thd_padding(tensor: torch.Tensor, padding_mask: torch.Tensor) -> torch.Tensor:
    """Return ``tensor`` with invalid THD token positions zeroed."""
    mask = padding_mask.view(padding_mask.shape[0], *([1] * (tensor.ndim - 1)))
    return tensor.masked_fill(mask, 0)


class _MaskTHDPaddingGrad(torch.autograd.Function):
    """Identity in forward and zero THD padding positions in backward.

    FA3 and FA4 may leave padding positions unwritten in their gradient buffers.
    Keeping the forward as an identity avoids copying Q/K/V, while the custom
    backward guarantees zero padding positions before gradients reach the caller.
    """

    @staticmethod
    def forward(ctx, tensor: torch.Tensor, padding_mask: torch.Tensor) -> torch.Tensor:
        """Save the padding mask and return the input without copying."""
        ctx.save_for_backward(padding_mask)
        return tensor

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        """Zero padding positions before propagating the input gradient."""
        (padding_mask,) = ctx.saved_tensors
        return _mask_thd_padding(grad_output, padding_mask), None


class FlashAttention(torch.nn.Module):
    """Dot product attention, using HazyResearch flash-attn package:
    https://github.com/Dao-AILab/flash-attention
    """

    def __init__(
        self,
        softmax_scale: float,
        attention_dropout: float = 0.0,
        attention_dropout_ctx: Optional[Callable] = nullcontext,
        attention_type: str = "self",
        layer_number: Optional[int] = None,
        deterministic: bool = False,
    ) -> None:
        super().__init__()

        if fa_utils.is_installed:
            assert (
                fa_utils.version >= fa_utils.version_required
            ), f"FlashAttention minimum version {fa_utils.version_required} is required."
            assert (
                fa_utils.version < fa_utils.max_version
            ), f"FlashAttention versions before {fa_utils.max_version} are supported."

        self.softmax_scale = softmax_scale
        self.attention_dropout_ctx = attention_dropout_ctx
        self.attention_dropout = attention_dropout
        self.attention_type = attention_type
        self.layer_number = 1 if layer_number is None else layer_number
        self.deterministic = deterministic
        self.logger = logging.getLogger("FlashAttention")
        if attn_log._is_logging_setup is False:
            attn_log.setup_logging()
        self.logger.setLevel(attn_log._log_level)
        if not self.logger.hasHandlers():
            self.logger.addHandler(attn_log._stream_handler)

    def forward(
        self,
        query_layer: torch.Tensor,
        key_layer: torch.Tensor,
        value_layer: torch.Tensor,
        attention_mask: Optional[Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]] = None,
        qkv_layout: str = "sbh3d",
        cu_seqlens_q: Optional[torch.Tensor] = None,
        cu_seqlens_kv: Optional[torch.Tensor] = None,
        max_seqlen_q: Optional[int] = None,
        max_seqlen_kv: Optional[int] = None,
        attn_mask_type: str = "causal",
        window_size: Optional[Tuple[int, int]] = None,
        softcap: float = 0.0,
        alibi_slopes: Optional[torch.Tensor] = None,
        cp_group: Optional[Union[dist_group_type, List[dist_group_type]]] = None,
        cp_global_ranks: List[int] = None,
        cp_stream: torch.cuda.Stream = None,
        cp_comm_type: str = "p2p",
        fp8: bool = False,
        fp8_meta: Optional[Dict[str, Any]] = None,
        quantizers=None,
        pad_between_seqs: Optional[bool] = False,
        inference_params: Optional[InferenceParams] = None,
        flash_attention_backend: Optional[PkgVersion] = PkgVersion("0"),
        fp8_output: bool = False,
        num_splits: Optional[int] = 1,
        cu_seqlens_q_padded: Optional[torch.Tensor] = None,
        cu_seqlens_kv_padded: Optional[torch.Tensor] = None,
        load_balancing_strategy=CPLoadBalancingStrategy.DUAL_CHUNK_SWAP,
    ) -> torch.Tensor:
        """flash-attn fprop"""

        assert all(
            x.dtype in [torch.float16, torch.bfloat16] or isinstance(x, Float8Tensor)
            for x in [query_layer, key_layer, value_layer]
        ), "FlashAttention only supports FP16 and BF16 data types, or Float8Tensors."
        assert all(
            x.device.type == te_device_type() for x in (query_layer, key_layer, value_layer)
        ), f"FlashAttention currently only supports {te_device_type()} tensors."
        assert (
            qkv_layout in QKVLayouts
        ), f"FlashAttention does not support qkv_layout = {qkv_layout}!"

        cp_size = 1
        if isinstance(cp_group, dist_group_type):
            cp_size = get_distributed_world_size(cp_group)
        elif isinstance(cp_group, list):
            for group in cp_group:
                cp_size *= get_distributed_world_size(group)
        context_parallel = cp_size > 1

        # get q_format and kv_format for training and inference
        qkv_format, q_format, kv_format = dpa_utils.get_qkv_format(qkv_layout, inference_params)

        # convert q, k, v to bshd if they are in sbhd; qkv_format doesn't change
        if all(not isinstance(x, Float8Tensor) for x in [query_layer, key_layer, value_layer]):
            if qkv_format == "sbhd":
                # For now just 128, will make it more general in the future
                if (
                    query_layer.shape[-1] == 128
                    and query_layer.shape[0] * query_layer.shape[1] >= 512
                    and qkv_layout == "sbh3d"
                ):
                    query_layer, key_layer, value_layer = _PrepareQKVForFA.apply(
                        query_layer, key_layer, value_layer
                    )
                else:
                    query_layer, key_layer, value_layer = [
                        x.transpose(0, 1).contiguous()
                        for x in (query_layer, key_layer, value_layer)
                    ]
            elif q_format == "sbhd" and kv_format == "bshd":
                query_layer = query_layer.transpose(0, 1).contiguous()
            if context_parallel:
                query_layer, key_layer, value_layer = [
                    x.contiguous() for x in (query_layer, key_layer, value_layer)
                ]
        else:
            if qkv_format == "sbhd":
                query_layer._data, key_layer._data, value_layer._data = [
                    x.transpose(0, 1).contiguous()
                    for x in (query_layer._data, key_layer._data, value_layer._data)
                ]
                query_layer, key_layer, value_layer = [
                    Float8Tensor.make_like(x, data=x._data, shape=x._data.shape)
                    for x in (query_layer, key_layer, value_layer)
                ]
            elif q_format == "sbhd" and kv_format == "bshd":
                query_layer._data = query_layer._data.transpose(0, 1).contiguous()
                query_layer = Float8Tensor.make_like(
                    query_layer, data=query_layer._data, shape=query_layer._data.shape
                )
            if context_parallel:
                query_layer._data, key_layer._data, value_layer._data = [
                    x.contiguous() for x in (query_layer._data, key_layer._data, value_layer._data)
                ]

        if is_cpu_offload_enabled():
            start_offload(query_layer, key_layer, value_layer, offload_base_tensor=True)

        # get batch_size, max_seqlen and cu_seqlens
        batch_size, context_len = None, None
        if inference_params is None:
            if qkv_format in ["sbhd", "bshd"]:
                batch_size = query_layer.shape[0]
                max_seqlen_q, max_seqlen_kv = query_layer.shape[1], key_layer.shape[1]
                max_seqlen_q *= cp_size
                max_seqlen_kv *= cp_size

                if "padding" in attn_mask_type:
                    assert (
                        not context_parallel
                    ), "Padding mask not supported with context parallelism!"

                    # [b * s, h, d]
                    query_layer, key_layer, value_layer = [
                        x.reshape(x.shape[0] * x.shape[1], *x.shape[2:])
                        for x in [query_layer, key_layer, value_layer]
                    ]

                    if self.attention_type == "self":
                        assert (
                            max_seqlen_q == max_seqlen_kv
                        ), "Maximum sequence length for Q and KV should be the same."
                        if cu_seqlens_q is None:
                            assert (
                                attention_mask is not None
                            ), "Please provide attention_mask for padding!"
                            cu_seqlens_q, indices_q = dpa_utils.get_cu_seqlens_and_indices(
                                attention_mask
                            )
                        else:
                            indices_q = dpa_utils.get_indices(max_seqlen_q, cu_seqlens_q)
                        cu_seqlens_kv = cu_seqlens_q
                        query_layer, key_layer, value_layer = dpa_utils.PackTensors.apply(
                            indices_q, query_layer, key_layer, value_layer
                        )
                    else:
                        if cu_seqlens_q is None or cu_seqlens_kv is None:
                            assert (
                                attention_mask is not None
                            ), "Please provide attention_mask for padding!"
                            cu_seqlens_q, indices_q = dpa_utils.get_cu_seqlens_and_indices(
                                attention_mask[0]
                            )
                            cu_seqlens_kv, indices_kv = dpa_utils.get_cu_seqlens_and_indices(
                                attention_mask[1]
                            )
                        else:
                            indices_q = dpa_utils.get_indices(max_seqlen_q, cu_seqlens_q)
                            indices_kv = dpa_utils.get_indices(max_seqlen_kv, cu_seqlens_kv)
                        query_layer = dpa_utils.PackTensors.apply(indices_q, query_layer)
                        key_layer, value_layer = dpa_utils.PackTensors.apply(
                            indices_kv, key_layer, value_layer
                        )
                else:
                    # Cumulative sequence lengths for unpadded data
                    if cu_seqlens_q is None:
                        cu_seqlens_q = dpa_utils.get_full_cu_seqlens(
                            batch_size,
                            max_seqlen_q,
                            query_layer.device,
                        )
                    if cu_seqlens_kv is None:
                        cu_seqlens_kv = dpa_utils.get_full_cu_seqlens(
                            batch_size,
                            max_seqlen_kv,
                            key_layer.device,
                        )
            elif qkv_format == "thd":
                assert (
                    cu_seqlens_q is not None and cu_seqlens_kv is not None
                ), "cu_seqlens_q and cu_seqlens_kv can not be None when qkv_format = thd!"
                if max_seqlen_q is None:
                    seqlens_q = cu_seqlens_q[1:] - cu_seqlens_q[:-1]
                    max_seqlen_q = seqlens_q.max().item()
                if max_seqlen_kv is None:
                    seqlens_kv = cu_seqlens_kv[1:] - cu_seqlens_kv[:-1]
                    max_seqlen_kv = seqlens_kv.max().item()
        else:
            if qkv_format in ["sbhd_2bshd", "bshd"]:
                # q is in bshd in both cases from conversion above or the original input
                batch_size, context_len = query_layer.shape[:2]
                cu_seqlens_q = cu_seqlens_q[: batch_size + 1]
                cu_seqlens_kv = cu_seqlens_kv[: batch_size + 1]
                # convert from bshd to thd_2bshd for flash_attn_varlen_func/_with_kvcache;
                # kernel assumes tensor is contiguous
                if isinstance(query_layer, Float8Tensor):
                    query_layer._data = convert_bshd_to_thd(
                        query_layer._data,
                        cu_seqlens_q,
                        batch_size * context_len,
                    )
                    query_layer = Float8Tensor.make_like(
                        query_layer, data=query_layer._data, shape=query_layer._data.shape
                    )
                else:
                    query_layer = convert_bshd_to_thd(
                        query_layer,
                        cu_seqlens_q,
                        batch_size * context_len,
                    )

        # FA4 prereleases such as 4.0.0b8 sort below 4.0.0, so key off the major
        # version instead of a stable-version range check when selecting the API.
        use_flash_attn_4 = (
            flash_attention_backend is not None and flash_attention_backend.major == 4
        )
        use_flash_attn_3 = (
            flash_attention_backend is not None and flash_attention_backend.major == 3
        )
        q_padding_mask = None
        if pad_between_seqs and qkv_format == "thd" and not context_parallel:
            assert cu_seqlens_q_padded is not None and cu_seqlens_kv_padded is not None, (
                "cu_seqlens_q_padded and cu_seqlens_kv_padded are required when "
                "pad_between_seqs=True"
            )
            q_padding_mask = dpa_utils.get_thd_padding_mask(
                query_layer.shape[0], cu_seqlens_q, cu_seqlens_q_padded
            )
            kv_padding_mask = dpa_utils.get_thd_padding_mask(
                key_layer.shape[0], cu_seqlens_kv, cu_seqlens_kv_padded
            )
            query_layer = _MaskTHDPaddingGrad.apply(query_layer, q_padding_mask)
            key_layer = _MaskTHDPaddingGrad.apply(key_layer, kv_padding_mask)
            value_layer = _MaskTHDPaddingGrad.apply(value_layer, kv_padding_mask)
        if (
            use_flash_attn_4
            and (10, 0) <= get_device_compute_capability() < (12, 0)
            and query_layer.shape[-1] == key_layer.shape[-1] == value_layer.shape[-1] == 256
            and all(not isinstance(x, Float8Tensor) for x in [query_layer, key_layer, value_layer])
            and any(not x.is_contiguous() for x in [query_layer, key_layer, value_layer])
        ):
            # FA4 D=256 SM10x kernels need packed K/V views materialized, even
            # when the last dimension is contiguous.
            query_layer, key_layer, value_layer = [
                x.contiguous() for x in (query_layer, key_layer, value_layer)
            ]
        if context_parallel and all(
            not isinstance(x, Float8Tensor) for x in [query_layer, key_layer, value_layer]
        ):
            assert (
                alibi_slopes is None
            ), "Alibi slope bias addition is not supported with context parallelism."
            if use_flash_attn_3 and softcap != 0.0:
                raise NotImplementedError(
                    "softcap is not supported by the FlashAttention 3 backend in context "
                    "parallel. Please use FlashAttention 2 (>= 2.6.0) for softcap support."
                )
            with self.attention_dropout_ctx():
                output = attn_forward_func_with_cp(
                    self.training,
                    query_layer,
                    key_layer,
                    value_layer,
                    cu_seqlens_q,
                    cu_seqlens_kv,
                    max_seqlen_q,
                    max_seqlen_kv,
                    (
                        cu_seqlens_q_padded
                        if pad_between_seqs
                        else (cu_seqlens_q if qkv_format == "thd" else None)
                    ),
                    (
                        cu_seqlens_kv_padded
                        if pad_between_seqs
                        else (cu_seqlens_kv if qkv_format == "thd" else None)
                    ),
                    self.attention_dropout if self.training else 0.0,
                    cp_group,
                    cp_global_ranks,
                    cp_stream,
                    cp_comm_type,
                    softmax_scale=self.softmax_scale,
                    qkv_format="bshd" if qkv_format == "sbhd" else qkv_format,
                    attn_mask_type=attn_mask_type,
                    deterministic=self.deterministic,
                    window_size=window_size,
                    softcap=softcap,
                    quantizers=quantizers,
                    pad_between_seqs=pad_between_seqs,
                    use_flash_attn_3=use_flash_attn_3,
                    use_flash_attn_4=use_flash_attn_4,
                    fp8_output=fp8_output,
                    load_balancing_strategy=load_balancing_strategy,
                )
        else:
            if is_cpu_offload_enabled():
                mark_activation_offload(
                    query_layer, key_layer, value_layer, cu_seqlens_q, cu_seqlens_kv
                )

            with self.attention_dropout_ctx():
                #       | API                     | use cases
                # ----------------------------------------------------------------------
                # FA v2 | flash_attn_func         | bshd/sbhd + not padding
                #       | flash_attn_varlen_func  | bshd/sbhd + padding
                #       |                         | thd + padding
                #       |                         | KV cache (not-paged/paged), i.e.
                #       |                         |     bshd/sbhd/thd + padding
                # FA v3 | flash_attn_func         | bshd/sbhd + not padding
                #       | flash_attn_varlen_func  | bshd/sbhd + padding
                #       |                         | thd + padding
                #       | flash_attn_with_kvcache | KV cache (not-paged/paged), i.e.
                #       |                         |     bshd/sbhd/thd + padding
                # FA v4 | flash_attn_func         | bshd/sbhd + not padding
                #       | flash_attn_varlen_func  | bshd/sbhd + padding
                #       |                         | thd + padding
                fa_optional_forward_args_thd = []
                if qkv_format in ["bshd", "sbhd"] and "padding" not in attn_mask_type:
                    func = None
                    if use_flash_attn_4:
                        func = flash_attn_func_v4
                    elif use_flash_attn_3:
                        func = flash_attn_func_v3
                    else:
                        func = flash_attn_func
                else:
                    if use_flash_attn_4:
                        func = flash_attn_varlen_func_v4
                    elif not use_flash_attn_3:
                        func = flash_attn_varlen_func
                    elif inference_params is None:
                        func = flash_attn_varlen_func_v3  # pylint: disable=possibly-used-before-assignment
                    else:
                        func = flash_attn_with_kvcache_v3  # pylint: disable=possibly-used-before-assignment
                    if not use_flash_attn_4 and (not use_flash_attn_3 or inference_params is None):
                        cu_q, cu_kv = _unalias_cu_seqlens(
                            cu_seqlens_q_padded if pad_between_seqs else cu_seqlens_q,
                            cu_seqlens_kv_padded if pad_between_seqs else cu_seqlens_kv,
                        )
                        fa_optional_forward_args_thd.append(cu_q)
                        fa_optional_forward_args_thd.append(cu_kv)
                        fa_optional_forward_args_thd.append(max_seqlen_q)
                        fa_optional_forward_args_thd.append(max_seqlen_kv)
                if use_flash_attn_4:
                    fa_4_optional_forward_kwargs = {
                        "window_size": window_size,
                        "num_splits": num_splits,
                    }
                    if inference_params is None:
                        fa_4_optional_forward_kwargs["deterministic"] = self.deterministic
                    if func is flash_attn_varlen_func_v4:
                        cu_q, cu_kv = _unalias_cu_seqlens(
                            cu_seqlens_q_padded if pad_between_seqs else cu_seqlens_q,
                            cu_seqlens_kv_padded if pad_between_seqs else cu_seqlens_kv,
                        )
                        fa_4_optional_forward_kwargs["cu_seqlens_q"] = cu_q
                        fa_4_optional_forward_kwargs["cu_seqlens_k"] = cu_kv
                        fa_4_optional_forward_kwargs["max_seqlen_q"] = max_seqlen_q
                        fa_4_optional_forward_kwargs["max_seqlen_k"] = max_seqlen_kv
                        if pad_between_seqs:
                            fa_4_optional_forward_kwargs["seqused_q"] = (
                                cu_seqlens_q[1:] - cu_seqlens_q[:-1]
                            )
                            fa_4_optional_forward_kwargs["seqused_k"] = (
                                cu_seqlens_kv[1:] - cu_seqlens_kv[:-1]
                            )
                    output = func(
                        query_layer,
                        key_layer,
                        value_layer,
                        softmax_scale=self.softmax_scale,
                        causal="causal" in attn_mask_type,
                        **fa_4_optional_forward_kwargs,
                    )
                    if isinstance(output, (List, Tuple)):
                        output = output[0]
                    if q_padding_mask is not None:
                        output = _mask_thd_padding(output, q_padding_mask)
                elif not use_flash_attn_3:
                    fa_optional_forward_kwargs = {}
                    if fa_utils.v2_3_plus:
                        fa_optional_forward_kwargs["window_size"] = window_size
                    if fa_utils.v2_4_plus:
                        fa_optional_forward_kwargs["alibi_slopes"] = alibi_slopes
                    if fa_utils.v2_4_1_plus:
                        fa_optional_forward_kwargs["deterministic"] = self.deterministic
                    if fa_utils.v2_6_0_plus:
                        fa_optional_forward_kwargs["softcap"] = softcap
                    if inference_params is not None:
                        # use block_table kwarg to support thd_2bshd for non-paged
                        fa_optional_forward_kwargs["block_table"] = (
                            inference_params.cache_manager.page_table[:batch_size]
                            if inference_params.is_paged
                            else inference_params.cache_manager.batch_indices_post_step.unsqueeze(
                                1
                            )[:batch_size]
                        )
                    output = func(
                        query_layer,
                        key_layer,
                        value_layer,
                        *fa_optional_forward_args_thd,
                        self.attention_dropout if self.training else 0.0,
                        softmax_scale=self.softmax_scale,
                        causal="causal" in attn_mask_type,
                        **fa_optional_forward_kwargs,
                    )
                else:
                    if softcap != 0.0 and not fa_utils.fa3_supports_softcap:
                        raise NotImplementedError(
                            "softcap is not supported by the installed FlashAttention 3 build. "
                            "Please use FlashAttention 2 (>= 2.6.0) for softcap support."
                        )
                    fa_3_optional_forward_kwargs = {}
                    fa_3_optional_forward_kwargs["window_size"] = window_size
                    fa_3_optional_forward_kwargs["num_splits"] = num_splits
                    if softcap != 0.0 and fa_utils.fa3_supports_softcap:
                        # FA3 entry points are autograd functions, so this drives the backward too.
                        fa_3_optional_forward_kwargs["softcap"] = softcap
                    if pad_between_seqs:
                        fa_3_optional_forward_kwargs["seqused_q"] = (
                            cu_seqlens_q[1:] - cu_seqlens_q[:-1]
                        )
                        fa_3_optional_forward_kwargs["seqused_k"] = (
                            cu_seqlens_kv[1:] - cu_seqlens_kv[:-1]
                        )
                    if inference_params is None:
                        fa_3_optional_forward_kwargs["deterministic"] = self.deterministic
                    else:
                        fa_3_optional_forward_kwargs["cu_seqlens_q"] = cu_seqlens_q
                        fa_3_optional_forward_kwargs["max_seqlen_q"] = max_seqlen_q
                        cache_seqlens = cu_seqlens_kv[1:] - cu_seqlens_kv[:-1]
                        fa_3_optional_forward_kwargs["cache_seqlens"] = cache_seqlens
                        # flash_attn_with_kvcache accepts thd_2bshd for non-paged
                        if inference_params.is_paged:
                            fa_3_optional_forward_kwargs["page_table"] = (
                                inference_params.cache_manager.page_table[:batch_size]
                            )
                    if fp8:
                        QKV_quantizer = quantizers["scaling_fwd"][META_QKV]
                        torch_dtype = get_fp8_torch_dtype(fp8_meta["recipe"], fprop_tensor=True)
                        torch_orig_dtype = query_layer.dtype

                        def convert_to_torch_float8(tensor, dtype):
                            out = torch.Tensor().to(device=tensor.device, dtype=dtype)
                            out.set_(
                                tensor._data.untyped_storage(),
                                tensor._data.storage_offset(),
                                tensor._data.shape,
                                tensor._data.stride(),
                            )
                            return out

                        assert isinstance(key_layer, query_layer.__class__) and isinstance(
                            value_layer, query_layer.__class__
                        ), "q, k, and v must have the same type."
                        if not isinstance(query_layer, Float8Tensor):
                            query_layer, key_layer, value_layer = (
                                QKV_quantizer(x) for x in [query_layer, key_layer, value_layer]
                            )
                        batch_size = cu_seqlens_q.shape[0] - 1
                        num_heads_k = key_layer.shape[-2]
                        fa_3_optional_forward_kwargs["q_descale"] = (
                            query_layer._scale_inv.unsqueeze(0).repeat(batch_size, num_heads_k)
                        )
                        fa_3_optional_forward_kwargs["k_descale"] = key_layer._scale_inv.unsqueeze(
                            0
                        ).repeat(batch_size, num_heads_k)
                        fa_3_optional_forward_kwargs["v_descale"] = (
                            value_layer._scale_inv.unsqueeze(0).repeat(batch_size, num_heads_k)
                        )
                        query_layer, key_layer, value_layer = (
                            convert_to_torch_float8(x, torch_dtype)
                            for x in [query_layer, key_layer, value_layer]
                        )
                    try:
                        output = func(
                            query_layer,
                            key_layer,
                            value_layer,
                            *fa_optional_forward_args_thd,
                            softmax_scale=self.softmax_scale,
                            causal="causal" in attn_mask_type,
                            **fa_3_optional_forward_kwargs,
                        )
                        if isinstance(output, (List, Tuple)):
                            output = output[0]
                    except TypeError as e:
                        if fa_utils.v3_0_0_beta:
                            e.args = (
                                e.args[0]
                                + ". Please update your flash-attn v3 (beta) installation as it "
                                + "may have added more supported arguments to its API. \n"
                                + fa_utils.v3_installation_steps,
                            ) + e.args[1:]
                        raise

                    if fp8:
                        output = output.to(dtype=torch_orig_dtype)
                    if q_padding_mask is not None:
                        output = _mask_thd_padding(output, q_padding_mask)
                    if fp8 and fp8_output:
                        O_quantizer = quantizers["scaling_fwd"][META_O]
                        output = O_quantizer(output)

        if inference_params is None:
            if qkv_format in ["sbhd", "bshd"] and "padding" in attn_mask_type:
                output = dpa_utils.UnpackTensor.apply(indices_q, batch_size * max_seqlen_q, output)
        elif qkv_format in ["bshd", "sbhd_2bshd"]:
            # all KV caching cases use thd_2bshd for calculation
            # convert results back to bshd from thd_2bshd
            if isinstance(query_layer, Float8Tensor):
                output._data = convert_thd_to_bshd(
                    output._data,
                    cu_seqlens_q,
                    batch_size,
                    context_len,
                )
                output = Float8Tensor.make_like(output, data=output._data, shape=output._data.shape)
            else:
                output = convert_thd_to_bshd(
                    output,
                    cu_seqlens_q,
                    batch_size,
                    context_len,
                )

        if q_format == "sbhd":
            # (bs)hd -> bs(hd) -> sb(hd)
            if fp8 and fp8_output:
                output_data = (
                    output._data.reshape(batch_size, max_seqlen_q // cp_size, -1)
                    .transpose(0, 1)
                    .contiguous()
                )
                output = Float8Tensor.make_like(
                    output,
                    data=output_data,
                    shape=output_data.shape,
                )
            else:
                output = output.view(batch_size, max_seqlen_q // cp_size, -1).transpose(0, 1)
        elif q_format == "bshd":
            # (bs)hd -> bs(hd)
            output = output.reshape(batch_size, max_seqlen_q // cp_size, -1)
        elif q_format == "thd":
            # thd -> t(hd)
            output = output.reshape(output.shape[0], -1)

        return output.contiguous()


@dataclass(slots=True)
class FusedAttnFwdArgs:
    """Single-argument bag for the forward path of :class:`FusedAttnFunc`."""

    # --- Differentiable tensors ---
    q: Optional[TensorOrQuantized]
    k: Optional[TensorOrQuantized]
    v: Optional[TensorOrQuantized]
    attn_bias: Optional[torch.Tensor]
    softmax_offset: Optional[torch.Tensor]
    packed_qkv: Optional[torch.Tensor]
    packed_kv: Optional[torch.Tensor]

    # --- Non-differentiable tensors ---
    cu_seqlens_q: torch.Tensor
    cu_seqlens_kv: torch.Tensor
    cu_seqlens_q_padded: Optional[torch.Tensor]
    cu_seqlens_kv_padded: Optional[torch.Tensor]
    page_table_k: Optional[torch.Tensor]
    page_table_v: Optional[torch.Tensor]

    # --- Attention config ---
    is_training: bool
    max_seqlen_q: int
    max_seqlen_kv: int
    attn_scale: float
    dropout_p: float
    fast_zero_fill: bool
    qkv_layout: str
    attn_bias_type: str
    attn_mask_type: str
    softmax_type: str
    window_size: Optional[Tuple[int, int]]
    bottom_right_diagonal: Optional[bool]
    fused_attention_backend: int
    deterministic: bool
    use_FAv2_bwd: bool
    return_max_logit: bool
    rng_gen: Optional[torch.Generator]

    # --- FP8 ---
    fp8: bool
    fp8_meta: Optional[Dict[str, Any]]
    quantizers: Optional[Any]
    fp8_output: bool
    bf16_backward: bool
    layer_number: Optional[int]


@dataclass(slots=True)
class FusedAttnBwdArgs:
    """Single-argument bag for the backward path of :class:`FusedAttnFunc`."""

    # --- Saved / restored tensors (populated at backward entry) ---
    grad_output: Optional[torch.Tensor] = None
    q_fp8: Optional[TensorOrQuantized] = None
    k_fp8: Optional[TensorOrQuantized] = None
    v_fp8: Optional[TensorOrQuantized] = None
    out_fp8: Optional[TensorOrQuantized] = None
    q: Optional[torch.Tensor] = None
    k: Optional[torch.Tensor] = None
    v: Optional[torch.Tensor] = None
    packed_qkv: Optional[torch.Tensor] = None
    packed_kv: Optional[torch.Tensor] = None
    out: Optional[torch.Tensor] = None
    cu_seqlens_q: Optional[torch.Tensor] = None
    cu_seqlens_kv: Optional[torch.Tensor] = None
    cu_seqlens_q_padded: Optional[torch.Tensor] = None
    cu_seqlens_kv_padded: Optional[torch.Tensor] = None
    # cuDNN aux pack: [softmax stats, rng_state, (bias), (softmax_offset)].
    softmax_stats: Optional[torch.Tensor] = None
    rng_state: Optional[torch.Tensor] = None
    aux_bias: Optional[torch.Tensor] = None
    aux_softmax_offset: Optional[torch.Tensor] = None
    # MXFP8 causal own-block attention: per-token-scaled V (E4M3) and its exponents.
    v_token_values: Optional[torch.Tensor] = None
    v_token_exponents: Optional[torch.Tensor] = None

    # --- Attention config ---
    max_seqlen_q: Optional[int] = None
    max_seqlen_kv: Optional[int] = None
    attn_scale: Optional[float] = None
    dropout_p: Optional[float] = None
    fast_zero_fill: Optional[bool] = None
    qkv_layout: Optional[str] = None
    dqkv_layout: Optional[str] = None
    o_format: Optional[str] = None
    attn_bias_type: Optional[str] = None
    attn_mask_type: Optional[str] = None
    softmax_type: Optional[str] = None
    window_size: Optional[Tuple[int, int]] = None
    bottom_right_diagonal: Optional[bool] = None
    fused_attention_backend: Optional[int] = None
    deterministic: Optional[bool] = None
    use_FAv2_bwd: Optional[bool] = None
    nominal_dtype: Optional[torch.dtype] = None

    # --- FP8 ---
    fp8: Optional[bool] = None
    causal_own_block: Optional[bool] = None
    is_input_fp8: Optional[bool] = None
    bf16_backward: Optional[bool] = None
    qkv_type: Optional[str] = None
    qkv_scale_inv_format: Optional[str] = None
    layer_number: Optional[int] = None
    QKV_quantizer: Optional[Any] = None
    O_quantizer: Optional[Any] = None
    S_quantizer: Optional[Any] = None
    dQKV_quantizer: Optional[Any] = None
    dO_quantizer: Optional[Any] = None
    dP_quantizer: Optional[Any] = None

    def setup_saved_tensors(self, ctx: torch.autograd.function.FunctionCtx) -> None:
        """Pull saved tensors from ``ctx`` into the fields backward consumes."""
        (
            self.q_fp8,
            self.k_fp8,
            self.v_fp8,
            self.out_fp8,
            self.q,
            self.k,
            self.v,
            self.out,
            self.cu_seqlens_q,
            self.cu_seqlens_kv,
            self.cu_seqlens_q_padded,
            self.cu_seqlens_kv_padded,
            self.softmax_stats,
            self.rng_state,
            self.aux_bias,
            self.aux_softmax_offset,
            self.packed_qkv,
            self.packed_kv,
            self.v_token_values,
            self.v_token_exponents,
        ) = restore_from_func_ctx(
            ctx
        )  # pylint: disable=unbalanced-tuple-unpacking

    def aux_ctx_tensors(self) -> List[torch.Tensor]:
        """The cuDNN aux pack, in the order the forward returned it."""
        aux = [self.softmax_stats, self.rng_state]
        if self.aux_bias is not None:
            aux.append(self.aux_bias)
        if self.aux_softmax_offset is not None:
            aux.append(self.aux_softmax_offset)
        return aux


def _fused_attn_qkv(args):
    if args.q is None and args.packed_qkv is not None:
        dim = -2 if "h3d" in args.qkv_layout else -3
        return args.packed_qkv.unbind(dim)
    if args.k is None and args.packed_kv is not None:
        dim = -2 if "h2d" in args.qkv_layout else -3
        return args.q, *args.packed_kv.unbind(dim)
    return args.q, args.k, args.v


def _fused_attn_forward_impl(
    args: FusedAttnFwdArgs,
) -> Tuple[Any, Optional[torch.Tensor], Tuple[Any, ...], Dict[str, Any]]:
    """Fused attention forward.

    Returns ``(out, max_logit, tensors_to_save, ctx_attrs)``: the attention
    output, the per-head max logit (``None`` unless requested), the tensors
    backward needs and the plain metadata :func:`_fused_attn_setup_ctx` turns
    into a :class:`FusedAttnBwdArgs`. A saved tensor identical to a forward
    input / the output is replaced by ``None`` and named in
    ``ctx_attrs["saved_from"]``, so backward takes it from there instead.
    """
    q, k, v = _fused_attn_qkv(args)
    is_training = args.is_training
    fp8 = args.fp8
    fp8_meta = args.fp8_meta
    qkv_layout = args.qkv_layout
    fused_attention_backend = args.fused_attention_backend

    # add NVTX range
    nvtx_label = "transformer_engine.FusedAttnFunc.forward"
    nvtx_range_push(f"{nvtx_label}")

    if is_cpu_offload_enabled():
        start_offload(q, k, v, offload_base_tensor=True)

    # recipe passed in through autocast or set by NVTE_DPA_FP8_RECIPE;
    # may be different from fp8_meta["recipe"]
    fp8_recipe = FP8GlobalStateManager.get_fp8_recipe()
    if fp8_meta is not None and fp8_meta.get("local_recipes", None) is not None:
        fp8_recipe = fp8_meta["local_recipes"][0]

    # qkv_layout may change due to MXFP8 quantization
    # o_format should stay the same as original q_format
    original_qkv_layout = qkv_layout
    _, o_format, _ = dpa_utils.get_qkv_format(qkv_layout)

    # input types are inferred from real data while output types are controlled by fp8_output
    # fp8_output should be set upstream
    assert isinstance(k, q.__class__) and isinstance(
        v, q.__class__
    ), "q, k, v must be of the same class, e.g. torch.Tensor or QuantizedTensorStorage."
    is_input_fp8 = isinstance(q, QuantizedTensorStorage)
    is_output_fp8 = args.fp8_output

    # whether fwd kernel will be run in FP8: fp8 = (DPA.fp8 and DPA.fp8_meta["recipe"].fp8_dpa)
    # whether bwd kernel will be run in FP8:
    is_bwd_fp8 = fp8 and int(os.getenv("NVTE_FP8_DPA_BWD", "1"))

    # get quantizers from DPA; all Nones if not fp8
    QKV_quantizer, O_quantizer, S_quantizer, dQKV_quantizer, dO_quantizer, dP_quantizer = (
        dpa_utils.get_attention_quantizers(fp8, args.quantizers)
    )

    # Effective FP8 sub-recipe label inferred from the QKV quantizer
    # instance. Drives save-for-backward and re-quantization dispatch
    # below so that CustomRecipe (and built-in recipes alike) work
    # without depending on `fp8_recipe.<predicate>()`.
    qkv_type = _qkv_quantizer_type(QKV_quantizer) if fp8 else None

    # MXFP8BlockScaling.fp8_dpa_causal_own_block: completed 32-token blocks in cuDNN MXFP8,
    # each query's own block in Triton with per-token V scales, backward in high precision
    # on the decoded operands (see transformer_engine/common/triton/mxfp8_causal_attention.py).
    own_block = qkv_type == "mxfp8" and getattr(fp8_recipe, "fp8_dpa_causal_own_block", False)
    v_token_values = v_token_exponents = None
    if own_block:
        assert not is_input_fp8, "MXFP8 causal own-block attention requires high-precision Q/K/V."
        is_bwd_fp8 = False

    # get nominal data type for out
    # FP16/BF16 attention: torch.float16 or torch.bfloat16
    # FP8 attention:       torch.float16 or torch.bfloat16
    out_nominal_dtype = q.dtype

    max_logit = None
    qkv_scale_inv_format = None
    if fp8:
        fused_attention_backend = FusedAttnBackend["FP8"]

        # q, k, v:             torch.Tensor; dtype = torch.float16 or torch.bfloat16
        # q_fp8, k_fp8, v_fp8: Float8Tensor/MXFP8Tensor;
        #                      dtype = torch.float16 or torch.bfloat16
        #                      fp8_dtype = tex.DType.kFloat8E4M3
        if is_input_fp8:
            q_fp8, k_fp8, v_fp8 = q, k, v

            if fp8_recipe.mxfp8():
                qkv_scale_inv_format = "bhsd"  # Same as what combine_and_quantize would give
        else:
            q_fp8, k_fp8, v_fp8, qkv_layout, qkv_scale_inv_format = combine_and_quantize(
                qkv_layout,
                q,
                k,
                v,
                QKV_quantizer,
                used_in_backward=is_training and not own_block,
                combined_qkv=args.packed_qkv,
                combined_kv=args.packed_kv,
            )

        # print quantizers
        print_quantizers(
            "FusedAttnFunc.forward >> before: ",
            args.layer_number,
            QKV_quantizer,
            O_quantizer,
            S_quantizer,
            dQKV_quantizer,
            dO_quantizer,
            dP_quantizer,
        )

        # out_:
        # DelayedScaling:       Float8Tensor; dtype = torch.float16 or torch.bfloat16
        #                                     fp8_dtype = tex.DType.kFloat8E4M3
        # Float8CurrentScaling: torch.Tensor; dtype = torch.float16 or torch.bfloat16
        # MXFP8BlockScaling:    torch.Tensor; dtype = torch.float16 or torch.bfloat16
        out_, aux_ctx_tensors, *_ = fused_attn_fwd(
            is_training,
            args.max_seqlen_q,
            args.max_seqlen_kv,
            args.cu_seqlens_q,
            args.cu_seqlens_kv,
            q_fp8,
            k_fp8,
            v_fp8,
            out_nominal_dtype,
            fused_attention_backend,
            args.attn_bias,
            args.cu_seqlens_q_padded,
            args.cu_seqlens_kv_padded,
            None,
            None,
            S_quantizer,
            O_quantizer,
            args.attn_scale,
            args.dropout_p,
            args.fast_zero_fill,
            qkv_layout,
            o_format,
            qkv_scale_inv_format,
            args.attn_bias_type,
            args.attn_mask_type,
            args.softmax_type,
            args.window_size,
            args.bottom_right_diagonal,
            args.rng_gen,
            args.softmax_offset,
            cuda_graph=is_graph_capturing(),
            causal_exclude_own_block=MXFP8_OWN_BLOCK if own_block else 0,
        )
        if own_block:
            # pylint: disable=import-outside-toplevel
            from transformer_engine.pytorch.triton.mxfp8_causal_attention import (
                own_block_attention,
                token_values,
            )

            _, q_format, kv_format = dpa_utils.get_qkv_format(qkv_layout)
            v_token_values, v_token_exponents = token_values(v, kv_format)
            own_block_attention(
                q_fp8,
                k_fp8,
                v_token_values,
                v_token_exponents,
                out_,
                aux_ctx_tensors[0],
                args.attn_scale,
                q_format,
                o_format,
            )

        # out_fp8: Float8Tensor/MXFP8Tensor; dtype = torch.float16 or torch.bfloat16
        #                        fp8_dtype = tex.DType.kFloat8E4M3
        # out:     torch.Tensor; dtype = torch.float16 or torch.bfloat16
        out_fp8 = out_
        out_f16 = out_
        bwd_requires_o_f16 = is_training and (
            not is_bwd_fp8
            or (
                is_bwd_fp8
                and ((qkv_type == "current" and _dpa_fp8_cs_o_in_f16) or qkv_type == "mxfp8")
            )
        )
        bwd_requires_o_fp8 = (
            is_training
            and is_bwd_fp8
            and (qkv_type == "delayed" or (qkv_type == "current" and not _dpa_fp8_cs_o_in_f16))
        )
        if isinstance(out_, QuantizedTensorStorage):
            if not is_output_fp8 or bwd_requires_o_f16:
                out_f16 = out_.dequantize().view(out_.shape)
        else:
            if is_output_fp8 or bwd_requires_o_fp8:
                out_fp8 = O_quantizer(out_)

        # print quantizers
        print_quantizers(
            "FusedAttnFunc.forward >> after:  ",
            args.layer_number,
            QKV_quantizer,
            O_quantizer,
            S_quantizer,
            dQKV_quantizer,
            dO_quantizer,
            dP_quantizer,
        )

        # return appropriate tensors
        out_ret = out_fp8 if is_output_fp8 else out_f16

        # save q, k, v, o tensors
        fp8_tensors = (None, None, None, None)
        f16_tensors = (None, None, None, None, None, None)
        if own_block:
            # Backward decodes Q/K from these and V from the per-token-scaled copy.
            fp8_tensors = (q_fp8, k_fp8, None, None)
            f16_tensors = (None, None, None, out_f16, None, None)
        elif is_bwd_fp8:
            if (qkv_type == "current" and _dpa_fp8_cs_o_in_f16) or qkv_type == "mxfp8":
                fp8_tensors = (q_fp8, k_fp8, v_fp8, None)
                f16_tensors = (None, None, None, out_f16, None, None)
            elif qkv_type == "delayed" or (qkv_type == "current" and not _dpa_fp8_cs_o_in_f16):
                fp8_tensors = (q_fp8, k_fp8, v_fp8, out_fp8)
        else:
            if is_input_fp8:
                q, k, v = combine_and_dequantize(qkv_layout, q_fp8, k_fp8, v_fp8)
            f16_tensors = (q, k, v, out_f16, None, None)
    else:
        # q, k, v, out_: torch.Tensor; dtype = torch.float16 or torch.bfloat16
        out_, aux_ctx_tensors, *max_logit = fused_attn_fwd(
            is_training,
            args.max_seqlen_q,
            args.max_seqlen_kv,
            args.cu_seqlens_q,
            args.cu_seqlens_kv,
            q,
            k,
            v,
            out_nominal_dtype,
            fused_attention_backend,
            args.attn_bias,
            args.cu_seqlens_q_padded,
            args.cu_seqlens_kv_padded,
            args.page_table_k,
            args.page_table_v,
            None,  # s_quantizer
            None,  # o_quantizer
            args.attn_scale,
            args.dropout_p,
            args.fast_zero_fill,
            qkv_layout,
            o_format,
            None,
            args.attn_bias_type,
            args.attn_mask_type,
            args.softmax_type,
            args.window_size,
            args.bottom_right_diagonal,
            args.rng_gen,
            args.softmax_offset,
            args.return_max_logit,
            is_graph_capturing(),
        )
        max_logit = max_logit[0] if max_logit else None
        out_f16 = out_
        out_ret = out_
        fp8_tensors = (None, None, None, None)
        f16_tensors = (
            args.q,
            args.k,
            args.v,
            out_f16,
            args.packed_qkv if args.q is None else None,
            args.packed_kv if args.k is None else None,
        )

    nvtx_range_pop(f"{nvtx_label}")

    if is_cpu_offload_enabled() and NVTE_CPU_OFFLOAD_V1:
        if own_block:
            tensor_list = [q_fp8, k_fp8, v_token_values, v_token_exponents, out_f16]
        elif is_bwd_fp8:
            tensor_list = fp8_tensors
        else:
            tensor_list = [q, k, v, out_f16]

        mark_activation_offload(*tensor_list)
        mark_activation_offload(*aux_ctx_tensors)

    softmax_stats, rng_state, *aux = aux_ctx_tensors
    has_bias = args.attn_bias_type not in ["no_bias", "alibi"] and args.attn_bias is not None
    has_softmax_offset = args.softmax_type != "vanilla" and args.softmax_offset is not None
    assert len(aux) == has_bias + has_softmax_offset, "unexpected fused attention aux tensors"

    saved_from = (
        "q" if fp8_tensors[0] is args.q else None,
        "k" if fp8_tensors[1] is args.k else None,
        "v" if fp8_tensors[2] is args.v else None,
        "out" if fp8_tensors[3] is out_ret else None,
        "q" if f16_tensors[0] is args.q else None,
        "k" if f16_tensors[1] is args.k else None,
        "v" if f16_tensors[2] is args.v else None,
        "out" if f16_tensors[3] is out_ret else None,
        "packed_qkv" if f16_tensors[4] is not None else None,
        "packed_kv" if f16_tensors[5] is not None else None,
        None,
        None,
        "attn_bias" if has_bias else None,
        "softmax_offset" if has_softmax_offset else None,
        None,
        None,
    )
    tensors_to_save = (
        *fp8_tensors,
        *f16_tensors,
        softmax_stats,
        rng_state,
        None,
        None,
        v_token_values,
        v_token_exponents,
    )
    tensors_to_save = tuple(
        None if src else t for t, src in zip(tensors_to_save, saved_from, strict=True)
    )

    if is_bwd_fp8 and isinstance(S_quantizer, Float8Quantizer):
        S_quantizer = S_quantizer.copy()
        S_quantizer.scale = S_quantizer.scale.clone()

    ctx_attrs = {
        "fp8": is_bwd_fp8,
        "causal_own_block": own_block,
        "is_input_fp8": is_input_fp8,
        "saved_from": saved_from,
        "fused_attention_backend": fused_attention_backend,
        "nominal_dtype": out_nominal_dtype,
        "qkv_type": qkv_type,
        "qkv_layout": qkv_layout,
        "original_qkv_layout": original_qkv_layout,
        "o_format": o_format,
        "qkv_scale_inv_format": qkv_scale_inv_format,
        "QKV_quantizer": QKV_quantizer,
        "O_quantizer": O_quantizer,
        "S_quantizer": S_quantizer,
        "dQKV_quantizer": dQKV_quantizer,
        "dO_quantizer": dO_quantizer,
        "dP_quantizer": dP_quantizer,
    }
    return out_ret, max_logit, tensors_to_save, ctx_attrs


def _reload_qkv_layout(qkv_layout: str) -> str:
    """Layout of a CPU-offloaded (and hence de-interleaved) qkv on reload."""
    reload_layout = ""
    for split in qkv_layout.split("_"):
        temp_layout = ""
        rep_count = 1
        for s in split:
            if s.isalpha():
                temp_layout = temp_layout + s
            else:
                rep_count = int(s)
        for _ in range(rep_count):
            reload_layout = reload_layout + temp_layout + "_"
    return reload_layout[:-1]


def _fused_attn_setup_ctx(
    bwd_args: FusedAttnBwdArgs,
    fwd_args: FusedAttnFwdArgs,
    fwd_outputs: Any,
    ctx_attrs: Dict[str, Any],
    tensors_to_save_from_forward: Tuple[Any, ...],
) -> Tuple[Any, ...]:
    """Populate ``bwd_args`` from forward state; return the tensors to save.

    ``fwd_outputs`` is ``(out, max_logit)`` as returned by the forward impl.
    """
    out = fwd_outputs[0]
    fp8 = ctx_attrs["fp8"]

    bwd_args.fp8 = fp8
    bwd_args.causal_own_block = ctx_attrs["causal_own_block"]
    bwd_args.is_input_fp8 = ctx_attrs["is_input_fp8"]
    # assume fwd and bwd always use the same high precision, i.e. torch.float16 or torch.bfloat16
    # used when some tensors are base tensors and loose the "dtype" attribute
    bwd_args.nominal_dtype = ctx_attrs["nominal_dtype"]
    # Return dQ/dK/dV in bf16 even if is_input_fp8
    bwd_args.bf16_backward = fwd_args.bf16_backward
    bwd_args.layer_number = fwd_args.layer_number
    for name in (
        "QKV_quantizer",
        "O_quantizer",
        "S_quantizer",
        "dQKV_quantizer",
        "dO_quantizer",
        "dP_quantizer",
        "qkv_type",
        "o_format",
        "qkv_scale_inv_format",
    ):
        setattr(bwd_args, name, ctx_attrs[name])

    bwd_args.max_seqlen_q = fwd_args.max_seqlen_q
    bwd_args.max_seqlen_kv = fwd_args.max_seqlen_kv
    bwd_args.attn_scale = fwd_args.attn_scale
    bwd_args.dropout_p = fwd_args.dropout_p
    bwd_args.fast_zero_fill = fwd_args.fast_zero_fill

    qkv_layout = ctx_attrs["qkv_layout"]
    if NVTE_CPU_OFFLOAD_V1 and is_current_layer_offloaded() and is_cpu_offload_enabled():
        # If interleaved tensor is offloaded, reloaded tensor will be
        # non-interleaved, so we need to modify the QKV layout
        # for backward
        bwd_args.qkv_layout = _reload_qkv_layout(qkv_layout)
    else:
        bwd_args.qkv_layout = qkv_layout
        if fwd_args.fp8 and not fp8:
            bwd_args.qkv_layout = ctx_attrs["original_qkv_layout"]
    # dqkv should have the same layout as the original qkv
    bwd_args.dqkv_layout = ctx_attrs["original_qkv_layout"]

    bwd_args.attn_bias_type = fwd_args.attn_bias_type
    bwd_args.attn_mask_type = fwd_args.attn_mask_type
    bwd_args.softmax_type = fwd_args.softmax_type
    bwd_args.window_size = fwd_args.window_size
    bwd_args.bottom_right_diagonal = fwd_args.bottom_right_diagonal
    bwd_args.fused_attention_backend = (
        ctx_attrs["fused_attention_backend"] if fp8 else FusedAttnBackend["F16"]
    )
    bwd_args.use_FAv2_bwd = fwd_args.use_FAv2_bwd
    bwd_args.deterministic = fwd_args.deterministic

    sources = {
        "q": fwd_args.q,
        "k": fwd_args.k,
        "v": fwd_args.v,
        "packed_qkv": fwd_args.packed_qkv,
        "packed_kv": fwd_args.packed_kv,
        "attn_bias": fwd_args.attn_bias,
        "softmax_offset": fwd_args.softmax_offset,
        "out": out,
    }
    (
        q_fp8,
        k_fp8,
        v_fp8,
        out_fp8,
        q,
        k,
        v,
        out_f16,
        packed_qkv,
        packed_kv,
        softmax_stats,
        rng_state,
        aux_bias,
        aux_softmax_offset,
        v_token_values,
        v_token_exponents,
    ) = (
        sources[src] if src else saved
        for saved, src in zip(tensors_to_save_from_forward, ctx_attrs["saved_from"], strict=True)
    )
    return (
        q_fp8,
        k_fp8,
        v_fp8,
        out_fp8,
        q,
        k,
        v,
        out_f16,
        fwd_args.cu_seqlens_q,
        fwd_args.cu_seqlens_kv,
        fwd_args.cu_seqlens_q_padded,
        fwd_args.cu_seqlens_kv_padded,
        softmax_stats,
        rng_state,
        aux_bias,
        aux_softmax_offset,
        packed_qkv,
        packed_kv,
        v_token_values,
        v_token_exponents,
    )


def _fused_attn_backward_impl(
    args: FusedAttnBwdArgs,
) -> Tuple[Optional[torch.Tensor], ...]:
    """Fused attention backward: ``(dq, dk, dv, d_bias, d_softmax_offset)``."""
    d_out = args.grad_output
    # d_out:     torch.Tensor; dtype = torch.float16 or torch.bfloat16
    # d_out_fp8: Float8Tensor; dtype = torch.float16 or torch.bfloat16
    #                          fp8_dtype = tex.DType.kFloat8E5M2
    if not isinstance(d_out, QuantizedTensorStorage) and not args.use_FAv2_bwd:
        d_out = d_out.contiguous()
    d_out_fp8 = None
    do_format = args.o_format
    do_scale_inv_format = None
    if args.fp8:
        if isinstance(d_out, QuantizedTensorStorage):
            d_out_fp8 = d_out
        elif isinstance(args.dO_quantizer, MXFP8Quantizer):
            (d_out_fp8,), do_scale_inv_format = mxfp8_quantize_fast_path(
                [(d_out, args.dO_quantizer)],
                do_format,
            )
        else:
            d_out_fp8 = args.dO_quantizer(d_out)
    q_fp8, k_fp8, v_fp8, out_fp8 = args.q_fp8, args.k_fp8, args.v_fp8, args.out_fp8
    if args.causal_own_block:
        # pylint: disable=import-outside-toplevel
        from transformer_engine.pytorch.triton.mxfp8_causal_attention import decode_operands

        args.q, args.k, args.v = decode_operands(
            q_fp8,
            k_fp8,
            args.v_token_values,
            args.v_token_exponents,
            args.nominal_dtype,
            dpa_utils.get_qkv_format(args.qkv_layout)[1],
        )
    q, k, v = _fused_attn_qkv(args)
    out = args.out
    cu_seqlens_q, cu_seqlens_kv = args.cu_seqlens_q, args.cu_seqlens_kv
    cu_seqlens_q_padded, cu_seqlens_kv_padded = args.cu_seqlens_q_padded, args.cu_seqlens_kv_padded
    aux_ctx_tensors = args.aux_ctx_tensors()

    if not aux_ctx_tensors[0].is_contiguous():
        aux_ctx_tensors[0] = aux_ctx_tensors[0].contiguous()
    rest = [None]
    if args.use_FAv2_bwd:
        softmax_lse, rng_state = aux_ctx_tensors
        dq = torch.empty_like(q)
        dk = torch.empty_like(k)
        dv = torch.empty_like(v)
        d_out, q, k, v, out = [dpa_utils.maybe_contiguous(x) for x in (d_out, q, k, v, out)]
        # from transformer_engine.pytorch.attention.dot_product_attention import flash_attn_cuda_bwd
        flash_attn_cuda_bwd(
            d_out,
            q,
            k,
            v,
            out,
            softmax_lse,
            dq,
            dk,
            dv,
            cu_seqlens_q,
            cu_seqlens_kv,
            args.max_seqlen_q,
            args.max_seqlen_kv,
            args.dropout_p,
            args.attn_scale,
            False,
            "causal" in args.attn_mask_type,
            None,
            rng_state,
        )
        dq = dq[..., : d_out.shape[-1]]
        dk = dk[..., : d_out.shape[-1]]
        dv = dv[..., : d_out.shape[-1]]
        # Zero-fill positions beyond cu_seqlens_*_padded[-1] in dQ/dK/dV for THD.
        # Use Q's padded boundary for dQ and KV's padded boundary for dK/dV.
        # Sync-free `arange + mask` so capture and eager paths run the same code.
        _qkv_format = args.qkv_layout.split("_")[0].replace("3", "").replace("2", "")
        if _qkv_format == "thd":
            if cu_seqlens_q_padded is not None and isinstance(dq, torch.Tensor) and dq.shape[0] > 0:
                q_pad_mask = torch.arange(dq.shape[0], device=dq.device) >= cu_seqlens_q_padded[-1]
                dq[q_pad_mask] = 0
            if cu_seqlens_kv_padded is not None:
                kv_actual_t = cu_seqlens_kv_padded[-1]
                for d_tensor in (dk, dv):
                    if isinstance(d_tensor, torch.Tensor) and d_tensor.shape[0] > 0:
                        kv_pad_mask = (
                            torch.arange(d_tensor.shape[0], device=d_tensor.device) >= kv_actual_t
                        )
                        d_tensor[kv_pad_mask] = 0
    else:
        with get_nvtx_range_context("FusedAttnFunc.backward"):
            # get nominal data type of dq, dk, dv
            # FP16/BF16 attention: torch.float16 or torch.bfloat16
            # FP8 attention:       torch.float16 or torch.bfloat16
            dqkv_nominal_dtype = args.nominal_dtype

            if args.fp8:
                # print quantizers
                print_quantizers(
                    "FusedAttnFunc.backward >> before: ",
                    args.layer_number,
                    args.QKV_quantizer,
                    args.O_quantizer,
                    args.S_quantizer,
                    args.dQKV_quantizer,
                    args.dO_quantizer,
                    args.dP_quantizer,
                )

                # DelayedScaling/Float8CurrentScaling/MXFP8BlockScaling:
                #   q_fp8, k_fp8, v_fp8:        Float8Tensor/MXFP8Tensor; dtype = torch.float16 or torch.bfloat16,
                #                               fp8_dtype = tex.DType.kFloat8E4M3
                #   d_out_fp8:                  Float8Tensor/MXFP8Tensor; dtype = torch.float16 or torch.bfloat16
                #                               fp8_dtype = tex.DType.kFloat8E5M2
                # DelayedScaling:
                #   out_:                       Float8Tensor; dtype = torch.float16 or torch.bfloat16
                #                               fp8_dtype = tex.DType.kFloat8E4M3
                #   dq_, dk_, dv_:              Float8Tensor; dtype = torch.float16 or torch.bfloat16
                #                               fp8_dtype = tex.DType.kFloat8E5M2
                # Float8CurrentScaling:
                #   out_:                       NVTE_DPA_FP8CS_O_in_F16=1:
                #                               torch.Tensor; dtype = torch.float16 or torch.bfloat16
                #                               NVTE_DPA_FP8CS_O_in_F16=0:
                #                               Float8Tensor; dtype = torch.float16 or torch.bfloat16
                #                               fp8_dtype = tex.DType.kFloat8E4M3
                #   dq_, dk_, dv_:              torch.Tensor; dtype = torch.float16 or torch.bfloat16
                # MXFP8BlockScaling:
                #   out_, dq_, dk_, dv_, d_out: torch.Tensor; dtype = torch.float16 or torch.bfloat16
                out_ = out_fp8
                if args.qkv_type == "current" and _dpa_fp8_cs_o_in_f16:
                    out_ = out
                if args.qkv_type == "mxfp8":
                    out_ = out
                    aux_ctx_tensors.append(d_out)
                dq_, dk_, dv_, *rest = fused_attn_bwd(
                    args.max_seqlen_q,
                    args.max_seqlen_kv,
                    cu_seqlens_q,
                    cu_seqlens_kv,
                    q_fp8,
                    k_fp8,
                    v_fp8,
                    out_,
                    d_out_fp8,
                    dqkv_nominal_dtype,
                    aux_ctx_tensors,
                    args.fused_attention_backend,
                    cu_seqlens_q_padded,
                    cu_seqlens_kv_padded,
                    args.S_quantizer,
                    args.dP_quantizer,
                    args.dQKV_quantizer,
                    args.attn_scale,
                    args.dropout_p,
                    args.fast_zero_fill,
                    args.qkv_layout,
                    args.o_format,
                    do_format,
                    args.dqkv_layout,
                    args.qkv_scale_inv_format,
                    do_scale_inv_format,
                    args.attn_bias_type,
                    args.attn_mask_type,
                    args.softmax_type,
                    args.window_size,
                    args.bottom_right_diagonal,
                    args.deterministic,
                    is_graph_capturing(),
                )
                # dq, dk, dv:             torch.Tensor; dtype = torch.float16 or torch.bfloat16
                dq, dk, dv = dq_, dk_, dv_
                is_quantized_tensor = isinstance(dq_, QuantizedTensorStorage)

                if is_quantized_tensor and (not args.is_input_fp8 or args.bf16_backward):
                    # return in F16
                    dq, dk, dv = combine_and_dequantize(
                        args.dqkv_layout,
                        dq_,
                        dk_,
                        dv_,
                        src_nominal_dtype=dq_.dtype,
                    )
                if not is_quantized_tensor and args.is_input_fp8 and not args.bf16_backward:
                    # return in FP8
                    dq, dk, dv, _, _ = combine_and_quantize(
                        args.dqkv_layout, dq_, dk_, dv_, args.dQKV_quantizer
                    )

                # print quantizers
                print_quantizers(
                    "FusedAttnFunc.backward >> after:  ",
                    args.layer_number,
                    args.QKV_quantizer,
                    args.O_quantizer,
                    args.S_quantizer,
                    args.dQKV_quantizer,
                    args.dO_quantizer,
                    args.dP_quantizer,
                )
            else:
                if isinstance(d_out, QuantizedTensorStorage):
                    d_out = d_out.dequantize(dtype=args.nominal_dtype)
                # q, k, v, out, d_out, dq, dk, dv: torch.Tensor; torch.float16 or torch.bfloat16
                dq, dk, dv, *rest = fused_attn_bwd(
                    args.max_seqlen_q,
                    args.max_seqlen_kv,
                    cu_seqlens_q,
                    cu_seqlens_kv,
                    q,
                    k,
                    v,
                    out,
                    d_out,
                    dqkv_nominal_dtype,
                    aux_ctx_tensors,
                    args.fused_attention_backend,
                    cu_seqlens_q_padded,
                    cu_seqlens_kv_padded,
                    None,
                    None,
                    None,
                    args.attn_scale,
                    args.dropout_p,
                    args.fast_zero_fill,
                    args.qkv_layout,
                    args.o_format,
                    do_format,
                    args.dqkv_layout,
                    None,
                    None,
                    args.attn_bias_type,
                    args.attn_mask_type,
                    args.softmax_type,
                    args.window_size,
                    args.bottom_right_diagonal,
                    args.deterministic,
                    is_graph_capturing(),
                )

    d_bias = None
    if args.attn_bias_type not in ["no_bias", "alibi"]:
        d_bias = rest[0]
    d_softmax_offset = None
    if args.softmax_type != "vanilla":
        d_softmax_offset = rest[1]
    return dq, dk, dv, d_bias, d_softmax_offset


class FusedAttnFunc(torch.autograd.Function):
    """FusedAttention forward and backward implementation"""

    @staticmethod
    def forward(
        ctx,
        q,
        k,
        v,
        attn_bias,
        softmax_offset,
        fwd_args: FusedAttnFwdArgs,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        # pylint: disable=missing-function-docstring
        # q/k/v/attn_bias/softmax_offset are positional so autograd tracks them;
        # they are re-attached to fwd_args for the single-argument helpers.
        fwd_args.q = q
        fwd_args.k = k
        fwd_args.v = v
        fwd_args.attn_bias = attn_bias
        fwd_args.softmax_offset = softmax_offset
        out, max_logit, tensors_to_save_from_forward, ctx_attrs = _fused_attn_forward_impl(fwd_args)
        bwd_args = FusedAttnBwdArgs()
        tensors_to_save = _fused_attn_setup_ctx(
            bwd_args, fwd_args, (out, max_logit), ctx_attrs, tensors_to_save_from_forward
        )
        tensors_to_save, tensor_objects = prepare_for_saving(*tensors_to_save)
        ctx.save_for_backward(*tensors_to_save)
        ctx.tensor_objects = tensor_objects
        ctx.backward_objects = bwd_args
        if fwd_args.return_max_logit:
            return out, max_logit
        return out

    @staticmethod
    def backward(ctx, d_out, *_args):
        # pylint: disable=missing-function-docstring
        bwd_args: FusedAttnBwdArgs = ctx.backward_objects
        bwd_args.grad_output = d_out
        bwd_args.setup_saved_tensors(ctx)
        ctx.backward_objects = None
        return (*_fused_attn_backward_impl(bwd_args), None)


def _fused_attn_q_shape(args) -> Tuple[int, ...]:
    if args.q is not None:
        return tuple(args.q.shape)
    shape = list(args.packed_qkv.shape)
    del shape[-2 if "h3d" in args.qkv_layout else -3]
    return tuple(shape)


def _fused_attn_stats_shape(
    args: FusedAttnFwdArgs, q_format: str, q_shape: Tuple[int, ...]
) -> Tuple[int, ...]:
    """Shape of the softmax stats auxiliary tensor cuDNN returns."""
    if q_format == "thd":
        num_heads = q_shape[1]
        sm = get_device_compute_capability()
        if uses_ragged_attention_graph(10 * sm[0] + sm[1]):
            return (q_shape[0], num_heads, 1)
        batch_size = args.cu_seqlens_q.shape[0] - 1
        return (batch_size, num_heads, args.max_seqlen_q, 1)
    if q_format == "bshd":
        batch_size, num_heads = q_shape[0], q_shape[2]
    else:
        batch_size, num_heads = q_shape[1], q_shape[2]
    return (batch_size, num_heads, args.max_seqlen_q, 1)


def _fused_attn_forward_fake(
    args: FusedAttnFwdArgs,
) -> Tuple[TensorSpec, Optional[TensorSpec], Tuple[Any, ...], Dict[str, Any]]:
    """Data-free twin of :func:`_fused_attn_forward_impl` (non-FP8 only)."""
    q = args.q if args.q is not None else args.packed_qkv
    v = args.v
    if v is None:
        v = args.packed_qkv if args.packed_qkv is not None else args.packed_kv
    q_shape = _fused_attn_q_shape(args)
    _, o_format, _ = dpa_utils.get_qkv_format(args.qkv_layout)
    out = TensorSpec(shape=(*q_shape[:-1], v.shape[-1]), dtype=q.dtype, device=q.device)
    max_logit = None
    if args.return_max_logit:
        max_logit = TensorSpec(shape=(q_shape[-2],), dtype=q.dtype, device=q.device)
    softmax_stats = TensorSpec(
        shape=_fused_attn_stats_shape(args, o_format, q_shape), dtype=torch.float32, device=q.device
    )
    rng_state = TensorSpec(shape=(2,), dtype=torch.int64, device=q.device)
    has_bias = args.attn_bias_type not in ["no_bias", "alibi"] and args.attn_bias is not None
    has_softmax_offset = args.softmax_type != "vanilla" and args.softmax_offset is not None
    tensors_to_save = (*(None,) * 10, softmax_stats, rng_state, None, None, None, None)
    saved_from = (
        *(None,) * 4,
        "q",
        "k",
        "v",
        "out",
        "packed_qkv" if args.q is None and args.packed_qkv is not None else None,
        "packed_kv" if args.k is None and args.packed_kv is not None else None,
        None,
        None,
        "attn_bias" if has_bias else None,
        "softmax_offset" if has_softmax_offset else None,
        None,
        None,
    )
    ctx_attrs = {
        "fp8": False,
        "causal_own_block": False,
        "is_input_fp8": False,
        "saved_from": saved_from,
        "fused_attention_backend": args.fused_attention_backend,
        "nominal_dtype": q.dtype,
        "qkv_type": None,
        "qkv_layout": args.qkv_layout,
        "original_qkv_layout": args.qkv_layout,
        "o_format": o_format,
        "qkv_scale_inv_format": None,
        "QKV_quantizer": None,
        "O_quantizer": None,
        "S_quantizer": None,
        "dQKV_quantizer": None,
        "dO_quantizer": None,
        "dP_quantizer": None,
    }
    return out, max_logit, tensors_to_save, ctx_attrs


def _fused_attn_pack_grad(grad, dim, count):
    """Recover the packed allocation produced by native attention backward."""
    shape, strides = list(grad.shape), list(grad.stride())
    packed_stride = shape[dim + 1] * strides[dim + 1]
    shape.insert(dim + 1, count)
    strides.insert(dim + 1, packed_stride)
    return grad.as_strided(shape, strides)


def _fused_attn_backward_op_impl(
    args: FusedAttnBwdArgs,
) -> Tuple[Optional[torch.Tensor], ...]:
    dq, dk, dv, d_bias, d_softmax_offset = _fused_attn_backward_impl(args)
    dqkv, dkv = None, None
    if args.packed_qkv is not None:
        dim = -2 if "h3d" in args.dqkv_layout else -3
        dqkv = _fused_attn_pack_grad(dq, dim, 3)
        dq, dk, dv = None, None, None
    elif args.packed_kv is not None:
        dim = -2 if "h2d" in args.dqkv_layout else -3
        dkv = _fused_attn_pack_grad(dk, dim, 2)
        dk, dv = None, None
    return dq, dk, dv, d_bias, d_softmax_offset, dqkv, dkv


def _fused_attn_backward_fake(
    args: FusedAttnBwdArgs,
) -> Tuple[Optional[TensorSpec], ...]:
    """Data-free twin of :func:`_fused_attn_backward_op_impl`."""
    dq, dk, dv, dqkv, dkv = (
        TensorSpec(shape=tuple(t.shape), dtype=t.dtype, device=t.device) if t is not None else None
        for t in (args.q, args.k, args.v, args.packed_qkv, args.packed_kv)
    )
    q = args.q if args.q is not None else args.packed_qkv
    d_bias = None
    if args.aux_bias is not None:
        d_bias = TensorSpec(shape=tuple(args.aux_bias.shape), dtype=q.dtype, device=q.device)
    d_softmax_offset = None
    if args.aux_softmax_offset is not None:
        d_softmax_offset = TensorSpec(
            shape=(1, _fused_attn_q_shape(args)[-2], 1, 1), dtype=torch.float32, device=q.device
        )
    return dq, dk, dv, d_bias, d_softmax_offset, dqkv, dkv


# Custom op used under ``torch.compile``.
_fused_attn_op = register_custom_op_with_autograd(
    op_name="fused_attn",
    input_tensors_for_grad=[
        "q",
        "k",
        "v",
        "attn_bias",
        "softmax_offset",
        "packed_qkv",
        "packed_kv",
    ],
    fwd_arg_type=FusedAttnFwdArgs,
    fwd_impl=_fused_attn_forward_impl,
    fwd_fake_impl=_fused_attn_forward_fake,
    setup_context=_fused_attn_setup_ctx,
    bwd_arg_type=FusedAttnBwdArgs,
    bwd_impl=_fused_attn_backward_op_impl,
    bwd_fake_impl=_fused_attn_backward_fake,
    fwd_tags=(torch.Tag.nondeterministic_seeded,),
)


def _needs_eager_fused_attention(call: Dict[str, Any]) -> Optional[str]:
    """Why this FusedAttention call has to run outside the graph, or None.

    `call` maps `FusedAttention.forward`'s parameter names to the arguments
    this call passed, including `self`.
    """
    if _fused_attn_op is None:
        return "fused attention without custom-op support"
    if call.get("fp8", False):
        return "FP8 attention"
    if call.get("cp_group") is not None:
        return "context parallelism"
    if call.get("score_mod") is not None:
        return "score_mod"
    if call["self"].use_FAv2_bwd:
        return "NVTE_FUSED_ATTN_USE_FAv2_BWD"
    if is_cpu_offload_enabled():
        return "CPU activation offloading"
    return None


class FusedAttention(torch.nn.Module):
    """Dot product attention using `cuDNN attention <https://github.com/NVIDIA/cudnn-frontend>`_:

    PyTorch constructs and executes attention graphs through the cuDNN frontend Python API.
    Standard attention and experimental score modification share graph lifecycle helpers.
    Plans are cached per device and tensor metadata; support queries do not compile plans.

    FusedAttnBackend["F16"]
       cuDNN attention for FP16/BF16 with any sequence length.
    FusedAttnBackend["FP8"]
       cuDNN attention for FP8 with any sequence length. It supports the following recipes, where
       "Inputs", "Intermediates" and "Outputs" are in the format of "tensor: quantizer". The recipes
       are implemented in transformer_engine.pytorch.cpp_extensions.fused_attn.

                                    Direction   Inputs                                       Intermediates  Outputs
       DelayedScaling (DS)          forward     Q/K/V: DS                                    S: DS          O: DS
                                    backward    Q/K/V/O (from forward), dO: DS               dP: DS         dQ/dK/dV: DS
       Float8CurrentScaling (CS)    forward     Q/K/V: CS                                    S: DS          O: F16
                                    backward    Q/K/V (from forward), dO: CS,
                                                O: F16 (or CS if NVTE_DPA_FP8CS_O_in_F16=0)  dP: DS         dQ/dK/dV: F16
       MXFP8BlockScaling (MXFP8)    forward     Q/K row, V col: MXFP8                        S: None        O: F16
                                    backward    Q/K row+col, V row: MXFP8,
                                                O/dO: F16, dO row+col: MXFP8                 dP: None       dQ/dK/dV: F16

       For MXFP8, "row" and "col" are the quantization directions, which align with the contraction axes
       of the matmuls that consume the tensor. For more details, please refer to
       `How Scales Are Applied in MXFP8 Attention <https://nvidia.github.io/cudnn-frontend/mxfp8-attention-scaling/>`_.
    """

    def __init__(
        self,
        softmax_scale: float,
        attention_dropout: float = 0.0,
        attention_dropout_ctx: Optional[Callable] = nullcontext,
        attention_type: str = "self",
        layer_number: Optional[int] = None,
        deterministic: bool = False,
        softmax_type: str = "vanilla",
        return_max_logit: Optional[bool] = False,
    ) -> None:
        super().__init__()

        self.softmax_scale = softmax_scale
        self.attention_dropout = attention_dropout
        self.attention_dropout_ctx = attention_dropout_ctx
        self.attention_type = attention_type
        self.use_FAv2_bwd = os.getenv(
            "NVTE_FUSED_ATTN_USE_FAv2_BWD", "0"
        ) == "1" and get_device_compute_capability() == (9, 0)
        self.layer_number = 1 if layer_number is None else layer_number
        self.deterministic = deterministic
        self.softmax_type = softmax_type
        self.return_max_logit = return_max_logit

        def remove_extra_states_check(self, incompatible_keys):  # pylint: disable=unused-argument
            """
            Temporarily remove fused_attention._extra_state as a missing key
            or an unexpected key when loading Transformer Engine checkpoints.
            Please store FP8 metadata as DotProductAttention's _extra_state,
            rather than FusedAttention's _extra_state. This hook will be
            phased out in Transformer Engine 2.0.
            """
            for key in incompatible_keys.missing_keys:
                if "fused_attention._extra_state" in key:
                    incompatible_keys.missing_keys.remove(key)
            for key in incompatible_keys.unexpected_keys:
                if "fused_attention._extra_state" in key:
                    incompatible_keys.unexpected_keys.remove(key)
                    warnings.warn(
                        "fused_attention._extra_state is not loaded from checkpoint. Please map "
                        "FusedAttention's _extra_state to DotProductAttention's _extra_state."
                    )

        self.register_load_state_dict_post_hook(remove_extra_states_check)

    @no_torch_dynamo(when=_needs_eager_fused_attention)
    def forward(
        self,
        query_layer: torch.Tensor,
        key_layer: torch.Tensor,
        value_layer: torch.Tensor,
        qkv_layout: str = "sbh3d",
        cu_seqlens_q: Optional[torch.Tensor] = None,
        cu_seqlens_kv: Optional[torch.Tensor] = None,
        cu_seqlens_q_padded: Optional[torch.Tensor] = None,
        cu_seqlens_kv_padded: Optional[torch.Tensor] = None,
        max_seqlen_q: Optional[int] = None,
        max_seqlen_kv: Optional[int] = None,
        attn_mask_type: str = "causal",
        attention_mask: Optional[Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]] = None,
        window_size: Optional[Tuple[int, int]] = None,
        bottom_right_diagonal: Optional[bool] = None,
        fused_attention_backend: FusedAttnBackend = FusedAttnBackend["No_Backend"],
        core_attention_bias_type: str = "no_bias",
        core_attention_bias: Optional[torch.Tensor] = None,
        fast_zero_fill: bool = True,
        cp_group: Optional[Union[dist_group_type, List[dist_group_type]]] = None,
        cp_global_ranks: List[int] = None,
        cp_stream: torch.cuda.Stream = None,
        cp_comm_type: str = "p2p",
        fp8: bool = False,
        fp8_meta: Optional[Dict[str, Any]] = None,
        quantizers=None,
        pad_between_seqs: bool = False,
        inference_params: Optional[InferenceParams] = None,
        softmax_offset: torch.Tensor = None,
        fp8_output: bool = False,
        score_mod: Optional[Callable] = None,
        score_mod_bprop: Optional[Callable] = None,
        score_mod_tensors: Optional[Dict[str, torch.Tensor]] = None,
        score_mod_bprop_tensors: Optional[Dict[str, torch.Tensor]] = None,
        packed_qkv: Optional[torch.Tensor] = None,
        packed_kv: Optional[torch.Tensor] = None,
        bf16_backward: bool = False,
        load_balancing_strategy=CPLoadBalancingStrategy.DUAL_CHUNK_SWAP,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """fused attention fprop"""
        assert (
            fused_attention_backend != FusedAttnBackend["No_Backend"]
        ), "No fused attention backend supports this input combination!"
        assert all(
            x.dtype in [torch.float16, torch.bfloat16] or isinstance(x, QuantizedTensorStorage)
            for x in [query_layer, key_layer, value_layer]
        ), "FusedAttention only supports FP16 and BF16 data types, or QuantizedTensors."
        assert all(
            x.device.type == te_device_type() for x in (query_layer, key_layer, value_layer)
        ), f"FusedAttention only supports {te_device_type()} tensors."
        assert (
            qkv_layout in QKVLayouts
        ), f"FusedAttention does not support qkv_layout = {qkv_layout}!"

        cp_size = 1
        if isinstance(cp_group, dist_group_type):
            cp_size = get_distributed_world_size(cp_group)
        elif isinstance(cp_group, list):
            for group in cp_group:
                cp_size *= get_distributed_world_size(group)
        context_parallel = cp_size > 1

        # get q_format and kv_format for training and inference
        qkv_format, q_format, kv_format = dpa_utils.get_qkv_format(qkv_layout, inference_params)

        # cuDNN can work with 0-length sequences in the batch for both bshd/sbhd and thd formats
        # however, for bshd/sbhd, q/k/v tensors need to have the same batch size as indicated by
        # cu_seqlens, whereas thd does not have this requirement
        # e.g. if q_format = bshd, and q.shape = [3, 1, 16, 64], we should have k.shape[0] =
        # v.shape[0] = q.shape[0], and cu_seqlens_q.shape = cu_seqlens_kv.shape = [4]
        if q_format in ["bshd", "sbhd"] or kv_format in ["bshd", "sbhd"]:
            batch_size = query_layer.shape[0] if q_format == "bshd" else query_layer.shape[1]
            cu_seqlens_q = cu_seqlens_q[: batch_size + 1]
            cu_seqlens_kv = cu_seqlens_kv[: batch_size + 1]

        page_table = None
        if inference_params is None:
            if qkv_format in ["sbhd", "bshd"]:
                if qkv_format == "sbhd":
                    batch_size = query_layer.shape[1]
                    max_seqlen_q = query_layer.shape[0]
                    max_seqlen_kv = key_layer.shape[0]
                if qkv_format == "bshd":
                    batch_size = query_layer.shape[0]
                    max_seqlen_q = query_layer.shape[1]
                    max_seqlen_kv = key_layer.shape[1]
                max_seqlen_q *= cp_size
                max_seqlen_kv *= cp_size
                if "padding" in attn_mask_type:
                    assert (
                        not context_parallel
                    ), "Padding mask not supported with context parallelism!"
                    if cu_seqlens_q is None or cu_seqlens_kv is None:
                        if attention_mask is None:
                            raise RuntimeError(
                                "Please provide attention_mask or cu_seqlens for padding!"
                            )
                        if self.attention_type == "self":
                            cu_seqlens_q = dpa_utils.get_cu_seqlens(attention_mask)
                            cu_seqlens_kv = cu_seqlens_q
                        else:
                            cu_seqlens_q = dpa_utils.get_cu_seqlens(attention_mask[0])
                            cu_seqlens_kv = dpa_utils.get_cu_seqlens(attention_mask[1])
                else:
                    if cu_seqlens_q is None:
                        cu_seqlens_q = dpa_utils.get_full_cu_seqlens(
                            batch_size,
                            max_seqlen_q,
                            query_layer.device,
                        )
                    if cu_seqlens_kv is None:
                        cu_seqlens_kv = dpa_utils.get_full_cu_seqlens(
                            batch_size,
                            max_seqlen_kv,
                            key_layer.device,
                        )
            if qkv_format == "thd":
                assert (
                    max_seqlen_q is not None
                    and max_seqlen_kv is not None
                    and cu_seqlens_q is not None
                    and cu_seqlens_kv is not None
                ), "max_seqlen_q/kv and cu_seqlens_q/kv can not be None when qkv_format is thd!"
        elif inference_params.is_paged:
            page_table = inference_params.cache_manager.page_table

        if (q_format == "thd" or "padding" in attn_mask_type) and cu_seqlens_q_padded is None:
            cu_seqlens_q_padded = cu_seqlens_q
        if (kv_format == "thd" or "padding" in attn_mask_type) and cu_seqlens_kv_padded is None:
            cu_seqlens_kv_padded = cu_seqlens_kv

        use_FAv2_bwd = (
            self.use_FAv2_bwd
            and (core_attention_bias_type == "no_bias")
            and (fused_attention_backend == FusedAttnBackend["F16"])
        )

        if fp8:
            fp8_recipe = FP8GlobalStateManager.get_fp8_recipe()
            if fp8_meta is not None and fp8_meta.get("local_recipes", None) is not None:
                fp8_recipe = fp8_meta["local_recipes"][0]
            assert fused_attention_backend == FusedAttnBackend["FP8"], (
                f"cuDNN attention sub-backend {int(FusedAttnBackend['FP8'])}"
                " is required for FP8 attention!"
            )
            assert fp8_meta is not None, "FP8 metadata fp8_meta is required for FP8 attention!"
            if fp8_recipe.delayed():
                assert not context_parallel or fp8_recipe.reduce_amax, (
                    "Amax reduction across TP+CP group is necessary when using context parallelism"
                    " with FP8!"
                )
            if fp8_recipe.float8_current_scaling() and context_parallel:
                all_quantizers = dpa_utils.get_attention_quantizers(fp8, quantizers)
                for q in all_quantizers:
                    if isinstance(q, Float8CurrentScalingQuantizer):
                        q.with_amax_reduction = True
                        q.amax_reduction_group = (
                            cp_group[0] if cp_comm_type == "a2a+p2p" else cp_group
                        )

        if context_parallel:
            assert (
                fp8 or fused_attention_backend == FusedAttnBackend["F16"]
            ), f"{fused_attention_backend} does not work with context parallelism!"
            assert core_attention_bias_type not in [
                "alibi"
            ], f"{core_attention_bias_type} is not supported with context parallelism!"
            query_layer, key_layer, value_layer = [
                x.contiguous() for x in (query_layer, key_layer, value_layer)
            ]
            with self.attention_dropout_ctx():
                output = attn_forward_func_with_cp(
                    self.training,
                    query_layer,
                    key_layer,
                    value_layer,
                    cu_seqlens_q,
                    cu_seqlens_kv,
                    max_seqlen_q,
                    max_seqlen_kv,
                    cu_seqlens_q_padded,
                    cu_seqlens_kv_padded,
                    self.attention_dropout if self.training else 0.0,
                    cp_group,
                    cp_global_ranks,
                    cp_stream,
                    cp_comm_type,
                    softmax_scale=self.softmax_scale,
                    qkv_format=qkv_format,
                    attn_mask_type=attn_mask_type,
                    attn_bias_type=core_attention_bias_type,
                    attn_bias=core_attention_bias,
                    deterministic=self.deterministic,
                    use_fused_attention=True,
                    window_size=window_size,
                    fp8=fp8,
                    fp8_meta=fp8_meta,
                    quantizers=quantizers,
                    pad_between_seqs=pad_between_seqs,
                    softmax_type=self.softmax_type,
                    softmax_offset=softmax_offset,
                    fp8_output=fp8_output,
                    layer_number=self.layer_number,
                    return_max_logit=self.return_max_logit,
                    load_balancing_strategy=load_balancing_strategy,
                )
        elif score_mod is not None:
            output = FusedAttentionWithScoreModFunc.apply(
                self.training,
                query_layer,
                key_layer,
                value_layer,
                q_format,
                kv_format,
                self.softmax_scale,
                score_mod,
                score_mod_bprop,
                score_mod_tensors,
                score_mod_bprop_tensors,
                self.deterministic,
            )
        else:
            fwd_args = FusedAttnFwdArgs(
                q=query_layer,
                k=key_layer,
                v=value_layer,
                attn_bias=core_attention_bias,
                softmax_offset=softmax_offset,
                cu_seqlens_q=cu_seqlens_q,
                cu_seqlens_kv=cu_seqlens_kv,
                cu_seqlens_q_padded=cu_seqlens_q_padded,
                cu_seqlens_kv_padded=cu_seqlens_kv_padded,
                page_table_k=page_table,
                page_table_v=page_table,
                packed_qkv=packed_qkv,
                packed_kv=packed_kv,
                is_training=self.training,
                max_seqlen_q=max_seqlen_q,
                max_seqlen_kv=max_seqlen_kv,
                attn_scale=self.softmax_scale,
                dropout_p=self.attention_dropout if self.training else 0.0,
                fast_zero_fill=fast_zero_fill,
                qkv_layout=qkv_layout,
                attn_bias_type=core_attention_bias_type,
                attn_mask_type=attn_mask_type,
                softmax_type=self.softmax_type,
                window_size=window_size,
                bottom_right_diagonal=bottom_right_diagonal,
                fused_attention_backend=fused_attention_backend,
                deterministic=self.deterministic,
                use_FAv2_bwd=use_FAv2_bwd,
                return_max_logit=self.return_max_logit,
                rng_gen=None,
                fp8=fp8,
                fp8_meta=fp8_meta if fp8 else None,
                quantizers=quantizers if fp8 else None,
                fp8_output=fp8_output,
                bf16_backward=bf16_backward,
                layer_number=self.layer_number,
            )
            with self.attention_dropout_ctx():
                if torch.compiler.is_compiling() and _fused_attn_op is not None:
                    if packed_qkv is not None:
                        fwd_args.q, fwd_args.k, fwd_args.v = None, None, None
                    elif packed_kv is not None:
                        fwd_args.k, fwd_args.v = None, None
                    output = _fused_attn_op(fwd_args)
                    if not self.return_max_logit:
                        output = output[0]
                else:
                    output = FusedAttnFunc.apply(
                        query_layer,
                        key_layer,
                        value_layer,
                        core_attention_bias,
                        softmax_offset,
                        fwd_args,
                    )

        if self.return_max_logit:
            # ...hd -> ...(hd)
            return output[0].view(*output[0].shape[:-2], -1), output[1]
        # ...hd -> ...(hd)
        return output.view(*output.shape[:-2], -1)
