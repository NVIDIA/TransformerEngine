# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Attention."""
from contextlib import nullcontext
import math
import os
from typing import Any, Callable, Dict, List, Optional, Tuple, Union
import warnings
import logging

from packaging.version import Version as PkgVersion
import torch
import torch.nn.functional as F
from torch.fx.experimental.symbolic_shapes import guard_scalar
from torch.nn.parameter import Parameter

from transformer_engine.pytorch.device import te_device_type
from transformer_engine.common.recipe import (
    Format,
    Recipe,
    DelayedScaling,
    Float8CurrentScaling,
    MXFP8BlockScaling,
)
from transformer_engine.pytorch.quantization import (
    QuantizerRole,
    get_fp8_te_dtype,
    FP8GlobalStateManager,
    RecipeState,
    DelayedScalingRecipeState,
    MXFP8BlockScalingRecipeState,
    Float8CurrentScalingRecipeState,
    Float8BlockScalingRecipeState,
)
from transformer_engine.pytorch.quantized_tensor import QuantizedTensorStorage
from transformer_engine.pytorch.tensor.storage.float8_tensor_storage import Float8TensorStorage
from transformer_engine.pytorch.tensor.storage.mxfp8_tensor_storage import MXFP8TensorStorage
from transformer_engine.pytorch.module.base import TransformerEngineBaseModule
from transformer_engine.pytorch.export import is_in_onnx_export_mode
from transformer_engine.pytorch.constants import (
    AttnMaskTypes,
    AttnTypes,
    CPLoadBalancingStrategy,
    DType,
    dist_group_type,
)
from transformer_engine.pytorch.distributed import (
    get_distributed_world_size,
    checkpoint,
    set_all_rng_states,
    CudaRNGStatesTracker,
)
from transformer_engine.pytorch.jit import no_torch_dynamo
from transformer_engine.pytorch.utils import SplitAlongDim
from transformer_engine.pytorch.graph import is_graph_capturing
from transformer_engine.pytorch.attention.inference import InferenceParams

# Import attention utils
import transformer_engine.pytorch.attention.dot_product_attention.utils as dpa_utils
from transformer_engine.pytorch.attention.dot_product_attention.utils import (
    AttentionLogging as attn_log,
    FlashAttentionUtils,
)

from transformer_engine.pytorch.attention.dot_product_attention.backends import (
    UnfusedDotProductAttention,
    FusedAttention,
    FlashAttention,
    MLATritonAttention,
)


# Setup Attention Logging
attn_log.setup_logging()

# Global vars for available attention backends and ALiBi cache
_attention_backends = {
    "attention_params": None,
    "use_flash_attention": None,
    "flash_attention_backend": None,
    "use_fused_attention": None,
    "fused_attention_backend": None,
    "use_unfused_attention": None,
    "backend_selection_requires_update": False,
}

# Mixed THD attention alternates between a small set of policy-specific attention
# configurations. Cache their full backend-selection results to avoid re-running the
# selector for every policy in every layer and forward pass.
_THD_POLICY_BACKEND_CACHE_LIMIT = 64
_THD_POLICY_BACKEND_ENV_VARS = dpa_utils.BACKEND_SELECTION_ENV_VARS
_thd_policy_backend_cache = []

_alibi_cache = {
    "_num_heads": None,
    "_alibi_slopes": None,
    "_max_seqlen_q": None,
    "_max_seqlen_kv": None,
    "_bottom_right_alignment": True,
    "_alibi_bias": None,
    "_alibi_slopes_require_update": False,
    "_alibi_bias_require_update": False,
}

# Sequence-ID validation synchronizes once to report malformed policy metadata. Share
# successful validations across DPA layers, and retain only a small number of recent
# policy sets so dynamically constructed batches do not grow the cache without bound.
_THD_POLICY_VALIDATION_CACHE_LIMIT = 64
_thd_policy_validation_cache = []


def _get_thd_policy_attention_backend(
    policy: Dict[str, Any],
    attention_params_kwargs: Dict[str, Any],
    pad_between_seqs: bool,
) -> Tuple[Any, ...]:
    """Select and cache a mixed-policy backend for reuse by the scalar forward."""
    attention_params = dpa_utils.AttentionParams(
        **attention_params_kwargs,
        batch_size=policy["sequence_ids"].numel(),
        attn_mask_type=policy["mask_type"],
        window_size=policy["window_size"],
        bottom_right_diagonal=policy["bottom_right_diagonal"],
        pad_between_seqs=pad_between_seqs,
    )
    selector = dpa_utils.get_attention_backend
    environment = tuple(os.environ.get(name) for name in _THD_POLICY_BACKEND_ENV_VARS)
    for cache_index, (
        cached_selector,
        cached_environment,
        cached_attention_params,
        cached_selection,
    ) in enumerate(_thd_policy_backend_cache):
        if (
            selector is cached_selector
            and environment == cached_environment
            and attention_params == cached_attention_params
        ):
            _thd_policy_backend_cache.append(_thd_policy_backend_cache.pop(cache_index))
            selection = cached_selection
            break
    else:
        selection = selector(attention_params)
        _thd_policy_backend_cache.append((selector, environment, attention_params, selection))
        if len(_thd_policy_backend_cache) > _THD_POLICY_BACKEND_CACHE_LIMIT:
            _thd_policy_backend_cache.pop(0)

    (
        use_flash_attention,
        flash_attention_backend,
        use_fused_attention,
        fused_attention_backend,
        use_unfused_attention,
        _,
    ) = selection
    _attention_backends.update(
        {
            "attention_params": attention_params,
            "use_flash_attention": use_flash_attention,
            "flash_attention_backend": flash_attention_backend,
            "use_fused_attention": use_fused_attention,
            "fused_attention_backend": fused_attention_backend,
            "use_unfused_attention": use_unfused_attention,
            "backend_selection_requires_update": False,
        }
    )
    return selection


def _get_thd_policy_tensor_version(tensor: torch.Tensor) -> Optional[int]:
    """Return the mutation version when the tensor tracks one."""
    try:
        return tensor._version
    except RuntimeError:
        return None


def _validate_thd_policy_sequence_ids(policies: List[Dict[str, Any]], batch_size: int) -> None:
    """Validate static mixed-THD sequence IDs outside CUDA graph capture."""
    sequence_id_tensors = tuple(policy["sequence_ids"] for policy in policies)
    sequence_id_versions = tuple(
        _get_thd_policy_tensor_version(sequence_ids) for sequence_ids in sequence_id_tensors
    )

    for cache_index, (cached_batch_size, cached_tensors, cached_versions) in enumerate(
        _thd_policy_validation_cache
    ):
        if (
            cached_batch_size == batch_size
            and sequence_id_versions == cached_versions
            and len(sequence_id_tensors) == len(cached_tensors)
            and all(
                sequence_ids is cached_sequence_ids
                for sequence_ids, cached_sequence_ids in zip(sequence_id_tensors, cached_tensors)
            )
        ):
            _thd_policy_validation_cache.append(_thd_policy_validation_cache.pop(cache_index))
            return

    if is_graph_capturing():
        raise RuntimeError(
            "Mixed THD policy sequence_ids must be validated by an eager warm-up call "
            "before CUDA graph capture."
        )

    order_checks = [
        sequence_ids[1:] > sequence_ids[:-1]
        for sequence_ids in sequence_id_tensors
        if sequence_ids.numel() > 1
    ]
    if order_checks:
        strictly_ascending = torch.cat(order_checks).all()
    else:
        strictly_ascending = torch.ones((), dtype=torch.bool, device=sequence_id_tensors[0].device)
    all_sequence_ids = torch.cat(
        [sequence_ids.to(dtype=torch.int64) for sequence_ids in sequence_id_tensors]
    )
    expected_sequence_ids = torch.arange(
        batch_size, dtype=torch.int64, device=all_sequence_ids.device
    )
    exact_coverage = torch.all(torch.sort(all_sequence_ids).values == expected_sequence_ids)
    valid_order, valid_coverage = torch.stack((strictly_ascending, exact_coverage)).tolist()

    if not valid_order:
        raise ValueError("Mixed THD policy sequence_ids must be strictly ascending.")
    if not valid_coverage:
        raise ValueError("Mixed THD policies must assign every sequence exactly once.")

    _thd_policy_validation_cache.append((batch_size, sequence_id_tensors, sequence_id_versions))
    if len(_thd_policy_validation_cache) > _THD_POLICY_VALIDATION_CACHE_LIMIT:
        _thd_policy_validation_cache.pop(0)


class _IdentityWithMaskedGradient(torch.autograd.Function):
    """Preserve tensor storage in forward and zero unselected backward lanes."""

    @staticmethod
    def forward(ctx, tensor: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Return the input unchanged and save the mask for the backward pass."""
        ctx.save_for_backward(mask)
        return tensor

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> Tuple[torch.Tensor, None]:
        """Zero gradients for positions excluded by the saved mask."""
        (mask,) = ctx.saved_tensors
        return torch.where(mask, grad_output, 0.0), None


def _infer_custom_dpa_local_recipes(
    fp8_recipe: Recipe,
    fp8_meta: Dict[str, Any],
    quantizers: Dict[str, Any],
) -> Optional[List[Recipe]]:
    """Infer native-equivalent DPA recipe labels for CustomRecipe control-flow.

    CustomRecipe owns quantizer construction, but DPA backend selection and a
    few fused-attention branches still dispatch on recipe predicates. Attach
    local recipe labels that match the qfactory DPA quantizer family while
    keeping the actual qfactory-created quantizers untouched.
    """
    try:
        qkv_quantizer = quantizers["scaling_fwd"][dpa_utils.META_QKV]
    except (KeyError, IndexError, TypeError):
        return None

    from transformer_engine.pytorch.tensor.float8_tensor import (
        Float8CurrentScalingQuantizer,
        Float8Quantizer,
    )
    from transformer_engine.pytorch.tensor.mxfp8_tensor import MXFP8Quantizer

    if isinstance(qkv_quantizer, MXFP8Quantizer):
        return [
            MXFP8BlockScaling(
                fp8_format=fp8_recipe.fp8_format,
                fp8_dpa=fp8_recipe.fp8_dpa,
                fp8_mha=fp8_recipe.fp8_mha,
            )
        ]

    def _delayed_scaling_recipe() -> Optional[DelayedScaling]:
        fwd_state = fp8_meta.get("scaling_fwd")
        ds_recipe = getattr(fwd_state, "_inner_delayed_scaling_recipe", None)
        if ds_recipe is None:
            return None
        return DelayedScaling(
            fp8_format=ds_recipe.fp8_format,
            margin=ds_recipe.margin,
            amax_history_len=ds_recipe.amax_history_len,
            amax_compute_algo=ds_recipe.amax_compute_algo,
            scaling_factor_compute_algo=ds_recipe.scaling_factor_compute_algo,
            reduce_amax=ds_recipe.reduce_amax,
            fp8_dpa=fp8_recipe.fp8_dpa,
            fp8_mha=fp8_recipe.fp8_mha,
        )

    if isinstance(qkv_quantizer, Float8CurrentScalingQuantizer):
        ds_recipe = _delayed_scaling_recipe()
        if ds_recipe is not None:
            return [
                Float8CurrentScaling(
                    fp8_format=fp8_recipe.fp8_format,
                    fp8_dpa=fp8_recipe.fp8_dpa,
                    fp8_mha=fp8_recipe.fp8_mha,
                ),
                ds_recipe,
            ]

    if isinstance(qkv_quantizer, Float8Quantizer):
        ds_recipe = _delayed_scaling_recipe()
        if ds_recipe is not None:
            return [ds_recipe]

    return None


"""
This feature is **experimental** and subject to change.

Some models may use different FP8 recipes for their linear layers and attention layers. To support this,
users can either use multiple, nested autocast() contexts to assign a distinct recipe for each layer,
or use a single autocast() for the non-attention layers and configure the recipe for the attention
layers as follows.

+-------------------+-----------+-----------------------------------------------------------------------------------+
| Linear            | Attention | Configuration                                                                     |
+===================+===========+===================================================================================+
| FP8DS/FP8CS/NVFP4 | FP16/BF16 | Pass FP8DS, FP8CS, NVFP4 or MXFP8 to autocast();                                  |
| /MXFP8            |           | export NVTE_DPA_FP8_RECIPE="F16"                                                  |
+-------------------+-----------+-----------------------------------------------------------------------------------+
| FP8DS             | FP8DS     | Pass FP8DS to autocast();                                                         |
+-------------------+-----------+-----------------------------------------------------------------------------------+
| FP8CS             | FP8DS     | Pass FP8CS to autocast();                                                         |
|                   |           | Attention FP8DS reuses the fp8_format, fp8_dpa, fp8_mha values from linear FP8CS; |
|                   |           | export NVTE_DPA_FP8_RECIPE="DelayedScaling"       # switch to DS                  |
|                   |           | export NVTE_DPA_FP8DS_AMAX_ALGO="most_recent"     # or "max"                      |
|                   |           | export NVTE_DPA_FP8DS_AMAX_HISTLEN=1              # or any other integer          |
|                   |           | export NVTE_DPA_FP8DS_REDUCE_AMAX=1               # or 0                          |
+-------------------+-----------+-----------------------------------------------------------------------------------+
| MXFP8             | FP8DS     | Pass MXFP8 to autocast();                                                         |
|                   |           | Attention FP8DS reuses the fp8_format, fp8_dpa, fp8_mha values from linear MXFP8; |
|                   |           | export NVTE_DPA_FP8_RECIPE="DelayedScaling"       # switch to DS                  |
|                   |           | export NVTE_DPA_FP8DS_AMAX_ALGO="most_recent"     # or "max"                      |
|                   |           | export NVTE_DPA_FP8DS_AMAX_HISTLEN=1              # or any other integer          |
|                   |           | export NVTE_DPA_FP8DS_REDUCE_AMAX=1               # or 0                          |
+-------------------+-----------+-----------------------------------------------------------------------------------+
| NVFP4             | FP8DS     | Pass NVFP4 to autocast();                                                         |
|                   |           | Attention FP8DS reuses the fp8_dpa, fp8_mha values from linear NVFP4;             |
|                   |           | export NVTE_DPA_FP8_RECIPE="DelayedScaling"       # switch to DS                  |
|                   |           | export NVTE_DPA_FP8_FORMAT="HYBRID"               # or "E4M3", "E5M2"             |
|                   |           | export NVTE_DPA_FP8DS_AMAX_ALGO="most_recent"     # or "max"                      |
|                   |           | export NVTE_DPA_FP8DS_AMAX_HISTLEN=1              # or any other integer          |
|                   |           | export NVTE_DPA_FP8DS_REDUCE_AMAX=1               # or 0                          |
+-------------------+-----------+-----------------------------------------------------------------------------------+
| FP8DS             | FP8CS     | Pass FP8DS to autocast();                                                         |
|                   |           | Attention uses FP8DS for S, dP tensors, and creates a new FP8CS recipe for QKV, O,|
|                   |           | dO, dQKV tensors based on fp8_format, fp8_dpa, fp8_mha from linear FP8DS;         |
|                   |           | export NVTE_DPA_FP8_RECIPE="Float8CurrentScaling" # switch to CS                  |
+-------------------+-----------+-----------------------------------------------------------------------------------+
| FP8CS             | FP8CS     | Pass FP8CS to autocast();                                                         |
|                   |           | Attention uses FP8CS for QKV, O, dO, dQKV tensors, and creates a new FP8DS recipe |
|                   |           | for S, dP tensors based on fp8_format, fp8_dpa, fp8_mha from linear FP8CS and:    |
|                   |           | export NVTE_DPA_FP8DS_AMAX_ALGO="most_recent"     # or "max"                      |
|                   |           | export NVTE_DPA_FP8DS_AMAX_HISTLEN=1              # or any other integer          |
|                   |           | export NVTE_DPA_FP8DS_REDUCE_AMAX=1               # or 0                          |
+-------------------+-----------+-----------------------------------------------------------------------------------+
| MXFP8             | FP8CS     | Pass MXFP8 to autocast();                                                         |
|                   |           | Attention creates a new FP8CS recipe based on fp8_format, fp8_dpa, fp8_mha from   |
|                   |           | linear MXFP8, and:                                                                |
|                   |           | export NVTE_DPA_FP8_RECIPE="Float8CurrentScaling" # switch to CS                  |
|                   |           | export NVTE_DPA_FP8DS_AMAX_ALGO="most_recent"     # or "max"                      |
|                   |           | export NVTE_DPA_FP8DS_AMAX_HISTLEN=1              # or any other integer          |
|                   |           | export NVTE_DPA_FP8DS_REDUCE_AMAX=1               # or 0                          |
+-------------------+-----------+-----------------------------------------------------------------------------------+
| NVFP4             | FP8CS     | Pass NVFP4 to autocast();                                                         |
|                   |           | Attention creates a new FP8CS recipe for QKV, O, dO, dQKV, and a new FP8DS recipe |
|                   |           | for S, dP, based on the fp8_dpa, fp8_mha values from linear NVFP4 and:            |
|                   |           | export NVTE_DPA_FP8_RECIPE="Float8CurrentScaling" # switch to CS                  |
|                   |           | export NVTE_DPA_FP8_FORMAT="HYBRID"               # or "E4M3", "E5M2"             |
|                   |           | export NVTE_DPA_FP8DS_AMAX_ALGO="most_recent"     # or "max"                      |
|                   |           | export NVTE_DPA_FP8DS_AMAX_HISTLEN=1              # or any other integer          |
|                   |           | export NVTE_DPA_FP8DS_REDUCE_AMAX=1               # or 0                          |
+-------------------+-----------+-----------------------------------------------------------------------------------+
| FP8DS/FP8CS       | MXFP8     | Pass FP8DS/FP8CS to autocast();                                                   |
|                   |           | Attention creates a new MXFP8 recipe based on fp8_format, fp8_dpa, fp8_mha from   |
|                   |           | linear FP8DS/FP8CS                                                                |
|                   |           | export NVTE_DPA_FP8_RECIPE="MXFP8BlockScaling"    # switch to MXFP8BS             |
+-------------------+-----------+-----------------------------------------------------------------------------------+
| MXFP8             | MXFP8     | Pass MXFP8 to autocast();                                                         |
+-------------------+-----------+-----------------------------------------------------------------------------------+
| NVFP4             | MXFP8     | Pass NVFP4 to autocast();                                                         |
|                   |           | Attention MXFP8 reuses the fp8_dpa, fp8_mha values from linear NVFP4;             |
|                   |           | export NVTE_DPA_FP8_RECIPE="MXFP8BlockScaling"    # switch to MXFP8BS             |
|                   |           | export NVTE_DPA_FP8_FORMAT="HYBRID"               # or "E4M3", "E5M2"             |
+-------------------+-----------+-----------------------------------------------------------------------------------+
"""
_dpa_fp8_recipe = os.getenv("NVTE_DPA_FP8_RECIPE", "")
formats = {"HYBRID": Format.HYBRID, "E4M3": Format.E4M3, "E5M2": Format.E5M2}
_dpa_fp8_format = formats[os.getenv("NVTE_DPA_FP8_FORMAT", "HYBRID")]
_dpa_fp8ds_amax_algo = os.getenv("NVTE_DPA_FP8DS_AMAX_ALGO", "most_recent")
_dpa_fp8ds_amax_histlen = int(os.getenv("NVTE_DPA_FP8DS_AMAX_HISTLEN", "1"))
_dpa_fp8ds_reduce_amax = os.getenv("NVTE_DPA_FP8DS_REDUCE_AMAX", "1") == "1"


# Plugin system: override FlashAttention and get_attention_backend if enabled
if os.environ.get("NVTE_PLUGIN"):
    import transformer_engine_torch as tex

    _FlashAttentionNative = FlashAttention
    FlashAttention = getattr(tex, "flash_attention", _FlashAttentionNative)
    _plugin_get_attention_backend = getattr(tex, "get_attention_backend", None)
    if _plugin_get_attention_backend is not None:
        dpa_utils._original_get_attention_backend = dpa_utils.get_attention_backend
        dpa_utils.get_attention_backend = _plugin_get_attention_backend


__all__ = ["DotProductAttention"]


def _pad_qkv_head_dim(query_layer, key_layer, value_layer):
    """Pad Q/K/V to the same head dimension for better backend selection result."""
    orig_head_dim_qk = query_layer.shape[-1]
    orig_head_dim_v = value_layer.shape[-1]
    padded_head_dim = max(orig_head_dim_qk, orig_head_dim_v)
    if orig_head_dim_qk < padded_head_dim:
        query_layer = F.pad(query_layer, (0, padded_head_dim - orig_head_dim_qk))
        key_layer = F.pad(key_layer, (0, padded_head_dim - key_layer.shape[-1]))
    if orig_head_dim_v < padded_head_dim:
        value_layer = F.pad(value_layer, (0, padded_head_dim - orig_head_dim_v))
    return query_layer, key_layer, value_layer, orig_head_dim_qk, orig_head_dim_v


def _trim_output(attn_out, num_attention_heads, padded_head_dim_v, orig_head_dim_v):
    """Trim FlashAttention output after padding V to a larger head dimension."""
    out_shape = attn_out.shape[:-1]
    attn_out = attn_out.reshape(*out_shape, num_attention_heads, padded_head_dim_v)
    return attn_out[..., :orig_head_dim_v].reshape(*out_shape, -1)


def _needs_eager_dpa(call: Dict[str, Any]) -> Optional[str]:
    """Why this DotProductAttention call has to run outside the graph, or None.

    `call` maps `DotProductAttention.forward`'s parameter names to the arguments
    this call passed, including `self`.
    """
    # FP8 GEMMs with the attention itself in high precision -- the common
    # training setup -- stay on the compiled path; only FP8 attention bails out.
    qstate = FP8GlobalStateManager.quantization_state
    fp8_recipe = qstate.fp8_recipe
    if qstate.fp8_enabled and fp8_recipe is not None:
        if fp8_recipe.fp8_dpa or fp8_recipe.fp8_mha:
            return "FP8 attention"

    if call["self"].cp_group is not None:
        return "context parallelism"

    if call.get("checkpoint_core_attention", False):
        return "activation checkpointing of the attention"

    if call.get("thd_attention_policies") is not None:
        return "mixed THD attention policies"

    qkv_format = call.get("qkv_format") or call["self"].qkv_format
    if qkv_format == "thd" and (
        call.get("max_seqlen_q") is None or call.get("max_seqlen_kv") is None
    ):
        # Deriving it reads the sequence lengths off cu_seqlens, which is a
        # device synchronization and a data-dependent value while tracing.
        return "deriving max_seqlen from cu_seqlens"

    if call.get("qkv_layer") is None and call.get("kv_layer") is None:
        qkv = [call.get(name) for name in ("query_layer", "key_layer", "value_layer")]
        if dpa_utils.qkv_layout_needs_detection(*qkv):
            return "detecting packed q/k/v that were not declared via qkv_layer/kv_layer"

    if call["self"].rng_states_tracker is not None and call["self"].attention_dropout > 0:
        # Forking the tracker swaps the global CUDA generator state, which Dynamo
        # refuses to trace. With no dropout there is nothing to fork for.
        return "attention dropout under a CUDA RNG states tracker"
    return None


def _unpack_packed_qkv(
    qkv_layer: Optional[torch.Tensor],
    kv_layer: Optional[torch.Tensor],
    query_layer: Optional[torch.Tensor],
    key_layer: Optional[torch.Tensor],
    value_layer: Optional[torch.Tensor],
    qkv_format: str,
    qkv_interleave_dim: int,
    inference_params: Optional[InferenceParams],
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[str]]:
    """Resolve declarative packed inputs into q/k/v.

    Derives q/k/v as zero-copy views of the packed buffer (``qkv_layer`` or
    ``kv_layer``) and constructs the exact layout string from the declaration.
    The layout enum is truthful by construction, so no pointer-based detection
    is needed downstream (this also covers thd and FP8 DPA).

    Returns ``(query_layer, key_layer, value_layer, declared_qkv_layout)``;
    the layout is ``None`` when no packed input is given.
    """
    if qkv_layer is None and kv_layer is None:
        if query_layer is None or key_layer is None or value_layer is None:
            raise ValueError(
                "query_layer, key_layer and value_layer are required unless packed"
                " inputs (qkv_layer or query_layer + kv_layer) are provided."
            )
        return query_layer, key_layer, value_layer, None

    if qkv_layer is not None and kv_layer is not None:
        raise ValueError("qkv_layer and kv_layer are mutually exclusive.")
    if inference_params is not None:
        raise ValueError(
            "Packed inputs (qkv_layer/kv_layer) are not supported with KV caching"
            " (inference_params); pass separate query/key/value tensors instead."
        )
    if qkv_interleave_dim not in (-3, -2):
        raise ValueError(
            "qkv_interleave_dim must be -3 (e.g. bs3hd) or -2 (e.g. bsh3d), got"
            f" {qkv_interleave_dim}."
        )
    packed = qkv_layer if qkv_layer is not None else kv_layer
    # The declared layout describes the packed buffer's memory, so it must have
    # stride 1 in its last dimension (the check get_qkv_layout would otherwise
    # perform on the derived q/k/v views).
    if packed.stride(-1) != 1:
        raise ValueError(
            "The packed tensor (qkv_layer/kv_layer) must have stride 1 in its last"
            f" dimension, got strides {tuple(packed.stride())}."
        )

    def _unpack(packed: torch.Tensor, num: int) -> Tuple[torch.Tensor, ...]:
        # With select, autograd would build each view's gradient as a zero-filled tensor of
        # the packed shape and sum them. SplitAlongDim instead returns the backend's packed
        # gradient buffer when the view gradients alias it, or concatenates them otherwise.
        # Its backward inspects data pointers, which dynamo cannot trace.
        if torch.compiler.is_compiling() or isinstance(packed, QuantizedTensorStorage):
            return tuple(packed.select(qkv_interleave_dim, i) for i in range(num))
        return tuple(
            x.squeeze(qkv_interleave_dim)
            for x in SplitAlongDim.apply(packed, qkv_interleave_dim, [1] * num)
        )

    def _packed_layout(fmt: str, num: int) -> str:
        # bshd + 3 @ -3 -> bs3hd; bshd + 3 @ -2 -> bsh3d; thd + 2 @ -2 -> th2d
        pos = len(fmt) + qkv_interleave_dim + 1
        return fmt[:pos] + str(num) + fmt[pos:]

    if qkv_layer is not None:
        if any(x is not None for x in (query_layer, key_layer, value_layer)):
            raise ValueError(
                "qkv_layer already packs Q, K and V: query_layer, key_layer and"
                " value_layer must be None when qkv_layer is provided."
            )
        expected_rank = 4 if qkv_format == "thd" else 5
        if qkv_layer.dim() != expected_rank:
            raise ValueError(
                f"qkv_layer must be a {expected_rank}D tensor for"
                f" qkv_format={qkv_format!r}, got {qkv_layer.dim()}D."
            )
        if qkv_layer.shape[qkv_interleave_dim] != 3:
            raise ValueError(
                f"qkv_layer must have size 3 at dim {qkv_interleave_dim}"
                f" (qkv_interleave_dim), got shape {tuple(qkv_layer.shape)}."
            )
        query_layer, key_layer, value_layer = _unpack(qkv_layer, 3)
        return query_layer, key_layer, value_layer, _packed_layout(qkv_format, 3)

    if query_layer is None:
        raise ValueError(
            "kv_layer packs only K and V: query_layer is required when kv_layer is provided."
        )
    if key_layer is not None or value_layer is not None:
        raise ValueError(
            "kv_layer already packs K and V: key_layer and value_layer must be"
            " None when kv_layer is provided."
        )
    if kv_layer.dim() != query_layer.dim() + 1:
        raise ValueError(
            "kv_layer must have one more dimension than query_layer, got"
            f" {kv_layer.dim()}D kv_layer and {query_layer.dim()}D query_layer."
        )
    if kv_layer.shape[qkv_interleave_dim] != 2:
        raise ValueError(
            f"kv_layer must have size 2 at dim {qkv_interleave_dim}"
            f" (qkv_interleave_dim), got shape {tuple(kv_layer.shape)}."
        )
    key_layer, value_layer = _unpack(kv_layer, 2)
    return (
        query_layer,
        key_layer,
        value_layer,
        f"{qkv_format}_{_packed_layout(qkv_format, 2)}",
    )


class DotProductAttention(TransformerEngineBaseModule):
    r"""Allows the model to jointly attend to information from different
    representation subspaces as described in the paper:
    `Attention Is All You Need <https://arxiv.org/abs/1706.03762>`_.

    .. note::

        Argument :attr:`attention_mask` in the ``forward`` call is only used when
        :attr:`attn_mask_type` includes '"padding"' or ``"arbitrary"``.

    .. warning::

        FlashAttention uses a non-deterministic algorithm for optimal performance. To observe
        deterministic behavior at the cost of performance, use FlashAttention version >= ``2.4.1``
        and set the environment variable :attr:`NVTE_ALLOW_NONDETERMINISTIC_ALGO=0`. In order
        to disable ``flash-attn`` entirely, set :attr:`NVTE_FLASH_ATTN=0`.

    .. note::

        Transformer Engine stores the FP8 metadata under a ``._extra_state`` key when checkpointing.
        As the FP8 attention support expands from one backend to multiple backends, the location
        of that key has also shifted (see `FP8 checkpoint compatibility <https://docs.nvidia.com/deeplearning/transformer-engine/faq.html#fp8-checkpoint-compatibility>`_).

    .. rubric:: Fine-grained Linear and attention recipes

    .. warning::

        Fine-grained attention configuration through ``CustomRecipe`` and a quantizer factory is
        experimental and subject to change.

    A quantizer factory can select different recipes for Linear and DotProductAttention tensors
    using ``QuantizerRole``. DotProductAttention itself supports only its fixed recipe families:
    FP8 delayed scaling, FP8 current scaling, and MXFP8 block scaling. In particular, a factory may
    return NVFP4 quantizers for Linear roles, but it must not return NVFP4 quantizers for DPA roles.

    .. list-table:: Example Linear and attention combinations
        :header-rows: 1

        * - Linear
          - Attention
          - Configuration
          - Status
        * - NVFP4
          - FP8 current scaling for QKV/O and delayed scaling for S/dP
          - ``nvfp4_linear_fp8_dpa_factory``
          - Validated factory provided by Transformer Engine
        * - NVFP4
          - MXFP8
          - User-defined factory shown below
          - Experimental example; not broadly validated

    The validated NVFP4 Linear + FP8 attention combination is available from the quantizer factory
    zoo::

        from transformer_engine.common.recipe import CustomRecipe
        from transformer_engine.pytorch.quantization import autocast
        from transformer_engine.pytorch.custom_recipes.quantizer_factory_zoo import (
            nvfp4_linear_fp8_dpa_factory,
        )

        recipe = CustomRecipe(
            qfactory=nvfp4_linear_fp8_dpa_factory,
            fp8_dpa=True,
        )
        with autocast(recipe=recipe):
            output = model(input)

    The following factory demonstrates the experimental NVFP4 Linear + MXFP8 attention
    combination. With ``CustomRecipe``, the per-role selection is expressed directly in the
    factory, so ``NVTE_DPA_FP8_RECIPE`` is not needed. DPA also issues hint-only roles for its
    output boundaries; these must resolve to a DPA-supported quantizer even when the boundary
    tensor remains in BF16. For MXFP8 attention, the fused kernel handles the S/dP slots
    internally, so their factory-provided quantizers are not consumed::

        from transformer_engine.common.recipe import CustomRecipe
        from transformer_engine.pytorch.constants import DType
        from transformer_engine.pytorch.custom_recipes.quantizer_factories import nvfp4_factory
        from transformer_engine.pytorch.quantization import autocast
        from transformer_engine.pytorch.tensor.mxfp8_tensor import MXFP8Quantizer

        def nvfp4_linear_mxfp8_dpa_factory(role):
            # NVFP4 for Linear roles and MXFP8 for supported DPA roles.
            is_dpa = role is not None and role.module_type == "dpa"
            is_dpa_boundary = (
                role is not None
                and not role.module_type
                and ("dpa_output" in role.name or "dpa_grad_input" in role.name)
            )

            if is_dpa or is_dpa_boundary:
                is_bwd_role = (
                    is_dpa and role.tensor_type in ("do", "dp", "dqkv")
                ) or (
                    is_dpa_boundary and "dpa_grad_input" in role.name
                )
                fp8_dtype = DType.kFloat8E5M2 if is_bwd_role else DType.kFloat8E4M3
                return MXFP8Quantizer(fp8_dtype=fp8_dtype)

            return nvfp4_factory(role)

        recipe = CustomRecipe(
            qfactory=nvfp4_linear_mxfp8_dpa_factory,
            fp8_dpa=True,
        )
        with autocast(recipe=recipe):
            output = model(input)


    Parameters
    ----------
    num_attention_heads : int
                         number of attention heads in the transformer layer.
    kv_channels : Union[int, Tuple[int, int]]
                the head size in key and value tensors. If the same, :attr:`kv_channels` can be
                an integer; if not, :attr:`kv_channels` should be a tuple of two integers.
    num_gqa_groups : Optional[int], default = None
                    number of GQA groups in the transformer layer.
                    Grouped Query Attention is described in
                    `this paper <https://arxiv.org/pdf/2305.13245.pdf>`_.
                    This only affects the keys and values, not the queries.
                    GQA-1 is equivalent to Multi-Query Attention
                    (`MQA <https://arxiv.org/pdf/1911.02150.pdf>`_), while GQA-H
                    is equivalent to MHA, i.e. ``num_gqa_groups = num_attention_heads``.
    attention_dropout : float, default = 0.0
                      dropout probability for the dropout op during multi-head attention.
    attn_mask_type : str, default = "causal"
                   type of attention mask passed into softmax operation, options are ``"no_mask"``,
                   ``"padding"``, ``"causal"``, ``"padding,causal"``, ``"causal,padding"``,
                   ``"padding_causal"``, ``"causal_bottom_right"``, ``"padding_causal_bottom_right"``, and
                   ``"arbitrary"``, where ``"padding,causal"``, ``"causal,padding"`` and ``"padding_causal"``
                   are equivalent. This arg can be overridden by :attr:`attn_mask_type` in the
                   :meth:`forward` method. It is useful for cases involving compilation/tracing, e.g.
                   ONNX export, and the forward arg is useful for dynamically changing mask types,
                   e.g. a different mask for training and inference.

                   1. For ``"no_mask"``, no attention mask is applied.
                   2. For ``"causal"``, ``"causal_bottom_right"``, or the causal mask in
                      ``"padding_causal"`` and ``"padding_causal_bottom_right"``, Transformer Engine
                      calculates and applies an upper triangular mask to the softmax input.
                      No user input is needed. Causal masks without the ``"bottom_right"`` appendix align
                      the diagonal line to the top left corner of the softmax matrix. With
                      ``"bottom_right"``, the causal mask is aligned to the bottom right corner, which is
                      often used in inference/KV caching.
                   3. For ``"padding"``, or the padding mask in ``"padding_causal"`` and
                      ``"padding_causal_bottom_right"``, users need to provide the locations of padded
                      tokens, either via :attr:`cu_seqlens_q` and :attr:`cu_seqlens_kv` (both of shape
                      ``[batch_size + 1]``), or via :attr:`attention_mask` (one tensor for self-attention
                      of shape ``[batch_size, 1, 1, max_seqlen_q]``, or two tensors in a tuple for
                      cross-attention of shapes ``[batch_size, 1, 1, max_seqlen_q]`` and
                      ``[batch_size, 1, 1, max_seqlen_kv]``).
                   4. For ``"arbitrary"``, users need to provide a mask that is broadcastable to
                      the shape of softmax input ``[batch_size, num_heads, max_seqlen_q, max_seqlen_kv]``.

    window_size : Optional[Tuple[int, int]], default = None
                sliding window size for local attention, where query at position i attends to keys
                in ``[i + seqlen_k - seqlen_q - window_size[0], i + seqlen_k - seqlen_q
                + window_size[1]] inclusive. Special cases ``(-1, -1)`` and ``(-1, 0)`` mean no sliding
                window and causal mask specifically. Both ``causal`` and ``causal_bottom_right`` masks
                map to ``window_size = (-1, 0)`` and Transformer Engine distinguishes them based on
                ``attn_mask_type``. Similar to :attr:`attn_mask_type`, ``window_size`` can
                be overridden by :attr:`window_size` in ``forward`` as well.
    bottom_right_diagonal: Optional[bool], default = `None`
                Align sliding window and ALiBi diagonal to the top left (`False`)
                or bottom right (`True`) corner of the softmax matrix in the encoder.
                If `None`, it will be set to `False` for `attn_mask_type` =
                {'causal', 'padding_causal'} and `True` for other mask types.
    softcap : float, default = 0.0
                tanh logit softcapping value applied to the attention scores as
                ``softcap * tanh(scores / softcap)``. A value of ``0.0`` disables
                softcapping. Similar to :attr:`window_size`, ``softcap`` can be
                overridden by :attr:`softcap` in ``forward`` as well.
    attention_type : str, default = "self"
                   type of attention, either ``"self"`` and ``"cross"``.
    layer_number : int, default = None
                 layer number of the current ``DotProductAttention`` when multiple such modules
                 are concatenated, for instance in consecutive transformer blocks.
    qkv_format : str, default = "sbhd"
               dimension format for ``query_layer``, ``key_layer`` and ``value_layer``,
               {``"sbhd"``, ``"bshd"``, ``"thd"``}. ``s`` stands for the sequence length, ``b`` batch size,
               ``h`` the number of heads, ``d`` head size, and ``t`` the total number of tokens
               in a batch, with ``t = sum(s_i), for i = 0...b-1``. ``"sbhd"`` and ``"bshd"`` formats
               are used for when sequences in a batch are of equal length or padded to
               equal length, and the ``"thd"`` format is used for when sequences in a batch
               have different lengths. Please note that these formats do not reflect how
               tensors ``query_layer``, ``key_layer``, ``value_layer`` are laid out in memory.
               For that, please use ``get_qkv_layout`` to gain the layout information.
    softmax_scale : Optional[float], default = None
                softmax scale for the attention scores. If ``None``, defaults to
                ``1.0/math.sqrt(kv_channels if isinstance(kv_channels, int) else kv_channels[0])``.
    softmax_type : str = {'vanilla', 'off-by-one', 'learnable'}, default = 'vanilla'
                 Softmax type as described in the paper
                 `Efficient Streaming Language Models with Attention Sinks
                 <https://arxiv.org/pdf/2309.17453v3>`_.

                 For a given attention score :math:`S = Q \cdot K^T`, of shape ``[b, h, s_q, s_kv]``:

                 * ``'vanilla'``:

                   .. math::
                      Softmax(S)_{:,:,:,i} = \frac{\exp(S_{:,:,:,i})}{\sum_j \exp(S_{:,:,:,j})}

                 * ``'off-by-one'``:

                   .. math::
                      Softmax(S)_{:,:,:,i} = \frac{\exp(S_{:,:,:,i})}{1 + \sum_j \exp(S_{:,:,:,j})}

                 * ``'learnable'``:

                   .. math::
                      Softmax(S)_{:,h,:,i} = \frac{\exp(S_{:,h,:,i})}{\exp(\alpha_h) + \sum_j \exp(S_{:,h,:,j})}

                   where :math:`\alpha` is a learnable parameter of shape ``[h]``.

                 ``'off-by-one'`` and ``'learnable'`` softmax types are also called sink attention
                 (``'zero sink'`` and ``'learnable sink'``).

    return_max_logit : Optional[bool], default = False
                     If true, returns the maximum attention score that can be used in a Muon optimizer to
                     rescale the Q and K projection weights (see `Muon is Scalable for LLM Training
                     <https://arxiv.org/pdf/2502.16982>`_).
                     :math:`\text{max_logit} = \max(S)`, where :math:`S = \text{mask}(Q \cdot K^T \cdot \text{softmax_scale} + \text{bias})` of shape ``[b, h, s_q, s_kv]``,
                     and :math:`\text{max_logit}` is of shape ``[h]``.
    name : Optional[str], default = None
                module instance name.

    Parallelism parameters
    ----------------------
    sequence_parallel : bool, default = False
                       if set to ``True``, uses sequence parallelism.
    tp_size : int, default = 1
             tensor parallel world size.
    tp_group : ProcessGroup, default = None
              tensor parallel process group.
    cp_group : Union[ProcessGroup, List[ProcessGroup]], default = None
              context parallel process group.
              ``ProcessGroup`` is for :attr:`cp_comm_type` of ``"p2p"``, ``"all_gather"``, and ``"a2a"``.
              ``List[ProcessGroup]`` is for :attr:`cp_comm_type` of ``"a2a+p2p"``, where :attr:`cp_group[0]`
              and :attr:`cp_group[1]` are for ``"a2a"`` and ``"p2p"`` communications respectively.
    cp_global_ranks : list of global rank IDs, default = None
                     global rank IDs of GPUs that are in ``cp_group``.
    cp_stream : CUDA stream, default = None
               context parallelism splits flash attention into multiple steps for
               compute and communication overlapping. To address the wave quantization
               issue of each split step, we add an additional CUDA stream so that we
               can overlap two flash attention kernels.
    cp_comm_type : str, default = "p2p"
                  inter-gpu communication type for context parallelism.
                  Can be ``"p2p"`` or ``"all_gather"`` or ``"a2a"`` or ``"a2a+p2p"``.

                  - ``"p2p"``: Exchange KV chunks with P2P communications in ring topology.
                    P2P is async and can be overlapped with attention compute.
                  - ``"all_gather"``: All-gather to get full sequence of KV before attention.
                    The all-gather is not async, and cannot be overlapped.
                  - ``"a2a"``: Like DeepSpeed Ulysses, scatter attention heads across the CP
                    group, and gather to get full sequence of QKV.
                  - ``"a2a+p2p"``: hierarchical CP implementation. First applying a2a to QKV
                    across each CP sub-group (e.g., via NVLink), then exchanging KV with
                    p2p between sub-groups (e.g., via IBLink).
    """

    def __init__(
        self,
        num_attention_heads: int,
        kv_channels: Union[int, Tuple[int, int]],
        num_gqa_groups: Optional[int] = None,
        attention_dropout: float = 0.0,
        qkv_format: str = "sbhd",
        attn_mask_type: str = "causal",
        window_size: Optional[Tuple[int, int]] = None,
        bottom_right_diagonal: Optional[bool] = None,
        softcap: float = 0.0,
        sequence_parallel: bool = False,
        tp_size: int = 1,
        get_rng_state_tracker: Optional[Callable] = None,
        tp_group: Optional[dist_group_type] = None,
        layer_number: Optional[int] = None,
        attention_type: str = "self",
        cp_group: Optional[Union[dist_group_type, List[dist_group_type]]] = None,
        cp_global_ranks: List[int] = None,
        cp_stream: torch.cuda.Stream = None,
        cp_comm_type: str = "p2p",
        softmax_scale: Optional[float] = None,
        softmax_type: str = "vanilla",
        return_max_logit: Optional[bool] = False,
        name: Optional[str] = None,
    ) -> None:
        super().__init__(name=name)

        # Cache the native recipe labels inferred from custom DPA quantizers.
        # ``init_fp8_metadata`` runs on every forward, while the quantizers only
        # change when their recipe state is rebuilt.
        self._custom_dpa_local_recipes_cache_key: Optional[Tuple[Any, ...]] = None
        self._custom_dpa_local_recipes_cache: Optional[List[Recipe]] = None
        self._qkv_capabilities_quantizer: Optional[Any] = None
        self._qkv_capabilities_cache: Optional[Tuple[bool, bool]] = None

        self.logger = logging.getLogger("DotProductAttention")
        self.logger.setLevel(attn_log._log_level)
        if not self.logger.hasHandlers():
            self.logger.addHandler(attn_log._stream_handler)
        self.qkv_format = qkv_format
        attn_mask_type = attn_mask_type.replace(",", "_")
        if attn_mask_type == "causal_padding":
            attn_mask_type = "padding_causal"
        self.attn_mask_type = attn_mask_type
        self.window_size = dpa_utils.check_set_window_size(attn_mask_type, window_size)
        self.bottom_right_diagonal = bottom_right_diagonal
        self.softcap = softcap
        if tp_group is None:
            self.tp_size = tp_size
            if tp_size == 1:
                self.set_tensor_parallel_group(tp_group)
        else:
            self.tp_size = get_distributed_world_size(tp_group)
            self.set_tensor_parallel_group(tp_group)
        self.get_rng_state_tracker = get_rng_state_tracker
        self.num_attention_heads = num_attention_heads
        self.layer_number = 1 if layer_number is None else layer_number
        self.cp_group = cp_group
        self.cp_global_ranks = cp_global_ranks
        self.cp_stream = cp_stream
        self.cp_comm_type = cp_comm_type
        self.load_balancing_strategy = CPLoadBalancingStrategy.DUAL_CHUNK_SWAP

        self.hidden_size_per_attention_head_k = (
            kv_channels if isinstance(kv_channels, int) else kv_channels[0]
        )
        self.hidden_size_per_attention_head_v = (
            kv_channels if isinstance(kv_channels, int) else kv_channels[1]
        )

        self.num_gqa_groups = num_attention_heads if num_gqa_groups is None else num_gqa_groups
        self.num_gqa_groups_per_partition = int(self.num_gqa_groups // self.tp_size)

        assert (
            num_attention_heads % self.num_gqa_groups == 0
        ), "The number of attention heads must be divisible by the number of GQA groups!"

        self.rng_states_tracker = None
        if sequence_parallel or get_rng_state_tracker is None:
            attention_dropout_ctx = nullcontext
        else:
            self.rng_states_tracker = get_rng_state_tracker()
            set_all_rng_states(self.rng_states_tracker.get_states())
            # Forking only matters if the dropout actually draws from the generator.
            attention_dropout_ctx = (
                self.rng_states_tracker.fork if attention_dropout > 0 else nullcontext
            )

        if softmax_scale is None:
            softmax_scale = 1.0 / math.sqrt(
                kv_channels if isinstance(kv_channels, int) else kv_channels[0]
            )
        self.softmax_scale = softmax_scale

        self.deterministic = (
            not bool(int(os.getenv("NVTE_ALLOW_NONDETERMINISTIC_ALGO", "1")))
            or torch.are_deterministic_algorithms_enabled()
        )

        assert attention_type in AttnTypes, f"attention_type {attention_type} not supported"

        self.attention_type = attention_type
        self.attention_dropout = attention_dropout
        self.return_max_logit = return_max_logit

        self.softmax_type = softmax_type
        if self.softmax_type == "vanilla":
            self.softmax_offset = None
        if self.softmax_type == "off-by-one":
            self.softmax_offset = torch.zeros(
                self.num_attention_heads // self.tp_size, device=te_device_type()
            )
        if self.softmax_type == "learnable":
            self.register_parameter(
                "softmax_offset",
                Parameter(
                    torch.zeros(self.num_attention_heads // self.tp_size, device=te_device_type())
                ),
                get_rng_state_tracker=get_rng_state_tracker,
            )

        attn_kwargs = {
            "attention_dropout": attention_dropout,
            "attention_dropout_ctx": attention_dropout_ctx,
        }

        self.flash_attention = FlashAttention(
            softmax_scale,
            attention_type=attention_type,
            layer_number=layer_number,
            deterministic=self.deterministic,
            **attn_kwargs,
        )

        # Instantiating three types since use of flash-attn and FusedAttention
        # might be ruled out due to forward inputs.
        self.fused_attention = FusedAttention(
            softmax_scale,
            attention_type=attention_type,
            layer_number=layer_number,
            deterministic=self.deterministic,
            **attn_kwargs,
            softmax_type=self.softmax_type,
            return_max_logit=self.return_max_logit,
        )

        self.unfused_attention = UnfusedDotProductAttention(
            softmax_scale,
            attention_type=attention_type,
            **attn_kwargs,
            layer_number=layer_number,
            softmax_type=self.softmax_type,
            return_max_logit=self.return_max_logit,
        )

        # Triton MLA backend for SM80 (A100). Opt-in via NVTE_MLA_TRITON=1; see
        # :meth:`forward` for the dispatch conditions. Always instantiated so
        # the env var can be flipped at runtime; the underlying triton kernel
        # is JIT-compiled lazily on first invocation.
        self.mla_triton_attention = (
            MLATritonAttention(
                softmax_scale,
                attention_dropout=attention_dropout,
            )
            if attention_dropout == 0.0
            else None
        )

        def remove_extra_states_check(self, incompatible_keys):  # pylint: disable=unused-argument
            """
            Temporarily remove core_attention._extra_state as a missing key
            when loading older Transformer Engine checkpoints. Will phase out
            this hook in Transformer Engine 2.0.
            """
            for key in incompatible_keys.missing_keys:
                if "core_attention._extra_state" in key:
                    incompatible_keys.missing_keys.remove(key)

        self.register_load_state_dict_post_hook(remove_extra_states_check)

    def _load_from_state_dict(
        self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
    ):
        """
        This function helps to load Transformer Engine 1.6 and 1.7 checkpoints, where FP8 attention
        metadata is stored under the ``core_attention.fused_attention._extra_state`` key and not the
        ``core_attention._extra_state`` key. Please see `FP8 checkpoint compatibility
        <https://docs.nvidia.com/deeplearning/transformer-engine/faq.html#fp8-checkpoint-compatibility>`_ for more details.
        """
        fused_attn_key = False
        dot_product_attn_key = False
        for k in state_dict.keys():
            if "core_attention.fused_attention._extra_state" in k:
                fused_attn_key = True
            if "core_attention._extra_state" in k:
                dot_product_attn_key = True
        if fused_attn_key and not dot_product_attn_key:
            prefix = prefix + "fused_attention."
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )

    def _checkpointed_attention_forward(
        self,
        attention_func: Callable,
        *forward_args: Tuple[torch.Tensor, ...],
        **forward_kwargs: Dict[str, Any],
    ) -> torch.Tensor:
        """Forward method with activation checkpointing."""

        def custom_forward(*input_args, **input_kwargs):
            return attention_func(*input_args, **input_kwargs)

        hidden_states = checkpoint(
            custom_forward,
            distribute_saved_activations=False,
            get_rng_state_tracker=self.get_rng_state_tracker,
            tp_group=self.tp_group,
            *forward_args,
            **forward_kwargs,
        )

        return hidden_states

    def set_context_parallel_group(
        self,
        cp_group: Union[dist_group_type, List[dist_group_type], None],
        cp_global_ranks: List[int],
        cp_stream: torch.cuda.Stream,
        cp_comm_type: str = "p2p",
        load_balancing_strategy=CPLoadBalancingStrategy.DUAL_CHUNK_SWAP,
    ) -> None:
        """
        Set the context parallel attributes for the given
        module before executing the forward pass.

        Parameters
        ----------
        cp_group : Union[ProcessGroup, List[ProcessGroup]]
                  context parallel process group.
                  ``ProcessGroup`` is for :attr:`cp_comm_type` of ``"p2p"``, ``"all_gather"``, and ``"a2a"``.
                  ``List[ProcessGroup]`` is for :attr:`cp_comm_type` of ``"a2a+p2p"``, where :attr:`cp_group[0]`
                  and :attr:`cp_group[1]` are for ``"a2a"`` and ``"p2p"`` communications respectively.
        cp_global_ranks : List[int]
                         list of global ranks in the context group.
        cp_stream : torch.cuda.Stream
                   cuda stream for context parallel execution.
        cp_comm_type : str, default = "p2p"
                      inter-gpu communication type for context parallelism.
                      Can be ``"p2p"`` or ``"all_gather"`` or ``"a2a"`` or ``"a2a+p2p"``.

                      - ``"p2p"``: Exchange KV chunks with P2P communications in ring topology.
                        P2P is async and can be overlapped with attention compute.
                      - ``"all_gather"``: All-gather to get full sequence of KV before attention.
                        The all-gather is not async, and cannot be overlapped.
                      - ``"a2a"``: Like DeepSpeed Ulysses, scatter attention heads across the CP
                        group, and gather to get full sequence of QKV.
                      - ``"a2a+p2p"``: hierarchical CP implementation. First applying a2a to QKV
                        across each CP sub-group (e.g., via NVLink), then exchanging KV with
                        p2p between sub-groups (e.g., via IBLink).
        load_balancing_strategy : CPLoadBalancingStrategy
                                  token partition strategy for context-parallel attention.
        """
        assert isinstance(load_balancing_strategy, CPLoadBalancingStrategy), (
            f"Expected {CPLoadBalancingStrategy.__name__}, "
            f"got {type(load_balancing_strategy).__name__}."
        )
        self.cp_group = cp_group
        self.cp_global_ranks = cp_global_ranks
        self.cp_stream = cp_stream
        self.cp_comm_type = cp_comm_type
        self.load_balancing_strategy = load_balancing_strategy

    def init_fp8_metadata(self, num_gemms: int = 1) -> None:
        """
        Override TransformerEngineBaseModule.init_fp8_metadata to allow for more flexible recipe support.
        Initialize fp8 related metadata and tensors during fprop.
        """
        _original_recipe = self.fp8_meta.get("recipe", None)

        # get_fp8_recipe() may build a default Recipe, which asserts it is not tracing.
        # With quantization off the base class does all that is needed.
        qstate = FP8GlobalStateManager.quantization_state
        if torch.compiler.is_compiling() and not (
            qstate.fp8_enabled or qstate.fp8_calibration or qstate.fp8_parameters
        ):
            super().init_fp8_metadata(num_gemms=num_gemms)
            return

        # global recipe set in autocast()
        fp8_recipe = FP8GlobalStateManager.get_fp8_recipe()
        if fp8_recipe.custom():
            super().init_fp8_metadata(num_gemms=num_gemms)
            fwd_quantizers = self.quantizers.get("scaling_fwd", ())
            cache_key = (
                id(self.fp8_meta.get("scaling_fwd")),
                tuple(id(quantizer) for quantizer in fwd_quantizers),
                fp8_recipe.fp8_format,
                fp8_recipe.fp8_dpa,
                fp8_recipe.fp8_mha,
            )
            if cache_key != self._custom_dpa_local_recipes_cache_key:
                self._custom_dpa_local_recipes_cache = _infer_custom_dpa_local_recipes(
                    fp8_recipe, self.fp8_meta, self.quantizers
                )
                self._custom_dpa_local_recipes_cache_key = cache_key

            if self._custom_dpa_local_recipes_cache is None:
                # Do not leave labels from an earlier supported quantizer
                # family attached after a rebuild to an unsupported family.
                self.fp8_meta.pop("local_recipes", None)
            else:
                self.fp8_meta["local_recipes"] = self._custom_dpa_local_recipes_cache
            return

        # switch/append recipe: fp8_recipe stays unchanged, but DPA.fp8_meta["recipe"] may be set to
        # a different recipe than fp8_recipe. DPA.quantizers may be a mix of different quantizers as well.
        #
        # fp8_recipe                | NVTE_DPA_FP8_RECIPE | self.fp8_meta["recipe"] | self.quantizers
        # --------------------------------------------------------------------------------------------
        # DelayedScaling (DS)       | unset               | DS                      | all DS
        # Float8CurrentScaling (CS) | unset               | DS                      | CS for QKV, O, dO, dQKV; DS for S, dP
        # x={DS, CS}                | y                   | refer to row x=y        | refer to row x=y
        fp8_recipe_dpa = fp8_recipe
        fp8_recipes = fp8_recipe
        if _dpa_fp8_recipe == "F16":
            # ignore the recipe from autocast, set fp8_dpa = False, fp8_mha = False
            fp8_recipe.fp8_dpa = False
            fp8_recipe.fp8_mha = False
        elif (
            fp8_recipe.float8_current_scaling() or fp8_recipe.mxfp8()
        ) and _dpa_fp8_recipe == "DelayedScaling":
            # reuse fp8_format, fp8_dpa, fp8_mha from fp8_recipe, and construct a DS recipe
            fake_recipe = DelayedScaling(
                fp8_format=fp8_recipe.fp8_format,
                amax_history_len=_dpa_fp8ds_amax_histlen,
                amax_compute_algo=_dpa_fp8ds_amax_algo,
                fp8_dpa=fp8_recipe.fp8_dpa,
                fp8_mha=fp8_recipe.fp8_mha,
                reduce_amax=_dpa_fp8ds_reduce_amax,
            )
            fp8_recipe_dpa = fake_recipe
            fp8_recipes = fp8_recipe_dpa
        elif fp8_recipe.nvfp4() and _dpa_fp8_recipe == "DelayedScaling":
            # reuse fp8_dpa, fp8_mha from fp8_recipe but not fp8_format; construct a DS recipe
            fake_recipe = DelayedScaling(
                fp8_format=_dpa_fp8_format,
                amax_history_len=_dpa_fp8ds_amax_histlen,
                amax_compute_algo=_dpa_fp8ds_amax_algo,
                fp8_dpa=fp8_recipe.fp8_dpa,
                fp8_mha=fp8_recipe.fp8_mha,
                reduce_amax=_dpa_fp8ds_reduce_amax,
            )
            fp8_recipe_dpa = fake_recipe
            fp8_recipes = fp8_recipe_dpa
        elif fp8_recipe.delayed() and _dpa_fp8_recipe == "Float8CurrentScaling":
            # reuse fp8_format, fp8_dpa, fp8_mha from fp8_recipe, and construct a CS+DS recipe
            fake_recipes = [
                Float8CurrentScaling(
                    fp8_format=fp8_recipe.fp8_format,
                    fp8_dpa=fp8_recipe.fp8_dpa,
                    fp8_mha=fp8_recipe.fp8_mha,
                ),
                fp8_recipe,
            ]
            fp8_recipe_dpa = fake_recipes[1]
            fp8_recipes = fake_recipes
        elif (
            fp8_recipe.float8_current_scaling()
            and _dpa_fp8_recipe in ("", "Float8CurrentScaling")
            and (fp8_recipe.fp8_dpa or fp8_recipe.fp8_mha)
        ):
            # use fp8_recipe for QKV, O, dO, dQKV, and construct a DS recipe for S, dP
            # reuse fp8_format, fp8_dpa, fp8_mha from fp8_recipe
            fake_recipe = DelayedScaling(
                fp8_format=fp8_recipe.fp8_format,
                amax_history_len=_dpa_fp8ds_amax_histlen,
                amax_compute_algo=_dpa_fp8ds_amax_algo,
                fp8_dpa=fp8_recipe.fp8_dpa,
                fp8_mha=fp8_recipe.fp8_mha,
                reduce_amax=_dpa_fp8ds_reduce_amax,
            )
            fp8_recipe_dpa = fake_recipe
            fp8_recipes = [fp8_recipe, fp8_recipe_dpa]
        elif fp8_recipe.mxfp8() and _dpa_fp8_recipe == "Float8CurrentScaling":
            # reuse fp8_format, fp8_dpa, fp8_mha from fp8_recipe, and construct a CS+DS recipe
            fake_recipes = [
                Float8CurrentScaling(
                    fp8_format=fp8_recipe.fp8_format,
                    fp8_dpa=fp8_recipe.fp8_dpa,
                    fp8_mha=fp8_recipe.fp8_mha,
                ),
                DelayedScaling(
                    fp8_format=fp8_recipe.fp8_format,
                    amax_history_len=_dpa_fp8ds_amax_histlen,
                    amax_compute_algo=_dpa_fp8ds_amax_algo,
                    fp8_dpa=fp8_recipe.fp8_dpa,
                    fp8_mha=fp8_recipe.fp8_mha,
                    reduce_amax=_dpa_fp8ds_reduce_amax,
                ),
            ]
            fp8_recipe_dpa = fake_recipes[1]
            fp8_recipes = fake_recipes
        elif fp8_recipe.nvfp4() and _dpa_fp8_recipe == "Float8CurrentScaling":
            # reuse fp8_dpa, fp8_mha from fp8_recipe but not fp8_format
            # construct a CS recipe for QKV, O, dO, dQKV and a DS recipe for S, dP
            fake_recipes = [
                Float8CurrentScaling(
                    fp8_format=_dpa_fp8_format,
                    fp8_dpa=fp8_recipe.fp8_dpa,
                    fp8_mha=fp8_recipe.fp8_mha,
                ),
                DelayedScaling(
                    fp8_format=_dpa_fp8_format,
                    amax_history_len=_dpa_fp8ds_amax_histlen,
                    amax_compute_algo=_dpa_fp8ds_amax_algo,
                    fp8_dpa=fp8_recipe.fp8_dpa,
                    fp8_mha=fp8_recipe.fp8_mha,
                    reduce_amax=_dpa_fp8ds_reduce_amax,
                ),
            ]
            fp8_recipe_dpa = fake_recipes[1]
            fp8_recipes = fake_recipes
        elif (
            fp8_recipe.delayed() or fp8_recipe.float8_current_scaling()
        ) and _dpa_fp8_recipe == "MXFP8BlockScaling":
            # reuse fp8_format, fp8_dpa, fp8_mha from fp8_recipe, and construct a MXFP8 recipe
            fake_recipe = MXFP8BlockScaling(
                fp8_format=fp8_recipe.fp8_format,
                fp8_dpa=fp8_recipe.fp8_dpa,
                fp8_mha=fp8_recipe.fp8_mha,
            )
            fp8_recipe_dpa = fake_recipe
            fp8_recipes = fp8_recipe_dpa
        elif fp8_recipe.nvfp4() and _dpa_fp8_recipe == "MXFP8BlockScaling":
            # reuse fp8_dpa, fp8_mha from fp8_recipe but not fp8_format; construct a MXFP8 recipe
            fake_recipe = MXFP8BlockScaling(
                fp8_format=_dpa_fp8_format,
                fp8_dpa=fp8_recipe.fp8_dpa,
                fp8_mha=fp8_recipe.fp8_mha,
            )
            fp8_recipe_dpa = fake_recipe
            fp8_recipes = fp8_recipe_dpa

        # reduce over TP+CP groups; expect fp8_group to be set up so
        # assume attention uses the same fp8_group as GEMMs
        fp8_group = FP8GlobalStateManager.get_fp8_group()

        self.fast_setattr("fp8_parameters", FP8GlobalStateManager.with_fp8_parameters())
        self.fast_setattr("fp8", FP8GlobalStateManager.is_fp8_enabled())
        self.fast_setattr("fp8_calibration", FP8GlobalStateManager.is_fp8_calibration())
        fp8_enabled = self.fp8 or self.fp8_calibration
        self.fp8_meta["fp8_checkpoint"] = self.fp8 or self.fp8_calibration
        if self.fp8_parameters or fp8_enabled:
            self.fp8_meta["global_recipe"] = fp8_recipe
            self.fp8_meta["local_recipes"] = (
                fp8_recipes if isinstance(fp8_recipes, List) else [fp8_recipes]
            )

        if self.fp8_parameters or fp8_enabled:
            if self.fp8_initialized and fp8_recipe_dpa == self.fp8_meta["recipe"]:
                # FP8 init has already been run and recipe is the same, don't do anything.
                return
            self.fp8_meta["recipe"] = fp8_recipe_dpa
            if fp8_recipe != fp8_recipe_dpa:
                # fp8_recipe has changed, rehash the key.
                autocast_key = FP8GlobalStateManager.get_unique_autocast_key(
                    fp8_recipe_dpa, fp8_group
                )
                FP8GlobalStateManager.quantization_state.autocast_arguments[autocast_key] = (
                    fp8_recipe_dpa,
                    fp8_group,
                )
        else:
            # If fp8 isn't enabled, turn off and return.
            self.fast_setattr("fp8_initialized", False)
            return

        if self.fp8_parameters and not self.fp8_initialized:
            self.fp8_meta["num_gemms"] = num_gemms
            self.init_fp8_meta_tensors(fp8_recipes)

        if fp8_enabled:
            # Set FP8 and other FP8 metadata
            self.fp8_meta["num_gemms"] = num_gemms
            self.fp8_meta["fp8_group"] = fp8_group

            # Set FP8_MAX per tensor according to recipe
            self.fp8_meta["fp8_max_fwd"] = self.fp8_meta["recipe"].fp8_format.value.max_fwd
            self.fp8_meta["fp8_max_bwd"] = self.fp8_meta["recipe"].fp8_format.value.max_bwd

            # Allocate scales and amaxes
            self.init_fp8_meta_tensors(fp8_recipes)
            self.fast_setattr("fp8_initialized", True)

            self.fp8_meta["recipe"] = fp8_recipe_dpa
            if fp8_recipe != fp8_recipe_dpa:
                # fp8_recipe has changed, rehash the key.
                autocast_key = FP8GlobalStateManager.get_unique_autocast_key(
                    fp8_recipe_dpa, fp8_group
                )
                FP8GlobalStateManager.quantization_state.autocast_arguments[autocast_key] = (
                    fp8_recipe_dpa,
                    fp8_group,
                )

        _current_recipe = self.fp8_meta["recipe"]
        if _original_recipe is not None and not (
            issubclass(_current_recipe.__class__, _original_recipe.__class__)
            or issubclass(_original_recipe.__class__, _current_recipe.__class__)
        ):
            warnings.warn(
                f"Recipe type changed from {_original_recipe.__class__.__name__} "
                f"to {_current_recipe.__class__.__name__}. "
                "This may affect model behavior."
            )
            # Clear cached workspaces as they were created with the old recipe/quantizer type
            self._fp8_workspaces.clear()

    def get_qkv_quantization_capabilities(self) -> Tuple[bool, bool]:
        """Return MHA boundary capabilities from the canonical QKV quantizer.

        The returned flags are ``(float8_current_scaling, mxfp8_scaling)``.
        """
        self.init_fp8_metadata(num_gemms=3)
        try:
            qkv_quantizer = self.quantizers["scaling_fwd"][dpa_utils.META_QKV]
        except (KeyError, IndexError, TypeError) as exc:
            role = QuantizerRole(
                module_type="dpa",
                tensor_type="qkv",
                name=self.name or "",
            )
            raise RuntimeError(
                f"DotProductAttention did not materialize the canonical QKV quantizer for {role}."
            ) from exc

        if qkv_quantizer is self._qkv_capabilities_quantizer:
            assert self._qkv_capabilities_cache is not None
            return self._qkv_capabilities_cache

        from transformer_engine.pytorch.tensor.float8_tensor import (
            Float8CurrentScalingQuantizer,
            Float8Quantizer,
        )
        from transformer_engine.pytorch.tensor.mxfp8_tensor import MXFP8Quantizer

        if isinstance(qkv_quantizer, Float8CurrentScalingQuantizer):
            capabilities = (True, False)
        elif isinstance(qkv_quantizer, MXFP8Quantizer):
            capabilities = (False, True)
        elif isinstance(qkv_quantizer, Float8Quantizer):
            capabilities = (False, False)
        else:
            capabilities = None

        if capabilities is not None:
            self._qkv_capabilities_quantizer = qkv_quantizer
            self._qkv_capabilities_cache = capabilities
            return capabilities

        role = QuantizerRole(
            module_type="dpa",
            tensor_type="qkv",
            name=self.name or "",
        )
        raise TypeError(
            f"Unsupported CustomRecipe quantizer for {role}: {type(qkv_quantizer).__name__}."
        )

    def set_meta_tensor(self, fwd: bool, recipe: Union[Recipe, List[Recipe]]) -> None:
        """Override to allow multiple recipes. Init scales and amaxes for fwd | bwd."""
        if isinstance(recipe, Recipe) and recipe.custom():
            TransformerEngineBaseModule.set_meta_tensor(self, fwd, recipe)
            return
        if isinstance(recipe, Recipe):
            recipe = [recipe]
        fp8_recipe_dpa = recipe[-1]
        fp8_meta_tensor_key = "scaling_fwd" if fwd else "scaling_bwd"

        # Return early if recipe state matches recipe
        if self.fp8_meta_tensors_initialized:
            recipe_state = self.fp8_meta[fp8_meta_tensor_key]
            if fp8_recipe_dpa.delayed() and isinstance(recipe_state, DelayedScalingRecipeState):
                self.adjust_amax_history_length(fp8_recipe_dpa.amax_history_len, fwd=fwd)
                return
            if fp8_recipe_dpa.mxfp8() and isinstance(recipe_state, MXFP8BlockScalingRecipeState):
                return
            if fp8_recipe_dpa.float8_current_scaling() and isinstance(
                recipe_state, Float8CurrentScalingRecipeState
            ):
                return
            if fp8_recipe_dpa.float8_block_scaling() and isinstance(
                recipe_state, Float8BlockScalingRecipeState
            ):
                return

        # When fp8_recipe=Float8CurrentScaling, recipe=[CS, DS], and QKV/dQKV, O/dO use CS quantizers, S/dP use DS quantizers.
        # See table above in init_fp8_metadata for more detail.
        num_gemms = [2, 1] if len(recipe) == 2 else [3]
        # Max. number of fp8 tensors per GEMM = 3 (input, weight, output) for fwd and
        # 2 (grad_output and grad_input) for bwd
        num_fp8_tensors = [x * 3 if fwd else x * 2 for x in num_gemms]

        # Initialize recipe state and quantizers
        recipe_states = [
            RecipeState.create(
                recipe[i],
                mode=("forward" if fwd else "backward"),
                num_quantizers=num_fp8_tensors[i],
            )
            for i in range(len(recipe))
        ]

        # Reached the rebuild path because ``fp8_meta_tensors_initialized``
        # was flipped to False after first init — most commonly because the
        # base-class ``output_quantizer_role`` / ``grad_input_quantizer_role``
        # setter invalidated state when MHA wired boundary roles. That
        # setter is recipe-agnostic, so this code fires for built-in
        # recipes too even though they don't consume role information here
        # (e.g. ``test_dpa_fp8_extra_state`` reaches this path with pure
        # DelayedScaling).
        #
        # Rebuilding the recipe state must preserve persistent training
        # buffers (delayed-scaling ``scale`` / ``amax_history``) so the new
        # quantizer instances and the ``FP8GlobalStateManager`` reduction
        # buffers end up viewing the SAME tensor objects, and so any
        # checkpoint-loaded state isn't silently destroyed on the first
        # forward after ``load_state_dict``.
        #
        # Inheritance targets the "primary" state stored under
        # ``fp8_meta[fp8_meta_tensor_key]`` — the one tracked across
        # ``set_meta_tensor`` calls. Auxiliary states in a multi-recipe
        # splice (e.g. the CS half of ``[CS, DS]``) are stateless and have
        # nothing to inherit.
        old_state = self.fp8_meta.get(fp8_meta_tensor_key)
        primary_idx = -1 if len(recipe) == 2 else 0
        if old_state is not None:
            recipe_states[primary_idx].inherit_state_from(old_state)

        self.fp8_meta[fp8_meta_tensor_key] = recipe_states[primary_idx]
        self.quantizers[fp8_meta_tensor_key] = []
        for recipe_state in recipe_states:
            self.quantizers[fp8_meta_tensor_key].extend(recipe_state.make_quantizers())

    def get_quantizer_roles(
        self,
        *,
        fwd: bool,
        num_quantizers: int,
    ) -> Optional[List[QuantizerRole]]:
        """QuantizerRole list for quantizers used by ``DotProductAttention``.

        DPA internally performs two matmuls::

            S = softmax(Q · K^T)   (GEMM1)
            O = S · V              (GEMM2)

        cuDNN's fused-attention API exposes FP8 scale/amax descriptors as
        a flat array of **slot groups** numbered 1-3.  The numbering is a
        cuDNN convention — it does *not* correspond to operation order
        inside DPA:

        Forward  (3 slot groups × 3 positions = 9 slots):

        =========== =========================================== ===========
        Slot group  Primary tensor                              cuDNN enum
        =========== =========================================== ===========
        Group 1     QKV — inputs to GEMM1 (Q·K^T)              GEMM1_OUTPUT
        Group 2     O — output of GEMM2 (S·V)                  GEMM2_INPUT
        Group 3     S — post-softmax, input to GEMM2 (S·V)     GEMM3_OUTPUT
        =========== =========================================== ===========

        Backward (3 slot groups × 2 positions = 6 slots):

        =========== =========================================== ===========
        Slot group  Primary tensor                              cuDNN enum
        =========== =========================================== ===========
        Group 1     dQKV — gradients flowing back to Q, K, V   GRAD_OUTPUT1
        Group 2     dO — gradient of the attention output       GRAD_INPUT2
        Group 3     dP — gradient of the softmax output         GRAD_INPUT3
        =========== =========================================== ===========

        Unused positions within a group share the role of the group's
        primary tensor.

        **Boundary slots** — O (fwd) and dQKV (bwd) leave DPA and enter
        the next module (e.g. proj linear).  DPA does not know that
        consumer, so these default to ``None``.  The parent module
        (e.g. ``MultiheadAttention``) can set
        :attr:`output_quantizer_role` / :attr:`grad_input_quantizer_role`
        to fill in the consumer identity.

        When not set, a hint-only ``QuantizerRole`` with empty
        ``module_type`` / ``tensor_type`` is emitted, with ``name``
        containing ``"dpa_output"`` or ``"dpa_grad_input"``.  This lets
        the factory return a DPA-compatible quantizer (required by the
        fused kernel) even when the downstream consumer is unknown.
        """
        name = self.name or ""
        if fwd:
            qkv_role = QuantizerRole(module_type="dpa", tensor_type="qkv", name=name)
            o_role = self._output_quantizer_role
            if o_role is None:
                o_role = QuantizerRole(name=f"{name}.dpa_output" if name else "dpa_output")
            s_role = QuantizerRole(module_type="dpa", tensor_type="s", name=name)
            base = [
                qkv_role,
                qkv_role,
                qkv_role,  # Group 1: QKV (inputs to Q·K^T)
                o_role,
                o_role,
                o_role,  # Group 2: O (output of S·V) — boundary
                s_role,
                s_role,
                s_role,  # Group 3: S (post-softmax, input to S·V)
            ]
        else:
            dqkv_role = self._grad_input_quantizer_role
            if dqkv_role is None:
                dqkv_role = QuantizerRole(
                    name=f"{name}.dpa_grad_input" if name else "dpa_grad_input"
                )
            do_role = QuantizerRole(module_type="dpa", tensor_type="do", name=name)
            dp_role = QuantizerRole(module_type="dpa", tensor_type="dp", name=name)
            base = [
                dqkv_role,
                dqkv_role,  # Group 1: dQKV (grads to Q,K,V) — boundary
                do_role,
                do_role,  # Group 2: dO (grad of attention output)
                dp_role,
                dp_role,  # Group 3: dP (grad of softmax output)
            ]
        return base[:num_quantizers]

    @staticmethod
    def _partition_thd_mask_policies(
        policies: List[Dict[str, Any]],
        attention_params_kwargs: Dict[str, Any],
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        """Partition policies using padded-first backend routing.

        Backend selection here checks support, not relative performance. If any backend
        supports a policy with inter-sequence padding, preserve the original packed layout;
        otherwise compact that policy's tokens before attention.
        """
        padded_policies = []
        grouped_policies = []
        for policy in policies:
            if policy["sequence_ids"].numel() == 0:
                continue
            *_, available_backends = _get_thd_policy_attention_backend(
                policy,
                attention_params_kwargs,
                True,
            )
            if any(available_backends):
                padded_policies.append(policy)
            else:
                grouped_policies.append(policy)
        return padded_policies, grouped_policies

    @staticmethod
    def _select_thd_sequences(
        cu_seqlens: torch.Tensor,
        cu_seqlens_padded: Optional[torch.Tensor],
        sequence_ids: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Describe selected THD sequences without moving their token storage."""
        sequence_ids = sequence_ids.to(dtype=torch.long)
        physical_cu_seqlens = cu_seqlens if cu_seqlens_padded is None else cu_seqlens_padded
        physical_starts = physical_cu_seqlens.index_select(0, sequence_ids)
        sequence_lengths = cu_seqlens.index_select(0, sequence_ids + 1) - cu_seqlens.index_select(
            0, sequence_ids
        )
        selected_cu_seqlens = torch.cat(
            (
                sequence_lengths.new_zeros(1),
                torch.cumsum(sequence_lengths, dim=0, dtype=torch.int32),
            )
        )
        selected_cu_seqlens_padded = torch.cat((physical_starts, physical_cu_seqlens[-1:]))
        return selected_cu_seqlens, selected_cu_seqlens_padded

    @staticmethod
    def _selected_thd_token_mask(
        token_count: int,
        cu_seqlens: torch.Tensor,
        cu_seqlens_padded: Optional[torch.Tensor],
        sequence_ids: torch.Tensor,
    ) -> torch.Tensor:
        """Return a sync-free mask for selected tokens in physical THD storage."""
        sequence_ids = sequence_ids.to(dtype=torch.long)
        physical_cu_seqlens = cu_seqlens if cu_seqlens_padded is None else cu_seqlens_padded
        starts = physical_cu_seqlens.index_select(0, sequence_ids)
        lengths = cu_seqlens.index_select(0, sequence_ids + 1) - cu_seqlens.index_select(
            0, sequence_ids
        )
        ends = starts + lengths
        boundaries = torch.cat((starts, ends)).to(dtype=torch.long)
        deltas = torch.cat((torch.ones_like(starts), -torch.ones_like(ends)))
        token_deltas = torch.zeros(
            token_count + 1,
            dtype=deltas.dtype,
            device=cu_seqlens.device,
        ).index_add(0, boundaries, deltas)
        return torch.cumsum(token_deltas[:-1], dim=0, dtype=torch.int32).ne(0)

    def _forward_thd_mask_types_with_padding(
        self,
        query_layer: torch.Tensor,
        key_layer: torch.Tensor,
        value_layer: torch.Tensor,
        cu_seqlens_q: torch.Tensor,
        cu_seqlens_kv: torch.Tensor,
        cu_seqlens_q_padded: Optional[torch.Tensor],
        cu_seqlens_kv_padded: Optional[torch.Tensor],
        policies: List[Dict[str, Any]],
        max_seqlen_q: Optional[int],
        max_seqlen_kv: Optional[int],
        *,
        attention_params_kwargs: Dict[str, Any],
        checkpoint_core_attention: bool,
        fast_zero_fill: bool,
        bf16_backward: Optional[bool],
        num_splits: Optional[int],
    ) -> torch.Tensor:
        """Dispatch mixed THD policies with inter-sequence padding."""
        output = None
        for policy in policies:
            sequence_ids = policy["sequence_ids"]
            policy_q_token_mask = self._selected_thd_token_mask(
                query_layer.shape[0],
                cu_seqlens_q,
                cu_seqlens_q_padded,
                sequence_ids,
            )
            policy_kv_token_mask = self._selected_thd_token_mask(
                key_layer.shape[0],
                cu_seqlens_kv,
                cu_seqlens_kv_padded,
                sequence_ids,
            )
            policy_query = _IdentityWithMaskedGradient.apply(
                query_layer, policy_q_token_mask[:, None, None]
            )
            policy_key = _IdentityWithMaskedGradient.apply(
                key_layer, policy_kv_token_mask[:, None, None]
            )
            policy_value = _IdentityWithMaskedGradient.apply(
                value_layer, policy_kv_token_mask[:, None, None]
            )
            _get_thd_policy_attention_backend(
                policy,
                attention_params_kwargs,
                True,
            )
            selected_cu_seqlens_q, selected_cu_seqlens_q_padded = self._select_thd_sequences(
                cu_seqlens_q,
                cu_seqlens_q_padded,
                sequence_ids,
            )
            selected_cu_seqlens_kv, selected_cu_seqlens_kv_padded = self._select_thd_sequences(
                cu_seqlens_kv,
                cu_seqlens_kv_padded,
                sequence_ids,
            )
            policy_output = self.forward(
                policy_query,
                policy_key,
                policy_value,
                qkv_format="thd",
                cu_seqlens_q=selected_cu_seqlens_q,
                cu_seqlens_kv=selected_cu_seqlens_kv,
                cu_seqlens_q_padded=selected_cu_seqlens_q_padded,
                cu_seqlens_kv_padded=selected_cu_seqlens_kv_padded,
                max_seqlen_q=max_seqlen_q,
                max_seqlen_kv=max_seqlen_kv,
                attn_mask_type=policy["mask_type"],
                window_size=policy["window_size"],
                bottom_right_diagonal=policy["bottom_right_diagonal"],
                checkpoint_core_attention=checkpoint_core_attention,
                fast_zero_fill=fast_zero_fill,
                pad_between_seqs=True,
                bf16_backward=bf16_backward,
                num_splits=num_splits,
            )
            policy_output = torch.where(policy_q_token_mask.unsqueeze(-1), policy_output, 0.0)
            output = policy_output if output is None else output + policy_output
        if output is None:
            raise ValueError("Mixed THD policies must assign at least one sequence.")
        return output

    def _forward_thd_mask_types_grouped(
        self,
        query_layer: torch.Tensor,
        key_layer: torch.Tensor,
        value_layer: torch.Tensor,
        cu_seqlens_q: torch.Tensor,
        cu_seqlens_kv: torch.Tensor,
        cu_seqlens_q_padded: Optional[torch.Tensor],
        cu_seqlens_kv_padded: Optional[torch.Tensor],
        policies: List[Dict[str, Any]],
        max_seqlen_q: Optional[int],
        max_seqlen_kv: Optional[int],
        *,
        attention_params_kwargs: Dict[str, Any],
        checkpoint_core_attention: bool,
        fast_zero_fill: bool,
        bf16_backward: Optional[bool],
        num_splits: Optional[int],
    ) -> torch.Tensor:
        """Dispatch mixed THD policies by compacting each policy's tokens."""
        output_features = query_layer.shape[-2] * value_layer.shape[-1]
        output = query_layer.new_zeros((query_layer.shape[0], output_features))
        grouped_attention_params_kwargs = {
            **attention_params_kwargs,
            "qkv_layout": "thd_thd_thd",
        }
        for policy in policies:
            sequence_ids = policy["sequence_ids"]
            if sequence_ids.numel() == 0:
                continue
            q_token_mask = self._selected_thd_token_mask(
                query_layer.shape[0],
                cu_seqlens_q,
                cu_seqlens_q_padded,
                sequence_ids,
            )
            kv_token_mask = self._selected_thd_token_mask(
                key_layer.shape[0],
                cu_seqlens_kv,
                cu_seqlens_kv_padded,
                sequence_ids,
            )
            q_token_indices = torch.nonzero(q_token_mask, as_tuple=False).flatten()
            kv_token_indices = torch.nonzero(kv_token_mask, as_tuple=False).flatten()
            selected_cu_seqlens_q, _ = self._select_thd_sequences(
                cu_seqlens_q,
                cu_seqlens_q_padded,
                sequence_ids,
            )
            selected_cu_seqlens_kv, _ = self._select_thd_sequences(
                cu_seqlens_kv,
                cu_seqlens_kv_padded,
                sequence_ids,
            )
            policy_query = query_layer.index_select(0, q_token_indices)
            policy_key = key_layer.index_select(0, kv_token_indices)
            policy_value = value_layer.index_select(0, kv_token_indices)
            _get_thd_policy_attention_backend(
                policy,
                {
                    **grouped_attention_params_kwargs,
                    "num_tokens_q": policy_query.shape[0],
                    "num_tokens_kv": policy_key.shape[0],
                },
                False,
            )
            policy_output = self.forward(
                policy_query,
                policy_key,
                policy_value,
                qkv_format="thd",
                cu_seqlens_q=selected_cu_seqlens_q,
                cu_seqlens_kv=selected_cu_seqlens_kv,
                max_seqlen_q=max_seqlen_q,
                max_seqlen_kv=max_seqlen_kv,
                attn_mask_type=policy["mask_type"],
                window_size=policy["window_size"],
                bottom_right_diagonal=policy["bottom_right_diagonal"],
                checkpoint_core_attention=checkpoint_core_attention,
                fast_zero_fill=fast_zero_fill,
                pad_between_seqs=False,
                bf16_backward=bf16_backward,
                num_splits=num_splits,
            )
            output = output.index_copy(0, q_token_indices, policy_output)
        return output

    def _forward_thd_mask_types(
        self,
        query_layer: torch.Tensor,
        key_layer: torch.Tensor,
        value_layer: torch.Tensor,
        cu_seqlens_q: torch.Tensor,
        cu_seqlens_kv: torch.Tensor,
        cu_seqlens_q_padded: Optional[torch.Tensor],
        cu_seqlens_kv_padded: Optional[torch.Tensor],
        policies: List[Dict[str, Any]],
        max_seqlen_q: Optional[int],
        max_seqlen_kv: Optional[int],
        *,
        attention_params_kwargs: Dict[str, Any],
        checkpoint_core_attention: bool,
        fast_zero_fill: bool,
        pad_between_seqs: Optional[bool],
        bf16_backward: Optional[bool],
        num_splits: Optional[int],
        thd_attention_policy_dispatch: str,
    ) -> torch.Tensor:
        """Dispatch mixed THD policies through backend-compatible representations."""
        output_features = query_layer.shape[-2] * value_layer.shape[-1]
        if query_layer.shape[0] == 0:
            empty_output = query_layer.new_empty((0, output_features))
            return empty_output + 0 * (query_layer.sum() + key_layer.sum() + value_layer.sum())

        nonempty_policies = [policy for policy in policies if policy["sequence_ids"].numel() > 0]
        batch_size = cu_seqlens_q.shape[0] - 1
        if (
            thd_attention_policy_dispatch != "grouped"
            and len(nonempty_policies) == 1
            and nonempty_policies[0]["sequence_ids"].numel() == batch_size
        ):
            policy = nonempty_policies[0]
            _get_thd_policy_attention_backend(
                policy,
                attention_params_kwargs,
                pad_between_seqs,
            )
            return self.forward(
                query_layer,
                key_layer,
                value_layer,
                qkv_format="thd",
                cu_seqlens_q=cu_seqlens_q,
                cu_seqlens_kv=cu_seqlens_kv,
                cu_seqlens_q_padded=cu_seqlens_q_padded,
                cu_seqlens_kv_padded=cu_seqlens_kv_padded,
                max_seqlen_q=max_seqlen_q,
                max_seqlen_kv=max_seqlen_kv,
                attn_mask_type=policy["mask_type"],
                window_size=policy["window_size"],
                bottom_right_diagonal=policy["bottom_right_diagonal"],
                checkpoint_core_attention=checkpoint_core_attention,
                fast_zero_fill=fast_zero_fill,
                pad_between_seqs=pad_between_seqs,
                bf16_backward=bf16_backward,
                num_splits=num_splits,
            )
        if not nonempty_policies:
            raise ValueError("Mixed THD policies must assign at least one sequence.")

        if thd_attention_policy_dispatch == "grouped":
            padded_policies, grouped_policies = [], nonempty_policies
        else:
            padded_policies, grouped_policies = self._partition_thd_mask_policies(
                nonempty_policies,
                attention_params_kwargs,
            )
        padded_output = None
        if padded_policies:
            padded_output = self._forward_thd_mask_types_with_padding(
                query_layer,
                key_layer,
                value_layer,
                cu_seqlens_q,
                cu_seqlens_kv,
                cu_seqlens_q_padded,
                cu_seqlens_kv_padded,
                padded_policies,
                max_seqlen_q,
                max_seqlen_kv,
                attention_params_kwargs=attention_params_kwargs,
                checkpoint_core_attention=checkpoint_core_attention,
                fast_zero_fill=fast_zero_fill,
                bf16_backward=bf16_backward,
                num_splits=num_splits,
            )
        grouped_output = None
        if grouped_policies:
            grouped_output = self._forward_thd_mask_types_grouped(
                query_layer,
                key_layer,
                value_layer,
                cu_seqlens_q,
                cu_seqlens_kv,
                cu_seqlens_q_padded,
                cu_seqlens_kv_padded,
                grouped_policies,
                max_seqlen_q,
                max_seqlen_kv,
                attention_params_kwargs=attention_params_kwargs,
                checkpoint_core_attention=checkpoint_core_attention,
                fast_zero_fill=fast_zero_fill,
                bf16_backward=bf16_backward,
                num_splits=num_splits,
            )
        if padded_output is None:
            return grouped_output
        if grouped_output is None:
            return padded_output
        return padded_output + grouped_output

    @no_torch_dynamo(when=_needs_eager_dpa)
    def forward(
        self,
        query_layer: Optional[torch.Tensor] = None,
        key_layer: Optional[torch.Tensor] = None,
        value_layer: Optional[torch.Tensor] = None,
        attention_mask: Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]] = None,
        qkv_format: str = None,
        cu_seqlens_q: torch.Tensor = None,
        cu_seqlens_kv: torch.Tensor = None,
        cu_seqlens_q_padded: torch.Tensor = None,
        cu_seqlens_kv_padded: torch.Tensor = None,
        max_seqlen_q: int = None,
        max_seqlen_kv: int = None,
        attn_mask_type: Optional[str] = None,
        window_size: Optional[Tuple[int, int]] = None,
        bottom_right_diagonal: Optional[bool] = None,
        softcap: Optional[float] = None,
        checkpoint_core_attention: bool = False,
        core_attention_bias_type: str = "no_bias",
        core_attention_bias: Optional[torch.Tensor] = None,
        alibi_slopes: Optional[torch.Tensor] = None,
        fast_zero_fill: bool = True,
        inference_params: Optional[InferenceParams] = None,
        pad_between_seqs: Optional[bool] = None,
        fp8_output: Optional[bool] = False,
        bf16_backward: Optional[bool] = False,
        num_splits: Optional[int] = 1,
        score_mod: Optional[Callable] = None,
        score_mod_bprop: Optional[Callable] = None,
        score_mod_tensors: Optional[Dict[str, torch.Tensor]] = None,
        score_mod_bprop_tensors: Optional[Dict[str, torch.Tensor]] = None,
        qkv_layer: Optional[torch.Tensor] = None,
        kv_layer: Optional[torch.Tensor] = None,
        qkv_interleave_dim: int = -3,
        thd_attention_policies: Optional[List[Dict[str, Any]]] = None,
        thd_attention_policy_dispatch: str = "auto",
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor], None]:
        r"""
        Dot Product Attention Layer.

        .. note::

            Argument :attr:`attention_mask` is only used when :attr:`attn_mask_type`
            includes ``"padding"`` or ``"arbitrary"``.

        .. note::

            DotProductAttention supports three backends: 1) FlashAttention which calls
            HazyResearch/Dao-AILab's `flash-attn <https://arxiv.org/pdf/2305.13245.pdf>`_
            PyTorch API, 2) FusedAttention which has multiple fused attention implementations
            based on `cuDNN Graph API
            <https://docs.nvidia.com/deeplearning/cudnn/latest/developer/graph-api.html>`_
            (see :attr:`FusedAttention` for more details on FusedAttention backends), and 3)
            UnfusedDotProductAttention which is the native PyTorch implementation
            with fused scaled masked softmax.

        .. note::

            Users can use environment variables :attr:`NVTE_FLASH_ATTN`, :attr:`NVTE_FUSED_ATTN`,
            and :attr:`NVTE_UNFUSED_ATTN` to control which DotProductAttention backend to use.
            Transformer Engine first filters backends by support for the runtime environment
            and input configuration, then applies a performance-based preference order.
            On supported pre-Hopper GPUs, FlashAttention is preferred over FusedAttention and
            UnfusedDotProductAttention when both optimized backends are eligible. On Hopper and
            newer GPUs, including Blackwell, FusedAttention is preferred over FlashAttention and
            UnfusedDotProductAttention when both optimized backends are eligible.
            If FusedAttention is being used, users can also choose to switch to flash-attn's
            implementation for backward by setting :attr:`NVTE_FUSED_ATTN_USE_FAv2_BWD=1`
            (default: 0), because of the performance differences between various versions of
            flash-attn and FusedAttention.

        .. note::
            .. _cu_seqlens note:

            When training data has variable sequence lengths, users have two options.

            1. Manipulate the data and pad all sequences to the same length. Use
               :attr:`qkv_format` = {"bshd", "sbhd"} and
               :attr:`attn_mask_type` = {"padding", "padding_causal", "padding_causal_bottom_right"}.
               Pass in :attr:`cu_seqlens_q` and :attr:`cu_seqlens_kv`, or :attr:`attention_mask`
               (which will be converted to :attr:`cu_seqlens_q` and :attr:`cu_seqlens_kv`), to provide
               the real sequence length information. For example, a batch of 3 sequences
               ``[a a a b b c c c c]`` can be padded to ``[a a a PAD b b PAD PAD c c c c]``, and the cumulative
               sequence length tensors would be
               :attr:`cu_seqlens_q` = :attr:`cu_seqlens_kv` = ``[0, 3, 5, 9]`` for self-attention.

            2. Do not perform padding on training data. Use :attr:`qkv_format` = "thd" and
               :attr:`attn_mask_type` = {"padding", "padding_causal", "padding_causal_bottom_right"}.
               Pass in :attr:`cu_seqlens_q` and :attr:`cu_seqlens_kv`, or :attr:`attention_mask`,
               as in option 1. For example, a batch of 3 sequences ``[a a a b b c c c c]`` can be processed
               without any padding, and the sequence length tensors would be
               :attr:`cu_seqlens_q` = :attr:`cu_seqlens_kv` = ``[0, 3, 5, 9]`` for self-attention.

               In certain use cases, a varying number of identifier tokens are inserted between
               sequences. These tokens do not participate in the attention calculation.
               :attr:`cu_seqlens_q_padded` and :attr:`cu_seqlens_kv_padded` must be specified
               in such cases to correctly identify the start and end of each sequence in a batch.
               For example, a batch of 3 sequences ``[a a a 1 b b 2 2 c c c c 3]`` would have
               :attr:`cu_seqlens_q` = :attr:`cu_seqlens_kv` = ``[0, 3, 5, 9]``, and
               :attr:`cu_seqlens_q_padded` = :attr:`cu_seqlens_kv_padded` = ``[0, 4, 8, 13]``
               for self-attention.

        .. note::
            .. _max_seqlen note:

            When :attr:`qkv_format` = {"bshd", "sbhd"}, sequences are of equal length in a batch.
            :attr:`max_seqlen_q` and :attr:`max_seqlen_kv` should be the same as the "s" dimension of
            :attr:`query_layer` and :attr:`key_layer` tensors. When unset, Transformer Engine will
            infer them as such.

            When :attr:`qkv_format` = "thd", sequences have varying lengths. :attr:`max_seqlen_q` and
            :attr:`max_seqlen_kv` should be the maximum query and key/value sequence length in a batch.
            When unset, Transformer Engine deduces them from :attr:`cu_seqlens_q` and :attr:`cu_seqlens_kv`.
            This deduction costs a small kernel and some CPU-GPU synchronization, and to avoid this
            overhead, users are recommended to obtain the maximum sequence lengths from the data loaders
            and pass them in.

            - As the maximum sequence lengths, batch size, and number of tokens change from batch to batch,
              dynamic shapes need to be supported for tensor construction. FlashAttention and
              UnfusedDotProductAttention naturally do so, while FusedAttention requires parameters to be static
              to create graphs before performance heuristics analysis. To reduce the number of graphs created
              per run, Transformer Engine 1.13+ quantizes relevant parameters: for cuDNN < 9.6, {batch size,
              :attr:`max_seqlen_q`, :attr:`max_seqlen_kv`}, and for cuDNN >= 9.6, {"t" dimension of
              :attr:`query_layer`, "t" dimension of :attr:`key_layer`}.

        .. note::

            :attr:`score_mod`, :attr:`score_mod_bprop`, :attr:`score_mod_tensors`, and
            :attr:`score_mod_bprop_tensors` are experimental cuDNN frontend Flex Attention
            APIs. Their callback signatures and supported configurations may change.

        Parameters
        ----------
        query_layer : Optional[torch.Tensor], default = None
                     Query tensor. Required unless a packed input (``qkv_layer``, or
                     ``kv_layer`` together with ``query_layer``) is provided instead.
        key_layer : Optional[torch.Tensor], default = None
                   Key tensor. Required unless a packed input (``qkv_layer`` or ``kv_layer``)
                   is provided instead.
        value_layer : Optional[torch.Tensor], default = None
                     Value tensor. Required unless a packed input (``qkv_layer`` or ``kv_layer``)
                     is provided instead.
        attention_mask: Optional[Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]],
             default = None. Boolean tensor(s) used to mask out attention softmax input.
             It should be ``None`` for causal masks and ``"no_mask"``. For padding masks, it should be
             a single tensor of ``[batch_size, 1, 1, seqlen_q]`` for self-attention, and a tuple of
             two tensors of shapes ``[batch_size, 1, 1, seqlen_q]`` and ``[batch_size, 1, 1, seqlen_kv]``
             for cross-attention. For ``"arbitrary"`` mask, it should be of a shape broadcastable
             to ``[batch_size, num_heads, max_seqlen_q, max_seqlen_kv]``. A ``True`` value means
             the corresponding position is masked out and a ``False`` means that position
             is allowed to participate in attention.
        qkv_format: str, default = None
                   If provided, overrides :attr:`qkv_format` from initialization.
        cu_seqlens_q: Optional[torch.Tensor], default = None
                   Cumulative sum of sequence lengths (without offset) in a batch for ``query_layer``,
                   with shape [batch_size + 1] and dtype torch.int32.
                   See :ref:`note<cu_seqlens note>` for more details.
        cu_seqlens_kv: Optional[torch.Tensor], default = None
                   Cumulative sum of sequence lengths (without offset) in a batch for ``key_layer``
                   and ``value_layer``, with shape [batch_size + 1] and dtype torch.int32.
                   See :ref:`note<cu_seqlens note>` for more details.
        cu_seqlens_q_padded: Optional[torch.Tensor], default = None
                   Cumulative sum of sequence lengths (with offset) in a batch for
                   ``query_layer``, with shape ``[batch_size + 1]`` and dtype torch.int32.
                   When there is no padding between sequences in a batch,
                   :attr:`cu_seqlens_q_padded` = :attr:`cu_seqlens_q`.
                   See :ref:`note<cu_seqlens note>` for more details.
        cu_seqlens_kv_padded: Optional[torch.Tensor], default = None
                   Cumulative sum of sequence lengths (with offset) in a batch for ``key_layer``
                   and ``value_layer``, with shape ``[batch_size + 1]`` and dtype torch.int32.
                   When there is no padding between sequences in a batch,
                   :attr:`cu_seqlens_kv_padded` = :attr:`cu_seqlens_kv`.
                   See :ref:`note<cu_seqlens note>` for more details.
        max_seqlen_q: Optional[int], default = None
                      Maximum sequence length in ``query_layer``.
                      See :ref:`note<max_seqlen note>` for more details.
        max_seqlen_kv: Optional[int], default = None
                       Maximum sequence length in ``key_layer`` and ``value_layer``.
                       See :ref:`note<max_seqlen note>` for more details.
        attn_mask_type: {'no_mask', 'padding', 'causal', 'padding,causal', 'causal,padding',
                       'padding_causal', 'causal_bottom_right', 'padding_causal_bottom_right',
                       'arbitrary'}, default = None. Type of attention mask passed into
                       softmax operation. 'padding,causal', 'causal,padding' and 'padding_causal'
                       are equivalent. By default, causal masks are aligned to the top left corner
                       of the softmax matrix. When ``"bottom_right"`` is specified in the mask type,
                       causal masks are aligned to the bottom right corner.
        window_size: Optional[Tuple[int, int]], default = None
                    Sliding window size for local attention.
        softcap: Optional[float], default = None
                    tanh logit softcapping value applied to the attention scores as
                    ``softcap * tanh(scores / softcap)``. A value of ``0.0`` disables
                    softcapping. When `None`, the value passed to the constructor is used.
        bottom_right_diagonal: Optional[bool], default = None
                    Align sliding window and ALiBi diagonal to the top left (`False`)
                    or bottom right (`True`) corner of the softmax matrix in the encoder.
                    If `None`, it will be set to `False` for `attn_mask_type` =
                    {'causal', 'padding_causal'} and `True` for other mask types.
                    Note: This parameter will be automatically overridden based on the
                    `attn_mask_type` - it will be forced to `False` for 'causal' and
                    'padding_causal' mask types, and forced to `True` for mask types
                    containing 'bottom_right' (e.g., 'causal_bottom_right',
                    'padding_causal_bottom_right'), regardless of the explicitly passed value.
        checkpoint_core_attention : bool, default = False
                                   If true, forward activations for attention are recomputed
                                   during the backward pass in order to save memory that would
                                   otherwise be occupied to store the forward activations until
                                   backprop.
        core_attention_bias_type: str, default = "no_bias"
                    Bias type, {``"no_bias"``, ``"pre_scale_bias"``, ``"post_scale_bias"``, ``"alibi"``}
        core_attention_bias: Optional[torch.Tensor], default = None
                    Bias tensor for :math:`Q \cdot K^T`, shape ``[1, num_head, max_seqlen_q, max_seqlen_kv]``.
                    It should be ``None`` for ``"no_bias"`` and ``"alibi"`` bias types.
        alibi_slopes: Optional[torch.Tensor], default = None
                     ALiBi slopes in FP32 and shape ``[nheads]`` or ``[batch_size, nheads]``.
                     It adds a bias of (-alibi_slope * (i + seqlen_k - seqlen_q - j))
                     to the attention score of query i and key j.
        fast_zero_fill: bool, default = True
                    Whether to use the fast path to set output tensors to 0 or not.
        inference_params: Optional[InferenceParams], default = None
            Optimizes execution performance during inference by caching Keys and Values of the
            current decoding iteration. These cached values are appended to the K and V values
            computed in previous iterations, eliminating the need to recalculate them for the
            entire sequence.
            Initialization of ``inference_params`` is required prior to use to ensure sufficient
            memory allocation.
            Adjustments of the sequence_len_offset should be done after a complete forward pass.
            If rotary positional embeddings (RoPE) are utilized, they must be prepared beforehand.
            Supports "sbhd" and "bshd" layouts, with the "sbhd" layout being more efficient.
        pad_between_seqs: Optional[bool], default = None
            If ``None``, inferred from qkv_format, cu_seqlens and cu_seqlens_padded.
            If ``True``, there are padding tokens between individual sequences in a packed batch.
        fp8_output: Optional[bool], default = False
            Whether to enforce output to be in FP8 or not.
        num_splits: Optional[int], default = 1
            Optional split control for FlashAttention-3 only. When set, this value is forwarded
            to the FA3 backend to control internal kernel splitting behavior for non-context-parallel
            cases. It is ignored for other backends and when context parallelism is enabled.
        score_mod: Optional[Callable], default = None
            Experimental cuDNN frontend score modification callback. This is a cuDNN-only path
            and is mutually exclusive with masks, bias, ALiBi, sink attention, dropout, FP8,
            context parallelism, THD format, KV caching, and return_max_logit. The callback
            signature is ``score_mod(graph, score, tensors) -> score``.
            For stateful callbacks, provide ``score_mod_graph_cache_key`` on the callable
            or bound-method owner to enable graph caching. The key must describe the graph
            structure and change when that structure changes; it must not contain tensors.
            Pass runtime data through ``score_mod_tensors`` and ``score_mod_bprop_tensors``.
        score_mod_bprop: Optional[Callable], default = None
            Optional cuDNN frontend callback for the backward pass of score_mod. The callback
            signature is ``score_mod_bprop(graph, dP, tensors) -> dP``.
        score_mod_tensors: Optional[Dict[str, torch.Tensor]], default = None
            Runtime tensors exposed to score_mod as cuDNN graph tensors. Keys are
            user-defined string names consumed by the callback through ``tensors[name]``;
            there is no predefined set of accepted keys.
        score_mod_bprop_tensors: Optional[Dict[str, torch.Tensor]], default = None
            Runtime tensors exposed to score_mod_bprop as cuDNN graph tensors. Keys are
            user-defined string names consumed by the callback through ``tensors[name]``;
            there is no predefined set of accepted keys.
        qkv_layer: Optional[torch.Tensor], default = None
            Fully packed QKV tensor. When the QKV projection produces one packed buffer
            (e.g. a fused QKV GEMM), it can be passed here directly instead of slicing
            it into :attr:`query_layer`/:attr:`key_layer`/:attr:`value_layer` views.
            For :attr:`qkv_format` = {"bshd", "sbhd"}, it must be a 5D tensor of shape
            ``[b, s, 3, h, d]``/``[s, b, 3, h, d]`` (:attr:`qkv_interleave_dim` = -3) or
            ``[b, s, h, 3, d]``/``[s, b, h, 3, d]`` (:attr:`qkv_interleave_dim` = -2);
            for :attr:`qkv_format` = "thd", a 4D tensor of shape ``[t, 3, h, d]`` or
            ``[t, h, 3, d]``. Q/K/V are derived as zero-copy views and the memory layout
            (e.g. ``bs3hd``) is declared from the packing itself, so no pointer-based
            layout detection runs on this path -- including for "thd" and FP8 attention.
            Mutually exclusive with :attr:`query_layer`, :attr:`key_layer`,
            :attr:`value_layer` and :attr:`kv_layer`.
        kv_layer: Optional[torch.Tensor], default = None
            Packed KV tensor, used together with :attr:`query_layer`
            (e.g. ``[b, s, 2, hg, d]`` for :attr:`qkv_interleave_dim` = -3, or
            ``[b, s, hg, 2, d]`` for :attr:`qkv_interleave_dim` = -2). K/V are derived
            as zero-copy views and the layout (e.g. ``bshd_bs2hd``) is declared, not
            detected. Mutually exclusive with :attr:`key_layer`, :attr:`value_layer`
            and :attr:`qkv_layer`.
        qkv_interleave_dim: int, default = -3
            Dimension of :attr:`qkv_layer`/:attr:`kv_layer` where the 3 (QKV) or 2 (KV)
            interleave sits; must be -3 (e.g. ``bs3hd``) or -2 (e.g. ``bsh3d``,
            Megatron-style). This is an explicit knob rather than shape inference,
            since e.g. ``h == 3`` would make the shapes ambiguous.
        thd_attention_policies: Optional[List[Dict[str, Any]]],
            default = None
            Per-sequence policies for packed THD attention. Each list item must contain
            ``"sequence_ids"``, ``"mask_type"``, and ``"window_size"``, and may contain
            ``"bottom_right_diagonal"`` to override the diagonal alignment for that policy.
            If omitted, the forward or module-level alignment is used. Sequence IDs are
            supplied as a one-dimensional, strictly ascending CUDA integer tensor;
            all policy tensors must be disjoint and together contain every sequence
            exactly once. A list may contain multiple policies with the same mask type
            and different windows. Policy IDs are validated before their first use and
            must remain immutable during CUDA graph capture. Context parallelism is not
            supported. Mixed THD dispatch is intentionally padded-first:
            Transformer Engine queries its ordinary backend selector for every policy and
            preserves the original packed layout whenever an inter-sequence-padding backend
            is available. This is a capability check, not a performance comparison. If no
            such backend is available, the policy's logical tokens are compacted before its
            scalar-mask attention call.
        thd_attention_policy_dispatch: {``"auto"``, ``"grouped"``}, default = ``"auto"``
            Dispatch strategy for mixed THD policies. ``"auto"`` uses the padded-first
            backend capability check described above. ``"grouped"`` compacts each policy's
            logical tokens before attention, without changing backend eligibility for this or
            other attention calls.
        """
        global _attention_backends

        if thd_attention_policy_dispatch not in {"auto", "grouped"}:
            raise ValueError("thd_attention_policy_dispatch must be either 'auto' or 'grouped'.")

        thd_mask_policies = None
        if thd_attention_policies is not None:
            if not isinstance(thd_attention_policies, list) or not thd_attention_policies:
                raise ValueError("thd_attention_policies must be a non-empty list.")
            if attn_mask_type is not None or window_size is not None:
                raise ValueError(
                    "Mixed THD policies specify mask_type and window_size per policy; do not "
                    "also pass attn_mask_type or window_size."
                )

            required_policy_keys = {"sequence_ids", "mask_type", "window_size"}
            optional_policy_keys = {"bottom_right_diagonal"}
            thd_mask_policies = []
            for policy_index, policy in enumerate(thd_attention_policies):
                if not isinstance(policy, dict):
                    raise ValueError(f"Mixed THD policy {policy_index} must be a dictionary.")
                policy_keys = set(policy)
                if not required_policy_keys.issubset(policy_keys) or not policy_keys.issubset(
                    required_policy_keys | optional_policy_keys
                ):
                    raise ValueError(
                        f"Mixed THD policy {policy_index} must contain 'sequence_ids', "
                        "'mask_type', and 'window_size', and may optionally contain "
                        "'bottom_right_diagonal'."
                    )
                mask_type = policy["mask_type"]
                if not isinstance(mask_type, str):
                    raise ValueError(f"Mixed THD policy {policy_index} mask_type must be a string.")
                mask_type = mask_type.replace(",", "_")
                if mask_type == "causal_padding":
                    mask_type = "padding_causal"
                if mask_type not in AttnMaskTypes or "padding" not in mask_type:
                    raise ValueError(
                        f"Mixed THD policies support only padding mask types, got {mask_type!r}."
                    )
                policy_window_size = dpa_utils.check_set_window_size(
                    mask_type,
                    policy["window_size"],
                )
                policy_bottom_right_diagonal = policy.get("bottom_right_diagonal")
                if policy_bottom_right_diagonal is not None and not isinstance(
                    policy_bottom_right_diagonal, bool
                ):
                    raise ValueError(
                        f"Mixed THD policy {policy_index} bottom_right_diagonal must be a bool."
                    )
                if policy_bottom_right_diagonal is None:
                    policy_bottom_right_diagonal = bottom_right_diagonal
                if policy_bottom_right_diagonal is None:
                    policy_bottom_right_diagonal = self.bottom_right_diagonal
                if mask_type in {"causal", "padding_causal"}:
                    policy_bottom_right_diagonal = False
                if policy_bottom_right_diagonal is None or mask_type in {
                    "causal_bottom_right",
                    "padding_causal_bottom_right",
                }:
                    policy_bottom_right_diagonal = True
                thd_mask_policies.append(
                    {
                        "sequence_ids": policy["sequence_ids"],
                        "mask_type": mask_type,
                        "window_size": policy_window_size,
                        "bottom_right_diagonal": policy_bottom_right_diagonal,
                    }
                )

        query_layer, key_layer, value_layer, declared_qkv_layout = _unpack_packed_qkv(
            qkv_layer,
            kv_layer,
            query_layer,
            key_layer,
            value_layer,
            qkv_format if qkv_format is not None else self.qkv_format,
            qkv_interleave_dim,
            inference_params,
        )

        with self.prepare_forward_ctx(
            query_layer,
            num_gemms=3,
            allow_non_contiguous=True,
            allow_different_data_and_param_types=self.softmax_type != "vanilla",
        ) as query_layer:
            # checks for RNG
            if self.rng_states_tracker is not None and is_graph_capturing():
                assert isinstance(
                    self.rng_states_tracker, CudaRNGStatesTracker
                ), "Unsupported RNG states tracker."

            # checks for FP8
            if self.fp8:
                if self.fp8_meta["recipe"].fp8_mha:
                    if not self.fp8_meta["recipe"].fp8_dpa:
                        self.fp8_meta["recipe"].fp8_dpa = True
                        self.logger.warning(
                            """Forcing fp8_meta["recipe"].fp8_dpa=True due to """
                            """fp8_meta["recipe"].fp8_mha=True"""
                        )
            if self.fp8 and self.fp8_meta["recipe"].fp8_dpa:
                forward_dtype = get_fp8_te_dtype(self.fp8_meta["recipe"], fprop_tensor=True)
                backward_dtype = get_fp8_te_dtype(self.fp8_meta["recipe"], fprop_tensor=False)
                assert forward_dtype in [
                    DType.kFloat8E4M3,
                    DType.kFloat8E5M2,
                ] and backward_dtype in [
                    DType.kFloat8E4M3,
                    DType.kFloat8E5M2,
                ], """DotProductAttention only supports "E4M3" and "E5M2" FP8 data types."""
            else:
                fp8_output = False

            # checks for q/k/v shapes
            assert all(
                x.device.type == te_device_type() for x in (query_layer, key_layer, value_layer)
            ), f"DotProductAttention only supports {te_device_type()} tensors."
            assert (
                query_layer.dtype == key_layer.dtype and query_layer.dtype == value_layer.dtype
            ), "Queries, keys and values must have the same data type!"
            assert (
                key_layer.shape[:-1] == value_layer.shape[:-1]
            ), "Keys and values must have the same batch size, sequence length and number of heads!"
            num_attention_heads = query_layer.shape[-2]
            num_gqa_groups = key_layer.shape[-2]
            assert (
                query_layer.shape[-1] == key_layer.shape[-1]
            ), "Queries and keys must have the same head dimension!"
            head_dim_qk, head_dim_v = query_layer.shape[-1], value_layer.shape[-1]
            assert head_dim_qk == self.hidden_size_per_attention_head_k, (
                f"Keys have head_dim = {head_dim_qk}, but expected head_dim ="
                f" {self.hidden_size_per_attention_head_k}!"
            )
            assert head_dim_v == self.hidden_size_per_attention_head_v, (
                f"Values have head_dim = {head_dim_v}, but expected head_dim ="
                f" {self.hidden_size_per_attention_head_v}!"
            )
            assert num_gqa_groups == self.num_gqa_groups_per_partition, (
                "Keys and values must have num_gqa_group ="
                f" {self.num_gqa_groups_per_partition} heads! Found {num_gqa_groups}."
            )

            # checks for scalar attention mask and sliding window
            if thd_mask_policies is None:
                if attn_mask_type is None:
                    attn_mask_type = self.attn_mask_type
                else:
                    attn_mask_type = attn_mask_type.replace(",", "_")
                    if attn_mask_type == "causal_padding":
                        attn_mask_type = "padding_causal"
                assert (
                    attn_mask_type in AttnMaskTypes
                ), f"Attention mask type {attn_mask_type} is not supported!"
                if window_size is None:
                    window_size = self.window_size
                window_size = dpa_utils.check_set_window_size(attn_mask_type, window_size)
                if bottom_right_diagonal is None:
                    bottom_right_diagonal = self.bottom_right_diagonal
                if attn_mask_type in {"causal", "padding_causal"}:
                    bottom_right_diagonal = False
                if bottom_right_diagonal is None or attn_mask_type in {
                    "causal_bottom_right",
                    "padding_causal_bottom_right",
                }:
                    bottom_right_diagonal = True

            # softcap is not mask-specific: resolve it outside the thd_mask_policies branch so the
            # packed-THD policy path gets the constructor value too, rather than a bare None.
            if softcap is None:
                softcap = self.softcap
            # A cap that is negative or non-finite is silently inconsistent rather than
            # harmless, because the backends disagree about it. tanh is odd, so
            # UnfusedDotProductAttention's `cap * tanh(x / cap)` applies a negative cap as its
            # absolute value and yields NaN for a non-finite one, while FlashAttention caps only
            # when `softcap > 0` and so drops both without a word.
            if not math.isfinite(softcap) or softcap < 0.0:
                raise ValueError(f"softcap must be finite and non-negative, got {softcap}.")

            # checks for qkv_format
            if qkv_format is None:
                qkv_format = self.qkv_format
            assert qkv_format in [
                "sbhd",
                "bshd",
                "thd",
            ], "DotProductAttention only supports qkv_format = {'sbhd', 'bshd', 'thd'}!"
            batch_size = None
            if qkv_format in ["sbhd", "bshd"]:
                assert all(
                    len(x.shape) == 4 for x in (query_layer, key_layer, value_layer)
                ), f"Queries, keys and values must be 4D tensors when {qkv_format=}!"
                if qkv_format == "sbhd":
                    batch_size = query_layer.shape[1]
                    max_seqlen_q = query_layer.shape[0] if max_seqlen_q is None else max_seqlen_q
                    max_seqlen_kv = key_layer.shape[0] if max_seqlen_kv is None else max_seqlen_kv
                else:
                    batch_size = query_layer.shape[0]
                    max_seqlen_q = query_layer.shape[1] if max_seqlen_q is None else max_seqlen_q
                    max_seqlen_kv = key_layer.shape[1] if max_seqlen_kv is None else max_seqlen_kv
                # Backend selection bakes these in, which it cannot do symbolically.
                if not is_in_onnx_export_mode():
                    max_seqlen_q = guard_scalar(max_seqlen_q)
                    max_seqlen_kv = guard_scalar(max_seqlen_kv)
            if qkv_format == "thd":
                assert all(
                    len(x.shape) == 3 for x in (query_layer, key_layer, value_layer)
                ), "Queries, keys and values must be 3D tensors when qkv_format = thd!"
                if thd_mask_policies is None:
                    assert (
                        "padding" in attn_mask_type
                    ), "Attention mask type must be padding or padding_causal for qkv_format=thd!"
                assert (
                    cu_seqlens_q is not None and cu_seqlens_kv is not None
                ), "cu_seqlens_q and cu_seqlens_kv can not be None when qkv_format = thd!"
                assert (
                    cu_seqlens_q.shape == cu_seqlens_kv.shape
                    and len(cu_seqlens_q.shape) == 1
                    and len(cu_seqlens_kv.shape) == 1
                ), "cu_seqlens_q and cu_seqlens_q must both have shape [batch_size + 1]!"
                assert (
                    cu_seqlens_q.dtype == torch.int32 and cu_seqlens_kv.dtype == torch.int32
                ), "cu_seqlens_q and cu_seqlens_q must both be in dtype torch.int32!"
                batch_size = len(cu_seqlens_q) - 1
                if max_seqlen_q is None:
                    if cu_seqlens_q_padded is not None:
                        seqlens_q = cu_seqlens_q_padded[1:] - cu_seqlens_q_padded[:-1]
                    else:
                        seqlens_q = cu_seqlens_q[1:] - cu_seqlens_q[:-1]
                    max_seqlen_q = int((seqlens_q.max().item() + 63) // 64 * 64)
                if max_seqlen_kv is None:
                    if cu_seqlens_kv_padded is not None:
                        seqlens_kv = cu_seqlens_kv_padded[1:] - cu_seqlens_kv_padded[:-1]
                    else:
                        seqlens_kv = cu_seqlens_kv[1:] - cu_seqlens_kv[:-1]
                    max_seqlen_kv = int((seqlens_kv.max().item() + 63) // 64 * 64)

            if thd_mask_policies is not None:
                # Validate the shared call contract before dispatching each policy
                # through an ordinary scalar-mask attention invocation.
                if qkv_format != "thd":
                    raise ValueError("Mixed THD policies are supported only with qkv_format='thd'.")
                if attention_mask is not None:
                    raise ValueError("Mixed THD policies do not support an attention_mask.")
                if (
                    core_attention_bias_type != "no_bias"
                    or core_attention_bias is not None
                    or alibi_slopes is not None
                ):
                    raise ValueError(
                        "Mixed THD policies do not yet support attention bias or ALiBi."
                    )
                if inference_params is not None:
                    raise ValueError("Mixed THD policies do not support KV caching.")
                if (
                    score_mod is not None
                    or score_mod_bprop is not None
                    or score_mod_tensors is not None
                    or score_mod_bprop_tensors is not None
                ):
                    raise ValueError("Mixed THD policies do not support score modification.")
                if fp8_output or self.fp8 or self.return_max_logit:
                    raise ValueError(
                        "Mixed THD policies do not yet support FP8 or max-logit output."
                    )
                assigned_sequence_count = 0
                for policy in thd_mask_policies:
                    sequence_ids = policy["sequence_ids"]
                    if not isinstance(sequence_ids, torch.Tensor):
                        raise ValueError("Mixed THD policy sequence_ids must be a torch.Tensor.")
                    if sequence_ids.ndim != 1 or sequence_ids.dtype not in (
                        torch.int32,
                        torch.int64,
                    ):
                        raise ValueError(
                            "Mixed THD policy sequence_ids must be one-dimensional int32 or "
                            "int64 tensors."
                        )
                    if sequence_ids.device != query_layer.device:
                        raise ValueError(
                            "Mixed THD policy sequence_ids must be on the Q/K/V device."
                        )
                    assigned_sequence_count += sequence_ids.numel()
                if assigned_sequence_count != batch_size:
                    raise ValueError(
                        "Mixed THD policies must assign every sequence exactly once by count: "
                        f"got {assigned_sequence_count} assignments for {batch_size} sequences."
                    )
                _validate_thd_policy_sequence_ids(thd_mask_policies, batch_size)

            # update KV cache and retrieve saved tokens from cache for inference
            if inference_params is not None:
                assert self.layer_number is not None, "Layer number must be set!"

                # convert top-left causal to bottom-right causal due to KV caching
                # users can still use the same attention mask for inference as for training
                assert "padding" in attn_mask_type, "KV caching requires padding mask!"
                if attn_mask_type == "padding_causal":
                    attn_mask_type = attn_mask_type + "_bottom_right"
                    # since attention mask is changed, set `bottom_right_diagonal` to True
                    bottom_right_diagonal = True

                if self.attention_type != "cross":
                    self.fast_setattr("attention_type", "cross")
                    self.flash_attention.attention_type = self.attention_type
                    self.fused_attention.attention_type = self.attention_type
                    self.unfused_attention.attention_type = self.attention_type

                query_layer, key_layer, value_layer = [
                    x.contiguous() if not x.is_contiguous() else x
                    for x in [query_layer, key_layer, value_layer]
                ]

                # get full K/V tensors from cache and adjust cu_seqlens, qkv_format based on the cache
                (
                    key_layer,
                    value_layer,
                    cu_seqlens_q,
                    cu_seqlens_kv,
                    max_seqlen_kv,
                    qkv_format,
                ) = inference_params.step(
                    self.layer_number,
                    key_layer,
                    value_layer,
                    qkv_format,
                )
                cu_seqlens_q_padded = None
                cu_seqlens_kv_padded = None

            # get qkv's memory layout
            if declared_qkv_layout is not None:
                # Packed inputs (qkv_layer/kv_layer) declare the layout: the enum is
                # truthful by construction, so the pointer-based detection in
                # get_qkv_layout is skipped entirely -- for dense, thd (t3hd/th3d)
                # and FP8 DPA alike.
                qkv_layout = declared_qkv_layout
                q_format = qkv_format
                kv_format = qkv_format
            elif all(
                isinstance(x, Float8TensorStorage) for x in [query_layer, key_layer, value_layer]
            ):
                (
                    qkv_layout,
                    query_layer._data,
                    key_layer._data,
                    value_layer._data,
                    q_format,
                    kv_format,
                ) = dpa_utils.get_qkv_layout(
                    query_layer._data,
                    key_layer._data,
                    value_layer._data,
                    qkv_format=qkv_format,
                    inference_params=inference_params,
                )
            elif all(
                isinstance(x, MXFP8TensorStorage) for x in [query_layer, key_layer, value_layer]
            ):
                # Pre-quantized MXFP8 q/k/v: the wrapper has no real storage, so run
                # layout detection on the underlying rowwise data (mirrors the Float8 path).
                (
                    qkv_layout,
                    query_layer._rowwise_data,
                    key_layer._rowwise_data,
                    value_layer._rowwise_data,
                    q_format,
                    kv_format,
                ) = dpa_utils.get_qkv_layout(
                    query_layer._rowwise_data,
                    key_layer._rowwise_data,
                    value_layer._rowwise_data,
                    qkv_format=qkv_format,
                    inference_params=inference_params,
                )
            else:
                (
                    qkv_layout,
                    query_layer,
                    key_layer,
                    value_layer,
                    q_format,
                    kv_format,
                ) = dpa_utils.get_qkv_layout(
                    query_layer,
                    key_layer,
                    value_layer,
                    qkv_format=qkv_format,
                    inference_params=inference_params,
                )

            # adjust max_seqlen and cu_seqlens for CP
            cp_size = 1
            cp_size_a2a = 1
            if isinstance(self.cp_group, dist_group_type):
                cp_size = get_distributed_world_size(self.cp_group)
            elif isinstance(self.cp_group, list):
                for group in self.cp_group:
                    cp_size *= get_distributed_world_size(group)
                if self.cp_comm_type == "a2a+p2p" and len(self.cp_group) > 0:
                    cp_size_a2a = get_distributed_world_size(self.cp_group[0])
            context_parallel = cp_size > 1
            if thd_mask_policies is not None and context_parallel:
                raise ValueError("Mixed THD policies do not support context parallelism.")
            if q_format in ["sbhd", "bshd"]:
                max_seqlen_q *= cp_size
                if cu_seqlens_q is None:
                    if "padding" in attn_mask_type:
                        assert (
                            attention_mask is not None
                        ), "Please provide attention_mask for padding!"
                        if self.attention_type == "self":
                            cu_seqlens_q = dpa_utils.get_cu_seqlens(attention_mask)
                        else:
                            cu_seqlens_q = dpa_utils.get_cu_seqlens(attention_mask[0])
                    else:
                        cu_seqlens_q = dpa_utils.get_full_cu_seqlens(
                            batch_size,
                            max_seqlen_q,
                            query_layer.device,
                        )
            if kv_format in ["sbhd", "bshd"]:
                max_seqlen_kv *= cp_size
                if cu_seqlens_kv is None:
                    if "padding" in attn_mask_type:
                        assert (
                            attention_mask is not None
                        ), "Please provide attention_mask for padding!"
                        if self.attention_type == "self":
                            cu_seqlens_kv = dpa_utils.get_cu_seqlens(attention_mask)
                        else:
                            cu_seqlens_kv = dpa_utils.get_cu_seqlens(attention_mask[1])
                    else:
                        cu_seqlens_kv = dpa_utils.get_full_cu_seqlens(
                            batch_size,
                            max_seqlen_kv,
                            key_layer.device,
                        )

            # set ALiBi attributes
            global _alibi_cache
            if alibi_slopes is not None:
                assert (
                    core_attention_bias_type == "alibi"
                ), "core_attention_bias_type must be alibi in order to use alibi_slopes!"
                if self.layer_number == 1:
                    _alibi_cache["_alibi_slopes_require_update"] = True
                    _alibi_cache["_alibi_bias_require_update"] = True
            if core_attention_bias_type == "alibi":
                assert (
                    core_attention_bias is None
                ), "core_attention_bias must be None when core_attention_bias_type is alibi!"
                if (
                    _alibi_cache["_num_heads"] != query_layer.shape[-2]
                    or _alibi_cache["_max_seqlen_q"] != max_seqlen_q
                    or _alibi_cache["_max_seqlen_kv"] != max_seqlen_kv
                    or _alibi_cache["_bottom_right_alignment"] != bottom_right_diagonal
                    or _alibi_cache["_alibi_slopes"] is None
                ):
                    _alibi_cache["_alibi_slopes_require_update"] = True
                    _alibi_cache["_alibi_bias_require_update"] = True

            core_attention_bias_shape = (
                tuple(core_attention_bias.shape)
                if core_attention_bias_type != "no_bias" and core_attention_bias is not None
                else None
            )

            # Default pad_between_seqs auto-detect. For THD, infer presence of
            # inter-sequence padding from whether padded cu_seqlens were supplied --
            # sync-free, and stable across eager and CUDA graph capture (the auto-detect
            # must return the same value in both modes for backend selection to match).
            # If padded cu_seqlens are the *same object* as the unpadded ones, no real
            # inter-sequence padding exists (only THD tail padding) -- treat as False so
            # FlashAttention v2/v4 remain eligible.
            if pad_between_seqs is None:
                if qkv_format == "thd":
                    if (
                        cu_seqlens_q_padded is cu_seqlens_q
                        and cu_seqlens_kv_padded is cu_seqlens_kv
                    ):
                        pad_between_seqs = False
                    else:
                        pad_between_seqs = (
                            cu_seqlens_q_padded is not None or cu_seqlens_kv_padded is not None
                        )
                else:
                    pad_between_seqs = False

            # Validate experimental Flex Attention API inputs that backend selection
            # cannot represent.
            if score_mod is None:
                assert score_mod_bprop is None, "score_mod_bprop requires score_mod!"
                assert score_mod_tensors is None, "score_mod_tensors requires score_mod!"
                assert (
                    score_mod_bprop_tensors is None
                ), "score_mod_bprop_tensors requires score_mod!"
            else:
                assert callable(score_mod), "score_mod must be callable!"
                assert score_mod_bprop is None or callable(
                    score_mod_bprop
                ), "score_mod_bprop must be callable when provided!"
                assert (
                    not is_in_onnx_export_mode()
                ), "Flex Attention is not supported with ONNX export!"
                if score_mod_tensors is not None:
                    assert isinstance(score_mod_tensors, dict), "score_mod_tensors must be a dict!"
                    assert all(
                        isinstance(k, str) and isinstance(v, torch.Tensor)
                        for k, v in score_mod_tensors.items()
                    ), "score_mod_tensors must map string names to torch.Tensor instances!"
                if score_mod_bprop_tensors is not None:
                    assert (
                        score_mod_bprop is not None
                    ), "score_mod_bprop_tensors requires score_mod_bprop!"
                    assert isinstance(
                        score_mod_bprop_tensors, dict
                    ), "score_mod_bprop_tensors must be a dict!"
                    assert all(
                        isinstance(k, str) and isinstance(v, torch.Tensor)
                        for k, v in score_mod_bprop_tensors.items()
                    ), "score_mod_bprop_tensors must map string names to torch.Tensor instances!"

            # gather attention params for get_attention_backend
            attention_params_kwargs = {
                "qkv_type": type(query_layer),
                "qkv_dtype": query_layer.dtype,
                "qkv_layout": qkv_layout,
                "num_heads": num_attention_heads,
                "num_gqa_groups": num_gqa_groups,
                "max_seqlen_q": max_seqlen_q,
                "max_seqlen_kv": max_seqlen_kv,
                "num_tokens_q": (query_layer.shape[0] if q_format == "thd" else 0),
                "num_tokens_kv": (key_layer.shape[0] if kv_format == "thd" else 0),
                "head_dim_qk": head_dim_qk,
                "head_dim_v": head_dim_v,
                "softcap": softcap,
                "alibi_slopes_shape": (
                    alibi_slopes.shape
                    if core_attention_bias_type == "alibi" and alibi_slopes is not None
                    else None
                ),
                "core_attention_bias_type": core_attention_bias_type,
                "core_attention_bias_shape": core_attention_bias_shape,
                "core_attention_bias_stride": (
                    tuple(core_attention_bias.stride())
                    if core_attention_bias_type != "no_bias" and core_attention_bias is not None
                    else None
                ),
                "core_attention_bias_requires_grad": (
                    core_attention_bias.requires_grad
                    if core_attention_bias_type != "no_bias" and core_attention_bias is not None
                    else False
                ),
                "attention_dropout": self.attention_dropout,
                "context_parallel": context_parallel,
                "cp_comm_type": self.cp_comm_type,
                "cp_size": cp_size,
                "cp_size_a2a": cp_size_a2a,
                "deterministic": self.deterministic,
                "is_training": self.training,
                "device": query_layer.device,
                "requires_backward": torch.is_grad_enabled()
                and any(
                    t is not None and t.requires_grad
                    for t in (
                        query_layer,
                        key_layer,
                        value_layer,
                        core_attention_bias,
                        self.softmax_offset,
                    )
                ),
                "fp8": self.fp8,
                "fp8_meta": self.fp8_meta,
                "inference_params": inference_params,
                "softmax_type": self.softmax_type,
                "return_max_logit": self.return_max_logit,
                "cuda_graph": is_graph_capturing(),
                "num_splits": num_splits,
                "softmax_scale": self.softmax_scale,
                "fp8_output": fp8_output,
                "checkpoint_core_attention": checkpoint_core_attention,
                "has_score_mod": score_mod is not None,
                "has_score_mod_bprop": score_mod_bprop is not None,
            }
            if thd_mask_policies is not None:
                if _attention_backends["backend_selection_requires_update"]:
                    _thd_policy_backend_cache.clear()
                return self._forward_thd_mask_types(
                    query_layer,
                    key_layer,
                    value_layer,
                    cu_seqlens_q,
                    cu_seqlens_kv,
                    cu_seqlens_q_padded,
                    cu_seqlens_kv_padded,
                    thd_mask_policies,
                    max_seqlen_q,
                    max_seqlen_kv,
                    attention_params_kwargs=attention_params_kwargs,
                    checkpoint_core_attention=checkpoint_core_attention,
                    fast_zero_fill=fast_zero_fill,
                    pad_between_seqs=pad_between_seqs,
                    bf16_backward=bf16_backward,
                    num_splits=num_splits,
                    thd_attention_policy_dispatch=thd_attention_policy_dispatch,
                )

            attention_params = dpa_utils.AttentionParams(
                **attention_params_kwargs,
                batch_size=batch_size,
                attn_mask_type=attn_mask_type,
                window_size=window_size,
                bottom_right_diagonal=bottom_right_diagonal,
                pad_between_seqs=pad_between_seqs,
            )

            # Optionally pad inputs to `max(head_dim_qk, head_dim_v)` when it's required by the
            # kernel or when it leads to faster kernel selection. Note that the padded tensors could
            # still be unsupported input shapes by `{Flash,Fused}Attention`.
            can_pad_qkv_head_dim = (
                value_layer is not None
                and not isinstance(value_layer, Float8TensorStorage)
                and not is_in_onnx_export_mode()
            )
            has_packed_qkv = qkv_layer is not None or kv_layer is not None
            is_qkv_head_dim_padded = False
            orig_head_dim_v = head_dim_v
            if can_pad_qkv_head_dim and dpa_utils.should_pad_qkv_head_dim(
                attention_params,
                has_packed_qkv,
                invalidate_cache=_attention_backends["backend_selection_requires_update"],
            ):
                query_layer, key_layer, value_layer, _, _ = _pad_qkv_head_dim(
                    query_layer, key_layer, value_layer
                )
                padded_head_dim = max(head_dim_qk, head_dim_v)
                head_dim_qk = head_dim_v = padded_head_dim
                attention_params.head_dim_qk = padded_head_dim
                attention_params.head_dim_v = padded_head_dim
                is_qkv_head_dim_padded = True

            if is_in_onnx_export_mode():
                # We do not want to call get_attention_backend() in ONNX mode
                # and we want to avoid using any global variables like _attention_backends.
                use_flash_attention = False
                use_fused_attention = False
                use_unfused_attention = True
            else:
                if (
                    _attention_backends["attention_params"] is None
                    or attention_params != _attention_backends["attention_params"]
                ):
                    _attention_backends["attention_params"] = attention_params
                    _attention_backends["backend_selection_requires_update"] = True
                if _attention_backends["backend_selection_requires_update"]:
                    (
                        use_flash_attention,
                        flash_attention_backend,
                        use_fused_attention,
                        fused_attention_backend,
                        use_unfused_attention,
                        _,
                    ) = dpa_utils.get_attention_backend(attention_params)
                    # Set global _attention_backends var using return value
                    # from get_attention_backend()
                    _attention_backends["use_flash_attention"] = use_flash_attention
                    _attention_backends["flash_attention_backend"] = flash_attention_backend
                    _attention_backends["use_fused_attention"] = use_fused_attention
                    _attention_backends["fused_attention_backend"] = fused_attention_backend
                    _attention_backends["use_unfused_attention"] = use_unfused_attention
                    _attention_backends["backend_selection_requires_update"] = False
                    # logging.Logger methods graph-break under torch.compile, so
                    # selection is only logged in eager -- as in
                    # get_attention_backend. Note the arguments below are
                    # evaluated either way, so they have to stay traceable.
                    logger = (
                        dpa_utils.no_op_logger if torch.compiler.is_compiling() else self.logger
                    )
                    if use_flash_attention:
                        logger.info(
                            "Running with FlashAttention backend (version %s)",
                            flash_attention_backend,
                        )
                    elif use_fused_attention:
                        logger.info(
                            "Running with FusedAttention backend (sub-backend %s)",
                            int(fused_attention_backend),
                        )
                    elif use_unfused_attention:
                        logger.info("Running with UnfusedDotProductAttention backend")
                else:
                    use_flash_attention = _attention_backends["use_flash_attention"]
                    flash_attention_backend = _attention_backends["flash_attention_backend"]
                    use_fused_attention = _attention_backends["use_fused_attention"]
                    fused_attention_backend = _attention_backends["fused_attention_backend"]
                    use_unfused_attention = _attention_backends["use_unfused_attention"]

            # raise exception if no backend is available
            if sum([use_flash_attention, use_fused_attention, use_unfused_attention]) == 0:
                raise ValueError(
                    "No dot product attention backend is available for the provided inputs. Please"
                    " run with NVTE_DEBUG=1 NVTE_DEBUG_LEVEL=2 to find out the reasons for"
                    " disabling all backends."
                )

            # Optional MLA Triton fast path. Opt-in via NVTE_MLA_TRITON=1 and
            # only activated when every supported precondition holds. Any
            # mismatch (FP8, dropout, CP, sliding window, alibi, padding mask,
            # GQA, cross-attn with top-left causal, ONNX export, max-logit
            # output, etc.) silently falls through to the regular
            # FA/Fused/Unfused cascade — defaulting to no behavior change when
            # the env var is unset.
            #
            # The kernel's causal diagonal is bottom-right aligned. "causal" and
            # a window of (-1, 0) under a non-bottom-right mask are top-left
            # aligned, which only coincides when S_q == S_kv.
            top_left_causal = attn_mask_type == "causal" or (
                window_size == (-1, 0) and attn_mask_type != "causal_bottom_right"
            )
            if (
                os.getenv("NVTE_MLA_TRITON", "0") == "1"
                and not is_in_onnx_export_mode()
                and self.mla_triton_attention is not None
                and not self.return_max_logit
                and num_attention_heads == num_gqa_groups
                and (not top_left_causal or max_seqlen_q == max_seqlen_kv)
                and head_dim_qk != head_dim_v
                and head_dim_qk in (128, 192, 256)
                and head_dim_v in (64, 128)
                and query_layer.dtype in (torch.bfloat16, torch.float16)
                and not self.fp8
                and not context_parallel
                and core_attention_bias_type == "no_bias"
                and alibi_slopes is None
                and inference_params is None
                and self.softmax_type == "vanilla"
                and qkv_format in ("bshd", "sbhd")
                and attn_mask_type in (None, "no_mask", "causal", "causal_bottom_right")
                and window_size in (None, (-1, -1), (-1, 0))
                and torch.cuda.is_available()
                and torch.cuda.get_device_capability(query_layer.device)[0] >= 8
            ):
                # Causal masking can be requested via either ``attn_mask_type``
                # or FlashAttention-style ``window_size=(-1, 0)`` (left=infinite,
                # right=0 → causal). Both map to the kernel's ``is_causal=True``;
                # the gate above has already excluded top-left causal calls
                # whose alignment differs from the kernel's.
                is_causal_dispatch = attn_mask_type in (
                    "causal",
                    "causal_bottom_right",
                ) or window_size == (-1, 0)
                self.logger.info("Running with MLATriton backend (NVTE_MLA_TRITON=1)")
                return self.mla_triton_attention(
                    query_layer,
                    key_layer,
                    value_layer,
                    qkv_format=qkv_format,
                    is_causal=is_causal_dispatch,
                )

            # run attention
            softmax_offset = (
                self.softmax_offset.reshape(1, -1, 1, 1).to(torch.float32)
                if self.softmax_offset is not None
                else None
            )

            if use_flash_attention:
                # DSL 4.6.2 reverted bulk-copy lane election; Quack PR #181 restores it.
                quack_version = FlashAttentionUtils.quack_version
                cutlass_version = FlashAttentionUtils.cutlass_dsl_version
                affected_dependencies = (
                    quack_version is not None
                    and PkgVersion("0.6.0") <= quack_version < PkgVersion("0.6.4")
                    and cutlass_version is not None
                    and cutlass_version >= PkgVersion("4.6.2")
                )
                if (
                    flash_attention_backend is not None
                    and flash_attention_backend.major == 4
                    and attention_params.requires_backward
                    and affected_dependencies
                    and dpa_utils.get_device_compute_capability(query_layer.device) == (9, 0)
                ):
                    raise RuntimeError(
                        f"FA4 {flash_attention_backend} backward on Hopper (SM90) can hang with "
                        f"quack-kernels {quack_version} and CUTLASS DSL "
                        f"{cutlass_version}. Upgrade to a compatible "
                        "Quack release containing the fix in 0.6.4: "
                        "https://github.com/Dao-AILab/quack/pull/181"
                    )
                if core_attention_bias_type == "alibi":
                    alibi_slopes, _ = dpa_utils.get_alibi(
                        _alibi_cache,
                        query_layer.shape[-2],
                        max_seqlen_q,
                        max_seqlen_kv,
                        alibi_slopes=alibi_slopes,
                    )
                attn_out = self.flash_attention(
                    query_layer,
                    key_layer,
                    value_layer,
                    attention_mask=attention_mask,
                    qkv_layout=qkv_layout,
                    cu_seqlens_q=cu_seqlens_q,
                    cu_seqlens_kv=cu_seqlens_kv,
                    attn_mask_type=attn_mask_type,
                    window_size=window_size,
                    softcap=softcap,
                    alibi_slopes=alibi_slopes,
                    cp_group=self.cp_group,
                    cp_global_ranks=self.cp_global_ranks,
                    cp_stream=self.cp_stream,
                    cp_comm_type=self.cp_comm_type,
                    load_balancing_strategy=self.load_balancing_strategy,
                    max_seqlen_q=max_seqlen_q,
                    max_seqlen_kv=max_seqlen_kv,
                    fp8=self.fp8 and self.fp8_meta["recipe"].fp8_dpa,
                    fp8_meta=self.fp8_meta,
                    quantizers=self.quantizers,
                    pad_between_seqs=pad_between_seqs,
                    inference_params=inference_params,
                    flash_attention_backend=flash_attention_backend,
                    fp8_output=fp8_output,
                    num_splits=num_splits,
                    cu_seqlens_q_padded=cu_seqlens_q_padded,
                    cu_seqlens_kv_padded=cu_seqlens_kv_padded,
                )

            elif use_fused_attention:
                fu_core_attention_bias_type = core_attention_bias_type
                fu_core_attention_bias = core_attention_bias
                if core_attention_bias_type == "alibi" and (alibi_slopes is not None):
                    fu_core_attention_bias_type = "post_scale_bias"
                    _, fu_core_attention_bias = dpa_utils.get_alibi(
                        _alibi_cache,
                        query_layer.shape[-2],
                        max_seqlen_q,
                        max_seqlen_kv,
                        alibi_slopes=alibi_slopes,
                        bias_dtype=query_layer.dtype,
                        bottom_right_alignment=bottom_right_diagonal,
                    )
                if checkpoint_core_attention:
                    attn_out = self._checkpointed_attention_forward(
                        self.fused_attention,
                        query_layer,
                        key_layer,
                        value_layer,
                        qkv_layout=qkv_layout,
                        cu_seqlens_q=cu_seqlens_q,
                        cu_seqlens_kv=cu_seqlens_kv,
                        cu_seqlens_q_padded=cu_seqlens_q_padded,
                        cu_seqlens_kv_padded=cu_seqlens_kv_padded,
                        max_seqlen_q=max_seqlen_q,
                        max_seqlen_kv=max_seqlen_kv,
                        attn_mask_type=attn_mask_type,
                        attention_mask=attention_mask,
                        window_size=window_size,
                        bottom_right_diagonal=bottom_right_diagonal,
                        fused_attention_backend=fused_attention_backend,
                        core_attention_bias_type=fu_core_attention_bias_type,
                        core_attention_bias=fu_core_attention_bias,
                        fast_zero_fill=fast_zero_fill,
                        cp_group=self.cp_group,
                        cp_global_ranks=self.cp_global_ranks,
                        cp_stream=self.cp_stream,
                        cp_comm_type=self.cp_comm_type,
                        load_balancing_strategy=self.load_balancing_strategy,
                        fp8=self.fp8 and self.fp8_meta["recipe"].fp8_dpa,
                        fp8_meta=self.fp8_meta,
                        quantizers=self.quantizers,
                        pad_between_seqs=pad_between_seqs,
                        inference_params=inference_params,
                        softmax_offset=softmax_offset,
                        fp8_output=fp8_output,
                        packed_qkv=qkv_layer,
                        packed_kv=kv_layer,
                        bf16_backward=bf16_backward,
                    )
                else:
                    attn_out = self.fused_attention(
                        query_layer,
                        key_layer,
                        value_layer,
                        qkv_layout=qkv_layout,
                        cu_seqlens_q=cu_seqlens_q,
                        cu_seqlens_kv=cu_seqlens_kv,
                        cu_seqlens_q_padded=cu_seqlens_q_padded,
                        cu_seqlens_kv_padded=cu_seqlens_kv_padded,
                        max_seqlen_q=max_seqlen_q,
                        max_seqlen_kv=max_seqlen_kv,
                        attn_mask_type=attn_mask_type,
                        attention_mask=attention_mask,
                        window_size=window_size,
                        bottom_right_diagonal=bottom_right_diagonal,
                        fused_attention_backend=fused_attention_backend,
                        core_attention_bias_type=fu_core_attention_bias_type,
                        core_attention_bias=fu_core_attention_bias,
                        fast_zero_fill=fast_zero_fill,
                        cp_group=self.cp_group,
                        cp_global_ranks=self.cp_global_ranks,
                        cp_stream=self.cp_stream,
                        cp_comm_type=self.cp_comm_type,
                        load_balancing_strategy=self.load_balancing_strategy,
                        fp8=self.fp8 and self.fp8_meta["recipe"].fp8_dpa,
                        fp8_meta=self.fp8_meta,
                        quantizers=self.quantizers,
                        pad_between_seqs=pad_between_seqs,
                        inference_params=inference_params,
                        softmax_offset=softmax_offset,
                        fp8_output=fp8_output,
                        score_mod=score_mod,
                        score_mod_bprop=score_mod_bprop,
                        score_mod_tensors=score_mod_tensors,
                        score_mod_bprop_tensors=score_mod_bprop_tensors,
                        packed_qkv=qkv_layer,
                        packed_kv=kv_layer,
                        bf16_backward=bf16_backward,
                    )

            elif use_unfused_attention:
                allow_emulation = (
                    os.getenv("NVTE_UnfusedDPA_Emulate_FP8", "0") == "1" or is_in_onnx_export_mode()
                )
                if checkpoint_core_attention:
                    attn_out = self._checkpointed_attention_forward(
                        self.unfused_attention,
                        _alibi_cache,
                        query_layer,
                        key_layer,
                        value_layer,
                        qkv_layout=qkv_layout,
                        cu_seqlens_q=cu_seqlens_q,
                        cu_seqlens_kv=cu_seqlens_kv,
                        max_seqlen_q=max_seqlen_q,
                        max_seqlen_kv=max_seqlen_kv,
                        attn_mask_type=attn_mask_type,
                        attention_mask=attention_mask,
                        window_size=window_size,
                        bottom_right_diagonal=bottom_right_diagonal,
                        softcap=softcap,
                        core_attention_bias_type=core_attention_bias_type,
                        core_attention_bias=core_attention_bias,
                        alibi_slopes=alibi_slopes,
                        inference_params=inference_params,
                        softmax_offset=softmax_offset,
                        fp8=self.fp8 and self.fp8_meta["recipe"].fp8_dpa and allow_emulation,
                        fp8_meta=self.fp8_meta,
                        quantizers=self.quantizers,
                        fp8_output=fp8_output,
                    )
                else:
                    attn_out = self.unfused_attention(
                        _alibi_cache,
                        query_layer,
                        key_layer,
                        value_layer,
                        qkv_layout=qkv_layout,
                        cu_seqlens_q=cu_seqlens_q,
                        cu_seqlens_kv=cu_seqlens_kv,
                        max_seqlen_q=max_seqlen_q,
                        max_seqlen_kv=max_seqlen_kv,
                        attn_mask_type=attn_mask_type,
                        attention_mask=attention_mask,
                        window_size=window_size,
                        bottom_right_diagonal=bottom_right_diagonal,
                        softcap=softcap,
                        core_attention_bias_type=core_attention_bias_type,
                        core_attention_bias=core_attention_bias,
                        alibi_slopes=alibi_slopes,
                        inference_params=inference_params,
                        softmax_offset=softmax_offset,
                        fp8=self.fp8 and self.fp8_meta["recipe"].fp8_dpa and allow_emulation,
                        fp8_meta=self.fp8_meta,
                        quantizers=self.quantizers,
                        fp8_output=fp8_output,
                    )
            else:
                return None

            if is_qkv_head_dim_padded:
                trim_args = (num_attention_heads, head_dim_v, orig_head_dim_v)
                if self.return_max_logit:
                    attn_out = (_trim_output(attn_out[0], *trim_args), *attn_out[1:])
                else:
                    attn_out = _trim_output(attn_out, *trim_args)
            return attn_out
