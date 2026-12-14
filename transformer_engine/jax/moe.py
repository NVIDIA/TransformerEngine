# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.
"""Mixture-of-Experts (MoE) layer for TransformerEngine JAX.

This module exposes :func:`moe`, a fused MoE forward + backward path built on
top of TE's NCCL-backed Expert Parallelism primitives
(``tex.ep_dispatch`` / ``tex.ep_combine``). The ``router_info`` argument
selects how tokens are routed:

* :class:`RouterComputationInfo` -- TE computes the router::

      gate  ->  topk  ->  ep_dispatch  ->  per-expert FFN (grouped GEMMs)
            ->  ep_combine  ->  output

* :class:`RoutingMapInfo` -- the caller supplies expert indices and routing
  weights (e.g. hash routing), and the ``gate -> topk`` stage is skipped::

      external routing  ->  ep_dispatch  ->  per-expert FFN (grouped GEMMs)
                        ->  ep_combine  ->  output

Both paths run under a single ``jax.custom_vjp`` so the routing, dispatch, FFN and
combine steps fuse cleanly under XLA without leaking intermediate
residuals into the user-facing autograd graph.

Sharding model
--------------
* Inbound activations are 2D ``[T, H]`` or 3D ``[B, S, H]`` sharded
  ``((outer_dp_axes..., ep_axes...), None, None)``. The public
  :func:`moe` soft-repins this on entry and warns when a reshard is
  inserted.
* The EP, grouped-quantize, and grouped-GEMM primitives operate at global
  view. Their custom partitioning rules handle per-shard execution,
  including EP placement and DP/FSDP gathers and reductions.

FC1 and FC2 use independent quantizer sets. The sets are differentiable
``custom_vjp`` arguments and are returned by the backward rule so
stateful recipes follow the same update semantics as the other TE MLPs.
``aux_loss_coeff`` and ``expert_bias`` are also supported.
"""

import math
import os
import warnings
from dataclasses import replace
from functools import partial
from collections.abc import Mapping
from typing import Any, Optional, Tuple, Union

import flax.struct
import flax.linen as nn
import jax
import jax.numpy as jnp
from jax.ad_checkpoint import checkpoint_name
from jax.sharding import NamedSharding, PartitionSpec as P

from . import cpp_extensions as tex
from .cpp_extensions.activation import ActivationParams
from .cpp_extensions import ep_overlap as tex_ep_overlap
from .cpp_extensions.misc import jax_dtype_to_te_dtype
from .quantize import (
    GroupedScaledTensor1x,
    GroupedQuantizer,
    Quantizer,
    QuantizerSet,
    ScaledTensorFactory,
    ScalingMode,
    QuantizeLayout,
    QuantizerFactory,
    ScaledTensor2x,
    TensorUsage,
    noop_quantizer_set,
    with_sharding_constraint_by_logical_axes,
)
from .quantize.dequantizer import _unswizzle_mxfp8_grouped_scale
from .cpp_extensions.gemm import swizzled_scale
from .flax.module import _convert_to_activation_function
from .router import ScoreFunction, _validate_score_function
from .sharding import MeshResource, _get_mesh, global_mesh_resource, global_shard_guard

__all__ = [
    "RouterComputationInfo",
    "RoutingMapInfo",
    "get_moe_recv_capacity_per_rank",
    "moe",
]


def _resolve_moe_activation_params(activation_type, activation_params):
    if activation_params is None:
        activation_params = {}
    if not isinstance(activation_params, Mapping):
        raise TypeError("activation_params must be a mapping or None")
    if activation_type != "situglu":
        if activation_params:
            raise ValueError("activation_params are only supported for activation_type='situglu'")
        return ActivationParams()
    unknown = activation_params.keys() - {"gate_beta", "up_beta"}
    if unknown:
        raise ValueError(f"Unsupported SiTU activation_params: {sorted(unknown, key=str)}")
    return ActivationParams.create("situglu", **activation_params)


def _fused_glu_activation_kwargs(activation_type, act_params, *, backward=False):
    act_func = "situglu" if activation_type == "situglu" else "swiglu"
    return {"act_func": ("d" if backward else "") + act_func, "act_params": act_params}


@flax.struct.dataclass
class RouterComputationInfo:
    """Router parameters and settings for :func:`moe` to compute routing itself.

    Array fields are pytree leaves; the remaining fields are static.

    Parameters
    ----------
    gate_kernel : jnp.ndarray
        ``[hidden, num_experts]`` router projection.
    num_experts_per_tok : int
        Top-k value for routing.
    expert_bias : Optional[jnp.ndarray]
        ``[num_experts]`` learnable router bias added before the top-k
        when ``score_function='sigmoid'`` or ``'sqrtsoftplus'``. ``None``
        disables it. The bias has no gradient through the top-k primitive
        itself (it only steers expert selection); a zero cotangent is
        returned for it.
    score_function : Union[str, ScoreFunction]
        ``"softmax"`` (default), ``"sigmoid"``, or ``"sqrtsoftplus"``.
    use_pre_softmax : bool
        Apply softmax before top-k (vs. after).
    num_groups, group_topk : Optional[int]
        Grouped top-k knobs (DeepSeek-style). ``None`` disables grouping.
    scaling_factor : float
        Multiplier on the routing weights.
    aux_loss_coeff : float
        Per-step expert-load-balance loss coefficient. ``0.0`` (default)
        disables the aux loss entirely. When non-zero, the loss is computed
        over the global batch from token-sharded routing scores; only the
        ``[E]`` per-expert token counts and summed scores are all-reduced
        across ``(*data_parallelism_axes, ep_axis)``.
    gate_kernel_axes : Tuple[Optional[str], ...]
        Logical sharding axes of ``gate_kernel``.
    """

    gate_kernel: jnp.ndarray
    num_experts_per_tok: int = flax.struct.field(pytree_node=False)
    expert_bias: Optional[jnp.ndarray] = None
    score_function: Union[str, ScoreFunction] = flax.struct.field(
        pytree_node=False, default="softmax"
    )
    use_pre_softmax: bool = flax.struct.field(pytree_node=False, default=False)
    num_groups: Optional[int] = flax.struct.field(pytree_node=False, default=None)
    group_topk: Optional[int] = flax.struct.field(pytree_node=False, default=None)
    scaling_factor: float = flax.struct.field(pytree_node=False, default=1.0)
    aux_loss_coeff: float = flax.struct.field(pytree_node=False, default=0.0)
    gate_kernel_axes: Tuple[Optional[str], ...] = flax.struct.field(pytree_node=False, default=())


@flax.struct.dataclass
class RoutingMapInfo:
    """Caller-computed routing for :func:`moe`, bypassing TE's router.

    Note: the shape of ``routing_indices`` provides the number of experts per token.

    Parameters
    ----------
    routing_indices : jnp.ndarray
        Integer expert indices with shape ``[batch, sequence, top_k]``, or
        ``[tokens, top_k]`` for a ``[tokens, hidden]`` input.
        Non-differentiable. Each token's ``top_k`` indices must be distinct,
        otherwise the default receive-capacity bound is invalid.
    routing_weights : jnp.ndarray
        Routing weights with the same shape as ``routing_indices``.
        Gradients are returned through the custom VJP, so caller-side
        routers remain fully differentiable.
    """

    routing_indices: jnp.ndarray
    routing_weights: jnp.ndarray


def _num_experts_per_tok(router_info: Union[RouterComputationInfo, RoutingMapInfo]) -> int:
    if isinstance(router_info, RouterComputationInfo):
        return router_info.num_experts_per_tok
    return router_info.routing_indices.shape[-1]


def _moe_mesh_axes(resource: MeshResource):
    """Resolve physical MoE axes, keeping EP innermost in the batch shard."""
    if resource.ep_resource is None:
        raise ValueError("TE MoE requires MeshResource.ep_resource to name physical mesh axes.")
    ep_axes = tex.ep._normalize_ep_axes(resource.ep_resource)
    if not ep_axes:
        raise ValueError("TE MoE requires MeshResource.ep_resource to name a physical mesh axis.")
    outer_axes = tuple(
        dict.fromkeys(
            axis for axis in (resource.dp_resource, resource.fsdp_resource) if axis is not None
        )
    )
    if any(not isinstance(axis, str) or not axis for axis in outer_axes):
        raise ValueError("TE MoE DP and FSDP resources must name physical mesh axes.")
    if any(axis in outer_axes for axis in ep_axes):
        raise ValueError("TE MoE EP and outer data-parallel axes must be distinct.")
    return resource.ep_resource, outer_axes


def _resolve_moe_mesh_resource(
    mesh_resource=None,
    quant_before_fsdp_ag=False,
):
    """Resolve and snapshot the explicit or active mesh resource."""
    if not isinstance(quant_before_fsdp_ag, bool):
        raise TypeError("quant_before_fsdp_ag must be a bool.")
    if mesh_resource is not None and not isinstance(mesh_resource, MeshResource):
        raise TypeError("mesh_resource must be a MeshResource or None.")
    if mesh_resource is None:
        try:
            mesh_resource = global_mesh_resource()
        except AssertionError:
            mesh_resource = None

    if mesh_resource is None:
        raise ValueError(
            "TE MoE requires mesh_resource=MeshResource(...) or an active global_shard_guard"
            " context."
        )
    # Snapshot the mutable resource so the custom VJP retains its forward-time axes.
    mesh_resource = replace(mesh_resource)
    _moe_mesh_axes(mesh_resource)
    if quant_before_fsdp_ag and not mesh_resource.fsdp_resource:
        raise ValueError("quant_before_fsdp_ag=True requires MeshResource.fsdp_resource.")
    return mesh_resource, quant_before_fsdp_ag


# Per-expert dispatch-slot alignment fed to ``tex.ep_prepare`` as
# ``dispatch_output_per_expert_alignment``. NCCL EP HT requires the
# per-expert recv block to be at least 128-token aligned, and all current
# TE grouped-GEMM recipes (bf16/fp16/fp8/mxfp8) are satisfied by the
# same 128-token tile, so a single constant covers every supported path.
_ALIGN_SIZE = 128
_CUDNN_JAX_ALIGN_SIZE = 256


def _select_cudnn_jax_fusion(rejection_reasons: list[str], *, activation_type="silu") -> bool:
    """Select shared cuDNN GLU/dGLU fusion or the unfused TE path."""
    from transformer_engine_jax import get_device_compute_capability

    reasons = list(rejection_reasons)
    try:
        capability = get_device_compute_capability(0)
    except RuntimeError as exc:
        reasons.append(f"could not query GPU compute capability: {exc}")
    else:
        if capability < 100:
            reasons.append(f"fused kernels require SM100+, got SM{capability}")
        is_situ = activation_type == "situglu"
        if is_situ and capability not in (100, 103):
            reasons.append(f"SiTU fusion requires SM100/SM103, got SM{capability}")
        if not reasons:
            available, error = tex.grouped_gemm_glu_dependencies_available(
                act_func="situglu" if is_situ else "swiglu"
            )
            if available:
                return True
            reasons.append(f"shared fused API is incompatible: {error}")
    if activation_type == "situglu":
        raise ValueError("SiTU requires cuDNN MXFP8 fusion: " + "; ".join(reasons))
    warnings.warn(
        "use_cudnn_fusion=True: falling back to the unfused TE grouped-GEMM path: "
        + "; ".join(reasons)
        + ". Install cuDNN Frontend with shared grouped_gemm_glu/grouped_gemm_dglu "
        "JAX APIs for dense MXFP8 and CuTeDSL JAX support; use supported GPU hardware.",
        UserWarning,
        stacklevel=2,
    )
    return False


def _cudnn_jax_fusion_rejection_reasons(
    x,
    wi,
    wi_0_bias,
    wi_1_bias,
    quantizer_sets,
    *,
    num_experts,
    activation_type,
    ep_axis,
) -> list[str]:
    """Return reasons this call cannot use cuDNN's shared grouped GLU/dGLU JAX APIs."""
    errors = []
    if activation_type != "situglu" and str(activation_type).lower() != "silu":
        errors.append("requires activation_type='silu' or 'situglu'")
    if wi_0_bias is not None or wi_1_bias is not None:
        errors.append("does not support FC1 gate/up bias")
    hidden = x.shape[-1]
    standard_layout = wi.ndim == 3 and wi.shape[-2] == hidden and wi.shape[-1] % 64 == 0
    native_layout = wi.ndim == 3 and wi.shape[-1] == hidden and wi.shape[-2] % 64 == 0
    if not standard_layout and not native_layout:
        errors.append(
            "requires rank-3 wi in standard [E,K,2N] or cuDNN-native [E,2N,K] "
            f"layout with a 64-aligned gated dimension and K={hidden}, got {wi.shape}"
        )
    if x.dtype not in (jnp.bfloat16, jnp.float16):
        errors.append(f"requires BF16 or FP16 activations, got {x.dtype}")

    fc1_quantizer_set, fc2_quantizer_set = quantizer_sets
    required_quantizers = {
        "fc1.x": fc1_quantizer_set.x,
        "fc1.kernel": fc1_quantizer_set.kernel,
        "fc1.dgrad": fc1_quantizer_set.dgrad,
        "fc2.x": fc2_quantizer_set.x,
        "fc2.kernel": fc2_quantizer_set.kernel,
        "fc2.dgrad": fc2_quantizer_set.dgrad,
    }
    for name, quantizer in required_quantizers.items():
        if not isinstance(quantizer, GroupedQuantizer):
            errors.append(f"requires a grouped MXFP8 quantizer for {name}")
        elif quantizer.scaling_mode != ScalingMode.MXFP8_1D_SCALING:
            errors.append(f"requires MXFP8_1D_SCALING for {name}")
        elif not quantizer.q_layout.is_rowwise_colwise:
            errors.append(f"requires rowwise+colwise quantization for {name}")

    if all(isinstance(q, GroupedQuantizer) for q in required_quantizers.values()):
        if fc1_quantizer_set.x.q_dtype != fc1_quantizer_set.kernel.q_dtype:
            errors.append("requires identical FC1 activation and weight MXFP8 payload dtypes")
        if fc1_quantizer_set.dgrad.q_dtype != jnp.float8_e4m3fn:
            errors.append("requires FC1 dgrad MXFP8 payload dtype float8_e4m3fn")
        if fc2_quantizer_set.dgrad.q_dtype != fc2_quantizer_set.kernel.q_dtype:
            errors.append("requires identical FC2 dgrad and weight MXFP8 payload dtypes")
        supported = (jnp.float8_e4m3fn, jnp.float8_e5m2)
        for name, quantizer in required_quantizers.items():
            if quantizer.q_dtype not in supported:
                errors.append(f"unsupported MXFP8 payload dtype {quantizer.q_dtype} for {name}")

    mesh = _get_mesh()
    if (
        mesh is not None
        and not mesh.empty
        and all(a in mesh.shape for a in tex.ep._normalize_ep_axes(ep_axis))
    ):
        num_local_experts = num_experts // math.prod(
            mesh.shape[a] for a in tex.ep._normalize_ep_axes(ep_axis)
        )
        if num_local_experts > 1024:
            errors.append(f"requires at most 1024 local experts, got {num_local_experts}")

    return errors


def get_moe_recv_capacity_per_rank(
    *,
    num_experts: int,
    num_experts_per_tok: int,
    max_tokens_per_rank: int,
    ep_size: int,
    recv_capacity_factor: Optional[float] = None,
    alignment: Optional[int] = None,
    use_cudnn_fusion: bool = True,
) -> int:
    """Return the aligned receive capacity for one EP rank.

    ``recv_capacity_factor=None`` reserves the dropless worst case. A finite
    factor >= 1 scales the capacity needed by perfectly balanced routing and
    is capped at the worst case. The balanced baseline includes the independent
    per-local-expert alignment required by NCCL EP. When ``alignment`` is not
    supplied, ``use_cudnn_fusion=True`` (default) reserves 256-token alignment,
    including fallbacks; ``False`` reserves 128 for regular TE grouped GEMM. This keeps
    eager bootstrap callers in sync with the later compiled ``moe()`` call.
    The bound assumes each token's top-k expert indices are distinct.
    """
    if not isinstance(use_cudnn_fusion, bool):
        raise TypeError("use_cudnn_fusion must be a bool")
    if alignment is None:
        alignment = _CUDNN_JAX_ALIGN_SIZE if use_cudnn_fusion else _ALIGN_SIZE
    if num_experts <= 0 or num_experts_per_tok <= 0 or max_tokens_per_rank <= 0:
        raise ValueError(
            "num_experts, num_experts_per_tok, and max_tokens_per_rank must be positive"
        )
    if ep_size <= 0 or num_experts % ep_size != 0:
        raise ValueError(f"num_experts={num_experts} must be divisible by ep_size={ep_size}")
    if alignment <= 0:
        raise ValueError(f"alignment must be positive, got {alignment}")
    if recv_capacity_factor is not None:
        recv_capacity_factor = float(recv_capacity_factor)
        if not math.isfinite(recv_capacity_factor) or recv_capacity_factor < 1.0:
            raise ValueError(
                "recv_capacity_factor must be finite and >= 1.0, or None for worst-case capacity; "
                f"got {recv_capacity_factor}"
            )

    num_local_experts = num_experts // ep_size
    tokens_per_ep_group = ep_size * max_tokens_per_rank
    max_local_assignments = tokens_per_ep_group * min(num_experts_per_tok, num_local_experts)
    max_nonempty_experts = min(num_local_experts, max_local_assignments)
    padded_total_bound = max_local_assignments + (alignment - 1) * max_nonempty_experts
    aligned_total_bound = ((padded_total_bound + alignment - 1) // alignment) * alignment
    per_expert_bound = (
        num_local_experts * ((tokens_per_ep_group + alignment - 1) // alignment) * alignment
    )
    worst_case = min(per_expert_bound, aligned_total_bound)
    if recv_capacity_factor is None:
        return worst_case

    balanced_per_expert = (
        max_tokens_per_rank * num_experts_per_tok + num_local_experts - 1
    ) // num_local_experts
    balanced_aligned = (
        num_local_experts * ((balanced_per_expert + alignment - 1) // alignment) * alignment
    )
    requested = math.ceil(balanced_aligned * recv_capacity_factor)
    requested = ((requested + alignment - 1) // alignment) * alignment
    return min(requested, worst_case)


def _with_sharding_constraint_cast_bwd(x: jnp.ndarray, sharding) -> jnp.ndarray:
    """Sharding constraint that keeps bwd cotangents in the primal dtype.

    Plain ``jax.lax.with_sharding_constraint`` is identity on the fwd
    but does not constrain the dtype of the cotangent that flows back
    through it. In this MoE bwd, ``d_x`` is built from two paths:

      * ``d_x_from_dispatch`` from ``ep_dispatch_bwd`` -- primal dtype
        (bf16 in mixed precision).
      * ``d_x_from_gate = d_logits_2d @ gate_kernel.T`` where
        ``d_logits_2d`` is produced by
        ``fused_topk_with_score_function_bwd``. That primitive runs at
        fp32 because the fwd promoted ``logits_2d`` to fp32 (the fused
        topk/softmax/sigmoid/sqrtsoftplus kernels are only validated at fp32).

    JAX's type promotion then makes ``d_x_from_gate + d_x_from_dispatch``
    fp32, so the user-visible ``d_x`` ends up wider than ``x``. That
    doubles activation-grad bandwidth and breaks any downstream kernel
    that pins a bf16 input layout. This wrapper inserts an explicit
    cast back to the primal dtype on the bwd side and re-asserts the
    same sharding there as well.
    """

    @jax.custom_vjp
    def _constraint(y):
        return jax.lax.with_sharding_constraint(y, sharding)

    def _constraint_fwd(y):
        return jax.lax.with_sharding_constraint(y, sharding), jnp.zeros((), dtype=y.dtype)

    def _constraint_bwd(dtype_ref, grad):
        return (jax.lax.with_sharding_constraint(grad.astype(dtype_ref.dtype), sharding),)

    _constraint.defvjp(_constraint_fwd, _constraint_bwd)
    return _constraint(x)


def _prepare_moe_input(
    x: jnp.ndarray,
    ep_axis: Union[str, Tuple[str, ...]],
    data_parallelism_axes: Tuple[str, ...],
    *,
    caller: str,
) -> jnp.ndarray:
    """Validate and constrain an MoE input to the EP communication layout.

    NCCL EP forms communication groups from consecutive global ranks, with
    the EP axes as the innermost components of the compound leading mesh axis.
    The expected activation layout is therefore
    ``P((*data_parallelism_axes, *ep_axes), None, None)``. If ``x`` has an
    incompatible known sharding, this function warns before inserting the
    reshard. The custom constraint also keeps the backward cotangent in the
    input activation dtype.

    Parameters
    ----------
    x : jnp.ndarray
        Rank-3 MoE input activation.
    ep_axis : Union[str, Tuple[str, ...]]
        Physical mesh axis, or ordered tuple of axes, used for expert parallelism.
    data_parallelism_axes : Tuple[str, ...]
        Physical outer data-parallel mesh axes.
    caller : str
        Public API name used in diagnostics.

    Returns
    -------
    jnp.ndarray
        ``x`` constrained to the EP-compatible input sharding.
    """
    mesh = _get_mesh()
    if mesh is None or mesh.empty:
        raise ValueError(f"{caller}(...) requires an active jax.sharding.Mesh.")
    ep_axes = tex.ep._normalize_ep_axes(ep_axis)
    for axis in (*ep_axes, *data_parallelism_axes):
        if axis not in mesh.shape:
            raise ValueError(f"TE MoE resource axis {axis!r} is not in the active mesh.")

    expected_leading: Any = (*data_parallelism_axes, *ep_axes) if data_parallelism_axes else ep_axis
    expected_spec = P(expected_leading, None, None)
    actual_spec = getattr(getattr(x, "sharding", None), "spec", None)
    if actual_spec is not None and tuple(actual_spec) != tuple(expected_spec):
        warnings.warn(
            f"{caller}(...): inbound x sharding {actual_spec} does not match expected "
            f"{expected_spec}; inserting a reshard. Apply "
            "jax.lax.with_sharding_constraint upstream to avoid this overhead.",
            UserWarning,
            stacklevel=3,
        )
    return _with_sharding_constraint_cast_bwd(x, NamedSharding(mesh, expected_spec))


# =============================================================================
# Process-level NCCL EP bootstrap (must run eagerly, outside jax.jit)
# =============================================================================
#
# ``tex.ep_bootstrap`` does a NCCL UID allgather over the JAX runtime, which
# cannot run from inside a jit-traced function. The caller must bootstrap
# eagerly once per process before any jitted MoE call, then record the
# bootstrap signature via ``record_ep_bootstrap_signature_for_moe``. The
# per-call check below verifies the recorded signature matches the current
# MoE invocation. NCCL EP permits a smaller token count than the bootstrap
# maximum, but the dispatch receive capacity itself must match exactly.

_te_ep_bootstrap_signature: Optional[Tuple[int, int, int, int, int, Any]] = None


def record_ep_bootstrap_signature_for_moe(
    num_experts: int,
    max_tokens_per_rank: int,
    recv_capacity_per_rank: int,
    hidden_dim: int,
    ep_size: int,
    max_token_dtype: Any = jnp.bfloat16,
) -> None:
    """Record the params passed to ``ep_bootstrap`` so the per-call check
    in ``_moe_fwd_rule`` can verify compatibility. Call this once per
    process immediately after ``ep_bootstrap``.
    """
    global _te_ep_bootstrap_signature
    _te_ep_bootstrap_signature = (
        num_experts,
        max_tokens_per_rank,
        recv_capacity_per_rank,
        hidden_dim,
        ep_size,
        jnp.dtype(max_token_dtype),
    )


_nondeterministic_remat_warned = False


def _ep_dispatch_deterministic(cfg) -> bool:
    """Effective EP dispatch mode: a user-set NCCL_EP_DETERMINISTIC overrides the bootstrap arg."""
    env = os.environ.get("NCCL_EP_DETERMINISTIC")
    if env is not None:
        return env.strip().lower() in ("1", "on", "true")
    return cfg.deterministic


def _warn_if_nondeterministic_remat(*checkpoint_names) -> None:
    """Warn once per process when checkpoint names are set on a non-deterministic EP group."""
    global _nondeterministic_remat_warned
    if _nondeterministic_remat_warned or all(name is None for name in checkpoint_names):
        return
    cfg = tex.ep._ep_config
    if cfg is None or cfg.ep_size == 1 or _ep_dispatch_deterministic(cfg):
        return
    _nondeterministic_remat_warned = True
    warnings.warn(
        "EP dispatch is non-deterministic (ep_bootstrap(deterministic=False) or"
        " NCCL_EP_DETERMINISTIC=0). Under a selective remat policy, the recomputed dispatch rows"
        " may not match saved tensors, giving wrong gradients. Use deterministic mode with"
        " selective remat.",
        UserWarning,
        stacklevel=3,
    )


def _te_ep_assert_compatible_bootstrap(
    num_experts: int,
    max_tokens_per_rank: int,
    recv_capacity_per_rank: int,
    hidden_dim: int,
    ep_size: int,
    token_dtype: Any,
) -> None:
    """Verify a prior eager ``ep_bootstrap`` is compatible with this call."""
    if _te_ep_bootstrap_signature is None:
        raise RuntimeError(
            "TE EP was not bootstrapped. Call"
            " transformer_engine.jax.ep.ep_bootstrap(...) eagerly (outside"
            " any jax.jit) once per process, then"
            " transformer_engine.jax.moe.record_ep_bootstrap_signature_for_moe(...)"
            " with the same params, before invoking moe()."
        )
    b_num_experts, b_max_tpr, b_recv_pr, b_hidden, b_ep_size, b_token_dtype = (
        _te_ep_bootstrap_signature
    )
    if jnp.dtype(token_dtype).itemsize > b_token_dtype.itemsize:
        raise ValueError(
            f"moe() token dtype {jnp.dtype(token_dtype)} is wider than the EP group's"
            f" bootstrap max_token_dtype={b_token_dtype}; pass a wider max_token_dtype to"
            " ep_bootstrap and record_ep_bootstrap_signature_for_moe."
        )
    # EP=1 sizes its own receive buffer, so the bootstrap capacity does not apply.
    capacity_fits = ep_size == 1 or recv_capacity_per_rank <= b_recv_pr
    if (
        num_experts != b_num_experts
        or hidden_dim != b_hidden
        or ep_size != b_ep_size
        or max_tokens_per_rank > b_max_tpr
        or not capacity_fits
    ):
        raise ValueError(
            "TE EP was already bootstrapped with signature"
            f" (num_experts={b_num_experts}, max_tokens_per_rank={b_max_tpr},"
            f" recv_capacity_per_rank={b_recv_pr}, hidden_dim={b_hidden},"
            f" ep_size={b_ep_size}); this moe() call needs"
            f" (num_experts={num_experts}, max_tokens_per_rank={max_tokens_per_rank},"
            f" recv_capacity_per_rank={recv_capacity_per_rank}, hidden_dim={hidden_dim},"
            f" ep_size={ep_size}). Re-bootstrap with wider params (or matching exact"
            " sizes) is required. NCCL EP dispatch capacity must exactly match bootstrap."
        )


# =============================================================================
# Residual container threaded fwd -> bwd
# =============================================================================


@flax.struct.dataclass
class _Ctx:
    """Residuals carried from the fwd rule into the bwd rule.

    Flattened automatically by jax.custom_vjp; ``cfg`` and
    ``routing_weights_dtype`` are static fields (the rest are jnp.ndarray,
    GroupedNoScaleTensor, or None when aux_loss_coeff == 0). ``router`` and the router-side
    residuals (``logits_2d``, ``saved_scores``, ``routing_map``) are None
    when routing is caller-supplied via :class:`RoutingMapInfo`.
    """

    x: jnp.ndarray
    router: Optional[RouterComputationInfo]
    logits_2d: Optional[jnp.ndarray]
    saved_scores: Optional[jnp.ndarray]
    routing_map: Optional[jnp.ndarray]
    selected_experts: jnp.ndarray
    cfg: Any = flax.struct.field(pytree_node=False)
    handle_mem: jnp.ndarray
    recv_topk_weights: jnp.ndarray
    casted_sorted_x_lhs_trans: Any
    casted_wi_rhs_trans: Any
    gate_proj_out: jnp.ndarray
    up_proj_out: jnp.ndarray
    casted_intermediate_lhs_trans: Any
    casted_wo_rhs_trans: Any
    expert_outputs: jnp.ndarray
    local_group_sizes: jnp.ndarray
    quantizer_sets: Any
    aux_tokens_per_expert: Any = None
    aux_saved_scores: Any = None
    # Caller-supplied routing only: dtype of the routing_weights cotangent.
    routing_weights_dtype: Any = flax.struct.field(pytree_node=False, default=None)
    # EP/GEMM overlap path only: per-device residuals of the fused calls (see _ep_overlap_fwd).
    overlap: Any = None


# =============================================================================
# Per-shard FFN body
# =============================================================================


def _validate_moe_quantizer_sets(
    quantizer_sets: Tuple[QuantizerSet, QuantizerSet],
    *,
    num_token_groups: int,
    num_expert_groups: int,
) -> None:
    """Validate the current global-view MoE quantizer contract.

    Quantizers passed to the public MoE API always describe the global logical
    operation. The shard-mapped FFN consumes only its local group count, but it
    must not rewrite that public metadata into a shard-local representation.

    Stateful grouped recipes will eventually require sharded leading group
    dimensions on their internal state. Until that representation exists, MoE
    supports only no-op quantizers and stateless MXFP8 grouped quantizers.
    """
    if not isinstance(quantizer_sets, tuple) or len(quantizer_sets) != 2:
        raise TypeError("MoE quantizer_sets must be a tuple of FC1 and FC2 QuantizerSet objects.")

    expected_groups = {
        "x": num_token_groups,
        "kernel": num_expert_groups,
        "dgrad": num_token_groups,
    }
    for set_name, quantizer_set in zip(("FC1", "FC2"), quantizer_sets):
        if not isinstance(quantizer_set, QuantizerSet):
            raise TypeError(f"MoE {set_name} quantizer must be a QuantizerSet.")
        quantizers = {
            "x": quantizer_set.x,
            "kernel": quantizer_set.kernel,
            "dgrad": quantizer_set.dgrad,
        }
        if all(quantizer is None for quantizer in quantizers.values()):
            continue
        if any(quantizer is None for quantizer in quantizers.values()):
            raise TypeError(
                f"MoE {set_name} must use either all no-op quantizers or all grouped MXFP8 "
                "quantizers."
            )

        for source, quantizer in quantizers.items():
            if not isinstance(quantizer, GroupedQuantizer):
                raise TypeError(
                    f"MoE {set_name} {source} quantizer must be a GroupedQuantizer; "
                    f"got {type(quantizer).__name__}."
                )
            if not quantizer.scaling_mode.is_mxfp8_scaling:
                raise NotImplementedError(
                    "TE MoE currently supports only BF16/no-op and stateless MXFP8 grouped "
                    f"quantizers; {set_name} {source} uses {quantizer.scaling_mode}."
                )
            if jax.tree_util.tree_leaves(quantizer):
                raise NotImplementedError(
                    "TE MoE does not yet support stateful grouped quantizers. Quantizer state "
                    "must first be represented with a sharded global group dimension."
                )
            expected = expected_groups[source]
            if quantizer.n_groups != expected or len(quantizer.quantizers) != expected:
                raise ValueError(
                    f"MoE {set_name} {source} quantizer must describe the global logical "
                    f"group count {expected}; got n_groups={quantizer.n_groups} and "
                    f"{len(quantizer.quantizers)} child quantizers."
                )


def _validate_dispatch_quantizer(dispatch_quantizer, fc1_x_quantizer, hidden):
    """Check that tokens can be dispatched with ``dispatch_quantizer`` and requantized for FC1."""
    if dispatch_quantizer.scaling_mode != ScalingMode.MXFP8_1D_SCALING:
        raise NotImplementedError(
            "dispatch_quantizer supports only MXFP8_1D_SCALING, got"
            f" {dispatch_quantizer.scaling_mode}."
        )
    if dispatch_quantizer.q_dtype != jnp.float8_e4m3fn:
        raise ValueError(
            f"dispatch_quantizer supports only E4M3 payloads, got {dispatch_quantizer.q_dtype}."
        )
    if not isinstance(fc1_x_quantizer, GroupedQuantizer):
        raise ValueError(
            "dispatch_quantizer requires an MXFP8 grouped quantizer for the FC1 input."
        )
    if hidden % 512 != 0:
        raise ValueError(
            f"dispatch_quantizer requires the hidden size to be a multiple of 512, got {hidden}."
        )


def _with_grouped_weight_buffers(tensor, data, scale_inv, original_shape):
    """Rebuild a dense grouped weight while preserving its quantization metadata."""
    return GroupedScaledTensor1x(
        data=data,
        scale_inv=scale_inv,
        amax=tensor.amax,
        first_dims=None,
        last_dims=None,
        scaling_mode=tensor.scaling_mode,
        dq_dtype=tensor.dq_dtype,
        _dq_func=tensor._dq_func,
        is_colwise=tensor.is_colwise,
        data_layout=tensor.data_layout,
        flatten_axis=tensor.flatten_axis,
        original_shape=original_shape,
        pre_swizzled=True,
    )


def _gather_quantized_weight(tensor, fsdp_axis: str, fsdp_size: int, sharded_axis: int):
    """Gather an MXFP8 grouped weight without gathering its BF16 source.

    Grouped tensor data and scales are flat, with scales independently padded
    and swizzled for each expert. Reassemble each expert in logical order,
    then pad and swizzle its gathered scales for grouped GEMM. Whole-expert
    shards can instead concatenate their already-swizzled scale blocks.
    """
    if isinstance(tensor, ScaledTensor2x):
        return ScaledTensor2x(
            _gather_quantized_weight(tensor.rowwise_tensor, fsdp_axis, fsdp_size, sharded_axis),
            _gather_quantized_weight(tensor.colwise_tensor, fsdp_axis, fsdp_size, sharded_axis),
        )
    if not isinstance(tensor, GroupedScaledTensor1x):
        raise TypeError("Quantized FSDP gather requires grouped MXFP8 weight tensors.")

    local_shape = tensor.original_shape
    num_experts = local_shape[0]
    # The T layout swaps the two matrix dimensions within each expert.
    data_axis = (
        3 - sharded_axis if tensor.data_layout == "T" and sharded_axis != 0 else sharded_axis
    )
    global_shape = list(local_shape)
    global_shape[data_axis] *= fsdp_size
    global_shape = tuple(global_shape)
    data = jax.lax.all_gather(
        tensor.data.reshape(local_shape), fsdp_axis, axis=data_axis, tiled=True
    ).reshape(-1)

    local_matrix = local_shape[1:]
    global_matrix = global_shape[1:]
    # Scales use a block-wise 2D view. The local shape can include padding
    # that differs from the padding required after the gather.
    local_scale_shape = tensor.scaling_mode.get_scale_shape(
        local_matrix,
        data_layout=tensor.data_layout,
        is_colwise=tensor.is_colwise,
        is_padded=True,
        flatten_axis=tensor.flatten_axis - 1,
    )
    if sharded_axis == 0:
        # The grouped allocation includes a worst-case padding tail. Gather
        # only actual expert scale blocks, then allocate the gathered tail.
        local_scale_size = math.prod(local_scale_shape)
        scale_inv = jax.lax.all_gather(
            tensor.scale_inv[: num_experts * local_scale_size],
            fsdp_axis,
            axis=0,
            tiled=True,
        )
    else:
        scale_inv = _gather_quantized_matrix_scales(
            tensor, fsdp_axis, data_axis, local_scale_shape, global_matrix
        )
    expected_scale_size = tensor.scaling_mode.get_grouped_scale_shape(
        global_shape,
        global_shape[0],
        tensor.is_colwise,
        is_padded=True,
        flatten_axis=tensor.flatten_axis,
    )[0]
    scale_inv = jnp.pad(scale_inv, (0, expected_scale_size - scale_inv.size))
    return _with_grouped_weight_buffers(tensor, data, scale_inv, global_shape)


def _weight_scale_shapes(tensor, matrix_shape):
    """Return padded and active per-expert MXFP8 scale shapes."""
    kwargs = {
        "data_layout": tensor.data_layout,
        "is_colwise": tensor.is_colwise,
        "flatten_axis": tensor.flatten_axis - 1,
    }
    return (
        tensor.scaling_mode.get_scale_shape(matrix_shape, is_padded=True, **kwargs),
        tensor.scaling_mode.get_scale_shape(matrix_shape, is_padded=False, **kwargs),
    )


def _read_weight_scale(tensor, expert, padded_shape, plain_shape):
    """Read one expert's active scales in matrix order."""
    scale_size = math.prod(padded_shape)
    swizzled = jax.lax.dynamic_slice_in_dim(tensor.scale_inv, expert * scale_size, scale_size)
    plain = _unswizzle_mxfp8_grouped_scale(swizzled, padded_shape, tensor.is_colwise)
    return plain[: plain_shape[0], : plain_shape[1]]


def _swizzle_weight_scale(plain, padded_shape, is_colwise):
    """Pad and swizzle one expert's scale matrix for grouped GEMM."""
    padded = jnp.pad(
        plain, ((0, padded_shape[0] - plain.shape[0]), (0, padded_shape[1] - plain.shape[1]))
    )
    return swizzled_scale(padded, 1, is_colwise).reshape(-1)


def _gather_quantized_matrix_scales(tensor, fsdp_axis, data_axis, local_scale_shape, global_matrix):
    """Reassemble scales when FSDP splits each expert's matrix dimension."""
    _, local_unpadded_shape = _weight_scale_shapes(tensor, tensor.original_shape[1:])
    global_padded_shape, global_unpadded_shape = _weight_scale_shapes(tensor, global_matrix)
    scale_axis = data_axis - 1
    gathered_scales = []
    for expert in range(tensor.original_shape[0]):
        local_plain = _read_weight_scale(tensor, expert, local_scale_shape, local_unpadded_shape)
        full_plain = jax.lax.all_gather(local_plain, fsdp_axis, axis=scale_axis, tiled=True)
        assert full_plain.shape == global_unpadded_shape
        gathered_scales.append(
            _swizzle_weight_scale(full_plain, global_padded_shape, tensor.is_colwise)
        )
    return jnp.concatenate(gathered_scales)


def _resolve_cudnn_native_weight_layout(wi, hidden, layout=None):
    """Resolve FC1 parameter storage using its global shape or an explicit flag."""
    if layout is not None and not isinstance(layout, bool):
        raise TypeError("cudnn_native_weight_layout must be a bool or None")
    standard = wi.ndim == 3 and wi.shape[1] == hidden and wi.shape[2] % 2 == 0
    native = wi.ndim == 3 and wi.shape[2] == hidden and wi.shape[1] % 64 == 0
    if layout is None:
        if standard and native:
            raise ValueError(
                "Ambiguous square FC1 weight layout; pass cudnn_native_weight_layout="
                "False for standard [E,K,2N] or True for native [E,2N,K] storage."
            )
        if standard or native:
            return native
    elif native if layout else standard:
        return layout
    raise ValueError(f"Invalid FC1 weight shape {wi.shape} for K={hidden} and layout={layout}")


def _weight_fsdp_axis(spec, fsdp_axis):
    """Find the tensor dimension partitioned by the physical FSDP resource."""
    return next(
        (
            i
            for i, axes in enumerate(spec)
            if fsdp_axis in (axes if isinstance(axes, tuple) else (axes,))
        ),
        None,
    )


def _swiglu_column_indices(width, interleave):
    """Map contiguous gate/up halves to 32-column pairs, or undo that mapping."""
    if width % 64:
        raise ValueError("The global gated dimension must be divisible by 64")
    blocks = jnp.arange(width // 32)
    blocks = (
        blocks.reshape(2, -1).T.reshape(-1) if interleave else blocks.reshape(-1, 2).T.reshape(-1)
    )
    columns = (blocks[:, None] * 32 + jnp.arange(32)[None, :]).reshape(-1)
    return blocks, columns


def _reorder_quantized_swiglu_weight(tensor, *, interleave):
    """Permute gathered MXFP8 columns and their scales without requantization.

    Input logical storage is [E,K,2N]. Both rowwise and colwise copies may use
    physical N or T layout. Gate/up boundaries and permutations are 32-aligned,
    so each quantization block keeps its original data and inverse scale.
    """
    if isinstance(tensor, ScaledTensor2x):
        return ScaledTensor2x(
            _reorder_quantized_swiglu_weight(tensor.rowwise_tensor, interleave=interleave),
            _reorder_quantized_swiglu_weight(tensor.colwise_tensor, interleave=interleave),
        )
    if not isinstance(tensor, GroupedScaledTensor1x):
        raise TypeError("SwiGLU weight reordering requires grouped MXFP8 tensors")
    if tensor.scaling_mode != ScalingMode.MXFP8_1D_SCALING or not tensor.pre_swizzled:
        raise ValueError("SwiGLU weight reordering requires pre-swizzled MXFP8 scales")

    shape = tensor.original_shape
    data_axis = 1 if tensor.data_layout == "T" else 2
    block_indices, column_indices = _swiglu_column_indices(shape[data_axis], interleave)
    data = jnp.take(tensor.data.reshape(shape), column_indices, axis=data_axis).reshape(-1)
    padded_shape, plain_shape = _weight_scale_shapes(tensor, shape[1:])
    scale_axis = data_axis - 1
    # Rowwise scales cover 32 columns; colwise scales have one entry per column.
    scale_indices = (
        block_indices if plain_shape[scale_axis] == shape[data_axis] // 32 else column_indices
    )
    reordered_scales = []
    for expert in range(shape[0]):
        plain = _read_weight_scale(tensor, expert, padded_shape, plain_shape)
        reordered = jnp.take(plain, scale_indices, axis=scale_axis)
        reordered_scales.append(_swizzle_weight_scale(reordered, padded_shape, tensor.is_colwise))
    scale_inv = jnp.concatenate(reordered_scales)
    scale_inv = jnp.pad(scale_inv, (0, tensor.scale_inv.size - scale_inv.size))
    return _with_grouped_weight_buffers(tensor, data, scale_inv, shape)


def _prepare_fc1_weight(
    wi, quantizer, *, fused, native_layout, quant_before_fsdp_ag, fsdp_axis, fsdp_size, sharded_axis
):
    """Convert FC1 storage and gather quantized shards in the correct logical order."""
    gated_axis = 1 if native_layout else 2
    convert_layout = bool(fused) != native_layout
    convert_after_gather = convert_layout and quant_before_fsdp_ag and sharded_axis == gated_axis
    if native_layout and not fused:
        wi = wi.transpose(0, 2, 1)
        if sharded_axis in (1, 2):
            sharded_axis = 3 - sharded_axis
        if not convert_after_gather:
            gate, up = tex.unpack_gated_activation_pair(wi)
            wi = jnp.concatenate((gate, up), axis=-1)
    elif fused and not native_layout and not convert_after_gather:
        # pylint cannot infer the number of arrays returned by jnp.split.
        # pylint: disable-next=unbalanced-tuple-unpacking
        gate, up = jnp.split(wi, 2, axis=-1)
        wi = tex.pack_gated_activation_pair(gate, up)

    casted = tex.grouped_quantize(wi, quantizer, flatten_axis=-1)
    if quant_before_fsdp_ag and sharded_axis is not None:
        casted = _gather_quantized_weight(casted, fsdp_axis, fsdp_size, sharded_axis)
    if convert_after_gather:
        casted = _reorder_quantized_swiglu_weight(casted, interleave=bool(fused))
    return casted


def _ffn_fwd_per_shard(
    recv_tokens_local: jnp.ndarray,
    recv_topk_weights_local: jnp.ndarray,
    token_counts_local: jnp.ndarray,
    wi: jnp.ndarray,
    wo: jnp.ndarray,
    recv_scale_inv_local: Optional[jnp.ndarray],
    wi_0_bias: Optional[jnp.ndarray],
    wi_1_bias: Optional[jnp.ndarray],
    wo_bias: Optional[jnp.ndarray],
    quantizer_sets: Tuple[QuantizerSet, QuantizerSet],
    *,
    compute_dtype,
    num_local_experts: int,
    activation_type: str,
    apply_topk_weights_early: bool,
    use_cudnn_jax_fusion: bool,
    wi_0_checkpoint_name: Optional[str],
    wi_1_checkpoint_name: Optional[str],
    wo_checkpoint_name: Optional[str],
    cudnn_native_weight_layout: bool,
    quant_before_fsdp_ag: bool,
    fsdp_axis: Optional[str],
    fsdp_size: int,
    wi_fsdp_axis: Optional[int],
    wo_fsdp_axis: Optional[int],
    act_params: ActivationParams = ActivationParams(),
):
    """Run the grouped FFN on one shard's EP receive buffer.

    ``recv_scale_inv_local`` is set when ``recv_tokens_local`` holds dispatched MXFP8 data. The
    dispatched data is consumed by the forward FC1 GEMM directly, and only the FC1 operands for
    the backward pass are requantized from it.
    """
    hidden = recv_tokens_local.shape[-1]
    sorted_x = recv_tokens_local.reshape(-1, hidden)
    recv_w_flat = recv_topk_weights_local.reshape(-1)
    group_sizes = token_counts_local.reshape(-1).astype(jnp.int32)

    wi = wi.astype(compute_dtype)
    wo = wo.astype(compute_dtype)

    wi_combined_bias = (
        jnp.concatenate([wi_0_bias, wi_1_bias], axis=-1) if wi_0_bias is not None else None
    )

    fc1_quantizer_set, fc2_quantizer_set = quantizer_sets
    if recv_scale_inv_local is None:
        casted_sorted_x = tex.grouped_quantize(
            sorted_x,
            fc1_quantizer_set.x,
            group_sizes,
            flatten_axis=-1,
        )
    else:
        casted_sorted_x = tex.grouped_requantize(
            sorted_x,
            recv_scale_inv_local.reshape(sorted_x.shape[0], -1),
            group_sizes,
            fc1_quantizer_set.x,
            compute_dtype,
        )
    casted_wi = _prepare_fc1_weight(
        wi,
        fc1_quantizer_set.kernel,
        fused=use_cudnn_jax_fusion,
        native_layout=cudnn_native_weight_layout,
        quant_before_fsdp_ag=quant_before_fsdp_ag,
        fsdp_axis=fsdp_axis,
        fsdp_size=fsdp_size,
        sharded_axis=wi_fsdp_axis,
    )
    casted_intermediate = None
    if use_cudnn_jax_fusion:
        casted_sorted_x_lhs = casted_sorted_x.get_tensor(usage=TensorUsage.LHS)
        casted_wi_rhs = casted_wi.get_tensor(
            usage=TensorUsage.LHS if cudnn_native_weight_layout else TensorUsage.RHS
        )
        # Quantized gathering may have expanded the gated dimension since packing.
        combined = casted_wi_rhs.data.size // (num_local_experts * hidden)
        padded_offsets = jnp.cumsum(group_sizes, dtype=jnp.int32)
        prob = (
            recv_w_flat[:, None, None]
            if apply_topk_weights_early
            else jnp.ones((sorted_x.shape[0], 1, 1), dtype=jnp.float32)
        )
        (
            combined_out_3d,
            intermediate_row,
            intermediate_col,
            intermediate_scale_row,
            intermediate_scale_col,
        ) = tex.grouped_gemm_glu(
            casted_sorted_x_lhs.data.reshape(sorted_x.shape[0], hidden, 1),
            (
                casted_wi_rhs.data.reshape(num_local_experts, combined, hidden)
                if cudnn_native_weight_layout
                else casted_wi_rhs.data.reshape(num_local_experts, hidden, combined).transpose(
                    0, 2, 1
                )
            ),
            casted_sorted_x_lhs.scale_inv,
            casted_wi_rhs.scale_inv,
            padded_offsets,
            prob,
            compute_dtype=compute_dtype,
            output_dtype=fc2_quantizer_set.x.q_dtype,
            **_fused_glu_activation_kwargs(activation_type, act_params),
        )
        combined_out = combined_out_3d.reshape(sorted_x.shape[0], combined)
        if wi_0_checkpoint_name is not None:
            combined_out = checkpoint_name(combined_out, wi_0_checkpoint_name)
        if wi_1_checkpoint_name is not None:
            combined_out = checkpoint_name(combined_out, wi_1_checkpoint_name)
        # The fused backward consumes interleaved C directly. Keep both residual
        # slots as aliases instead of materializing an otherwise-unused unpack.
        gate_proj_out = up_proj_out = combined_out

        intermediate_shape = (sorted_x.shape[0], combined // 2)
        scaling_mode = fc2_quantizer_set.x.scaling_mode
        row_scale_size = scaling_mode.get_grouped_scale_shape(
            intermediate_shape,
            num_local_experts,
            False,
            is_padded=True,
            flatten_axis=1,
        )[0]
        col_scale_size = scaling_mode.get_grouped_scale_shape(
            intermediate_shape,
            num_local_experts,
            True,
            is_padded=True,
            flatten_axis=1,
        )[0]
        intermediate_scale_row = jnp.pad(
            intermediate_scale_row,
            (0, row_scale_size - intermediate_scale_row.size),
        )
        intermediate_scale_col = jnp.pad(
            intermediate_scale_col,
            (0, col_scale_size - intermediate_scale_col.size),
        )
        for checkpoint_label in (wi_0_checkpoint_name, wi_1_checkpoint_name):
            if checkpoint_label is not None:
                intermediate_row = checkpoint_name(intermediate_row, checkpoint_label)
                intermediate_col = checkpoint_name(intermediate_col, checkpoint_label)
                intermediate_scale_row = checkpoint_name(intermediate_scale_row, checkpoint_label)
                intermediate_scale_col = checkpoint_name(intermediate_scale_col, checkpoint_label)
        casted_intermediate = ScaledTensorFactory.create(
            data=intermediate_row.reshape(-1),
            scale_inv=intermediate_scale_row,
            colwise_data=intermediate_col.reshape(-1),
            colwise_scale_inv=intermediate_scale_col,
            scaling_mode=scaling_mode,
            dq_dtype=compute_dtype,
            data_layout=fc2_quantizer_set.x.data_layout,
            q_layout=fc2_quantizer_set.x.q_layout,
            flatten_axis=1,
            first_dims=group_sizes,
            original_shape=intermediate_shape,
            pre_swizzled=True,
        )
    else:
        combined_out = tex.grouped_gemm(
            casted_sorted_x.get_tensor(usage=TensorUsage.LHS),
            casted_wi.get_tensor(usage=TensorUsage.RHS),
            contracting_dims=((1,), (1,)),
            bias=wi_combined_bias,
        )
        # pylint: disable-next=unbalanced-tuple-unpacking
        gate_proj_out, up_proj_out = jnp.split(combined_out, 2, axis=-1)
    if not use_cudnn_jax_fusion:
        if wi_0_checkpoint_name is not None:
            gate_proj_out = checkpoint_name(gate_proj_out, wi_0_checkpoint_name)
        if wi_1_checkpoint_name is not None:
            up_proj_out = checkpoint_name(up_proj_out, wi_1_checkpoint_name)

    # Activation inputs (gate_proj_out, up_proj_out) stay in the wi GEMM
    # output dtype; the activation output (`intermediate`) stays in the
    # dtype the wo GEMM / wo's quantized input consumes. For bf16 compute
    # that's all bf16; for FP8/FP4 the downstream grouped_quantize is what
    # transitions to the target precision.
    if not use_cudnn_jax_fusion:
        act_fn = _convert_to_activation_function(activation_type)
        intermediate = act_fn(gate_proj_out) * up_proj_out
    if apply_topk_weights_early and not use_cudnn_jax_fusion:
        # Fold the per-token combine weights into the FFN intermediate;
        # the downstream wo GEMM is linear so this is equivalent to the
        # late-weighting path. Grouped GEMM skips overallocation tail padding automatically.
        # Padding between groups is padded with zeros by NCCL EP.
        intermediate = intermediate * recv_w_flat[:, None].astype(intermediate.dtype)

    if not use_cudnn_jax_fusion:
        casted_intermediate = tex.grouped_quantize(
            intermediate,
            fc2_quantizer_set.x,
            group_sizes,
            flatten_axis=-1,
        )
    casted_wo = tex.grouped_quantize(wo, fc2_quantizer_set.kernel, flatten_axis=-1)
    if quant_before_fsdp_ag and wo_fsdp_axis is not None:
        casted_wo = _gather_quantized_weight(casted_wo, fsdp_axis, fsdp_size, wo_fsdp_axis)
    expert_outputs = tex.grouped_gemm(
        casted_intermediate.get_tensor(usage=TensorUsage.LHS),
        casted_wo.get_tensor(usage=TensorUsage.RHS),
        contracting_dims=((1,), (1,)),
        bias=wo_bias,
    )
    if wo_checkpoint_name is not None:
        expert_outputs = checkpoint_name(expert_outputs, wo_checkpoint_name)
    expert_outputs_3d = expert_outputs.reshape(1, expert_outputs.shape[0], expert_outputs.shape[1])
    group_sizes_2d = group_sizes.reshape(1, num_local_experts)
    ffn_activation_residual = combined_out if use_cudnn_jax_fusion else gate_proj_out
    residuals = (
        casted_sorted_x.get_tensor(usage=TensorUsage.LHS_TRANS).checkpoint(fc1_quantizer_set.x),
        casted_wi.get_tensor(
            usage=(
                TensorUsage.RHS
                if use_cudnn_jax_fusion and cudnn_native_weight_layout
                else TensorUsage.RHS_TRANS
            )
        ).checkpoint(fc1_quantizer_set.kernel),
        ffn_activation_residual,
        up_proj_out,
        casted_intermediate.get_tensor(usage=TensorUsage.LHS_TRANS).checkpoint(fc2_quantizer_set.x),
        casted_wo.get_tensor(usage=TensorUsage.RHS_TRANS).checkpoint(fc2_quantizer_set.kernel),
        group_sizes_2d,
    )
    return expert_outputs_3d, residuals


def _ffn_bwd_per_shard(
    d_expert_outputs_local: jnp.ndarray,
    casted_sorted_x_lhs_trans,
    casted_wi_rhs_trans,
    gate_proj_out: jnp.ndarray,
    up_proj_out: jnp.ndarray,
    casted_intermediate_lhs_trans,
    casted_wo_rhs_trans,
    local_group_sizes: jnp.ndarray,
    recv_topk_weights_local: jnp.ndarray,
    quantizer_sets: Tuple[QuantizerSet, QuantizerSet],
    *,
    activation_type: str,
    apply_topk_weights_early: bool,
    has_bias: bool,
    use_cudnn_jax_fusion: bool,
    cudnn_native_weight_layout: bool,
    act_params: ActivationParams = ActivationParams(),
):
    """Backward mirror of :func:`_ffn_fwd_per_shard`."""
    group_sizes = local_group_sizes.reshape(-1).astype(jnp.int32)
    d_eo_2d = d_expert_outputs_local.reshape(-1, d_expert_outputs_local.shape[-1])
    recv_w_flat = recv_topk_weights_local.reshape(-1)
    fc1_quantizer_set, fc2_quantizer_set = quantizer_sets

    # wo bwd
    casted_d_eo = tex.grouped_quantize(
        d_eo_2d,
        fc2_quantizer_set.dgrad,
        group_sizes,
        flatten_axis=-1,
    )
    _casted_d_eo_lhs = casted_d_eo.get_tensor(usage=TensorUsage.LHS)
    _casted_d_eo_rhs = casted_d_eo.get_tensor(usage=TensorUsage.RHS)
    d_wo = tex.grouped_gemm(
        casted_intermediate_lhs_trans,
        _casted_d_eo_rhs,
        contracting_dims=((0,), (0,)),
    )
    d_wo_bias = tex.grouped_dbias(d_eo_2d, group_sizes) if has_bias else None

    if use_cudnn_jax_fusion:
        # The forward residual uses this slot for cuDNN's interleaved pre-activation C.
        combined_out = gate_proj_out
        rows, combined = combined_out.shape
        intermediate = combined // 2
        hidden = d_eo_2d.shape[-1]
        num_local_experts = group_sizes.size
        padded_offsets = jnp.cumsum(group_sizes, dtype=jnp.int32)
        prob = recv_w_flat if apply_topk_weights_early else jnp.ones((rows,), dtype=jnp.float32)
        (
            d_combined_row,
            d_combined_col,
            dprob,
            d_combined_scale_row,
            d_combined_scale_col,
        ) = tex.grouped_gemm_dglu(
            _casted_d_eo_lhs.data.reshape(rows, hidden),
            casted_wo_rhs_trans.data.reshape(num_local_experts, intermediate, hidden),
            combined_out,
            _casted_d_eo_lhs.scale_inv,
            casted_wo_rhs_trans.scale_inv,
            padded_offsets,
            prob,
            output_dtype=fc1_quantizer_set.dgrad.q_dtype,
            **_fused_glu_activation_kwargs(activation_type, act_params, backward=True),
        )
        d_recv_w_from_intermediate = (
            dprob.astype(recv_w_flat.dtype)
            if apply_topk_weights_early
            else jnp.zeros_like(recv_w_flat)
        )

        combined_shape = (rows, combined)
        scaling_mode = fc1_quantizer_set.dgrad.scaling_mode
        row_scale_size = scaling_mode.get_grouped_scale_shape(
            combined_shape,
            num_local_experts,
            False,
            is_padded=True,
            flatten_axis=1,
        )[0]
        col_scale_size = scaling_mode.get_grouped_scale_shape(
            combined_shape,
            num_local_experts,
            True,
            is_padded=True,
            flatten_axis=1,
        )[0]
        d_combined_scale_row = jnp.pad(
            d_combined_scale_row,
            (0, row_scale_size - d_combined_scale_row.size),
        )
        d_combined_scale_col = jnp.pad(
            d_combined_scale_col,
            (0, col_scale_size - d_combined_scale_col.size),
        )
        casted_d_combined = ScaledTensorFactory.create(
            data=d_combined_row.reshape(-1),
            scale_inv=d_combined_scale_row,
            colwise_data=d_combined_col.reshape(-1),
            colwise_scale_inv=d_combined_scale_col,
            scaling_mode=scaling_mode,
            dq_dtype=d_eo_2d.dtype,
            data_layout=fc1_quantizer_set.dgrad.data_layout,
            q_layout=fc1_quantizer_set.dgrad.q_layout,
            flatten_axis=1,
            first_dims=group_sizes,
            original_shape=combined_shape,
            pre_swizzled=True,
        )
        d_combined_for_bias = None
    else:
        d_intermediate = tex.grouped_gemm(
            _casted_d_eo_lhs,
            casted_wo_rhs_trans,
            contracting_dims=((1,), (2,)),
        )
        act_fn = _convert_to_activation_function(activation_type)
        if apply_topk_weights_early:
            # intermediate' = intermediate * w.
            # Masking is not required as grouped GEMMs consume only group-size rows.
            w_b = recv_w_flat[:, None].astype(d_intermediate.dtype)
            intermediate_unweighted = act_fn(gate_proj_out) * up_proj_out
            d_recv_w_from_intermediate = jnp.sum(
                d_intermediate * intermediate_unweighted,
                axis=-1,
            ).astype(recv_w_flat.dtype)
            d_intermediate = d_intermediate * w_b
        else:
            d_recv_w_from_intermediate = jnp.zeros_like(recv_w_flat)

        # Activation bwd stays in the GEMM dtype, matching the forward path.
        act_gp, dact_pullback = jax.vjp(act_fn, gate_proj_out)
        d_up_proj_out = d_intermediate * act_gp
        (d_gate_proj_out,) = dact_pullback(d_intermediate * up_proj_out)
        d_combined_for_bias = jnp.concatenate([d_gate_proj_out, d_up_proj_out], axis=-1)
        casted_d_combined = tex.grouped_quantize(
            d_combined_for_bias,
            fc1_quantizer_set.dgrad,
            group_sizes,
            flatten_axis=-1,
        )
    d_sorted_x = tex.grouped_gemm(
        casted_d_combined.get_tensor(usage=TensorUsage.LHS),
        casted_wi_rhs_trans,
        contracting_dims=(
            (1,),
            (1 if use_cudnn_jax_fusion and cudnn_native_weight_layout else 2,),
        ),
    )
    if use_cudnn_jax_fusion and cudnn_native_weight_layout:
        # dY^T @ X directly produces [E,2N,K], matching the persistent native
        # parameter, without a post-GEMM transpose or de-interleave/repack.
        d_wi_combined = tex.grouped_gemm(
            casted_d_combined.get_tensor(usage=TensorUsage.LHS_TRANS),
            casted_sorted_x_lhs_trans,
            contracting_dims=((0,), (0,)),
        )
    else:
        d_wi_combined = tex.grouped_gemm(
            casted_sorted_x_lhs_trans,
            casted_d_combined.get_tensor(usage=TensorUsage.RHS),
            contracting_dims=((0,), (0,)),
        )
    if use_cudnn_jax_fusion and not cudnn_native_weight_layout:
        d_wi_gate, d_wi_up = tex.unpack_gated_activation_pair(d_wi_combined)
        d_wi_combined = jnp.concatenate([d_wi_gate, d_wi_up], axis=-1)
    elif not use_cudnn_jax_fusion and cudnn_native_weight_layout:
        # pylint: disable-next=unbalanced-tuple-unpacking
        d_wi_gate, d_wi_up = jnp.split(d_wi_combined, 2, axis=-1)
        d_wi_combined = tex.pack_gated_activation_pair(d_wi_gate, d_wi_up).transpose(0, 2, 1)
    if has_bias:
        d_wi_combined_bias = tex.grouped_dbias(d_combined_for_bias, group_sizes)
        # pylint: disable-next=unbalanced-tuple-unpacking
        d_wi_0_bias, d_wi_1_bias = jnp.split(d_wi_combined_bias, 2, axis=-1)
    else:
        d_wi_0_bias = None
        d_wi_1_bias = None

    d_sorted_x_3d = d_sorted_x.reshape(1, d_sorted_x.shape[0], d_sorted_x.shape[1])
    d_recv_w_3d = d_recv_w_from_intermediate.reshape(1, -1)
    return (
        d_sorted_x_3d,
        d_recv_w_3d,
        d_wi_combined,
        d_wo,
        d_wi_0_bias,
        d_wi_1_bias,
        d_wo_bias,
    )


# =============================================================================
# Full fwd / bwd rules (custom_vjp halves)
# =============================================================================


def _aux_loss_scale(num_experts, topk, num_tokens, aux_loss_coeff):
    """Coefficient of ``sum_e P_e * N_e`` in ``fused_moe_aux_loss``."""
    return num_experts * aux_loss_coeff / (topk * num_tokens * num_tokens)


def _moe_fwd_rule(
    x,
    router_info,
    wi,
    wo,
    wi_0_bias,
    wi_1_bias,
    wo_bias,
    quantizer_sets,
    dispatch_quantizer,
    num_experts,
    activation_type,
    mesh_resource,
    input_axes,
    wi_kernel_axes,
    wo_kernel_axes,
    dtype,
    apply_topk_weights_early,
    recv_capacity_per_rank,
    collect_expert_counts,
    use_cudnn_jax_fusion,
    wi_0_checkpoint_name,
    wi_1_checkpoint_name,
    wo_checkpoint_name,
    dispatch_checkpoint_name,
    quant_before_fsdp_ag,
    use_cudnn_fusion: bool = True,
    cudnn_native_weight_layout: Optional[bool] = None,
    act_params: ActivationParams = ActivationParams(),
    use_ep_overlap: bool = False,
):
    """Forward: [gate -> route ->] ep_dispatch -> FFN -> ep_combine.

    Returns ``(output, aux_loss, total_recv_tokens, expert_counts)``.
    ``aux_loss`` is a zero scalar unless the router computes it and ``aux_loss_coeff`` > 0.
    """
    with global_shard_guard(mesh_resource):
        ep_axis, data_parallelism_axes = _moe_mesh_axes(mesh_resource)
        from jax.experimental.shard_map import shard_map

        router = router_info if isinstance(router_info, RouterComputationInfo) else None
        compute_aux_loss = router is not None and router.aux_loss_coeff > 0.0

        x = with_sharding_constraint_by_logical_axes(x, input_axes)

        mesh = _get_mesh()
        if mesh is None or mesh.empty:
            raise ValueError("moe(...) requires an active jax.sharding.Mesh.")
        if ep_axis is None:
            raise ValueError("moe(...) requires ep_axis to be set (TE EP backend).")
        num_ep = math.prod(mesh.shape[a] for a in tex.ep._normalize_ep_axes(ep_axis))
        if num_experts % num_ep != 0:
            raise ValueError(f"num_experts={num_experts} must be divisible by EP size={num_ep}")
        num_local_experts = num_experts // num_ep

        dp_size = 1
        for ax in data_parallelism_axes:
            dp_size *= mesh.shape[ax]
        num_procs = num_ep * dp_size
        _validate_moe_quantizer_sets(
            quantizer_sets,
            num_token_groups=dp_size * num_experts,
            num_expert_groups=num_experts,
        )
        B, S, H = x.shape
        K = _num_experts_per_tok(router_info)
        if dispatch_quantizer is not None:
            _validate_dispatch_quantizer(dispatch_quantizer, quantizer_sets[0].x, H)
        cudnn_native_weight_layout = _resolve_cudnn_native_weight_layout(
            wi, H, cudnn_native_weight_layout
        )
        kernel_spec = P(ep_axis, None, None)
        wi_input_spec = wo_input_spec = kernel_spec
        wi_fsdp_axis = wo_fsdp_axis = None
        if quant_before_fsdp_ag:
            # Logical axes describe parameter storage even under Auto mode,
            # where tracer types do not expose the physical input sharding.
            if nn.get_logical_axis_rules():
                wi_input_spec = nn.logical_to_mesh_axes(wi_kernel_axes)
                wo_input_spec = nn.logical_to_mesh_axes(wo_kernel_axes)
            else:
                # Preserve the existing no-Flax-rules convention.
                wi_input_spec = (
                    P(ep_axis, None, mesh_resource.fsdp_resource)
                    if cudnn_native_weight_layout
                    else P(ep_axis, mesh_resource.fsdp_resource, None)
                )
                wo_input_spec = P(ep_axis, None, mesh_resource.fsdp_resource)
            wi_fsdp_axis = _weight_fsdp_axis(wi_input_spec, mesh_resource.fsdp_resource)
            wo_fsdp_axis = _weight_fsdp_axis(wo_input_spec, mesh_resource.fsdp_resource)
            if mesh_resource.fsdp_resource not in data_parallelism_axes:
                raise ValueError(
                    "Quantized weight all-gather requires its FSDP axis among the outer batch axes."
                )
            if any(quantizer_set.kernel is None for quantizer_set in quantizer_sets):
                raise ValueError("Quantized weight all-gather requires MXFP8 kernel quantizers.")
            if any(
                axis is not None
                and axis != 0
                and weight.shape[axis] % (mesh.shape[mesh_resource.fsdp_resource] * 32)
                for weight, axis in ((wi, wi_fsdp_axis), (wo, wo_fsdp_axis))
            ):
                raise ValueError("FSDP weight shards must be divisible by the MXFP8 block size 32.")

        if B % num_procs != 0:
            raise ValueError(f"batch={B} not divisible by ep*dp={num_procs}")

        # Per-rank send capacity: B/num_procs rows x S tokens per rank.
        max_tokens_per_rank = (B // num_procs) * S
        # Keep capacity and alignment consistent with an EP bootstrap sized
        # for requested fusion, even when API/hardware checks choose unfused.
        dispatch_alignment = _CUDNN_JAX_ALIGN_SIZE if use_cudnn_fusion else _ALIGN_SIZE
        worst_case_recv_pr = get_moe_recv_capacity_per_rank(
            num_experts=num_experts,
            num_experts_per_tok=K,
            max_tokens_per_rank=max_tokens_per_rank,
            ep_size=num_ep,
            alignment=dispatch_alignment,
        )
        if recv_capacity_per_rank is None:
            recv_pr = worst_case_recv_pr
        else:
            recv_pr = int(recv_capacity_per_rank)
            if recv_pr <= 0 or recv_pr % dispatch_alignment != 0:
                raise ValueError(
                    "recv_capacity_per_rank must be a positive multiple of "
                    f"{dispatch_alignment}, got"
                    f" {recv_pr}"
                )

        _te_ep_assert_compatible_bootstrap(
            num_experts=num_experts,
            max_tokens_per_rank=max_tokens_per_rank,
            recv_capacity_per_rank=recv_pr,
            hidden_dim=H,
            ep_size=num_ep,
            token_dtype=x.dtype,
        )

        if not data_parallelism_axes:
            batch_pspec_axis: Any = ep_axis
        else:
            # ep must be innermost: ep_bootstrap forms NCCL EP comms from
            # consecutive global ranks (dp_color = rank // ep_size), so the
            # comm only stays within one model replica under (outer_dp, ep).
            batch_pspec_axis = (*data_parallelism_axes, *tex.ep._normalize_ep_axes(ep_axis))
        ep3_spec = P(batch_pspec_axis, None, None)
        ep2_spec = P(batch_pspec_axis, None)
        x = jax.lax.with_sharding_constraint(x, NamedSharding(mesh, ep3_spec))

        # ------------------------ Routing ------------------------

        if router is None:
            # ---------------- Caller-supplied routing ----------------
            routing_indices = jax.lax.with_sharding_constraint(
                router_info.routing_indices, NamedSharding(mesh, ep3_spec)
            )
            external_weights = jax.lax.with_sharding_constraint(
                router_info.routing_weights, NamedSharding(mesh, ep3_spec)
            )
            selected_experts = routing_indices.reshape(-1, K).astype(jnp.int32)
            routing_weights = external_weights.reshape(-1, K).astype(dtype)
            logits_2d = routing_map = saved_scores = None
        else:
            # ---------------- Gate (global view) ----------------
            # tex.fused_topk_with_score_function is only validated against its
            # pytorch reference at fp32 (see tests/pytorch/test_fused_router.py:
            # parametrize gates dtype on torch.float32 only; the tolerance helper
            # raises NotImplementedError for any other dtype). Keeping logits in
            # the activation dtype (e.g. bf16) lets sigmoid / softmax / topk
            # accumulate at low precision and silently produce NaNs on tokens
            # whose normalised weights underflow. Accumulate and output logits
            # in fp32 here to stay in the validated regime and avoid bf16
            # truncation / split-K partial-sum drift on near-tied experts.
            gate_kernel_cast = router.gate_kernel.astype(x.dtype)
            gate_logits = jnp.einsum(
                "bsh,he->bse",
                x,
                gate_kernel_cast,
                preferred_element_type=jnp.float32,
            )
            logits_2d = gate_logits.reshape(-1, num_experts)

            # ---------------- Routing (global view) ----------------
            # The fused top-k primitive takes an empty shape-(0,) tensor as "no bias".
            if router.expert_bias is None:
                eb_arg = jnp.zeros((0,), dtype=jnp.float32)
            else:
                eb_arg = router.expert_bias.astype(jnp.float32)
            topk_kwargs = {
                "topk": K,
                "use_pre_softmax": router.use_pre_softmax,
                "num_groups": -1 if router.num_groups is None else router.num_groups,
                "group_topk": -1 if router.group_topk is None else router.group_topk,
                "scaling_factor": router.scaling_factor,
                "score_function": router.score_function,
                "expert_bias": eb_arg,
                "compute_aux_scores": False,
            }
            sparse_probs, routing_map, saved_scores = tex.fused_topk_with_score_function_fwd(
                logits_2d, **topk_kwargs
            )
            sparse_probs = sparse_probs.astype(dtype)
            # argsort on a bool tensor places True last (False=0 < True=1), so the
            # last K indices are the selected expert IDs.
            selected_experts = jnp.argsort(routing_map, axis=-1)[..., -K:]
            routing_weights = jnp.take_along_axis(sparse_probs, selected_experts, axis=-1)

        if collect_expert_counts:
            if router is None:
                expert_counts = jnp.sum(
                    jax.nn.one_hot(selected_experts, num_experts, dtype=jnp.int32),
                    axis=(0, 1),
                )
            else:
                expert_counts = jnp.sum(routing_map.astype(jnp.int32), axis=0)
            # The token dimension is sharded over the compound data/EP axis.
            # Replicating the reduced result emits the required all-reduce.
            expert_counts = jax.lax.with_sharding_constraint(
                expert_counts, NamedSharding(mesh, P())
            )
        else:
            # Keep the custom-VJP output structure stable without paying for an
            # otherwise-unused per-layer all-reduce.
            expert_counts = jnp.zeros((num_experts,), dtype=jnp.int32)

        # ---------------- Aux loss (token-sharded) ----------------
        # aux_loss = coeff * E / (K * T^2) * sum_e P_e * N_e, where P_e (summed
        # aux probs) and N_e (tokens routed to e) are both sums over tokens, so
        # only these [E] partial sums are all-reduced across (*dp, ep). The topk
        # kernels are row-wise, so the token-sharded routing_map equals the one a
        # replicated recompute would produce. ``fused_moe_aux_loss_fwd`` is not
        # used because its partition rule runs the kernel on the local shard only.
        if compute_aux_loss:
            aux_logits_2d = jax.lax.with_sharding_constraint(
                logits_2d, NamedSharding(mesh, ep2_spec)
            )
            aux_tokens_per_expert = jnp.sum(routing_map.astype(jnp.int32), axis=0)
            # compute_aux_scores=True takes a separate kernel path: clean
            # per-expert softmax, no grouping / bias / scaling.
            aux_probs, _aux_rm, aux_saved_scores = tex.fused_topk_with_score_function_fwd(
                aux_logits_2d,
                topk=K,
                use_pre_softmax=False,
                num_groups=-1,
                group_topk=-1,
                scaling_factor=1.0,
                score_function=router.score_function,
                expert_bias=jnp.zeros((0,), dtype=jnp.float32),
                compute_aux_scores=True,
            )
            aux_probs_per_expert = jnp.sum(aux_probs.astype(jnp.float32), axis=0)
            aux_loss = _aux_loss_scale(
                num_experts, K, logits_2d.shape[0], router.aux_loss_coeff
            ) * jnp.sum(aux_probs_per_expert * aux_tokens_per_expert.astype(jnp.float32))
            aux_loss = aux_loss.astype(dtype)
        else:
            aux_loss = jnp.zeros((), dtype=dtype)
            aux_tokens_per_expert = None
            aux_saved_scores = None

        # ---------------- Routing -> (topk_idx, topk_w) at 3D ----------------
        topk_idx_3d = selected_experts.reshape(B, S, K).astype(jnp.int32)
        topk_w_3d = routing_weights.reshape(B, S, K).astype(jnp.float32)
        # tex.ep_prepare/dispatch's partition only folds ep_axis into a replicated
        # leading dim, not the outer dp/fsdp axes, so a replicated topk_idx makes
        # each rank see B/ep rows (not B/num_procs) and overrun the bootstrap-sized
        # send buffer. Pin both routing tensors to the (outer, ep) leading sharding
        # so per-rank token counts match max_tokens_per_rank.
        topk_idx_3d = jax.lax.with_sharding_constraint(topk_idx_3d, NamedSharding(mesh, ep3_spec))
        topk_w_3d = jax.lax.with_sharding_constraint(topk_w_3d, NamedSharding(mesh, ep3_spec))

        if use_ep_overlap:
            cfg = tex.EpLayerConfig(
                top_k=K,
                dispatch_output_per_expert_alignment=dispatch_alignment,
                topk_idx_dtype=int(jax_dtype_to_te_dtype(topk_idx_3d.dtype)),
            )
            output, total_recv_tokens, recv_topk_weights, handle_mem, overlap_res = _ep_overlap_fwd(
                x,
                topk_idx_3d,
                topk_w_3d,
                wi,
                wo,
                mesh=mesh,
                batch_axes=batch_pspec_axis,
                ep_axis=ep_axis,
                cfg=cfg,
                recv_pr=recv_pr,
                native_layout=cudnn_native_weight_layout,
                fc2_native_layout=use_ep_overlap == _EP_OVERLAP_FC2_NATIVE,
                mxfp8=_ep_overlap_recipe(quantizer_sets, dispatch_quantizer)[0],
                quantizer_sets=quantizer_sets,
                quant_gather_axis=(
                    _ep_overlap_quant_gather_axis(mesh_resource, wi_kernel_axes, wo_kernel_axes)
                    if quant_before_fsdp_ag
                    else None
                ),
                dispatch_checkpoint_name=dispatch_checkpoint_name,
                fc1_checkpoint_names=(wi_0_checkpoint_name, wi_1_checkpoint_name),
            )
            output = with_sharding_constraint_by_logical_axes(output, input_axes)
            ctx = _Ctx(
                x=x,
                router=router,
                logits_2d=logits_2d,
                saved_scores=saved_scores,
                routing_map=routing_map,
                selected_experts=selected_experts,
                cfg=cfg,
                handle_mem=handle_mem,
                recv_topk_weights=recv_topk_weights,
                casted_sorted_x_lhs_trans=None,
                casted_wi_rhs_trans=None,
                gate_proj_out=None,
                up_proj_out=None,
                casted_intermediate_lhs_trans=None,
                casted_wo_rhs_trans=None,
                expert_outputs=None,
                local_group_sizes=None,
                quantizer_sets=quantizer_sets,
                aux_tokens_per_expert=aux_tokens_per_expert,
                aux_saved_scores=aux_saved_scores,
                routing_weights_dtype=(
                    None if router is not None else router_info.routing_weights.dtype
                ),
                overlap=overlap_res,
            )
            static = {
                "has_bias": False,
                "x_shape": x.shape,
                "recv_pr": recv_pr,
                "cudnn_native_weight_layout": cudnn_native_weight_layout,
                "fc2_native_layout": use_ep_overlap == _EP_OVERLAP_FC2_NATIVE,
                "mxfp8": _ep_overlap_recipe(quantizer_sets, dispatch_quantizer)[0],
            }
            return (output, aux_loss, total_recv_tokens, expert_counts), (ctx, static)

        # ---------------- TE EP dispatch (global view) ----------------
        cfg = tex.EpLayerConfig(
            top_k=K,
            dispatch_output_per_expert_alignment=dispatch_alignment,
            topk_idx_dtype=int(jax_dtype_to_te_dtype(topk_idx_3d.dtype)),
        )
        dispatch_x = x
        if dispatch_quantizer is not None:
            dispatch_x = tex.quantize(
                x,
                QuantizerFactory.create(
                    scaling_mode=dispatch_quantizer.scaling_mode,
                    q_dtype=dispatch_quantizer.q_dtype,
                    q_layout=QuantizeLayout.ROWWISE,
                ),
            )
        (
            recv_tokens,
            recv_topk_weights,
            token_counts,
            total_recv_tokens,
            handle_mem,
        ) = tex.ep_prepare_and_dispatch_fwd(cfg, topk_idx_3d, dispatch_x, topk_w_3d, recv_pr)
        recv_scale_inv = None
        if dispatch_quantizer is not None:
            recv_tokens, recv_scale_inv = recv_tokens.data, recv_tokens.scale_inv
        token_counts = jax.lax.with_sharding_constraint(token_counts, NamedSharding(mesh, ep2_spec))
        if dispatch_checkpoint_name is not None:
            recv_tokens = checkpoint_name(recv_tokens, dispatch_checkpoint_name)
            recv_topk_weights = checkpoint_name(recv_topk_weights, dispatch_checkpoint_name)
            if dispatch_quantizer is not None:
                recv_scale_inv = checkpoint_name(recv_scale_inv, dispatch_checkpoint_name)
        recv_tokens = jax.lax.with_sharding_constraint(recv_tokens, NamedSharding(mesh, ep3_spec))
        if dispatch_quantizer is not None:
            recv_scale_inv = jax.lax.with_sharding_constraint(
                recv_scale_inv, NamedSharding(mesh, ep3_spec)
            )
        recv_topk_weights = jax.lax.with_sharding_constraint(
            recv_topk_weights, NamedSharding(mesh, ep2_spec)
        )

        # ---------------- FFN (per-shard via shard_map) ----------------
        has_bias = wi_0_bias is not None
        bias_spec = P(ep_axis, None)
        ffn_in_specs = (ep3_spec, ep2_spec, ep2_spec, wi_input_spec, wo_input_spec)
        ffn_in_args = [recv_tokens, recv_topk_weights, token_counts, wi, wo]
        if dispatch_quantizer is not None:
            ffn_in_specs += (ep3_spec,)
            ffn_in_args.append(recv_scale_inv)
        if has_bias:
            ffn_in_specs += (bias_spec, bias_spec, bias_spec)
            ffn_in_args.extend([wi_0_bias, wi_1_bias, wo_bias])

        # Quantized grouped tensors store their data, scales, and group metadata
        # as physical buffers rather than in the source tensor's logical shape.
        # A PartitionSpec used as a pytree prefix applies the same ownership to
        # every array leaf of the grouped tensor: dispatched-token buffers belong
        # to the compound batch shard, while expert-weight buffers belong to EP.
        token_buffer_spec = P(batch_pspec_axis)
        token_matrix_spec = P(batch_pspec_axis, None)
        expert_buffer_spec = P(ep_axis)
        residuals_spec = (
            token_buffer_spec,
            expert_buffer_spec,
            token_matrix_spec,
            token_matrix_spec,
            token_buffer_spec,
            expert_buffer_spec,
            ep2_spec,
        )

        def _ffn_fwd_body(*args):
            r_tok, r_w, tc, local_wi, local_wo, *rest = args
            r_scale_inv = rest.pop(0) if dispatch_quantizer is not None else None
            w0b, w1b, wob = rest if has_bias else (None, None, None)
            return _ffn_fwd_per_shard(
                r_tok,
                r_w,
                tc,
                local_wi,
                local_wo,
                r_scale_inv,
                w0b,
                w1b,
                wob,
                quantizer_sets,
                compute_dtype=x.dtype,
                num_local_experts=num_local_experts,
                activation_type=activation_type,
                act_params=act_params,
                apply_topk_weights_early=apply_topk_weights_early,
                use_cudnn_jax_fusion=use_cudnn_jax_fusion,
                wi_0_checkpoint_name=wi_0_checkpoint_name,
                wi_1_checkpoint_name=wi_1_checkpoint_name,
                wo_checkpoint_name=wo_checkpoint_name,
                cudnn_native_weight_layout=cudnn_native_weight_layout,
                quant_before_fsdp_ag=quant_before_fsdp_ag,
                fsdp_axis=mesh_resource.fsdp_resource,
                fsdp_size=(
                    mesh.shape[mesh_resource.fsdp_resource]
                    if mesh_resource.fsdp_resource is not None
                    else 1
                ),
                wi_fsdp_axis=wi_fsdp_axis,
                wo_fsdp_axis=wo_fsdp_axis,
            )

        expert_outputs, ffn_residuals = shard_map(
            _ffn_fwd_body,
            mesh=mesh,
            in_specs=ffn_in_specs,
            out_specs=(ep3_spec, residuals_spec),
            check_rep=False,
        )(*ffn_in_args)
        expert_outputs = jax.lax.with_sharding_constraint(
            expert_outputs, NamedSharding(mesh, ep3_spec)
        )

        # ---------------- TE EP combine (global view) ----------------
        out_partition_spec = (batch_pspec_axis, None, None)
        if apply_topk_weights_early:
            # expert_outputs is already weighted upstream.
            output = tex.ep_combine_fwd(
                cfg,
                handle_mem,
                expert_outputs,
                num_local_tokens=(B, S),
                out_partition_spec=out_partition_spec,
            )
        else:
            # HT combine is unweighted; apply routing weights before calling it.
            # Padded recv slots are ignored by combine via handle_mem metadata.
            w = recv_topk_weights[..., None].astype(expert_outputs.dtype)
            weighted = expert_outputs * w
            output = tex.ep_combine_fwd(
                cfg,
                handle_mem,
                weighted,
                num_local_tokens=(B, S),
                out_partition_spec=out_partition_spec,
            )
        # output of MLP should be sharded the same way as the activation input
        output = with_sharding_constraint_by_logical_axes(output, input_axes)

        (
            casted_sorted_x_lhs_trans,
            casted_wi_rhs_trans,
            gate_proj_out,
            up_proj_out,
            casted_intermediate_lhs_trans,
            casted_wo_rhs_trans,
            local_group_sizes,
        ) = ffn_residuals

        ctx = _Ctx(
            x=x,
            router=router,
            logits_2d=logits_2d,
            saved_scores=saved_scores,
            routing_map=routing_map,
            selected_experts=selected_experts,
            cfg=cfg,
            handle_mem=handle_mem,
            recv_topk_weights=recv_topk_weights,
            casted_sorted_x_lhs_trans=casted_sorted_x_lhs_trans,
            casted_wi_rhs_trans=casted_wi_rhs_trans,
            gate_proj_out=gate_proj_out,
            up_proj_out=up_proj_out,
            casted_intermediate_lhs_trans=casted_intermediate_lhs_trans,
            casted_wo_rhs_trans=casted_wo_rhs_trans,
            expert_outputs=expert_outputs,
            local_group_sizes=local_group_sizes,
            quantizer_sets=quantizer_sets,
            aux_tokens_per_expert=aux_tokens_per_expert,
            aux_saved_scores=aux_saved_scores,
            routing_weights_dtype=(
                None if router is not None else router_info.routing_weights.dtype
            ),
        )
        static = {
            "has_bias": has_bias,
            "x_shape": x.shape,
            # The dispatched buffer size; EP=1 sizes it from the local token count.
            "recv_pr": recv_tokens.shape[-2],
            "cudnn_native_weight_layout": cudnn_native_weight_layout,
        }
        # The integer metadata outputs are non-differentiable (see moe()).
        return (output, aux_loss, total_recv_tokens, expert_counts), (ctx, static)


def _moe_bwd_rule(
    num_experts,
    activation_type,
    mesh_resource,
    input_axes,
    wi_kernel_axes,
    wo_kernel_axes,
    dtype,
    apply_topk_weights_early,
    recv_capacity_per_rank,
    collect_expert_counts,
    use_cudnn_jax_fusion,
    wi_0_checkpoint_name,
    wi_1_checkpoint_name,
    wo_checkpoint_name,
    dispatch_checkpoint_name,
    quant_before_fsdp_ag,
    use_cudnn_fusion,
    cudnn_native_weight_layout,
    act_params,
    use_ep_overlap,
    residuals,
    cotangents,
):
    """Backward mirror of :func:`_moe_fwd_rule`."""
    with global_shard_guard(mesh_resource):
        ep_axis, data_parallelism_axes = _moe_mesh_axes(mesh_resource)
        del (
            dtype,
            recv_capacity_per_rank,
            collect_expert_counts,
            wi_0_checkpoint_name,
            wi_1_checkpoint_name,
            wo_checkpoint_name,
            dispatch_checkpoint_name,
            quant_before_fsdp_ag,
            use_cudnn_fusion,
            cudnn_native_weight_layout,
            use_ep_overlap,
        )  # captured / unused in bwd
        from jax.experimental.shard_map import shard_map

        # The integer metadata outputs are non-differentiable; their cotangents are unused.
        d_output, d_aux_loss, _d_total_recv_tokens, _d_expert_counts = cotangents

        ctx, static = residuals
        router = ctx.router
        has_bias = static["has_bias"]
        x_shape = static["x_shape"]
        recv_pr = static["recv_pr"]

        mesh = _get_mesh()
        if mesh is None or mesh.empty:
            raise ValueError("moe(...) requires an active jax.sharding.Mesh.")
        B, S, _ = x_shape
        K = ctx.selected_experts.shape[-1]
        if not data_parallelism_axes:
            batch_pspec_axis: Any = ep_axis
        else:
            batch_pspec_axis = (*data_parallelism_axes, *tex.ep._normalize_ep_axes(ep_axis))
        ep3_spec = P(batch_pspec_axis, None, None)
        ep2_spec = P(batch_pspec_axis, None)
        out_partition_spec = (batch_pspec_axis, None, None)

        if ctx.overlap is not None:
            d_output = jax.lax.with_sharding_constraint(d_output, NamedSharding(mesh, ep3_spec))
            d_x_from_dispatch, d_topk_w, d_wi, d_wo = _ep_overlap_bwd(
                d_output.astype(ctx.x.dtype),
                ctx.handle_mem,
                ctx.recv_topk_weights,
                ctx.overlap,
                mesh=mesh,
                batch_axes=batch_pspec_axis,
                ep_axis=ep_axis,
                dp_axes=tuple(data_parallelism_axes),
                cfg=ctx.cfg,
                native_layout=static["cudnn_native_weight_layout"],
                fc2_native_layout=static["fc2_native_layout"],
                mxfp8=static["mxfp8"],
            )
            d_wi_0_bias = d_wi_1_bias = d_wo_bias = None
        else:
            # ---------------- Combine bwd (global view) ----------------
            d_output = jax.lax.with_sharding_constraint(d_output, NamedSharding(mesh, ep3_spec))
            grad_pre_combine = tex.ep_combine_bwd(ctx.cfg, ctx.handle_mem, d_output, recv_pr)
            grad_pre_combine = jax.lax.with_sharding_constraint(
                grad_pre_combine, NamedSharding(mesh, ep3_spec)
            )
            if apply_topk_weights_early:
                # combine_fwd consumed already-weighted expert_outputs; the recv_w
                # cotangent flows through the early-weighting step inside the FFN bwd.
                d_expert_outputs = grad_pre_combine
                d_recv_w_from_combine = jnp.zeros_like(ctx.recv_topk_weights)
            else:
                w = ctx.recv_topk_weights[..., None].astype(grad_pre_combine.dtype)
                d_expert_outputs = grad_pre_combine * w
                d_recv_w_from_combine = (grad_pre_combine * ctx.expert_outputs).sum(axis=-1)
                d_recv_w_from_combine = d_recv_w_from_combine.astype(ctx.recv_topk_weights.dtype)

            # ---------------- FFN bwd (per-shard via shard_map) ----------------
            kernel_spec = P(ep_axis, None, None)
            bias_spec = P(ep_axis, None)
            token_buffer_spec = P(batch_pspec_axis)
            token_matrix_spec = P(batch_pspec_axis, None)
            expert_buffer_spec = P(ep_axis)
            residuals_specs = (
                token_buffer_spec,
                expert_buffer_spec,
                token_matrix_spec,
                token_matrix_spec,
                token_buffer_spec,
                expert_buffer_spec,
                ep2_spec,
            )
            bwd_in_specs = (ep3_spec, *residuals_specs, ep2_spec)
            bwd_in_args = [
                d_expert_outputs,
                ctx.casted_sorted_x_lhs_trans,
                ctx.casted_wi_rhs_trans,
                ctx.gate_proj_out,
                ctx.up_proj_out,
                ctx.casted_intermediate_lhs_trans,
                ctx.casted_wo_rhs_trans,
                ctx.local_group_sizes,
                ctx.recv_topk_weights,
            ]

            def _ffn_bwd_body(*args):
                grads = _ffn_bwd_per_shard(
                    *args,
                    ctx.quantizer_sets,
                    activation_type=activation_type,
                    act_params=act_params,
                    apply_topk_weights_early=apply_topk_weights_early,
                    has_bias=has_bias,
                    use_cudnn_jax_fusion=use_cudnn_jax_fusion,
                    cudnn_native_weight_layout=static["cudnn_native_weight_layout"],
                )
                (
                    d_sorted_x_local,
                    d_recv_w_local,
                    d_wi_local,
                    d_wo_local,
                    d_wi_0_bias_local,
                    d_wi_1_bias_local,
                    d_wo_bias_local,
                ) = grads
                if data_parallelism_axes:
                    dp_axes = tuple(data_parallelism_axes)
                    d_wi_local = jax.lax.psum(d_wi_local, axis_name=dp_axes)
                    d_wo_local = jax.lax.psum(d_wo_local, axis_name=dp_axes)
                    if has_bias:
                        d_wi_0_bias_local = jax.lax.psum(d_wi_0_bias_local, axis_name=dp_axes)
                        d_wi_1_bias_local = jax.lax.psum(d_wi_1_bias_local, axis_name=dp_axes)
                        d_wo_bias_local = jax.lax.psum(d_wo_bias_local, axis_name=dp_axes)
                return (
                    d_sorted_x_local,
                    d_recv_w_local,
                    d_wi_local,
                    d_wo_local,
                    d_wi_0_bias_local,
                    d_wi_1_bias_local,
                    d_wo_bias_local,
                )

            if has_bias:
                bwd_out_specs = (
                    ep3_spec,
                    ep2_spec,
                    kernel_spec,
                    kernel_spec,
                    bias_spec,
                    bias_spec,
                    bias_spec,
                )
            else:
                bwd_out_specs = (
                    ep3_spec,
                    ep2_spec,
                    kernel_spec,
                    kernel_spec,
                    None,
                    None,
                    None,
                )

            (
                d_sorted_x,
                d_recv_w_from_intermediate,
                d_wi,
                d_wo,
                d_wi_0_bias,
                d_wi_1_bias,
                d_wo_bias,
            ) = shard_map(
                _ffn_bwd_body,
                mesh=mesh,
                in_specs=bwd_in_specs,
                out_specs=bwd_out_specs,
                check_rep=False,
            )(
                *bwd_in_args
            )

            d_recv_w_total = d_recv_w_from_combine + d_recv_w_from_intermediate

            # ---------------- Dispatch bwd (global view) ----------------
            d_sorted_x = jax.lax.with_sharding_constraint(d_sorted_x, NamedSharding(mesh, ep3_spec))
            d_recv_w_total = jax.lax.with_sharding_constraint(
                d_recv_w_total, NamedSharding(mesh, ep2_spec)
            )
            d_x_from_dispatch, d_topk_w = tex.ep_dispatch_bwd(
                ctx.cfg,
                ctx.handle_mem,
                d_sorted_x,
                d_recv_w_total,
                num_local_tokens=(B, S),
                out_partition_spec=out_partition_spec,
            )

        if router is None:
            # Caller-supplied routing: d_topk_w is the routing-weights cotangent, and
            # the integer routing indices get a zero (None) cotangent.
            d_router_info = RoutingMapInfo(
                routing_indices=None,
                routing_weights=d_topk_w.astype(ctx.routing_weights_dtype),
            )
            d_x = d_x_from_dispatch
        else:
            # ---------------- Routing bwd (global view) ----------------
            # The cotangent on routing_weights is a sparse scatter into sparse_probs
            # at the selected_experts indices.
            d_topk_w_flat = d_topk_w.reshape(-1, K)
            d_sparse_probs = jnp.zeros(ctx.routing_map.shape, dtype=d_topk_w_flat.dtype)
            d_sparse_probs = d_sparse_probs.at[
                jnp.arange(ctx.routing_map.shape[0])[:, None], ctx.selected_experts
            ].set(d_topk_w_flat)

            d_logits_2d = tex.fused_topk_with_score_function_bwd(
                ctx.routing_map,
                ctx.saved_scores,
                d_sparse_probs.astype(ctx.saved_scores.dtype),
                topk=K,
                use_pre_softmax=router.use_pre_softmax,
                scaling_factor=router.scaling_factor,
                score_function=router.score_function,
                compute_aux_scores=False,
            )
            # ---------------- Aux loss bwd (token-sharded) ----------------
            if router.aux_loss_coeff > 0.0:
                d_logits_2d = d_logits_2d + _moe_aux_loss_bwd(
                    ctx, d_aux_loss, K, num_experts, mesh, ep2_spec
                ).astype(d_logits_2d.dtype)

            # ---------------- Gate bwd (global view) ----------------
            d_gate_logits = d_logits_2d.reshape(B, S, num_experts)
            gate_kernel_cast = router.gate_kernel.astype(ctx.x.dtype)
            d_x_from_gate = jnp.einsum("bse,he->bsh", d_gate_logits, gate_kernel_cast)
            d_gate_kernel = jnp.einsum("bsh,bse->he", ctx.x, d_gate_logits).astype(
                router.gate_kernel.dtype
            )
            d_gate_kernel = with_sharding_constraint_by_logical_axes(
                d_gate_kernel, router.gate_kernel_axes
            )
            d_x = d_x_from_gate + d_x_from_dispatch
            # expert_bias has no learnable bwd path through fused_topk: the
            # primitive's bwd returns None for the bias slot, so its cotangent is zero.
            d_router_info = router.replace(
                gate_kernel=d_gate_kernel,
                expert_bias=(
                    None if router.expert_bias is None else jnp.zeros_like(router.expert_bias)
                ),
            )

        # Pin output grads to the declared logical axes so downstream
        # optimizers see consistent shardings.
        d_x = with_sharding_constraint_by_logical_axes(d_x, input_axes)
        d_wi = with_sharding_constraint_by_logical_axes(d_wi, wi_kernel_axes)
        d_wo = with_sharding_constraint_by_logical_axes(d_wo, wo_kernel_axes)
        if has_bias:
            wi_bias_axes = (wi_kernel_axes[0], *wi_kernel_axes[2:])
            wo_bias_axes = (wo_kernel_axes[0], *wo_kernel_axes[2:])
            d_wi_0_bias = with_sharding_constraint_by_logical_axes(d_wi_0_bias, wi_bias_axes)
            d_wi_1_bias = with_sharding_constraint_by_logical_axes(d_wi_1_bias, wi_bias_axes)
            d_wo_bias = with_sharding_constraint_by_logical_axes(d_wo_bias, wo_bias_axes)

        return (
            d_x,
            d_router_info,
            d_wi,
            d_wo,
            d_wi_0_bias if has_bias else None,
            d_wi_1_bias if has_bias else None,
            d_wo_bias if has_bias else None,
            ctx.quantizer_sets,
            None,
        )


def _moe_aux_loss_bwd(ctx, d_aux_loss, K, num_experts, mesh, ep2_spec):
    """Aux-loss contribution using token-sharded scores and per-expert counts."""
    aux_sharding = NamedSharding(mesh, ep2_spec)
    T_global = ctx.logits_2d.shape[0]
    d_aux_per_expert = (
        _aux_loss_scale(num_experts, K, T_global, ctx.router.aux_loss_coeff)
        * d_aux_loss.reshape(()).astype(jnp.float32)
        * ctx.aux_tokens_per_expert.astype(jnp.float32)
    )
    d_aux_probs = jax.lax.with_sharding_constraint(
        jnp.broadcast_to(d_aux_per_expert[None, :], ctx.aux_saved_scores.shape),
        aux_sharding,
    )
    # routing_map is ignored by the kernel when compute_aux_scores=True;
    # the token-sharded routing-side map is passed for its shape/dtype.
    return tex.fused_topk_with_score_function_bwd(
        jax.lax.with_sharding_constraint(ctx.routing_map, aux_sharding),
        ctx.aux_saved_scores,
        d_aux_probs.astype(ctx.aux_saved_scores.dtype),
        topk=K,
        use_pre_softmax=False,
        scaling_factor=1.0,
        score_function=ctx.router.score_function,
        compute_aux_scores=True,
    )


# =============================================================================
# EP/GEMM overlap (FusedMoE) path
# =============================================================================
#
# With ``enable_ep_overlap=True`` and an eligible layer, dispatch -> FC1 -> SwiGLU -> FC2 ->
# combine runs as two fused calls per pass (ep_gemm.h): NCCL EP dispatch overlapped with FC1 +
# SwiGLU, and FC2 overlapped with the combine; the backward mirrors them and computes both weight
# gradients beside the EP calls. Routing, aux loss and the gate stay exactly as in the unfused
# path. The routing weights are applied in FC1's epilogue (act = silu(gate) * up * prob) rather
# than to FC2's output, so outputs match the unfused path within BF16 rounding, not bitwise.

_EP_OVERLAP_SM_ARCHS = (100, 103, 107)
# Rows per expert slab the overlap GEMMs take (whole M tiles; see ep_gemm.h).
_EP_OVERLAP_ALIGNMENT = 256
# Static ``use_ep_overlap`` values of the custom VJP: off, on with wo [E, F, H], on with the
# FC2 weight stored as the overlap GEMM reads it, wo [E, H, F] (``fc2_native_weight_layout``).
_EP_OVERLAP_OFF, _EP_OVERLAP_ON, _EP_OVERLAP_FC2_NATIVE = 0, 1, 2


def _ep_overlap_errors(
    x,
    router_info,
    wi,
    wo,
    wi_0_bias,
    wi_1_bias,
    wo_bias,
    quantizer_sets,
    dispatch_quantizer,
    *,
    num_experts,
    activation_type,
    mesh_resource,
    quant_before_fsdp_ag,
    recv_capacity_per_rank,
    use_cudnn_fusion,
    wi_kernel_axes=(),
    wo_kernel_axes=(),
) -> list:
    """Unmet requirements of the EP/GEMM overlap path for this call (empty when it can run).
    With ``enable_ep_overlap=True``, moe() raises on any of them: there is no fallback."""
    from transformer_engine_jax import get_device_compute_capability

    errors = []
    try:
        capability = get_device_compute_capability(0)
        if capability not in _EP_OVERLAP_SM_ARCHS:
            errors.append(f"needs SM 10.0, 10.3 or 10.7, got SM{capability}")
    except RuntimeError as exc:
        errors.append(f"could not query GPU compute capability: {exc}")
    if x.dtype != jnp.bfloat16:
        errors.append(f"needs BF16 activations, got {x.dtype}")
    if wi.dtype != jnp.bfloat16:
        errors.append(f"needs BF16 weights, got {wi.dtype}")
    if wo.dtype != jnp.bfloat16:
        errors.append(f"needs BF16 weights, got wo {wo.dtype}")
    if any(b is not None for b in (wi_0_bias, wi_1_bias, wo_bias)):
        errors.append("FFN biases are not supported")
    if str(activation_type).lower() != "silu":
        errors.append(f"needs activation_type='silu' (SwiGLU), got {activation_type!r}")
    mxfp8, mxfp8_reasons = _ep_overlap_recipe(quantizer_sets, dispatch_quantizer)
    errors.extend(mxfp8_reasons)
    if quant_before_fsdp_ag:
        if not mxfp8:
            errors.append("quant_before_fsdp_ag needs the MXFP8 recipe")
        elif _ep_overlap_quant_gather_axis(mesh_resource, wi_kernel_axes, wo_kernel_axes) is None:
            errors.append(
                "quant_before_fsdp_ag needs the expert dimension of wi and wo sharded over (ep,"
                " fsdp) (e.g. logical rule exp -> (ep, fsdp)); hidden-dim FSDP is not supported"
            )
    hidden = x.shape[-1]
    if mxfp8 and hidden % 512:
        errors.append(f"MXFP8 needs hidden_dim a multiple of 512, got {hidden}")
    if hidden % 256:
        errors.append(f"hidden_dim must be a multiple of 256, got {hidden}")
    ffn = wo_ffn = None
    if wi.ndim == 3:
        ffn = (wi.shape[2] if wi.shape[1] == hidden else wi.shape[1]) // 2
    if mxfp8 and (ffn is None or ffn % 256):
        errors.append(f"MXFP8 needs ffn_hidden_size a multiple of 256, got {ffn}")
    if ffn is None or ffn % 64:
        errors.append(f"ffn_hidden_size must be a multiple of 64, got {ffn}")
    del wo_ffn
    alignment = _CUDNN_JAX_ALIGN_SIZE if use_cudnn_fusion else _ALIGN_SIZE
    if recv_capacity_per_rank is not None and int(recv_capacity_per_rank) % 256:
        errors.append(
            f"recv_capacity_per_rank must be a multiple of 256, got {recv_capacity_per_rank}"
        )
    if alignment != _EP_OVERLAP_ALIGNMENT:
        # The cuDNN FE grouped GEMMs have no tail-tile kernels yet: every expert slab must fill
        # whole 256-row M tiles (ep_gemm.h; PyTorch FusedMoE takes only 256 as well).
        errors.append(
            f"needs an EP alignment of {_EP_OVERLAP_ALIGNMENT} (the cuDNN FE grouped GEMMs have no"
            f" tail tiles yet), got {alignment}; use_cudnn_fusion=True selects it"
        )
    ep_axes = tex.ep._normalize_ep_axes(mesh_resource.ep_resource)
    mesh = _get_mesh()
    if mesh is None or mesh.empty or any(a not in mesh.shape for a in ep_axes):
        errors.append("needs an active mesh with the EP axes")
    elif num_experts % math.prod(mesh.shape[a] for a in ep_axes):
        errors.append("num_experts must be divisible by the EP size")
    try:
        from .ep import ep_overlap_comm_sms, ep_overlap_group, ep_overlap_num_topk

        if ep_overlap_num_topk() != _num_experts_per_tok(router_info):
            errors.append(
                "ep_bootstrap(num_topk=...) must equal the layer's top-k"
                f" ({_num_experts_per_tok(router_info)}), got {ep_overlap_num_topk()}: NCCL EP"
                " needs it for the pull-push flow whose readiness signals the GEMMs follow"
            )
        if ep_overlap_comm_sms() <= 0:
            errors.append(
                "ep_bootstrap ran without communication SMs for the overlap; pass max_num_sms > 0"
            )
        if not ep_overlap_group():
            errors.append(
                "ep_bootstrap ran without overlap=True: the EP group must know it runs the"
                " overlapped calls (deterministic groups then fix the token order they need)"
            )
    except RuntimeError as exc:
        errors.append(str(exc))
    return errors


def _ep_overlap_quant_gather_axis(mesh_resource, wi_kernel_axes, wo_kernel_axes):
    """The FSDP axis for quantize-before-gather when both expert weights shard their expert
    dimension over (ep, fsdp) and nothing else, else None."""
    fsdp = mesh_resource.fsdp_resource
    if fsdp is None or not nn.get_logical_axis_rules():
        return None
    want = (mesh_resource.ep_resource, fsdp)
    for axes in (wi_kernel_axes, wo_kernel_axes):
        spec = tuple(nn.logical_to_mesh_axes(axes)) if axes else ()
        if len(spec) != 3 or spec[1:] != (None, None):
            return None
        first = spec[0] if isinstance(spec[0], tuple) else (spec[0],)
        if tuple(first) != want:
            return None
    return fsdp


def _ep_overlap_recipe(quantizer_sets, dispatch_quantizer):
    """(mxfp8, reasons): BF16 when no quantizer is set, MXFP8 when every grouped-GEMM quantizer
    is MXFP8 E4M3 (the overlap path quantizes its operands itself, in the forms ep_gemm.h needs)."""
    quantizers = [q for qs in quantizer_sets for q in (qs.x, qs.kernel, qs.dgrad)]
    if all(q is None for q in quantizers) and dispatch_quantizer is None:
        return False, []
    reasons = []
    for q in quantizers + ([dispatch_quantizer] if dispatch_quantizer is not None else []):
        if q is None or q.scaling_mode != ScalingMode.MXFP8_1D_SCALING:
            reasons.append("quantized overlap needs MXFP8 (MXFP8BlockScaling) for every operand")
            break
        if q.q_dtype != jnp.float8_e4m3fn:
            reasons.append(f"MXFP8 overlap needs E4M3 operands, got {q.q_dtype}")
            break
    return True, reasons


def _ep_overlap_mxfp8_rows(x):
    """Rowwise MXFP8 with compact scales [rows, cols / 32] of a 2D tensor."""
    q = QuantizerFactory.create(
        scaling_mode=ScalingMode.MXFP8_1D_SCALING,
        q_dtype=jnp.float8_e4m3fn,
        q_layout=QuantizeLayout.ROWWISE,
    )
    t = tex.quantize(x, q)
    rows, cols = x.shape
    return t.data.reshape(rows, cols), t.scale_inv.reshape(-1)[: rows * cols // 32].reshape(
        rows, cols // 32
    )


def _ep_overlap_mxfp8_operands(casted, shape):
    """(row data, row scales, col data, col scales) of a grouped rowwise+columnwise MXFP8 weight
    [E, m, n] as the overlap calls take them: E4M3 data [E, m, n], flat GEMM-swizzled scales of
    E * m * n / 32 (the grouped allocation's padding tail is dropped)."""
    count = math.prod(shape) // 32
    r, c = casted.rowwise_tensor, casted.colwise_tensor
    return (
        r.data.reshape(shape),
        r.scale_inv.reshape(-1)[:count],
        c.data.reshape(shape),
        c.scale_inv.reshape(-1)[:count],
    )


def _transpose_kernel_axes(kernel_axes):
    """Logical axes of an [E, a, b] kernel stored as [E, b, a]. Axes that do not name all three
    dims (e.g. ``()``, no logical names) are returned unchanged."""
    if len(kernel_axes) != 3:
        return kernel_axes
    return (kernel_axes[0], kernel_axes[2], kernel_axes[1])


def _ep_overlap_fc1_weight(wi, native_layout):
    """FC1 weights as the overlap GEMM reads them: [E, 2F, H], gate/up in 32-row blocks."""
    if native_layout:
        return wi
    gate, up = jnp.split(wi, 2, axis=-1)
    return tex.pack_gated_activation_pair(gate, up).transpose(0, 2, 1)


def _ep_overlap_fc1_weight_grad(d_w1, native_layout):
    """Inverse layout map of :func:`_ep_overlap_fc1_weight` for the weight gradient."""
    if native_layout:
        return d_w1
    gate, up = tex.unpack_gated_activation_pair(d_w1.transpose(0, 2, 1))
    return jnp.concatenate((gate, up), axis=-1)


def _ep_overlap_fwd(
    x,
    topk_idx_3d,
    topk_w_3d,
    wi,
    wo,
    *,
    mesh,
    batch_axes,
    ep_axis,
    cfg,
    recv_pr,
    native_layout,
    fc2_native_layout=False,
    mxfp8=False,
    quantizer_sets=None,
    quant_gather_axis=None,
    dispatch_checkpoint_name=None,
    fc1_checkpoint_names=(None, None),
):
    """Overlapped dispatch/FC1/SwiGLU/FC2/combine. MXFP8 quantizes the weights with the FC1/FC2
    kernel quantizers of ``quantizer_sets`` (rowwise and columnwise). With ``quant_gather_axis``
    (the FSDP axis, sharding the expert dimension together with EP), the weights enter as their
    local shards, are quantized there and gathered as MXFP8 (``_gather_quantized_weight``).
    Returns (output [B,S,H], total_recv_tokens, recv_topk_weights, handle_mem, residuals).

    TE checkpoint names tag the residuals of the fused dispatch+FC1 call: the routing state
    (``handle_mem``), received tokens (and their MXFP8 scales), received routing weights,
    expert layout (expert_token_offsets), the FC1 output and, for BF16, the SwiGLU output (MXFP8 recomputes the
    activation in the backward). The wo name tags nothing: the backward does not read FC2's
    output. Under a names-based remat policy JAX rebuilds unsaved residuals by re-running the
    fused dispatch+FC1 call only; FC2+combine is never re-run.

    A re-run dispatch may place the received rows in a different order, so the residuals must be
    saved or rebuilt together: each carries every given name (dispatch, wi_0, wi_1), nested, and
    is saved when the policy saves any of them. A mixed policy (dispatch saved and FC1
    rematerialized, or the reverse) therefore saves all of them."""
    from jax.experimental.shard_map import shard_map

    residual_names = (dispatch_checkpoint_name, *fc1_checkpoint_names)

    def _named(values):
        for name in residual_names:
            if name is not None:
                values = tuple(checkpoint_name(v, name) for v in values)
        return values

    H = x.shape[-1]
    K = cfg.top_k
    align = cfg.dispatch_output_per_expert_alignment
    w1 = _ep_overlap_fc1_weight(wi, native_layout)
    w2 = wo if fc2_native_layout else wo.transpose(0, 2, 1)
    tok = P(batch_axes, None, None)
    row = P(batch_axes)
    row2 = P(batch_axes, None)
    kspec = P(ep_axis, None, None)

    def body(x_l, idx_l, w_l, w1_l, w2_l):
        T = x_l.shape[0] * x_l.shape[1]
        tokens = x_l.reshape(T, H)
        idx = idx_l.reshape(T, K).astype(jnp.int32)
        tw = w_l.reshape(T, K).astype(jnp.float32)
        if mxfp8:
            tok_q, tok_s = _ep_overlap_mxfp8_rows(tokens)
            fsdp_size = mesh.shape[quant_gather_axis] if quant_gather_axis is not None else 1
            casted_w1 = _prepare_fc1_weight(
                w1_l,
                quantizer_sets[0].kernel,
                fused=True,
                native_layout=True,
                quant_before_fsdp_ag=quant_gather_axis is not None,
                fsdp_axis=quant_gather_axis,
                fsdp_size=fsdp_size,
                sharded_axis=0 if quant_gather_axis is not None else None,
            )
            casted_w2 = tex.grouped_quantize(w2_l, quantizer_sets[1].kernel, flatten_axis=-1)
            if quant_gather_axis is not None:
                casted_w2 = _gather_quantized_weight(casted_w2, quant_gather_axis, fsdp_size, 0)
            E_loc = w1_l.shape[0] * fsdp_size
            w1_q, w1_s, w1_c, w1_cs = _ep_overlap_mxfp8_operands(
                casted_w1, (E_loc,) + tuple(w1_l.shape[1:])
            )
            w2_q, w2_s, w2_c, w2_cs = _ep_overlap_mxfp8_operands(
                casted_w2, (E_loc,) + tuple(w2_l.shape[1:])
            )
            # The backward reads both weights columnwise: keep those as the weight residuals.
            weight_res = (w1_c, w1_cs, w2_c, w2_cs)
            (
                recv_tokens,
                recv_scale,
                recv_w,
                gemm_out,
                act_q,
                act_s,
                _counts,
                offsets,
                total,
                handle_mem,
            ) = tex_ep_overlap.ep_dispatch_gemm_fwd(
                idx,
                tok_q,
                tw,
                w1_q,
                recv_capacity=recv_pr,
                alignment=align,
                tokens_scale_inv=tok_s,
                w1_scale_inv=w1_s,
                scaling_mode=ScalingMode.MXFP8_1D_SCALING,
            )
            out = tex_ep_overlap.ep_combine_gemm_fwd(
                handle_mem,
                act_q,
                recv_w,
                offsets,
                w2_q,
                num_tokens=T,
                top_k=K,
                alignment=align,
                act_out_scale_inv=act_s,
                w2_scale_inv=w2_s,
                scaling_mode=ScalingMode.MXFP8_1D_SCALING,
            ).astype(x_l.dtype)
            # The MXFP8 backward recomputes the activation; keep the received rows' scales instead.
            act_out = recv_scale
        else:
            recv_tokens, _, recv_w, gemm_out, act_out, _, _counts, offsets, total, handle_mem = (
                tex_ep_overlap.ep_dispatch_gemm_fwd(
                    idx, tokens, tw, w1_l, recv_capacity=recv_pr, alignment=align
                )
            )
            out = tex_ep_overlap.ep_combine_gemm_fwd(
                handle_mem, act_out, recv_w, offsets, w2_l, num_tokens=T, top_k=K, alignment=align
            )
            weight_res = (w1_l, w2_l)
        # The backward GEMMs read the forward's expert layout (expert_token_offsets).
        recv_tokens, recv_w, offsets, handle_mem, gemm_out, act_out = _named(
            (recv_tokens, recv_w, offsets, handle_mem, gemm_out, act_out)
        )
        return (
            out.reshape(x_l.shape),
            total,
            recv_w,
            handle_mem,
            (recv_tokens, gemm_out, act_out, offsets),
            weight_res,
        )

    eflat = P(ep_axis)
    weight_res_specs = (kspec, eflat, kspec, eflat) if mxfp8 else (kspec, kspec)
    w_in_spec = kspec
    if quant_gather_axis is not None:
        w_in_spec = P((ep_axis, quant_gather_axis), None, None)
    out, total, recv_w, handle_mem, res, gathered = shard_map(
        body,
        mesh=mesh,
        in_specs=(tok, tok, tok, w_in_spec, w_in_spec),
        out_specs=(tok, row, row, row, (row2, row2, row2, row), weight_res_specs),
        check_rep=False,
    )(x, topk_idx_3d, topk_w_3d, w1, w2)
    total = total.reshape(-1, 1)
    # Residual weights for the backward: the per-EP-rank weights as the GEMMs read them (already
    # gathered over the data axes), so an FSDP backward does not gather them again.
    return out, total, recv_w, handle_mem, (*res, *gathered)


def _ep_overlap_bwd(
    d_output,
    handle_mem,
    recv_w,
    residuals,
    *,
    mesh,
    batch_axes,
    ep_axis,
    dp_axes,
    cfg,
    native_layout,
    fc2_native_layout=False,
    mxfp8=False,
):
    """Backward of :func:`_ep_overlap_fwd`. Returns (d_x, d_topk_w [B*S... ,K], d_wi, d_wo)."""
    from jax.experimental.shard_map import shard_map

    recv_tokens, gemm_out, act_out, offsets, *weights = residuals
    H = d_output.shape[-1]
    K = cfg.top_k
    align = cfg.dispatch_output_per_expert_alignment
    tok = P(batch_axes, None, None)
    row = P(batch_axes)
    row2 = P(batch_axes, None)
    kspec = P(ep_axis, None, None)

    def body(dy_l, hm, rw, rt, go, ao, offs, *ws):
        T = dy_l.shape[0] * dy_l.shape[1]
        dy = dy_l.reshape(T, H)
        if mxfp8:
            # ao holds the received rows' compact scales (see _ep_overlap_fwd).
            dy_q, dy_s = _ep_overlap_mxfp8_rows(dy)
            w1_c, w1_cs, w2_c, w2_cs = ws  # columnwise MXFP8 weights saved by the forward
            ggo, ggo_s, ggo_c, ggo_cs, grad_recv_w, d_w2 = tex_ep_overlap.ep_combine_gemm_bwd(
                hm,
                dy_q,
                go,
                rw,
                offs,
                w2_c,
                top_k=K,
                alignment=align,
                dy_scale_inv=dy_s,
                w2_scale_inv=w2_cs,
                scaling_mode=ScalingMode.MXFP8_1D_SCALING,
            )
            grad_tokens, grad_topk, d_w1 = tex_ep_overlap.ep_dispatch_gemm_bwd(
                hm,
                ggo,
                grad_recv_w,
                offs,
                w1_c,
                rt,
                num_tokens=T,
                top_k=K,
                alignment=align,
                grad_gemm_out_scale_inv=ggo_s,
                grad_gemm_out_col=ggo_c,
                grad_gemm_out_col_scale_inv=ggo_cs,
                w1_scale_inv=w1_cs,
                recv_scale_inv=ao,
                scaling_mode=ScalingMode.MXFP8_1D_SCALING,
            )
        else:
            w1_l, w2_l = ws
            grad_gemm_out, _, _, _, grad_recv_w, d_w2 = tex_ep_overlap.ep_combine_gemm_bwd(
                hm, dy, go, rw, offs, w2_l, top_k=K, alignment=align, wgrad_input=ao
            )
            grad_tokens, grad_topk, d_w1 = tex_ep_overlap.ep_dispatch_gemm_bwd(
                hm,
                grad_gemm_out,
                grad_recv_w,
                offs,
                w1_l,
                rt,
                num_tokens=T,
                top_k=K,
                alignment=align,
            )
        if dp_axes:
            d_w1 = jax.lax.psum(d_w1, axis_name=dp_axes)
            d_w2 = jax.lax.psum(d_w2, axis_name=dp_axes)
        return grad_tokens.reshape(dy_l.shape), grad_topk.reshape(*dy_l.shape[:2], K), d_w1, d_w2

    d_x, d_topk_w, d_w1, d_w2 = shard_map(
        body,
        mesh=mesh,
        in_specs=(tok, row, row, row2, row2, row2, row)
        + ((kspec, P(ep_axis), kspec, P(ep_axis)) if mxfp8 else (kspec, kspec)),
        out_specs=(tok, tok, kspec, kspec),
        check_rep=False,
    )(d_output, handle_mem, recv_w, recv_tokens, gemm_out, act_out, offsets, *weights)
    d_wi = _ep_overlap_fc1_weight_grad(d_w1, native_layout)
    d_wo = d_w2 if fc2_native_layout else d_w2.transpose(0, 2, 1)
    return d_x, d_topk_w, d_wi, d_wo


# =============================================================================
# custom_vjp + public entry
# =============================================================================


@partial(jax.custom_vjp, nondiff_argnums=tuple(range(9, 29)))
def _moe(
    x,
    router_info,
    wi,
    wo,
    wi_0_bias,
    wi_1_bias,
    wo_bias,
    quantizer_sets,
    dispatch_quantizer,
    num_experts,
    activation_type,
    mesh_resource,
    input_axes,
    wi_kernel_axes,
    wo_kernel_axes,
    dtype,
    apply_topk_weights_early,
    recv_capacity_per_rank,
    collect_expert_counts,
    use_cudnn_jax_fusion,
    wi_0_checkpoint_name,
    wi_1_checkpoint_name,
    wo_checkpoint_name,
    dispatch_checkpoint_name,
    quant_before_fsdp_ag,
    use_cudnn_fusion: bool = True,
    cudnn_native_weight_layout: Optional[bool] = None,
    act_params: ActivationParams = ActivationParams(),
    use_ep_overlap: bool = False,
):
    primal, _ = _moe_fwd_rule(
        x,
        router_info,
        wi,
        wo,
        wi_0_bias,
        wi_1_bias,
        wo_bias,
        quantizer_sets,
        dispatch_quantizer,
        num_experts,
        activation_type,
        mesh_resource,
        input_axes,
        wi_kernel_axes,
        wo_kernel_axes,
        dtype,
        apply_topk_weights_early,
        recv_capacity_per_rank,
        collect_expert_counts,
        use_cudnn_jax_fusion,
        wi_0_checkpoint_name,
        wi_1_checkpoint_name,
        wo_checkpoint_name,
        dispatch_checkpoint_name,
        quant_before_fsdp_ag,
        use_cudnn_fusion,
        cudnn_native_weight_layout,
        act_params,
        use_ep_overlap,
    )
    return primal


_moe.defvjp(_moe_fwd_rule, _moe_bwd_rule)


def moe(
    x: jnp.ndarray,
    router_info: Union[RouterComputationInfo, RoutingMapInfo],
    wi: jnp.ndarray,
    wo: jnp.ndarray,
    wi_0_bias: Optional[jnp.ndarray] = None,
    wi_1_bias: Optional[jnp.ndarray] = None,
    wo_bias: Optional[jnp.ndarray] = None,
    *,
    num_experts: int,
    activation_type: str = "silu",
    apply_topk_weights_early: bool = False,
    quantizer_sets: Tuple[QuantizerSet, QuantizerSet] = (
        noop_quantizer_set,
        noop_quantizer_set,
    ),
    mesh_resource: Optional[MeshResource] = None,
    quant_before_fsdp_ag: bool = False,
    input_axes: Tuple[Optional[str], ...] = (),
    wi_kernel_axes: Tuple[Optional[str], ...] = ("exp", "embed", "mlp"),
    wo_kernel_axes: Tuple[Optional[str], ...] = ("exp", "mlp", "embed"),
    dtype: jnp.dtype = jnp.float32,
    recv_capacity_per_rank: Optional[int] = None,
    collect_expert_counts: bool = True,
    wi_0_checkpoint_name: Optional[str] = None,
    wi_1_checkpoint_name: Optional[str] = None,
    wo_checkpoint_name: Optional[str] = None,
    dispatch_checkpoint_name: Optional[str] = None,
    use_cudnn_fusion: bool = True,
    cudnn_native_weight_layout: Optional[bool] = None,
    dispatch_quantizer: Optional[Quantizer] = None,
    activation_params: Optional[dict] = None,
    enable_ep_overlap: bool = False,
    fc2_native_weight_layout: bool = False,
) -> Tuple[jnp.ndarray, Optional[jnp.ndarray], jnp.ndarray, jnp.ndarray]:
    """Run a full MoE block under a single fused custom_vjp on the TE EP path.

    Returns ``(output, aux_loss, total_recv_tokens, expert_counts)``. ``aux_loss``
    is ``None`` when routing is caller-supplied or ``aux_loss_coeff == 0``, else
    a 0-d scalar. ``total_recv_tokens`` is a non-differentiable pre-drop
    recv-slot total; see ``ep_dispatch`` for using it to detect overflow.
    ``expert_counts`` is a non-differentiable int32 array of shape
    ``[num_experts]`` containing global top-k assignment counts (or zeros when
    ``collect_expert_counts=False``).

    Parameters
    ----------
    activation_type : str
        Gate activation (default ``"silu"``), or ``"situglu"`` for fused MXFP8
        SiTU-GLU on SM100/SM103. Unsupported SiTU configurations raise ``ValueError``.
    activation_params : Optional[dict]
        Static SiTU soft caps: ``gate_beta`` (default 4.0) and ``up_beta``
        (default 25.0). Values must be finite and positive. Other activations
        do not accept parameters.
    router_info : Union[RouterComputationInfo, RoutingMapInfo]
        :class:`RouterComputationInfo` makes TE compute the gate and top-k
        from the given router parameters. :class:`RoutingMapInfo` supplies
        precomputed expert indices and routing weights (e.g. hash routing)
        and skips TE's router.
    quantizer_sets : Tuple[QuantizerSet, QuantizerSet]
        Independent FC1 and FC2 quantizer sets describing the global logical
        operation. Token quantizers have ``dp_size * num_experts`` groups and
        kernel quantizers have ``num_experts`` groups; shard-local FFN calls use
        this global descriptor unchanged. Currently only no-op (BF16) and
        stateless grouped MXFP8 quantizers are supported. They are differentiable
        custom-VJP arguments so recipe state is threaded through backward.
    recv_capacity_per_rank : Optional[int]
        Exact aligned receive-buffer capacity for each EP rank. ``None``
        (default) reserves the dropless aligned worst case. The value must match
        the capacity used by ``ep_bootstrap``. Overflow is reported through
        ``total_recv_tokens`` when bootstrap used ``drop_on_overflow=True``.
        At EP=1 the receive buffer is sized from the local token count, so
        neither this value nor the bootstrap capacity sizes it, and
        ``drop_on_overflow`` does not apply.
    collect_expert_counts : bool
        Whether to compute global per-expert assignment counts. Disable this
        when the returned counts are unused to avoid an extra all-reduce.
    wi_0_checkpoint_name : Optional[str]
        JAX rematerialization checkpoint name for the gate projection output.
        With cuDNN fusion, also names the shared fused outputs, including its quantized output.
        ``None`` leaves the value unnamed.
    wi_1_checkpoint_name : Optional[str]
        JAX rematerialization checkpoint name for the up projection output.
        With cuDNN fusion, also names the same fused outputs, including its quantized output.
        ``None`` leaves the value unnamed.
    wo_checkpoint_name : Optional[str]
        JAX rematerialization checkpoint name for the per-expert down projection output.
        ``None`` leaves the value unnamed.
    dispatch_checkpoint_name : Optional[str]
        JAX rematerialization checkpoint name for the EP dispatch outputs.
        ``None`` leaves these values unnamed; the opaque prepare handle is never named.
    mesh_resource : Optional[MeshResource]
        Physical parallelism resources. ``None`` uses the active
        ``global_shard_guard`` context; an explicit resource takes precedence.
        One of these is required. Batch sharding combines ``dp_resource`` then
        ``fsdp_resource`` (omitting unset/duplicate axes), with ``ep_resource``
        innermost. EP must be set and distinct from the outer axes; it may be
        an ordered tuple of axes that together form one EP domain.
    quant_before_fsdp_ag : bool
        Quantize expert-weight shards before gathering their MXFP8 data and
        scales on ``mesh_resource.fsdp_resource``. Default ``False`` gathers
        full-precision weights first. ``True`` requires an FSDP resource and
        MXFP8 kernel quantizers. With active Flax logical-axis rules, the weight
        input specs follow ``wi_kernel_axes`` and ``wo_kernel_axes``; FSDP may
        shard whole experts or a matrix dimension within each expert. When
        FSDP shards the gated dimension, layout conversion permutes gathered
        FP8 data and inverse scales, preserving global gate/up pairing without
        gathering or requantizing full-precision weights.
    use_cudnn_fusion : bool
        Defaults to ``True``: try cuDNN's shared JAX grouped MXFP8 GLU/dGLU APIs
        on SM100+ GPUs; cuDNN selects the architecture-specific kernels. ``False`` uses unfused TE grouped GEMM.
        Requires cuDNN Frontend >= 1.32.0 with compatible JAX APIs.
        SiTU additionally requires SM100/SM103 and JAX GLU/dGLU APIs exposing
        ``situ_beta1`` and ``situ_beta2`` with Frontend >= 1.33.0.
        Ineligible SiTU calls raise
        ``ValueError``; there is no unfused SiTU path.
        Frontends whose JAX GLU/dGLU entry points only support BF16 discrete
        weights fall back to unfused TE grouped GEMM.
        Except for SiTU, ineligible calls warn and fall back to TE's regular
        grouped-GEMM implementation. API signatures and GPU capability determine support.
    cudnn_native_weight_layout : Optional[bool]
        ``False`` selects standard contiguous gate/up [E,K,2N] storage;
        ``True`` selects native [E,2N,K] storage with alternating 32-column
        gate/up blocks. Defaults to ``None``, inferring storage from the global
        shape. Ambiguous square shapes require an explicit flag. This option
        describes parameter storage independently of the selected execution path.
    dispatch_quantizer : Optional[Quantizer]
        Quantizer used to quantize tokens before EP dispatch so that the dispatch moves
        quantized data and compact scales instead of high-precision activations. Only MXFP8
        E4M3 quantizers are supported, and the hidden size must be a multiple of 512. The
        quantizer's layout is ignored; tokens are always quantized rowwise. Defaults to
        ``None`` (no dispatch quantization).
    enable_ep_overlap : bool
        Run dispatch -> FC1 -> SwiGLU -> FC2 -> combine and its backward as NCCL EP calls
        overlapped with grouped GEMMs (device readiness signals; ep_gemm.h). The call runs the
        overlap or raises; there is no fallback. Requirements: SM 10.0/10.3/10.7;
        ``ep_bootstrap(num_topk=top_k, max_num_sms>0)``; an EP alignment of 256 (the default
        ``use_cudnn_fusion=True``); BF16 or MXFP8 (E4M3) recipe; BF16 inputs and weights;
        SwiGLU; no biases; hidden % 256 == 0 and FFN % 64 == 0 (MXFP8: 512 and 256);
        recv_capacity_per_rank % 256 == 0. Matches the regular path within BF16 rounding (the
        routing weight is applied before FC2). TE checkpoint names: the dispatch, wi_0 and wi_1
        names all tag the residuals of the fused dispatch+FC1 call (routing state, received
        tokens/scales/weights, expert layout, FC1 output and, for BF16, the SwiGLU output),
        which are saved when the policy saves any of these names and otherwise rebuilt by
        re-running only the fused dispatch+FC1 call (never FC2+combine); the wo name tags
        nothing (the backward does not read FC2's output).
        Defaults to ``False``.
    fc2_native_weight_layout : bool
        ``True`` selects FC2 storage ``wo`` [E, H, F] (the overlap GEMM's layout) instead of
        [E, F, H]. With ``enable_ep_overlap``, use it together with
        ``cudnn_native_weight_layout=True`` to avoid a per-step weight layout conversion.
        Defaults to ``False``.

    Notes
    -----
    Per-expert dispatch-slot alignment is 128 tokens (``_ALIGN_SIZE``) with
    ``use_cudnn_fusion=False``. Requesting cuDNN fusion (the default) reserves
    256 tokens, also when falling back, to preserve compatibility with EP
    bootstrap buffer sizing.

    MeshResource fields name physical mesh axes, not Flax logical axes.
    ``input_axes``, ``wi_kernel_axes``, ``wo_kernel_axes`` and
    ``RouterComputationInfo.gate_kernel_axes`` remain logical-axis tuples
    resolved through the active Flax rules. The selected MeshResource is also used by internal TE sharding
    in both forward and backward, independently of an enclosing global context.

    ``enable_ep_overlap=True`` runs dispatch -> FC1 -> SwiGLU -> FC2 -> combine (and the backward)
    as NCCL EP calls overlapped with CuTeDSL grouped GEMMs (see ``enable_ep_overlap`` for the
    requirements; unmet ones raise). The overlap GEMMs read FC1 as [E, 2F, H] (gate/up in 32-row
    blocks, i.e. ``cudnn_native_weight_layout=True``) and FC2 as [E, H, F]
    (``fc2_native_weight_layout=True``); weights stored in other layouts are converted every pass.

    See module docstring for the rest of the parameter semantics and the
    surrounding design rationale.
    """
    if not isinstance(use_cudnn_fusion, bool):
        raise TypeError("use_cudnn_fusion must be a bool")
    if dispatch_quantizer is not None and not isinstance(dispatch_quantizer, Quantizer):
        raise TypeError("dispatch_quantizer must be a Quantizer or None")
    act_params = _resolve_moe_activation_params(activation_type, activation_params)
    if activation_type == "situglu" and not use_cudnn_fusion:
        raise ValueError("SiTU requires use_cudnn_fusion=True")
    mesh_resource, quant_before_fsdp_ag = _resolve_moe_mesh_resource(
        mesh_resource, quant_before_fsdp_ag
    )
    _warn_if_nondeterministic_remat(
        wi_0_checkpoint_name, wi_1_checkpoint_name, wo_checkpoint_name, dispatch_checkpoint_name
    )
    original_shape = x.shape
    if x.ndim not in (2, 3):
        raise ValueError(f"moe expects rank-2 or rank-3 input, got {x.shape}")
    if x.ndim == 2:
        x = x.reshape(x.shape[0], 1, x.shape[1])
        if input_axes:
            input_axes = (input_axes[0], None, input_axes[1])
        if isinstance(router_info, RoutingMapInfo):
            router_info = router_info.replace(
                routing_indices=router_info.routing_indices[:, None],
                routing_weights=router_info.routing_weights[:, None],
            )
    ep_axis, data_parallelism_axes = _moe_mesh_axes(mesh_resource)

    if isinstance(router_info, RouterComputationInfo):
        router_info = router_info.replace(
            score_function=_validate_score_function(router_info.score_function),
            aux_loss_coeff=float(router_info.aux_loss_coeff),
        )
        has_aux_loss = router_info.aux_loss_coeff > 0.0
    elif isinstance(router_info, RoutingMapInfo):
        routing_indices = router_info.routing_indices
        routing_weights = router_info.routing_weights
        if routing_indices.ndim != 3 or routing_indices.shape[:2] != x.shape[:2]:
            raise ValueError(
                "routing_indices must have shape [batch, sequence, top_k] matching x, "
                f"got x={x.shape}, routing_indices={routing_indices.shape}."
            )
        if routing_weights.shape != routing_indices.shape:
            raise ValueError(
                "routing_weights must have the same shape as routing_indices, got "
                f"{routing_weights.shape} and {routing_indices.shape}."
            )
        if routing_indices.shape[-1] <= 0:
            raise ValueError("routing_indices must select at least one expert per token.")
        router_info = router_info.replace(routing_indices=routing_indices.astype(jnp.int32))
        has_aux_loss = False
    else:
        raise TypeError(
            "router_info must be a RouterComputationInfo or RoutingMapInfo, got "
            f"{type(router_info).__name__}."
        )

    with global_shard_guard(mesh_resource):
        # Enforce ((outer_dp..., ep), None, None) on inbound activations. The
        # EP comm groups consecutive global ranks (dp_color = rank // ep_size),
        # so ep MUST be innermost in the partition spec. Soft re-pin: free if
        # upstream already matches, single reshard otherwise.
        x = _prepare_moe_input(x, ep_axis, data_parallelism_axes, caller="moe")

        cudnn_native_weight_layout = _resolve_cudnn_native_weight_layout(
            wi, x.shape[-1], cudnn_native_weight_layout
        )

        use_cudnn_jax_fusion = False
        if use_cudnn_fusion:
            rejection_reasons = _cudnn_jax_fusion_rejection_reasons(
                x,
                wi,
                wi_0_bias,
                wi_1_bias,
                quantizer_sets,
                num_experts=num_experts,
                activation_type=activation_type,
                ep_axis=ep_axis,
            )
            use_cudnn_jax_fusion = _select_cudnn_jax_fusion(
                rejection_reasons, activation_type=activation_type
            )

        use_ep_overlap = _EP_OVERLAP_OFF
        if enable_ep_overlap:
            tex_ep_overlap.check_ep_overlap_sms_env()
            overlap_errors = _ep_overlap_errors(
                x,
                router_info,
                wi,
                wo,
                wi_0_bias,
                wi_1_bias,
                wo_bias,
                quantizer_sets,
                dispatch_quantizer,
                num_experts=num_experts,
                activation_type=activation_type,
                mesh_resource=mesh_resource,
                quant_before_fsdp_ag=quant_before_fsdp_ag,
                recv_capacity_per_rank=recv_capacity_per_rank,
                use_cudnn_fusion=use_cudnn_fusion,
                wi_kernel_axes=wi_kernel_axes,
                wo_kernel_axes=wo_kernel_axes,
            )
            if overlap_errors:
                raise ValueError("enable_ep_overlap=True: " + "; ".join(overlap_errors))
            use_ep_overlap = _EP_OVERLAP_FC2_NATIVE if fc2_native_weight_layout else _EP_OVERLAP_ON
            use_cudnn_jax_fusion = False
            if not (cudnn_native_weight_layout and fc2_native_weight_layout):
                warnings.warn(
                    "enable_ep_overlap=True with weights stored in the default layout: the"
                    " overlap GEMMs read wi as [E, 2F, H] (cudnn_native_weight_layout=True) and"
                    " wo as [E, H, F] (fc2_native_weight_layout=True), so each pass converts"
                    " the weights in the graph (one weight-sized copy each way), which can"
                    " cost more than the overlap saves.",
                    UserWarning,
                    stacklevel=2,
                )
        if fc2_native_weight_layout and not use_ep_overlap:
            # wo is stored [E, H, F] (the overlap GEMM's layout); the regular path reads [E, F, H].
            wo = wo.transpose(0, 2, 1)
            wo_kernel_axes = _transpose_kernel_axes(wo_kernel_axes)

        output, aux_loss, total_recv_tokens, expert_counts = _moe(
            x,
            router_info,
            wi,
            wo,
            wi_0_bias,
            wi_1_bias,
            wo_bias,
            quantizer_sets,
            dispatch_quantizer,
            num_experts,
            activation_type,
            mesh_resource,
            input_axes,
            wi_kernel_axes,
            wo_kernel_axes,
            dtype,
            apply_topk_weights_early,
            recv_capacity_per_rank,
            collect_expert_counts,
            use_cudnn_jax_fusion,
            wi_0_checkpoint_name,
            wi_1_checkpoint_name,
            wo_checkpoint_name,
            dispatch_checkpoint_name,
            quant_before_fsdp_ag,
            use_cudnn_fusion,
            cudnn_native_weight_layout,
            act_params,
            use_ep_overlap,
        )
        if not has_aux_loss:
            aux_loss = None
        assert (
            output.dtype == x.dtype
        ), f"moe() output dtype {output.dtype} != input dtype {x.dtype}"
        return output.reshape(original_shape), aux_loss, total_recv_tokens, expert_counts
