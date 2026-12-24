# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Flax Linen MoE block for TransformerEngine JAX.

This module exposes :class:`_MoEBlock`, an experimental Flax Linen layer
that is a thin wrapper around the framework-agnostic functional MoE entry
point :func:`transformer_engine.jax.moe.moe`. The wrapper's only job is
to:

1. Register the gate kernel, per-expert FFN kernels, and optional biases
   as ``self.param`` slots (with the right
   :func:`flax.linen.with_logical_partitioning` annotations so JAX's
   sharding layer FSDPs the params correctly).
2. Resolve the EP axis name from the active
   :class:`transformer_engine.jax.sharding.MeshResource`.
3. Forward all knobs to :func:`moe`.

All routing, dispatch, FFN, combine, and aux-loss logic lives in
``moe.py`` under a *single* ``jax.custom_vjp`` so future fusions
(FP8-on-the-wire EP, fused ``ragged_all_to_all + grouped_gemm``, gate +
route + dispatch fusion) can land without touching this wrapper.

The class is intentionally underscore-prefixed; the public ``MoEBlock``
alias will be introduced once TE's NCCL-backed EP component (and the
recipe-driven alignment follow-up) stabilises (target: the TE release
following the 2.16 code freeze).
"""

from typing import Any, Callable, NewType, Optional, Tuple, Union

import jax.numpy as jnp
from flax import linen as nn

from transformer_engine.common.recipe import Recipe
from ..moe import (
    RouterComputationInfo,
    _moe_mesh_axes,
    _resolve_moe_mesh_resource,
    _transpose_kernel_axes,
    moe,
)
from ..quantize import QuantizerSet
from ..router import ScoreFunction
from ..cpp_extensions import pack_gated_activation_pair
from ..sharding import MeshResource, _get_mesh, global_shard_guard
from .module import TransformerEngineBase

PRNGKey = Any
Shape = Tuple[int, ...]
DType = NewType("DType", jnp.dtype)
Array = NewType("Array", jnp.ndarray)
Initializer = Callable[[PRNGKey, Shape, DType], Array]


__all__ = ["_MoEBlock"]


class _MoEBlock(TransformerEngineBase):
    """Experimental Flax MoE layer over TransformerEngine.

    See module docstring for the design (this class is a thin Flax
    wrapper around :func:`transformer_engine.jax.moe.moe`). Constructor
    knob set kept compatible with the previous bespoke implementation so
    existing call sites need no changes.

    Parameters
    ----------
    num_experts : int
        Total number of experts. Under EP this must be divisible by the
        EP mesh axis size.
    num_experts_per_tok : int
        Top-k value for routing.
    intermediate_size : int
        Hidden dim of the per-expert FFN (the inner ``mlp`` axis).
    activation_type : str
        Activation between ``layer_w0 @ wi_0`` and the elementwise
        product with ``layer_w0 @ wi_1``. Default ``"silu"``. Pass
        ``"situglu"`` for fused MXFP8
        SiTU-GLU on SM100/SM103. SiTU requires cuDNN Frontend >= 1.33.0 with compatible JAX
        APIs and ``use_cudnn_fusion=True``; there is no unfused SiTU path.
    activation_params : Optional[dict]
        Static SiTU soft caps: ``gate_beta`` (default 4.0) and ``up_beta``
        (default 25.0). Values must be finite and positive.

    score_function : Union[str, ScoreFunction]
        ``"softmax"`` (default), ``"sigmoid"``, or ``"sqrtsoftplus"`` for the routing scores.
    use_pre_softmax : bool
        Apply softmax before topk (vs. after).
    num_groups, group_topk : Optional[int]
        Grouped top-k knobs (DeepSeek-style). ``None`` disables grouping.
    scaling_factor : float
        Multiplier on the routing weights.
    use_expert_routing_bias : bool
        If ``True``, registers a per-expert routing bias (shape ``[E]``)
        used by the topk selection. Only meaningful with
        ``score_function="sigmoid"`` or ``"sqrtsoftplus"``; the underlying primitive validates
        the pairing.
    aux_loss_coeff : float
        If ``> 0``, return the MoE auxiliary load-balancing loss scalar
        in addition to the main output.

    gate_kernel_axes, wi_kernel_axes, wo_kernel_axes, input_axes :
        Logical sharding axis tuples (consumed by Flax's
        :func:`with_logical_partitioning` and our internal
        :func:`with_sharding_constraint_by_logical_axes`).
    mesh_resource : Optional[MeshResource]
        Physical DP, FSDP and EP mesh axes. ``None`` resolves the active global
        MeshResource context. An explicit resource takes precedence; one of
        these is required. Batch sharding uses DP and FSDP as outer axes and
        EP innermost; EP may be an ordered tuple of axes.
    quant_before_fsdp_ag : bool
        Quantize MXFP8 weight shards before their FSDP all-gather. Defaults to
        ``False``; ``True`` requires ``mesh_resource.fsdp_resource``.
    use_cudnn_fusion : bool
        Defaults to ``True``: try shared cuDNN GLU/dGLU fusion on SM100+ GPUs.
        Ineligible calls warn and use unfused TE grouped GEMM.
        ``False`` selects unfused execution. Use the same value when calculating
        EP bootstrap receive capacity with ``get_moe_recv_capacity_per_rank``.
    apply_topk_weights_early : bool
        If ``True``, multiply expert outputs by their top-k weights
        *inside* each shard before ``ep_combine`` (saves one global
        reduction at the cost of an extra broadcast). Default ``False``.
    recv_capacity_per_rank : Optional[int]
        Exact aligned receive capacity per EP rank. ``None`` reserves the
        dropless worst case. Unused at EP=1, which sizes the receive buffer
        from the local token count.
    dispatch_checkpoint_name : Optional[str]
        JAX rematerialization checkpoint name for the EP dispatch outputs.
        ``None`` leaves them unnamed.
    wi_0_checkpoint_name, wi_1_checkpoint_name, wo_checkpoint_name : Optional[str]
        JAX rematerialization checkpoint names for the FC1 (gate, up) and FC2 outputs, forwarded
        to :func:`moe`. ``None`` leaves them unnamed.
    dispatch_quantization_recipe : Optional[Recipe]
        Recipe used to quantize tokens before EP dispatch so that the dispatch moves quantized
        data plus compact scales instead of high-precision activations. Only MXFP8 recipes are
        supported, and the hidden size must be a multiple of 512. Defaults to ``None`` (no
        dispatch quantization).
    collect_expert_counts : bool
        Compute global per-expert assignment counts. Set to ``False`` when
        callers do not consume the counts to avoid the associated all-reduce;
        the returned ``expert_counts`` is then a zero-filled array.

    enable_ep_overlap : bool
        Overlap the EP dispatch/combine with the expert grouped GEMMs (NCCL EP readiness
        signals, forward and backward). Runs the overlap or raises; there is no fallback. See
        :func:`moe` for the requirements.
        Default ``False``.
    cudnn_native_weight_layout : bool
        Store ``wi`` as ``[E, 2 * intermediate_size, hidden]`` with gate/up in alternating 32-row
        blocks (the layout cuDNN's GLU fusion and the EP overlap FC1 GEMM read) instead of
        ``[E, hidden, 2 * intermediate_size]``. Forwarded to :func:`moe`. Default ``False``.
    fc2_native_weight_layout : bool
        Store ``wo`` as ``[E, hidden, intermediate_size]`` (the EP overlap FC2 GEMM's layout)
        instead of ``[E, intermediate_size, hidden]``. Forwarded to :func:`moe`. Default ``False``.

    With either native layout the logical axes of the weight are permuted to match, and the
    initializer runs in the default layout and is permuted, so the initial values equal the
    default layout's. Checkpoints are not interchangeable between layouts. With
    ``enable_ep_overlap`` both native layouts avoid a per-step weight layout conversion.

    Per-expert dispatch-slot alignment is 256 tokens when fusion is requested,
    including fallbacks, and 128 tokens with ``use_cudnn_fusion=False``.

    dtype : jnp.dtype
        Compute / parameter dtype.
    kernel_init, bias_init, expert_bias_init : Initializers.
    use_ffn_bias : bool
        Register per-expert FFN biases (``wi_0_bias``, ``wi_1_bias``,
        ``wo_bias``).

    quantization_recipe : Optional[Recipe]
        Recipe used to construct the FC1 and FC2 grouped-GEMM quantizer
        sets. ``None`` uses the recipe from the active TE autocast context,
        or no-op quantizers when autocast is disabled.
    """

    # Architecture
    num_experts: int = 8
    num_experts_per_tok: int = 2
    intermediate_size: int = 2048
    activation_type: str = "silu"

    # Routing
    score_function: Union[str, ScoreFunction] = "softmax"
    use_pre_softmax: bool = False
    num_groups: Optional[int] = None
    group_topk: Optional[int] = None
    scaling_factor: float = 1.0
    use_expert_routing_bias: bool = False
    aux_loss_coeff: float = 0.0

    # Sharding (logical axes)
    gate_kernel_axes: Tuple[Optional[str], ...] = ()
    wi_kernel_axes: Tuple[Optional[str], ...] = ("exp", "embed", "mlp")
    wo_kernel_axes: Tuple[Optional[str], ...] = ("exp", "mlp", "embed")
    input_axes: Tuple[Optional[str], ...] = ()

    # Parallelism
    mesh_resource: Optional[MeshResource] = None
    quant_before_fsdp_ag: bool = False

    # MoE knobs forwarded to ``moe()``
    use_cudnn_fusion: bool = True
    apply_topk_weights_early: bool = False
    recv_capacity_per_rank: Optional[int] = None
    dispatch_checkpoint_name: Optional[str] = None
    wi_0_checkpoint_name: Optional[str] = None
    wi_1_checkpoint_name: Optional[str] = None
    wo_checkpoint_name: Optional[str] = None
    dispatch_quantization_recipe: Optional[Recipe] = None
    collect_expert_counts: bool = True
    enable_ep_overlap: bool = False
    cudnn_native_weight_layout: bool = False
    fc2_native_weight_layout: bool = False

    # Dtypes / init / misc
    dtype: DType = jnp.float32
    kernel_init: Optional[Initializer] = None
    bias_init: Initializer = nn.initializers.zeros
    expert_bias_init: Initializer = nn.initializers.zeros
    use_ffn_bias: bool = False
    quantization_recipe: Optional[Recipe] = None
    activation_params: Optional[dict] = None

    def __post_init__(self):
        if self.kernel_init is None:
            object.__setattr__(
                self,
                "kernel_init",
                nn.initializers.variance_scaling(
                    1.0, "fan_in", "truncated_normal", dtype=self.dtype
                ),
            )
        super().__post_init__()

    @nn.compact
    def __call__(self, inputs: Array) -> Tuple[Array, Optional[Array], Array, Array]:
        """Run the MoE forward pass.

        Parameters
        ----------
        inputs : jnp.ndarray
            ``[batch, sequence, hidden]`` or ``[tokens, hidden]``.

        Returns
        -------
        output : jnp.ndarray
            Same shape as ``inputs``.
        aux_loss : Optional[jnp.ndarray]
            Scalar load-balancing loss when ``aux_loss_coeff > 0``,
            else ``None``.
        total_recv_tokens : jnp.ndarray
            Non-differentiable per-rank pre-drop recv-slot total; flags
            overflow when ``drop_on_overflow`` is set at ep_bootstrap.
        expert_counts : jnp.ndarray
            Global assignment counts for each expert.
        """
        mesh_resource, quant_before_fsdp_ag = _resolve_moe_mesh_resource(
            self.mesh_resource,
            self.quant_before_fsdp_ag,
        )
        _, data_parallelism_axes = _moe_mesh_axes(mesh_resource)
        assert inputs.ndim in (2, 3), (
            "_MoEBlock expects [tokens, hidden] or [batch, sequence, hidden] input, got shape"
            f" {inputs.shape}"
        )
        hidden_size = inputs.shape[-1]

        # Param registrations -- must run OUTSIDE any JAX transform that
        # alters the variable scope (e.g. shard_map). The functional
        # ``moe(...)`` opens its own shard_map internally for the EP
        # path, so registering params here is correct.
        gate_kernel = self.param(
            "gate_kernel",
            nn.with_logical_partitioning(self.kernel_init, self.gate_kernel_axes),
            (hidden_size, self.num_experts),
            self.dtype,
        )
        # FC1 is stored as one gated-SwiGLU kernel.  Keeping its two
        # projections contiguous lets the functional MoE path quantize and
        # all-gather one FP8 data buffer (and one scale buffer), rather than
        # materializing a concatenate inside the custom-VJP.
        wi_shape = (self.num_experts, hidden_size, 2 * self.intermediate_size)
        wo_shape = (self.num_experts, self.intermediate_size, hidden_size)
        wi_kernel_axes, wo_kernel_axes = self.wi_kernel_axes, self.wo_kernel_axes
        wi_init, wo_init = self.kernel_init, self.kernel_init
        # Native layouts initialize in the default layout, then permute, so values match it.
        if self.cudnn_native_weight_layout:

            def native_wi_init(key, shape, dtype, _init=self.kernel_init, _shape=wi_shape):
                del shape
                gate, up = jnp.split(_init(key, _shape, dtype), 2, axis=-1)
                return pack_gated_activation_pair(gate, up).transpose(0, 2, 1)

            wi_init = native_wi_init

            wi_shape = (wi_shape[0], wi_shape[2], wi_shape[1])
            wi_kernel_axes = _transpose_kernel_axes(wi_kernel_axes)
        if self.fc2_native_weight_layout:

            def native_wo_init(key, shape, dtype, _init=self.kernel_init, _shape=wo_shape):
                del shape
                return _init(key, _shape, dtype).transpose(0, 2, 1)

            wo_init = native_wo_init

            wo_shape = (wo_shape[0], wo_shape[2], wo_shape[1])
            wo_kernel_axes = _transpose_kernel_axes(wo_kernel_axes)
        wi = self.param(
            "wi",
            nn.with_logical_partitioning(wi_init, wi_kernel_axes),
            wi_shape,
            self.dtype,
        )
        wo = self.param(
            "wo",
            nn.with_logical_partitioning(wo_init, wo_kernel_axes),
            wo_shape,
            self.dtype,
        )
        wi_0_bias = wi_1_bias = wo_bias = None
        if self.use_ffn_bias:
            wi_0_bias = self.param(
                "wi_0_bias",
                nn.with_logical_partitioning(self.bias_init, ("exp", "mlp")),
                (self.num_experts, self.intermediate_size),
                self.dtype,
            )
            wi_1_bias = self.param(
                "wi_1_bias",
                nn.with_logical_partitioning(self.bias_init, ("exp", "mlp")),
                (self.num_experts, self.intermediate_size),
                self.dtype,
            )
            wo_bias = self.param(
                "wo_bias",
                nn.with_logical_partitioning(self.bias_init, ("exp", "embed")),
                (self.num_experts, hidden_size),
                self.dtype,
            )
        expert_bias = None
        if self.use_expert_routing_bias:
            # The router logits are promoted to fp32 before fused top-k; keep
            # the routing bias in the same dtype so it only affects selection.
            expert_bias = self.param(
                "expert_bias",
                nn.with_logical_partitioning(self.expert_bias_init, ("exp",)),
                (self.num_experts,),
                jnp.float32,
            )

        mesh = _get_mesh()
        data_parallel_size = 1
        for axis in data_parallelism_axes:
            data_parallel_size *= mesh.shape[axis]

        with global_shard_guard(mesh_resource):

            def make_grouped_quantizer_set(postfix):
                # Dispatched token groups span every data-parallel replica,
                # whereas expert kernels have one group per global expert.
                token_set = self.generate_quantizer_set(
                    f"{postfix}_token",
                    fp8_recipe=self.quantization_recipe,
                    n_groups=data_parallel_size * self.num_experts,
                )
                expert_set = self.generate_quantizer_set(
                    f"{postfix}_expert",
                    fp8_recipe=self.quantization_recipe,
                    n_groups=self.num_experts,
                )
                return QuantizerSet(
                    x=token_set.x,
                    kernel=expert_set.kernel,
                    dgrad=token_set.dgrad,
                )

            dispatch_quantizer = None
            if self.dispatch_quantization_recipe is not None:
                dispatch_quantizer = self.generate_quantizer_set(
                    "_dispatch", fp8_recipe=self.dispatch_quantization_recipe
                ).x

            quantizer_sets = (
                make_grouped_quantizer_set("_fc1"),
                make_grouped_quantizer_set("_fc2"),
            )

            router_info = RouterComputationInfo(
                gate_kernel=gate_kernel,
                num_experts_per_tok=self.num_experts_per_tok,
                expert_bias=expert_bias,
                score_function=self.score_function,
                use_pre_softmax=self.use_pre_softmax,
                num_groups=self.num_groups,
                group_topk=self.group_topk,
                scaling_factor=self.scaling_factor,
                aux_loss_coeff=self.aux_loss_coeff,
                gate_kernel_axes=self.gate_kernel_axes,
            )
            return moe(
                inputs,
                router_info,
                wi,
                wo,
                wi_0_bias,
                wi_1_bias,
                wo_bias,
                num_experts=self.num_experts,
                activation_type=self.activation_type,
                activation_params=self.activation_params,
                use_cudnn_fusion=self.use_cudnn_fusion,
                cudnn_native_weight_layout=self.cudnn_native_weight_layout,
                apply_topk_weights_early=self.apply_topk_weights_early,
                quantizer_sets=quantizer_sets,
                recv_capacity_per_rank=self.recv_capacity_per_rank,
                collect_expert_counts=self.collect_expert_counts,
                quant_before_fsdp_ag=quant_before_fsdp_ag,
                mesh_resource=mesh_resource,
                input_axes=self.input_axes,
                wi_kernel_axes=wi_kernel_axes,
                wo_kernel_axes=wo_kernel_axes,
                dtype=self.dtype,
                dispatch_checkpoint_name=self.dispatch_checkpoint_name,
                wi_0_checkpoint_name=self.wi_0_checkpoint_name,
                wi_1_checkpoint_name=self.wi_1_checkpoint_name,
                wo_checkpoint_name=self.wo_checkpoint_name,
                dispatch_quantizer=dispatch_quantizer,
                enable_ep_overlap=self.enable_ep_overlap,
                fc2_native_weight_layout=self.fc2_native_weight_layout,
            )
