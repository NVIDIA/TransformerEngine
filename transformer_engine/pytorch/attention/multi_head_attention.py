# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Multi-head Attention."""
import os
import collections
from typing import Any, Callable, Dict, List, Optional, Tuple, Union
import torch

from transformer_engine.pytorch.quantization import FP8GlobalStateManager, QuantizerRole
from transformer_engine.pytorch.quantized_tensor import QuantizedTensorStorage
from transformer_engine.pytorch.tensor.float8_tensor import Float8Tensor
from transformer_engine.pytorch.module.base import TransformerEngineBaseModule
from transformer_engine.pytorch.module import LayerNormLinear, Linear, RMSNorm, LayerNorm
from transformer_engine.pytorch.ops.basic.l2normalization import L2Normalization
from transformer_engine.pytorch.device import te_device_type
from transformer_engine.pytorch.utils import (
    SplitAlongDim,
    divide,
    get_default_init_method,
)
from transformer_engine.pytorch.constants import (
    AttnTypes,
    AttnBiasTypes,
    CPLoadBalancingStrategy,
    dist_group_type,
)
from transformer_engine.pytorch.distributed import (
    get_distributed_world_size,
    get_distributed_rank,
)

from transformer_engine.pytorch.attention.dot_product_attention import DotProductAttention
from transformer_engine.pytorch.attention.inference import InferenceParams
from transformer_engine.pytorch.attention.rope import apply_rotary_pos_emb
from transformer_engine.pytorch.attention.dot_product_attention import utils as dpa_utils

from transformer_engine.pytorch.cpu_offload import start_offload, is_cpu_offload_enabled

# Force DotProductAttention to use a different recipe than the fp8_recipe set in autocast().
# Useful when GEMMs and attention use different recipes. Supported values are "DelayedScaling"
# and "Float8CurrentScaling". Use other relevant variables here to define the recipe, e.g. fp8_dpa.
_dpa_fp8_recipe = os.getenv("NVTE_DPA_FP8_RECIPE", "")
_dpa_fp8_recipe_dpa = os.getenv("NVTE_DPA_FP8_RECIPE_DPA", "0") == "1"
_dpa_fp8_recipe_mha = os.getenv("NVTE_DPA_FP8_RECIPE_MHA", "0") == "1"


_projection_ops = None  # Imported on the first explicit projection-fusion setup.


class MultiheadAttention(torch.nn.Module):
    r"""
    Multi-head Attention (MHA), including Query,
    Key, Value and Output projection.

    .. note::

        Argument :attr:`attention_mask` in the :meth:`forward() <MultiheadAttention.forward>` method is only used when
        :attr:`attn_mask_type` includes ``"padding"`` or ``"arbitrary"``.

    Parameters
    ----------
    hidden_size : int
                 size of each input sample.
    num_attention_heads : int
                         number of attention heads in the transformer layer.
    kv_channels : int, default = None
                number of key-value channels. defaults to
                :attr:`hidden_size` / :attr:`num_attention_heads` if ``None``.
    attention_dropout : float, default = 0.1
                      dropout probability for the dropout op during multi-head attention.
    layernorm_epsilon : float, default = 1e-5
                       a value added to the denominator of layer normalization
                       for numerical stability.
    init_method : Callable, default = None
                 used for initializing weights of QKV and FC1 weights in the following way:
                 ``init_method(weight)``. When set to ``None``, defaults to
                 ``torch.nn.init.normal_(mean=0.0, std=0.023)``.
    output_layer_init_method : Callable, default = None
                              used for initializing weights of PROJ and FC2 in the following way:
                              ``output_layer_init_method(weight)``. When set to ``None``, defaults to
                              ``torch.nn.init.normal_(mean=0.0, std=0.023)``.
    layer_number : int, default = None
                 layer number of the current ``TransformerLayer`` when multiple such modules are
                 concatenated to form a transformer block.
    attn_mask_type : {'no_mask', 'padding', 'causal', 'padding_causal', 'causal_bottom_right',
                   'padding_causal_bottom_right','arbitrary'},
                   default = "causal"
                   type of attention mask passed into softmax operation. Overridden by
                   :attr:`attn_mask_type` in the :meth:`forward` method. The :meth:`forward`
                   arg is useful for dynamically changing mask types, e.g. a different
                   mask for training and inference. The :meth:`__init__` arg is useful for cases
                   involving compilation/tracing, e.g. ONNX export.
    window_size : Optional[Tuple[int, int]], default = None
                sliding window size for local attention, where query at position i attends to keys
                in ``[i + seqlen_k - seqlen_q - window_size[0], i + seqlen_k - seqlen_q + window_size[1]]`` inclusive. Special cases ``(-1, -1)`` and ``(-1, 0)`` mean no sliding
                window and causal mask specifically. Both ``"causal"`` and ``"causal_bottom_right"`` masks
                map to ``window_size = (-1, 0)`` and Transformer Engine distinguishes them based on
                ``attn_mask_type``. Similar to :attr:`attn_mask_type`, ``window_size`` can
                be overridden by :attr:`window_size` in :meth:`forward` as well.
    bottom_right_diagonal: Optional[bool], default = `None`
                          Align sliding window and ALiBi diagonal to the top left (`False`)
                          or bottom right (`True`) corner of the softmax matrix in the encoder.
                          If `None`, it will be set to `False` for `attn_mask_type` =
                          {`causal`, `padding_causal`} and `True` for other mask types.
    softcap : float, default = 0.0
             tanh logit softcapping value applied to the attention scores as
             ``softcap * tanh(scores / softcap)``. A value of ``0.0`` disables softcapping.
             Similar to :attr:`window_size`, ``softcap`` can be overridden by
             :attr:`softcap` in :meth:`forward` as well.
    num_gqa_groups : int, default = None
                         number of GQA groups in the transformer layer.
                         Grouped Query Attention is described in
                         `this paper <https://arxiv.org/pdf/2305.13245.pdf>`_.
                         This only affects the keys and values, not the querys.
                         GQA-1 is equivalent to Multi-Query Attention
                         (`MQA <https://arxiv.org/pdf/1911.02150.pdf>`_), while GQA-H
                         is equivalent to MHA, i.e. ``num_gqa_groups = num_attention_heads``.
    return_layernorm_output : bool, default = False
                             if set to ``True``, output of layernorm is returned from the :meth:`forward` method
                             together with the output of the linear transformation.
                             Example use case: residual connection for transformer module is
                             taken post layernorm.
    input_layernorm : bool, default = False
                     if set to ``True``, layer normalization to the input is applied.
    attention_type : { 'self', 'cross' }, default = 'self'
                   type of attention applied.
    zero_centered_gamma : bool, default = 'False'
                         if set to 'True', gamma parameter in LayerNorm is initialized to 0 and
                         the LayerNorm formula changes to

                         .. math::
                            y = \frac{x - \mathrm{E}[x]}{ \sqrt{\mathrm{Var}[x] + \varepsilon}} *
                            (1 + \gamma) + \beta
    normalization : { 'LayerNorm', 'RMSNorm' }, default = 'LayerNorm'
                   type of normalization applied.
    qkv_weight_interleaved : bool, default = True
                            if set to ``False``, the QKV weight is interpreted as a concatenation of
                            query, key, and value weights along the ``0th`` dimension. The default
                            interpretation is that the individual ``q``, ``k``, and ``v`` weights for each
                            attention head are interleaved. This parameter is set to ``False`` when
                            using :attr:`fuse_qkv_params=False`.
    rotary_pos_interleaved : bool, default = False
                            whether to use interleaved rotary position embeddings.
    bias : bool, default = True
          if set to ``False``, the transformer layer will not learn any additive biases.
    device : Union[torch.device, str], default=te_device_type()
          The device on which the parameters of the model will be allocated. It is the user's
          responsibility to ensure all parameters are moved to the GPU before running the
          forward pass.
    qkv_format : str, default = "sbhd"
            dimension format for ``query_layer``, ``key_layer`` and ``value_layer``,
            {``"sbhd"``, ``"bshd"``}. ``s`` stands for the sequence length, ``b`` batch size,
            ``h`` the number of heads and ``d`` head size. ``"sbhd"`` and ``"bshd"`` formats
            are used for when sequences in a batch are of equal length or padded to
            equal length. Please note that these formats do not reflect how
            tensors ``query_layer``, ``key_layer``, ``value_layer`` are laid out in memory.
            For that, please use ``get_qkv_layout`` to gain the layout information.
    name : str, default = None
        name of the module, currently used for debugging purposes.
    softmax_type : str = {'vanilla', 'off-by-one', 'learnable'}, default = 'vanilla'
                 Softmax type as described in the paper
                 `Efficient Streaming Language Models with Attention Sinks
                 <https://arxiv.org/pdf/2309.17453v3>`_.

                 For a given attention score :math:`S = Q \cdot K^T`, of shape ``[b, h, s_q, s_kv]``:

                 * ``'vanilla'``:

                   .. math::
                      S_{:,:,:,i} =  = \frac{\exp(S_{:,:,:,i})}{\sum_j \exp(S_{:,:,:,j})}

                 * ``'off-by-one'``:

                   .. math::
                      S_{:,:,:,i} =  = \frac{\exp(S_{:,:,:,i})}{1 + \sum_j \exp(S_{:,:,:,j})}

                 * ``'learnable'``:

                   .. math::
                      S_{:,:,:,i} =  = \frac{\exp(S_{:,h,:,i})}{\exp(\alpha_h) + \sum_j \exp(S_{:,h,:,j})}

                   where :math:`\alpha` is a learnable parameter of shape ``[h]``.

                 ``'off-by-one'`` and ``'learnable'`` softmax types are also called sink attention
                 (``'zero sink'`` and ``'learnable sink'``).

    Parallelism parameters
    ----------------------
    set_parallel_mode : bool, default = False
                      if set to ``True``, QKV and FC1 layers are used as Column Parallel
                      whereas PROJ and FC2 is used as Row Parallel as described
                      `here <https://arxiv.org/pdf/1909.08053.pdf>`_.
    sequence_parallel : bool, default = False
                       if set to ``True``, uses sequence parallelism.
    tp_group : ProcessGroup, default = None
              tensor parallel process group.
    tp_size : int, default = 1
             used as TP (tensor parallel) world size when TP groups are not formed during
             initialization. In this case, users must call the
             ``set_tensor_parallel_group(tp_group)`` method on the initialized module before the
             forward pass to supply the tensor parallel group needed for tensor and sequence
             parallel collectives.

    Optimization parameters
    -----------------------
    fuse_wgrad_accumulation : bool, default = 'False'
                             if set to ``True``, enables fusing of creation and accumulation of
                             the weight gradient. When enabled, it is assumed that the weights
                             have an additional ``main_grad`` attribute (used instead of the
                             regular ``grad``) which is a pre-allocated buffer of the correct
                             size to accumulate gradients in.
    params_dtype : torch.dtype, default = torch.get_default_dtype()
                  it controls the type used to allocate the initial parameters. Useful when
                  the model is trained with lower precision and the original FP32 parameters
                  would not fit in GPU memory.
    return_bias : bool, default = False
                 when set to ``True``, this module will not apply the additive bias itself, but
                 instead return the bias value during the :meth:`forward` method together with the
                 output of the linear transformation :math:`y = xA^T`. This is useful when
                 the bias addition can be fused to subsequent operations.
    fuse_qkv_params : bool, default = 'False'
                    if set to ``True``, ``TransformerLayer`` module exposes a single fused
                    parameter for query-key-value. This enables optimizations such as QKV
                    fusion without concatentations/splits and also enables the argument
                    ``fuse_wgrad_accumulation``.
    qk_norm_type : Optional[str], default = None
                    type of normalization to apply to query and key tensors.
                    Options: ``None``, ``'L2Normalization'``, ``'RMSNorm'``, ``'LayerNorm'``. When ``None``, no normalization is applied.
                    When ``'L2Normalization'``, L2 normalization is applied to query and key tensors.
                    When ``'RMSNorm'``, RMS normalization is applied to query and key tensors.
                    When ``'LayerNorm'``, layer normalization is applied to query and key tensors.
                    Normalization is applied after RoPE (if applicable) but before attention computation
                    when ``qk_norm_before_rope`` is ``False``. This follows the e.g. Llama4 approach
                    for QK normalization to improve training stability and model performance.
    qk_norm_eps : float, default = 1e-6
                    epsilon value for normalization of query and key tensors.
                    Only used when ``qk_norm_type`` is not ``None``.
    qk_norm_before_rope : bool, default = False
                    if set to ``True``, query and key normalization is applied before rotary position
                    embedding. When ``False`` (default), normalization is applied after RoPE.
                    This parameter allows supporting different architectural variants that apply
                    QK normalization at different points.
    seq_length : Optional[int], default = None
                    sequence length of input samples. Needed for JIT Warmup, a technique where jit
                    fused functions are warmed up before training to ensure same kernels are used for
                    forward propagation and activation recompute phase.
    micro_batch_size : Optional[int], default = None
                    batch size per training step. Needed for JIT Warmup, a technique where jit
                    fused functions are warmed up before training to ensure same kernels are
                    used for forward propagation and activation recompute phase.
    """

    def __init__(
        self,
        hidden_size: int,
        num_attention_heads: int,
        kv_channels: Optional[int] = None,
        attention_dropout: float = 0.1,
        layernorm_epsilon: float = 1e-5,
        init_method: Optional[Callable] = None,
        output_layer_init_method: Optional[Callable] = None,
        layer_number: Optional[int] = None,
        attn_mask_type: str = "causal",
        window_size: Optional[Tuple[int, int]] = None,
        bottom_right_diagonal: Optional[bool] = None,
        softcap: float = 0.0,
        tp_group: Optional[dist_group_type] = None,
        tp_size: int = 1,
        num_gqa_groups: Optional[int] = None,
        fuse_wgrad_accumulation: bool = False,
        get_rng_state_tracker: Optional[Callable] = None,
        sequence_parallel: bool = False,
        params_dtype: Optional[torch.dtype] = None,
        return_bias: bool = False,
        return_layernorm_output: bool = False,
        input_layernorm: bool = False,
        attention_type: str = "self",
        set_parallel_mode: bool = False,
        fuse_qkv_params: bool = False,
        zero_centered_gamma: bool = False,
        qkv_weight_interleaved: bool = True,
        rotary_pos_interleaved: bool = False,
        ub_overlap_ag: bool = False,
        ub_overlap_rs: bool = False,
        ub_overlap_rs_dgrad: bool = False,
        ub_bulk_dgrad: bool = False,
        ub_bulk_wgrad: bool = False,
        bias: bool = True,
        normalization: str = "LayerNorm",
        device: Union[torch.device, str] = te_device_type(),
        qkv_format: str = "sbhd",
        name: str = None,
        qk_norm_type: Optional[str] = None,
        qk_norm_eps: float = 1e-6,
        qk_norm_before_rope: bool = False,
        seq_length: Optional[int] = None,
        micro_batch_size: Optional[int] = None,
        softmax_type: str = "vanilla",
    ) -> None:
        super().__init__()

        self.qkv_format = qkv_format
        self.attn_mask_type = attn_mask_type
        self.window_size = window_size
        self.bottom_right_diagonal = bottom_right_diagonal
        self.softcap = softcap
        self.layer_number = 1 if layer_number is None else layer_number
        self.input_layernorm = input_layernorm
        self.attention_type = attention_type
        self.get_rng_state_tracker = get_rng_state_tracker
        self.tp_group = tp_group
        self.return_layernorm_output = return_layernorm_output
        self.params_dtype = torch.get_default_dtype() if params_dtype is None else params_dtype
        self.num_attention_heads = num_attention_heads
        self.return_bias = return_bias
        self.cp_size = 1
        self.cp_rank = 0
        self.softmax_type = softmax_type

        kv_channels = kv_channels if kv_channels else (hidden_size // num_attention_heads)

        if init_method is None:
            init_method = get_default_init_method()
        if output_layer_init_method is None:
            output_layer_init_method = get_default_init_method()

        if not fuse_qkv_params:
            qkv_weight_interleaved = False
        self.qkv_weight_interleaved = qkv_weight_interleaved
        self.rotary_pos_interleaved = rotary_pos_interleaved
        self.qk_norm_before_rope = qk_norm_before_rope

        assert attention_type in AttnTypes, f"attention_type {attention_type} not supported"
        if layer_number is not None:
            assert layer_number > 0, "layer_number must be a positive integer"

        tp_size = tp_size if tp_group is None else get_distributed_world_size(tp_group)
        self.tp_size = tp_size
        self.sequence_parallel = (tp_size > 1) and sequence_parallel

        self.num_attention_heads_per_partition = divide(num_attention_heads, tp_size)
        self.num_gqa_groups = num_attention_heads if num_gqa_groups is None else num_gqa_groups
        assert (
            num_attention_heads % self.num_gqa_groups == 0
        ), "The number of attention heads must be divisible by the number of GQA groups!"
        assert (
            self.num_gqa_groups % tp_size == 0
        ), "The number of GQA groups must be divisible by tensor parallel size!"
        self.num_gqa_groups_per_partition = int(self.num_gqa_groups // tp_size)

        self.hidden_size_per_attention_head = kv_channels
        self.hidden_size_q = self.hidden_size_per_attention_head * num_attention_heads
        self.hidden_size_kv = self.hidden_size_per_attention_head * self.num_gqa_groups

        self.name = name
        TransformerEngineBaseModule._validate_name(self)

        common_gemm_kwargs = {
            "fuse_wgrad_accumulation": fuse_wgrad_accumulation,
            "tp_group": tp_group,
            "tp_size": tp_size,
            "get_rng_state_tracker": get_rng_state_tracker,
            "sequence_parallel": sequence_parallel,
            "params_dtype": self.params_dtype,
            "device": device,
        }

        self.q_norm, self.k_norm = self._create_qk_norm_modules(
            qk_norm_type, qk_norm_eps, device, seq_length, micro_batch_size, params_dtype
        )

        qkv_parallel_mode = "column" if set_parallel_mode else None

        if self.attention_type == "self":
            parameters_split = None
            if not fuse_qkv_params:
                parameters_split = collections.OrderedDict(
                    [
                        ("query", self.hidden_size_q),
                        ("key", self.hidden_size_kv),
                        ("value", self.hidden_size_kv),
                    ]
                )
            if self.input_layernorm:
                self.layernorm_qkv = LayerNormLinear(
                    hidden_size,
                    self.hidden_size_q + 2 * self.hidden_size_kv,
                    eps=layernorm_epsilon,
                    init_method=init_method,
                    bias=bias,
                    return_bias=False,
                    parallel_mode=qkv_parallel_mode,
                    return_layernorm_output=return_layernorm_output,
                    parameters_split=parameters_split,
                    zero_centered_gamma=zero_centered_gamma,
                    ub_bulk_wgrad=ub_bulk_wgrad,
                    ub_bulk_dgrad=ub_bulk_dgrad,
                    ub_overlap_rs_dgrad=ub_overlap_rs_dgrad,
                    ub_overlap_ag=ub_overlap_ag,
                    normalization=normalization,
                    ub_name="qkv",
                    name=name + ".layernorm_linear_qkv" if name is not None else None,
                    **common_gemm_kwargs,
                )
            else:
                self.qkv = Linear(
                    hidden_size,
                    self.hidden_size_q + 2 * self.hidden_size_kv,
                    init_method=init_method,
                    bias=bias,
                    return_bias=False,
                    parallel_mode=qkv_parallel_mode,
                    parameters_split=parameters_split,
                    name=name + ".linear_qkv" if name is not None else None,
                    **common_gemm_kwargs,
                )
        elif self.attention_type == "cross":
            if self.input_layernorm:
                self.layernorm_query = LayerNormLinear(
                    hidden_size,
                    self.hidden_size_q,
                    eps=layernorm_epsilon,
                    init_method=init_method,
                    bias=bias,
                    return_bias=False,
                    parallel_mode=qkv_parallel_mode,
                    parameters_split=("query",) if not fuse_qkv_params else None,
                    return_layernorm_output=return_layernorm_output,
                    zero_centered_gamma=zero_centered_gamma,
                    ub_bulk_wgrad=ub_bulk_wgrad,
                    ub_bulk_dgrad=ub_bulk_dgrad,
                    ub_overlap_rs_dgrad=ub_overlap_rs_dgrad,
                    ub_overlap_ag=ub_overlap_ag,
                    normalization=normalization,
                    ub_name="qkv",
                    name=name + ".layernorm_linear_q" if name is not None else None,
                    **common_gemm_kwargs,
                )
            else:
                self.query_layer = Linear(
                    hidden_size,
                    self.hidden_size_q,
                    init_method=init_method,
                    bias=bias,
                    return_bias=False,
                    parallel_mode=qkv_parallel_mode,
                    **common_gemm_kwargs,
                )
            self.key_value = Linear(
                hidden_size,
                2 * self.hidden_size_kv,
                init_method=init_method,
                bias=bias,
                return_bias=False,
                parallel_mode=qkv_parallel_mode,
                parameters_split=("key", "value") if not fuse_qkv_params else None,
                name=name + ".linear_kv" if name is not None else None,
                **common_gemm_kwargs,
            )

        # Attention.
        self.core_attention = DotProductAttention(
            num_attention_heads,
            self.hidden_size_per_attention_head,
            num_gqa_groups=self.num_gqa_groups,
            attention_dropout=attention_dropout,
            qkv_format=self.qkv_format,
            tp_size=tp_size,
            get_rng_state_tracker=get_rng_state_tracker,
            sequence_parallel=sequence_parallel,
            tp_group=tp_group,
            layer_number=self.layer_number,
            attention_type=self.attention_type,
            softmax_type=self.softmax_type,
            name=name + ".core_attention" if name is not None else None,
        )

        # Linear
        self.proj = Linear(
            self.hidden_size_q,
            hidden_size,
            init_method=output_layer_init_method,
            bias=bias,
            return_bias=return_bias,
            parallel_mode="row" if set_parallel_mode else None,
            ub_overlap_rs=ub_overlap_rs,
            ub_overlap_ag=ub_overlap_ag,
            ub_name="proj",
            name=name + ".proj" if name is not None else None,
            **common_gemm_kwargs,
        )

    def _update_output_quantizer_roles(
        self,
        qkv_fp8_output: bool,
        proj_fp8_grad: bool,
        dpa_fp8_output: bool,
    ) -> None:
        """Set quantizer roles at the boundaries between QKV, DPA, and proj.

        MHA contains three submodules connected as follows::

            Forward:   QKV linear ──(QKV tensor)──> DPA ──(O tensor)──> Proj linear
            Backward:  QKV linear <──(dQKV tensor)── DPA <──(dO tensor)── Proj linear

        Each submodule owns quantizers for its internal tensors, but the
        *boundary* tensors (the arrows above) need to know which module
        will *consume* them so the quantizer factory can pick the right
        format.  This method sets those boundary roles on all four edges:

        1. ``qkv_fp8_output``  — **QKV linear → DPA (fwd)**: the QKV
           linear's ``output_quantizer_role`` is told its consumer is DPA.
        2. ``proj_fp8_grad``   — **Proj linear → DPA (bwd)**: proj's
           ``grad_input_quantizer_role`` is told its consumer is DPA.
        3. ``dpa_fp8_output``  — **DPA → Proj linear (fwd)**: DPA's
           ``output_quantizer_role`` is told its consumer is the proj linear.
        4. ``dpa_fp8_output``  — **DPA → QKV linear (bwd)**: DPA's
           ``grad_input_quantizer_role`` is told its consumer is QKV linear.

        When a flag is ``False`` the corresponding role is reset to ``None``
        so the module falls back to its own default.
        """
        dpa_name = self.core_attention.name or ""

        # ── Boundary 1 (fwd): QKV linear output → consumed by DPA ────────
        qkv_output_role = (
            QuantizerRole(module_type="dpa", tensor_type="qkv", name=dpa_name)
            if qkv_fp8_output
            else None
        )
        if self.attention_type == "self":
            if self.input_layernorm:
                self.layernorm_qkv.output_quantizer_role = qkv_output_role
            else:
                self.qkv.output_quantizer_role = qkv_output_role
        elif self.attention_type == "cross":
            if self.input_layernorm:
                self.layernorm_query.output_quantizer_role = qkv_output_role
            else:
                self.query_layer.output_quantizer_role = qkv_output_role
            self.key_value.output_quantizer_role = qkv_output_role

        # ── Boundary 2 (bwd): Proj grad-input (dO) → consumed by DPA ─────
        proj_grad_input_role = (
            QuantizerRole(module_type="dpa", tensor_type="do", name=dpa_name)
            if proj_fp8_grad
            else None
        )
        self.proj.grad_input_quantizer_role = proj_grad_input_role

        # ── Boundary 3 (fwd): DPA output (O) → consumed by Proj linear ───
        proj_name = self.proj.name or ""
        self.core_attention.output_quantizer_role = (
            QuantizerRole(module_type="linear", tensor_type="input", name=proj_name)
            if dpa_fp8_output
            else None
        )

        # ── Boundary 4 (bwd): DPA grad-input (dQKV) → consumed by QKV linear
        if self.attention_type == "self":
            qkv_linear = self.layernorm_qkv if self.input_layernorm else self.qkv
        else:
            qkv_linear = self.layernorm_query if self.input_layernorm else self.query_layer
        qkv_name = qkv_linear.name or ""
        self.core_attention.grad_input_quantizer_role = (
            QuantizerRole(module_type="linear", tensor_type="grad_output", name=qkv_name)
            if dpa_fp8_output
            else None
        )

    def fast_setattr(self, name: str, value: Any) -> None:
        """Fast attribute set for non-parameter fields."""
        self.__dict__[name] = value

    def _create_qk_norm_modules(
        self,
        qk_norm_type: Optional[str],
        qk_norm_eps: float,
        device: Union[torch.device, str],
        seq_length: Optional[int] = None,
        micro_batch_size: Optional[int] = None,
        params_dtype: Optional[torch.dtype] = None,
    ) -> Tuple[Optional[torch.nn.Module], Optional[torch.nn.Module]]:
        """
        Create query and key normalization modules based on the specified normalization type.

        Parameters
        ----------
        qk_norm_type : Optional[str]
            Type of normalization to apply. Options: None, 'L2Normalization', 'RMSNorm', 'LayerNorm'
        qk_norm_eps : float
            Epsilon value for numerical stability
        device : Union[torch.device, str]
            Device to place the normalization modules on
        seq_length : Optional[int], default = None
            Sequence length for L2Normalization optimization
        micro_batch_size : Optional[int], default = None
            Micro batch size for L2Normalization optimization
        params_dtype : Optional[torch.dtype], default = None
            Data type for the normalization modules

        Returns
        -------
        Tuple[Optional[torch.nn.Module], Optional[torch.nn.Module]]
            Query and key normalization modules (q_norm, k_norm)
        """
        if qk_norm_type is None:
            return None, None

        if qk_norm_type == "L2Normalization":
            l2_norm = L2Normalization(
                eps=qk_norm_eps,
                seq_length=seq_length,
                micro_batch_size=micro_batch_size,
            )
            # L2Normalization is parameter-free, so we can share the same instance
            return l2_norm, l2_norm

        if qk_norm_type == "RMSNorm":
            q_norm = RMSNorm(
                normalized_shape=self.hidden_size_per_attention_head,
                eps=qk_norm_eps,
                device=device,
                params_dtype=params_dtype,
            )
            k_norm = RMSNorm(
                normalized_shape=self.hidden_size_per_attention_head,
                eps=qk_norm_eps,
                device=device,
                params_dtype=params_dtype,
            )
            return q_norm, k_norm

        if qk_norm_type == "LayerNorm":
            q_norm = LayerNorm(
                normalized_shape=self.hidden_size_per_attention_head,
                eps=qk_norm_eps,
                device=device,
                params_dtype=params_dtype,
            )
            k_norm = LayerNorm(
                normalized_shape=self.hidden_size_per_attention_head,
                eps=qk_norm_eps,
                device=device,
                params_dtype=params_dtype,
            )
            return q_norm, k_norm

        raise ValueError(
            f"Unsupported QK norm type: {qk_norm_type}. "
            "Supported types: ['L2Normalization', 'RMSNorm', 'LayerNorm']"
        )

    def set_tensor_parallel_group(self, tp_group: Union[dist_group_type, None]) -> None:
        """
        Set the tensor parallel group for the given
        module before executing the forward pass.

        Parameters
        ----------
        tp_group : ProcessGroup, default = None
                  tensor parallel process group.
        """
        self.tp_group = tp_group

    def set_context_parallel_group(
        self,
        cp_group: Union[dist_group_type, List[dist_group_type], None],
        cp_global_ranks: List[int],
        cp_stream: torch.cuda.Stream,
        cp_comm_type: str = "p2p",
        load_balancing_strategy=CPLoadBalancingStrategy.DUAL_CHUNK_SWAP,
        *,
        fuse_qkv_proj_cp: bool | None = None,
        fuse_out_proj_cp: bool | None = None,
        max_local_tokens: int | None = None,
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
        fuse_qkv_proj_cp, fuse_out_proj_cp : optional bool
                      Fuse the selected self-attention projection's forward and input-gradient
                      GEMMs with all-to-all. Both default off. On the same CP group, omitted
                      switches keep their values. Configure the group on one layer on every CP rank,
                      including updates that turn both projections off. All ranks must use
                      matching inputs and gradient routes. Keep choices fixed for recomputation.
                      With both off, attention uses its native CP path.
                      Fusion requires packed QKV (fuse_qkv_params=True), interleaved GQA,
                      mega_up >= 0.4.0.dev0, CUDA compute capability 10.x, bias-free BF16, TP1,
                      zero dropout and dual-chunk A2A on 2, 4 or 8 ranks. A disabled projection
                      calls its native module and hooks. An enabled projection bypasses its hooks.
        max_local_tokens : optional int
                      Fixed local token capacity shared by this group's layers. Set a positive
                      size before or when first enabling fusion. Workspaces allocate on first
                      use; larger batches use native attention.
        """
        if any(
            value is not None for value in (fuse_qkv_proj_cp, fuse_out_proj_cp, max_local_tokens)
        ):
            global _projection_ops
            from . import fused_projection_cp

            fused_projection_cp._configure_group(
                cp_group, fuse_qkv_proj_cp, fuse_out_proj_cp, max_local_tokens
            )
            _projection_ops = fused_projection_cp
        if isinstance(cp_group, dist_group_type):
            self.cp_size = get_distributed_world_size(cp_group)
            self.cp_rank = get_distributed_rank(cp_group)
        elif isinstance(cp_group, list):
            assert (
                cp_comm_type == "a2a+p2p"
            ), "Only cp_comm_type of a2a+p2p requires hierarchical CP groups!"
            assert (
                len(cp_group) == 2
            ), "cp_comm_type = a2a+p2p requires cp_group = [a2a_cp_group, p2p_cp_group]!"
            cp_size_a2a = get_distributed_world_size(cp_group[0])
            cp_rank_a2a = get_distributed_rank(cp_group[0])
            cp_size_p2p = get_distributed_world_size(cp_group[1])
            cp_rank_p2p = get_distributed_rank(cp_group[1])
            self.cp_size = cp_size_a2a * cp_size_p2p
            self.cp_rank = cp_size_a2a * cp_rank_p2p + cp_rank_a2a

        # Preserve the legacy child-setter call unless an experimental strategy is requested.
        load_balancing_kwargs = (
            {}
            if load_balancing_strategy is CPLoadBalancingStrategy.DUAL_CHUNK_SWAP
            else {"load_balancing_strategy": load_balancing_strategy}
        )
        # Deep iterate but skip self to avoid infinite recursion.
        for index, child in enumerate(self.modules()):
            if index == 0:
                continue
            if hasattr(child, "set_context_parallel_group"):
                child.set_context_parallel_group(
                    cp_group,
                    cp_global_ranks,
                    cp_stream,
                    cp_comm_type,
                    **load_balancing_kwargs,
                )

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]] = None,
        encoder_output: Optional[torch.Tensor] = None,
        attn_mask_type: Optional[str] = None,
        window_size: Optional[Tuple[int, int]] = None,
        bottom_right_diagonal: Optional[bool] = None,
        is_first_microbatch: Optional[bool] = None,
        checkpoint_core_attention: bool = False,
        inference_params: Optional[InferenceParams] = None,
        rotary_pos_emb: Optional[Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]] = None,
        core_attention_bias_type: str = "no_bias",
        core_attention_bias: Optional[torch.Tensor] = None,
        alibi_slopes: Optional[torch.Tensor] = None,
        cu_seqlens_q: Optional[torch.Tensor] = None,
        cu_seqlens_kv: Optional[torch.Tensor] = None,
        cu_seqlens_q_padded: Optional[torch.Tensor] = None,
        cu_seqlens_kv_padded: Optional[torch.Tensor] = None,
        max_seqlen_q: Optional[int] = None,
        max_seqlen_kv: Optional[int] = None,
        fast_zero_fill: bool = True,
        pad_between_seqs: Optional[bool] = None,
        thd_attention_policies: Optional[List[Dict[str, Any]]] = None,
        thd_attention_policy_dispatch: str = "auto",
        softcap: Optional[float] = None,
    ) -> Tuple[Union[torch.Tensor, None], ...]:
        r"""
        Forward propagation for MultiheadAttention layer.

        .. note::

            Argument :attr:`attention_mask` is only used when :attr:`attn_mask_type`
            includes ``"padding"`` or ``"arbitrary"``.

        Parameters
        ----------
        hidden_states : torch.Tensor
             Input tensor.
        attention_mask: Optional[Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]],
             default = None. Boolean tensor(s) used to mask out attention softmax input.
             It should be ``None`` for causal masks and ``"no_mask"``. For padding masks, it should be
             a single tensor of ``[batch_size, 1, 1, seqlen_q]`` for self-attention, and a tuple of
             two tensors of shapes ``[batch_size, 1, 1, seqlen_q]`` and ``[batch_size, 1, 1, seqlen_kv]``
             for cross-attention. For ``"arbitrary"`` mask, it should be of a shape broadcastable to
             ``[batch_size, num_heads, max_seqlen_q, max_seqlen_kv]``. A ``True`` value means
             the corresponding position is masked out and a ``False`` means that position
             is allowed to participate in attention.
        attn_mask_type: {'no_mask', 'padding', 'causal', 'padding_causal', 'causal_bottom_right',
                       'padding_causal_bottom_right','arbitrary'},
                       default = None
                       type of attention mask passed into softmax operation. By default,
                       causal masks are aligned to the top left corner of the softmax matrix.
                       When ``"bottom_right"`` is specified in the mask type, causal masks are
                       aligned to the bottom right corner.
        window_size: Optional[Tuple[int, int]], default = None
                    sliding window size for local attention.
        bottom_right_diagonal: Optional[bool], default = `None`
                              Align sliding window and ALiBi diagonal to the top left (`False`)
                              or bottom right (`True`) corner of the softmax matrix in the encoder.
                              If `None`, it will be set to `False` for `attn_mask_type` =
                              {`causal`, `padding_causal`} and `True` for other mask types.
        softcap: Optional[float], default = None
                    tanh logit softcapping value applied to the attention scores as
                    ``softcap * tanh(scores / softcap)``. A value of ``0.0`` disables
                    softcapping. When `None`, the value passed to the constructor is used.
        thd_attention_policies: Optional[List[Dict[str, Any]]], default = None
                              Per-sequence policies for packed THD attention. Passed through to
                              :class:`DotProductAttention`; do not also pass :attr:`attn_mask_type`
                              or :attr:`window_size`.
        thd_attention_policy_dispatch: {``"auto"``, ``"grouped"``}, default = ``"auto"``
                              Dispatch strategy for :attr:`thd_attention_policies`. Passed through
                              to :class:`DotProductAttention`.
        encoder_output : Optional[torch.Tensor], default = None
             Output of the encoder block to be fed into the decoder block if using
             ``layer_type="decoder"``.
        is_first_microbatch : {True, False, None}, default = None
                             During training using either gradient accumulation or
                             pipeline parallelism a minibatch of data is further split
                             into microbatches. Between the microbatches of the same minibatch
                             the model weights are not updated. Setting this parameter indicates
                             whether the current microbatch is the first in a minibatch or not.
                             When set, this parameter enables additional optimizations:

                             * during FP8 training, it allows caching of the FP8 versions of
                               the weights
                             * it also allows skipping gradient accumulation during the
                               first microbatch (since it is the first gradient being
                               produced)
        checkpoint_core_attention: bool, default = False
                                  If ``True``, forward activations for core attention are recomputed
                                  during the backward pass in order to save memory that would
                                  otherwise be occupied to store the forward activations until
                                  backprop.
        rotary_pos_emb: Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]], default = None
                       Embeddings for query and key tensors for applying rotary position
                       embedding. By default no input embedding is applied.
        core_attention_bias_type: str, default = "no_bias"
                    Bias type, {``"no_bias"``, ``"pre_scale_bias"``, ``"post_scale_bias"``, ``"alibi"``}
        core_attention_bias: Optional[torch.Tensor], default = None
                    Bias tensor for :math:`Q \cdot K^T`, shape ``[1, num_head, max_seqlen_q, max_seqlen_kv]``.
                    It should be ``None`` for ``"no_bias"`` and ``"alibi"`` bias types.
        alibi_slopes: Optional[torch.Tensor], default = None
                     ALiBi slopes in FP32 and shape ``[nheads]`` or ``[batch_size, nheads]``.
                     It adds a bias of ``(-alibi_slope * (i + seqlen_k - seqlen_q - j))``
                     to the attention score of query i and key j.
        cu_seqlens_q: Optional[torch.Tensor], default = None
                   Cumulative sum of sequence lengths (without offset) in a batch for ``query_layer``,
                   with shape ``[batch_size + 1]`` and dtype torch.int32.
        cu_seqlens_kv: Optional[torch.Tensor], default = None
                   Cumulative sum of sequence lengths (without offset) in a batch for ``key_layer``
                   and ``value_layer``, with shape ``[batch_size + 1]`` and dtype torch.int32.
        cu_seqlens_q_padded: Optional[torch.Tensor], default = None
                   Cumulative sum of sequence lengths (with offset) in a batch for ``query_layer``,
                   with shape ``[batch_size + 1]`` and dtype torch.int32.
        cu_seqlens_kv_padded: Optional[torch.Tensor], default = None
                   Cumulative sum of sequence lengths (with offset) in a batch for ``key_layer``
                   and ``value_layer``, with shape ``[batch_size + 1]`` and dtype torch.int32.
        max_seqlen_q: Optional[int], default = None
                      Maximum sequence length in ``query_layer``.
                      Calculated from ``cu_seqlens_q`` if not provided.
        max_seqlen_kv: Optional[int], default = None
                       Maximum sequence length in ``key_layer`` and ``value_layer``.
                       Calculated from ``cu_seqlens_kv`` if not provided.
        fast_zero_fill: bool, default = True
                    Whether to set output tensors to 0 or not before use.
        pad_between_seqs: Optional[bool], default = None
            If ``None``, inferred from qkv_format, cu_seqlens and cu_seqlens_padded.
            If ``True``, there are padding tokens between individual sequences in a packed batch.
        """
        # hidden_states: [sq, b, h]

        if thd_attention_policies is None:
            if attn_mask_type is None:
                attn_mask_type = self.attn_mask_type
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

        # softcap is not mask-specific, so resolve it outside the policy branch above.
        if softcap is None:
            softcap = self.softcap

        if (
            thd_attention_policies is None
            and "padding" in attn_mask_type
            and attention_mask is not None
        ):
            for mask in attention_mask:
                assert mask.dtype == torch.bool, "Attention mask must be in boolean type!"

        assert (
            core_attention_bias_type in AttnBiasTypes
        ), f"core_attention_bias_type {core_attention_bias_type} is not supported!"

        projection_ops = _projection_ops
        projection_cp_fusion_plan = None
        if (
            projection_ops is not None
            and self.core_attention.cp_comm_type == "a2a"
            and projection_ops._group_mask(self.core_attention.cp_group)
        ):
            projection_cp_fusion_plan = projection_ops.prepare_projection_cp_fusion(
                self,
                hidden_states,
                eligible_call=(
                    not checkpoint_core_attention
                    and thd_attention_policies is None
                    and not pad_between_seqs
                    and softcap == 0.0
                    and core_attention_bias_type == "no_bias"
                    # The fused path uses the mask's default window. A different
                    # explicit window must retain the native attention path.
                    and window_size in (None, (-1, 0) if "causal" in attn_mask_type else (-1, -1))
                    and all(
                        value is None
                        for value in (
                            attention_mask,
                            encoder_output,
                            inference_params,
                            core_attention_bias,
                            alibi_slopes,
                        )
                    )
                ),
                rotary_pos_emb=rotary_pos_emb,
                attn_mask_type=attn_mask_type,
                cu_seqlens_q=cu_seqlens_q,
                cu_seqlens_kv=cu_seqlens_kv,
                cu_seqlens_q_padded=cu_seqlens_q_padded,
                cu_seqlens_kv_padded=cu_seqlens_kv_padded,
                max_seqlen_q=max_seqlen_q,
                max_seqlen_kv=max_seqlen_kv,
            )
            if projection_cp_fusion_plan is not None:
                max_seqlen_q, max_seqlen_kv = projection_cp_fusion_plan.maxima
                pad_between_seqs = False
                if projection_cp_fusion_plan.cu is not None and cu_seqlens_q_padded is None:
                    cu_seqlens_q_padded, cu_seqlens_kv_padded = cu_seqlens_q, cu_seqlens_kv

        # =================================================
        # Pre-allocate memory for key-value cache for inference
        # =================================================

        if (
            inference_params is not None
            and self.layer_number not in inference_params.cache_manager.cache
        ):
            inference_params.allocate_memory(self.layer_number)

        # ======================
        # Query, Key, and Value
        # ======================

        fp8 = FP8GlobalStateManager.is_fp8_enabled()
        custom_recipe = False
        if _dpa_fp8_recipe == "":
            fp8_recipe = FP8GlobalStateManager.get_fp8_recipe()
            custom_recipe = fp8_recipe.custom()
            fp8_dpa = fp8_recipe.fp8_dpa
            fp8_mha = fp8_recipe.fp8_mha
            float8_current_scaling = fp8_recipe.float8_current_scaling()
            mxfp8_scaling = fp8_recipe.mxfp8()
            if fp8 and custom_recipe and fp8_mha:
                # Wire every boundary this CustomRecipe may quantize before
                # DPA materializes its recipe state. Some quantizer families
                # disable the corresponding output below, but pre-wiring avoids
                # rebuilding that state after inspecting its canonical QKV slot.
                self._update_output_quantizer_roles(
                    rotary_pos_emb is None,
                    True,
                    True,
                )
                float8_current_scaling, mxfp8_scaling = (
                    self.core_attention.get_qkv_quantization_capabilities()
                )
        else:
            fp8_dpa = _dpa_fp8_recipe_dpa
            fp8_mha = _dpa_fp8_recipe_mha
            float8_current_scaling = _dpa_fp8_recipe == "Float8CurrentScaling"
            mxfp8_scaling = _dpa_fp8_recipe == "MXFP8BlockScaling"

        # QKV Gemm: do not produce FP8 output when fp8_mha = True if
        # 1. RoPE is on: RoPE is only implemented in F16 currently
        # 2. FP8CS recipe: due to cuBLAS limitation, FP8CS Gemms can not produce FP8 output
        # 3. MXFP8 recipe: QKV Gemm produces QKV in bs(hd), sb(hd), t(hd) shapes, quantization of which would be along
        # s/b/t and (hd) dimensions, whereas MXFP8 attention requires quantization along s and d, e.g. bhsd, sbhd, thd
        qkv_fp8_output = (
            fp8
            and fp8_mha
            and rotary_pos_emb is None
            and not float8_current_scaling
            and not mxfp8_scaling
        )
        # DPA: produce FP8 output to take advantage of O amax from DPA; Projection Gemm can take FP8 or F16 inputs
        # 1. FP8DS/FP8CS recipe: produce FP8 output
        # 2. MXFP8 recipe: produce F16 output; again, due to quantization dimensions mismatch
        # For CustomRecipe, fp8_dpa only controls DPA-internal quantization.
        # External MHA boundary tensors become FP8 only when fp8_mha is enabled.
        dpa_fp8_output_enabled = fp8_mha if custom_recipe else (fp8_dpa or fp8_mha)
        dpa_fp8_output = fp8 and dpa_fp8_output_enabled and not mxfp8_scaling
        # Projection Gemm: match DPA output except
        # 1. FP8CS recipe: produce F16 grads; again, due to cuBLAS limitation
        proj_fp8_grad = dpa_fp8_output and not float8_current_scaling

        # Custom fp8_mha boundaries were wired before DPA recipe-state setup so
        # querying its canonical QKV quantizer cannot trigger a second build.
        if not (fp8 and custom_recipe and fp8_mha and _dpa_fp8_recipe == ""):
            self._update_output_quantizer_roles(qkv_fp8_output, proj_fp8_grad, dpa_fp8_output)

        # Packed pass-through to DotProductAttention: the fused QKV/KV projection
        # already produces one packed buffer, which DPA accepts directly via its
        # declarative qkv_layer/kv_layer arguments (deriving q/k/v as zero-copy
        # views and skipping pointer-based layout detection). Only possible when
        # no per-tensor operation (RoPE, QK normalization, KV caching, CPU
        # offloading) needs the individual q/k/v slices.
        packed_dpa_eligible = (
            rotary_pos_emb is None
            and self.q_norm is None
            and self.k_norm is None
            and inference_params is None
            and not is_cpu_offload_enabled()
        )
        packed_qkv_layer = None
        packed_kv_layer = None
        packed_interleave_dim = -3

        layernorm_output = None
        if self.attention_type == "self":
            # Attention heads [sq, b, h] --> [sq, b, ng * (np/ng + 2) * hn]
            qkv_proj_module = self.layernorm_qkv if self.input_layernorm else self.qkv
            if (
                projection_cp_fusion_plan is not None
                and projection_cp_fusion_plan.qkv_proj is not None
            ):
                rows = projection_cp_fusion_plan.local_rows(hidden_states)
                if self.input_layernorm:
                    mixed_x_layer, normalized = projection_ops.layernorm_linear_with_cp_a2a(
                        qkv_proj_module, rows, projection_cp_fusion_plan.qkv_proj
                    )
                    if self.return_layernorm_output:
                        layernorm_output = projection_cp_fusion_plan.restore_output(normalized)
                else:
                    mixed_x_layer = projection_ops.linear_with_cp_a2a(
                        qkv_proj_module, rows, projection_cp_fusion_plan.qkv_proj
                    )
            else:
                mixed_x_layer = qkv_proj_module(
                    hidden_states,
                    is_first_microbatch=is_first_microbatch,
                    fp8_output=qkv_fp8_output,
                )
                if self.input_layernorm and self.return_layernorm_output:
                    mixed_x_layer, layernorm_output = mixed_x_layer

                if projection_cp_fusion_plan is not None:
                    mixed_x_layer = projection_cp_fusion_plan.exchange_native_qkv(
                        mixed_x_layer, self.qkv_weight_interleaved
                    )
            if projection_cp_fusion_plan is not None:
                mixed_x_layer = projection_cp_fusion_plan.to_attention_order(mixed_x_layer)

            # The exchanged projection contains complete KV groups (queries, K, V) for this rank.
            local_gqa_groups = self.num_gqa_groups_per_partition // (
                projection_cp_fusion_plan.cp if projection_cp_fusion_plan is not None else 1
            )
            effective_interleaved = (
                projection_cp_fusion_plan is not None or self.qkv_weight_interleaved
            )
            num_queries_per_key_value = (
                self.num_attention_heads_per_partition // self.num_gqa_groups_per_partition
            )
            if effective_interleaved:
                # [sq, b, ng * (np/ng + 2) * hn] --> [sq, b, ng, (np/ng + 2), hn]
                new_tensor_shape = mixed_x_layer.size()[:-1] + (
                    local_gqa_groups,
                    (num_queries_per_key_value + 2),
                    self.hidden_size_per_attention_head,
                )
                # split along second last dimension
                split_dim = -2
            else:
                # [sq, b, ng * (np/ng + 2) * hn] --> [sq, b, (np/ng + 2), ng, hn]
                new_tensor_shape = mixed_x_layer.size()[:-1] + (
                    (num_queries_per_key_value + 2),
                    local_gqa_groups,
                    self.hidden_size_per_attention_head,
                )
                # split along third last dimension
                split_dim = -3

            mixed_x_layer = mixed_x_layer.view(*new_tensor_shape)

            if (
                num_queries_per_key_value == 1
                and packed_dpa_eligible
                and not isinstance(mixed_x_layer, QuantizedTensorStorage)
            ):
                # np == ng: the projection output is a uniform 3-interleave
                # ([.., h, 3, d] interleaved / [.., 3, h, d] otherwise), which
                # DotProductAttention accepts directly as a declared packed
                # qkv_layer -- no slicing here, no layout detection there.
                packed_qkv_layer = mixed_x_layer
                packed_interleave_dim = split_dim
                query_layer = None
                key_layer = None
                value_layer = None
            else:
                # qkv_weight_interleaved:
                #  [sq, b, ng, (np/ng + 2), hn]
                #  --> [sq, b, ng, np/ng, hn], [sq, b, ng, 1, hn], [sq, b, ng, 1, hn]
                # not qkv_weight_interleaved:
                #  [sq, b, (np/ng + 2), ng, hn]
                #  --> [sq, b, np/ng, np, hn], [sq, b, 1, ng, hn], [sq, b, 1, ng, hn]
                query_layer, key_layer, value_layer = SplitAlongDim.apply(
                    mixed_x_layer, split_dim, (num_queries_per_key_value, 1, 1)
                )

                if self.qkv_format == "thd":
                    query_layer, key_layer, value_layer = (
                        x.reshape(x.size(0), -1, self.hidden_size_per_attention_head)
                        for x in (query_layer, key_layer, value_layer)
                    )
                else:
                    # query: -> [sq, b, np, hn]
                    # key, value: -> [sq, b, ng, hn]
                    query_layer, key_layer, value_layer = (
                        x.reshape(x.size(0), x.size(1), -1, self.hidden_size_per_attention_head)
                        for x in (query_layer, key_layer, value_layer)
                    )
        elif self.attention_type == "cross":
            # Attention heads [sk, b, h] --> [sk, b, (ng * 2 * hn)]
            mixed_kv_layer = self.key_value(
                encoder_output,
                is_first_microbatch=is_first_microbatch,
                fp8_output=qkv_fp8_output,
            )

            if self.qkv_weight_interleaved:
                # [sq, b, (ng * 2 * hn)] --> [sq, b, ng, 2 * hn]
                new_tensor_shape = mixed_kv_layer.size()[:-1] + (
                    self.num_gqa_groups_per_partition,
                    2 * self.hidden_size_per_attention_head,
                )
                # split along last dimension
                split_dim = -1
            else:
                # [sq, b, (ng * 2 * hn)] --> [sq, b, 2 * ng, hn]
                new_tensor_shape = mixed_kv_layer.size()[:-1] + (
                    2 * self.num_gqa_groups_per_partition,
                    self.hidden_size_per_attention_head,
                )
                # split along second last dimension
                split_dim = -2

            mixed_kv_layer = mixed_kv_layer.view(*new_tensor_shape)

            if packed_dpa_eligible and not isinstance(mixed_kv_layer, QuantizedTensorStorage):
                # Declare the packed KV to DotProductAttention instead of
                # slicing it: expose the 2-interleave as its own dimension.
                if self.qkv_weight_interleaved:
                    # [.., ng, 2 * hn] --> [.., ng, 2, hn]
                    packed_kv_shape = mixed_kv_layer.size()[:-1] + (
                        2,
                        self.hidden_size_per_attention_head,
                    )
                    packed_interleave_dim = -2
                else:
                    # [.., 2 * ng, hn] --> [.., 2, ng, hn]
                    packed_kv_shape = mixed_kv_layer.size()[:-2] + (
                        2,
                        self.num_gqa_groups_per_partition,
                        self.hidden_size_per_attention_head,
                    )
                    packed_interleave_dim = -3
                packed_kv_layer = mixed_kv_layer.view(*packed_kv_shape)
                key_layer = None
                value_layer = None
            else:
                # mixed_kv_layer --> 2 [sk, b, ng, hn]
                key_layer, value_layer = SplitAlongDim.apply(
                    mixed_kv_layer,
                    split_dim,
                    mixed_kv_layer.shape[split_dim] // 2,
                )
                key_layer, value_layer = (
                    x.reshape(
                        x.size(0),
                        x.size(1),
                        -1,
                        self.hidden_size_per_attention_head,
                    )
                    for x in (key_layer, value_layer)
                )

                if self.qkv_format == "thd":
                    key_layer, value_layer = (
                        x.reshape(x.size(0), -1, self.hidden_size_per_attention_head)
                        for x in (key_layer, value_layer)
                    )
                else:
                    # key, value: -> [sq, b, ng, hn]
                    key_layer, value_layer = (
                        x.reshape(x.size(0), x.size(1), -1, self.hidden_size_per_attention_head)
                        for x in (key_layer, value_layer)
                    )

            # Attention head [sq, b, h] --> [sq, b, hp]
            if self.input_layernorm:
                layernorm_query_outputs = self.layernorm_query(
                    hidden_states,
                    is_first_microbatch=is_first_microbatch,
                    fp8_output=qkv_fp8_output,
                )
                if self.return_layernorm_output:
                    query_layer, layernorm_output = layernorm_query_outputs
                else:
                    query_layer = layernorm_query_outputs
            else:
                query_layer = self.query_layer(
                    hidden_states,
                    is_first_microbatch=is_first_microbatch,
                    fp8_output=qkv_fp8_output,
                )

            # [sq, b, hp] --> [sq, b, np, hn]
            new_tensor_shape = query_layer.size()[:-1] + (
                self.num_attention_heads_per_partition,
                self.hidden_size_per_attention_head,
            )
            query_layer = query_layer.view(*new_tensor_shape)

        # ===========================
        # Apply normalization to query and key tensors (before RoPE if configured)
        # ===========================

        if self.q_norm is not None and self.qk_norm_before_rope:
            query_layer = self.q_norm(query_layer)
            key_layer = self.k_norm(key_layer)

        # ======================================================
        # Apply relative positional encoding (rotary embedding)
        # ======================================================

        if rotary_pos_emb is not None:
            assert not isinstance(query_layer, Float8Tensor) and not isinstance(
                key_layer, Float8Tensor
            ), "RoPE is not supported for Float8Tensors!"
            # duplicate the pos_emb for self attention
            if not isinstance(rotary_pos_emb, tuple):
                rotary_pos_emb = (rotary_pos_emb,) * 2

            q_pos_emb, k_pos_emb = rotary_pos_emb

            # Applyig RoPE for inference needs start positions of sequences
            # for each iteration.
            sequence_start_positions = (
                inference_params.get_seqlens_pre_step() if inference_params is not None else None
            )

            if pad_between_seqs:
                rotary_pos_cu_seq_lens_q = cu_seqlens_q_padded
                rotary_pos_cu_seq_lens_kv = cu_seqlens_kv_padded
            else:
                rotary_pos_cu_seq_lens_q = cu_seqlens_q
                rotary_pos_cu_seq_lens_kv = cu_seqlens_kv

            query_layer = apply_rotary_pos_emb(
                query_layer,
                q_pos_emb,
                self.qkv_format,
                fused=True,
                cu_seqlens=rotary_pos_cu_seq_lens_q,
                cp_size=1 if projection_cp_fusion_plan is not None else self.cp_size,
                cp_rank=0 if projection_cp_fusion_plan is not None else self.cp_rank,
                start_positions=sequence_start_positions,
                interleaved=self.rotary_pos_interleaved,
            )
            key_layer = apply_rotary_pos_emb(
                key_layer,
                k_pos_emb,
                self.qkv_format,
                fused=True,
                cu_seqlens=rotary_pos_cu_seq_lens_kv,
                cp_size=1 if projection_cp_fusion_plan is not None else self.cp_size,
                cp_rank=0 if projection_cp_fusion_plan is not None else self.cp_rank,
                start_positions=sequence_start_positions,
                interleaved=self.rotary_pos_interleaved,
            )

        # ===========================
        # Apply normalization to query and key tensors (after RoPE if not applied before)
        # ===========================

        if self.q_norm is not None and not self.qk_norm_before_rope:
            query_layer = self.q_norm(query_layer)
            key_layer = self.k_norm(key_layer)

        # ===========================
        # Core attention computation
        # ===========================
        if is_cpu_offload_enabled():
            start_offload(query_layer, key_layer, value_layer, offload_base_tensor=True)
        context_layer = self.core_attention(
            query_layer,
            key_layer,
            value_layer,
            qkv_format=self.qkv_format,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_kv=cu_seqlens_kv,
            cu_seqlens_q_padded=cu_seqlens_q_padded,
            cu_seqlens_kv_padded=cu_seqlens_kv_padded,
            max_seqlen_q=max_seqlen_q,
            max_seqlen_kv=max_seqlen_kv,
            attention_mask=attention_mask,
            attn_mask_type=attn_mask_type,
            window_size=window_size,
            softcap=softcap,
            bottom_right_diagonal=bottom_right_diagonal,
            thd_attention_policies=thd_attention_policies,
            thd_attention_policy_dispatch=thd_attention_policy_dispatch,
            checkpoint_core_attention=checkpoint_core_attention,
            core_attention_bias_type=core_attention_bias_type,
            core_attention_bias=core_attention_bias,
            alibi_slopes=alibi_slopes,
            fast_zero_fill=fast_zero_fill,
            inference_params=inference_params,
            pad_between_seqs=pad_between_seqs,
            fp8_output=dpa_fp8_output,
            qkv_layer=packed_qkv_layer,
            kv_layer=packed_kv_layer,
            qkv_interleave_dim=packed_interleave_dim,
            is_gemm_a2a_fused=projection_cp_fusion_plan is not None,
        )

        # ===================
        # Output. [sq, b, h]
        # ===================
        out_proj_module = self.proj
        if projection_cp_fusion_plan is not None:
            context_layer = projection_cp_fusion_plan.to_output_projection_order(context_layer)
        if projection_cp_fusion_plan is not None and projection_cp_fusion_plan.out_proj is not None:
            attention_output = projection_ops.linear_with_cp_a2a(
                out_proj_module, context_layer, projection_cp_fusion_plan.out_proj
            )
            attention_output = projection_cp_fusion_plan.restore_output(attention_output)
            attention_bias = None
        else:
            if projection_cp_fusion_plan is not None:
                context_layer = projection_cp_fusion_plan.native_output_input(context_layer)
            projection_output = out_proj_module(
                context_layer, is_first_microbatch=is_first_microbatch, fp8_grad=proj_fp8_grad
            )
            if self.return_bias:
                attention_output, attention_bias = projection_output
            else:
                attention_output, attention_bias = projection_output, None
        outputs = (attention_output,)
        if self.return_bias:
            outputs += (attention_bias,)
        if self.input_layernorm and self.return_layernorm_output:
            outputs += (layernorm_output,)
        return outputs if len(outputs) > 1 else outputs[0]
