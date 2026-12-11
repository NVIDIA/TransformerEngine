# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Multi-Latent Attention (MLA) block as used in DeepSeekV3."""

import math
from typing import Optional, Union

import torch

from transformer_engine.pytorch.module import Linear, LayerNormLinear
from transformer_engine.pytorch.attention import DotProductAttention
from transformer_engine.pytorch.distributed import allreduce, get_distributed_world_size
from transformer_engine.pytorch.attention.rope import (
    apply_mla_rope_kv,
    apply_mla_rope_q,
    build_mla_rope_tables,
    yarn_mscale,
)

__all__ = ["MultiLatentAttention"]


class _ReduceGrad(torch.autograd.Function):
    """Replicate an input across TP ranks and sum its gradients."""

    @staticmethod
    def forward(ctx, inp, tp_group):
        """Return the replicated input unchanged."""
        ctx.tp_group = tp_group
        return inp

    @staticmethod
    def backward(ctx, grad_output):
        """Sum gradients from each rank's attention heads."""
        grad_input = grad_output.clone(memory_format=torch.contiguous_format)
        grad_input, _ = allreduce(grad_input, ctx.tp_group)
        return grad_input, None


class MultiLatentAttention(torch.nn.Module):
    """
    Multi-Latent Attention as used in DeepSeekV3.

    Queries and key-values are projected through low-rank latents
    (``q_lora_rank``, ``kv_lora_rank``); RMSNorm on each latent is fused into
    the up-projection (:class:`LayerNormLinear` with RMSNorm). Each query/key
    head is split into a ``qk_nope_head_dim`` part and a ``qk_rope_head_dim``
    part; RoPE is applied only to the rope part, and the key rope part comes
    from a single shared head broadcast to all heads. Attention runs through
    :class:`DotProductAttention` with asymmetric head dims
    ``kv_channels=(qk_nope_head_dim + qk_rope_head_dim, v_head_dim)``, which
    supports the cuDNN fused attention backend.

    RoPE uses the fused MLA kernels from
    :mod:`transformer_engine.pytorch.attention.rope` (single-pass key/value
    assembly); the rope slice follows
    the DeepSeekV3 checkpoint convention (interleaved weights, NeoX output).

    Parameters
    ----------
    hidden_size : int
                 size of each input sample.
    num_attention_heads : int
                         number of attention heads.
    q_lora_rank : int, default = 1536
                 rank of the query latent.
    kv_lora_rank : int, default = 512
                  rank of the key-value latent.
    qk_nope_head_dim : int, default = 128
                      per-head dim of the non-rotary query/key part.
    qk_rope_head_dim : int, default = 64
                      per-head dim of the rotary query/key part.
    v_head_dim : int, default = 128
                per-head dim of the values.
    attention_dropout : float, default = 0.0
                       dropout probability on attention scores.
    attn_mask_type : str, default = "causal"
                    attention mask type passed to :class:`DotProductAttention`.
    layernorm_epsilon : float, default = 1e-6
                       epsilon of the latent RMSNorms (matches DeepSeekV3).
    rotary_base : float, default = 10000.0
                 RoPE base.
    rope_scaling_factor : float, optional
                         YaRN context-extension factor; ``None`` disables YaRN.
    original_max_position_embeddings : int, default = 4096
                                      pre-extension context length (YaRN).
    beta_fast : float, default = 32.0
               YaRN high-frequency rotation bound.
    beta_slow : float, default = 1.0
               YaRN low-frequency rotation bound.
    mscale : float, default = 1.0
            YaRN mscale of the rope part.
    mscale_all_dim : float, default = 0.0
                    YaRN mscale of all dims; sets the default softmax scale to
                    ``m**2 / sqrt(qk head dim)`` with ``m = 0.1 * mscale_all_dim * ln(factor) + 1``.
    softmax_scale : float, optional
                   softmax scale; defaults to ``1/sqrt(qk head dim)`` (times the YaRN
                   ``m**2`` when YaRN is enabled).
    qkv_format : str, default = "sbhd"
                layout of the input/output tensors.
    params_dtype : torch.dtype, optional
                  dtype of module parameters.
    tp_group : ProcessGroup, optional
              tensor-parallel process group for the up/output projections.
    tp_size : int, default = 1
             tensor-parallel world size.
    device : Union[torch.device, str], default = "cuda"
            device on which module parameters are allocated.
    """

    def __init__(
        self,
        hidden_size: int,
        num_attention_heads: int,
        q_lora_rank: int = 1536,
        kv_lora_rank: int = 512,
        qk_nope_head_dim: int = 128,
        qk_rope_head_dim: int = 64,
        v_head_dim: int = 128,
        attention_dropout: float = 0.0,
        attn_mask_type: str = "causal",
        layernorm_epsilon: float = 1e-6,
        rotary_base: float = 10000.0,
        rope_scaling_factor: Optional[float] = None,
        original_max_position_embeddings: int = 4096,
        beta_fast: float = 32.0,
        beta_slow: float = 1.0,
        mscale: float = 1.0,
        mscale_all_dim: float = 0.0,
        softmax_scale: Optional[float] = None,
        qkv_format: str = "sbhd",
        params_dtype: Optional[torch.dtype] = None,
        tp_group: Optional[torch.distributed.ProcessGroup] = None,
        tp_size: int = 1,
        device: Union[torch.device, str] = "cuda",
    ) -> None:
        super().__init__()

        if tp_group is not None:
            tp_size = get_distributed_world_size(tp_group)
        if qkv_format not in ("sbhd", "bshd"):
            raise ValueError("MultiLatentAttention supports sbhd/bshd formats.")
        if num_attention_heads % tp_size != 0:
            raise ValueError("num_attention_heads must be divisible by tp_size.")
        if qk_rope_head_dim <= 0 or qk_rope_head_dim % 2 != 0:
            raise ValueError("qk_rope_head_dim must be a positive even integer.")

        self.qkv_format = qkv_format
        self.num_attention_heads = num_attention_heads
        self.num_attention_heads_per_partition = num_attention_heads // tp_size
        self.qk_nope_head_dim = qk_nope_head_dim
        self.qk_rope_head_dim = qk_rope_head_dim
        self.qk_head_dim = qk_nope_head_dim + qk_rope_head_dim
        self.v_head_dim = v_head_dim
        self.kv_lora_rank = kv_lora_rank

        common = {"bias": False, "params_dtype": params_dtype, "device": device}
        tp = {"tp_group": tp_group, "tp_size": tp_size}

        self.q_down_proj = Linear(hidden_size, q_lora_rank, **common)
        self.q_up_proj = LayerNormLinear(
            q_lora_rank,
            num_attention_heads * self.qk_head_dim,
            normalization="RMSNorm",
            eps=layernorm_epsilon,
            parallel_mode="column" if tp_size > 1 else None,
            **tp,
            **common,
        )
        self.kv_down_proj = Linear(hidden_size, kv_lora_rank + qk_rope_head_dim, **common)
        self.kv_up_proj = LayerNormLinear(
            kv_lora_rank,
            num_attention_heads * (qk_nope_head_dim + v_head_dim),
            normalization="RMSNorm",
            eps=layernorm_epsilon,
            parallel_mode="column" if tp_size > 1 else None,
            **tp,
            **common,
        )
        self.out_proj = Linear(
            num_attention_heads * v_head_dim,
            hidden_size,
            parallel_mode="row" if tp_size > 1 else None,
            **tp,
            **common,
        )

        self.rotary_base = rotary_base
        self._yarn_kwargs = {
            "scaling_factor": rope_scaling_factor,
            "original_max_position_embeddings": original_max_position_embeddings,
            "beta_fast": beta_fast,
            "beta_slow": beta_slow,
            "mscale": mscale,
            "mscale_all_dim": mscale_all_dim,
        }
        self._rope_tables: Optional[tuple] = None

        if softmax_scale is None and rope_scaling_factor is not None:
            m = yarn_mscale(rope_scaling_factor, mscale_all_dim)
            softmax_scale = m * m / math.sqrt(self.qk_head_dim)
        self.softmax_scale = softmax_scale

        self.core_attention = DotProductAttention(
            num_attention_heads,
            kv_channels=(self.qk_head_dim, v_head_dim),
            attention_dropout=attention_dropout,
            qkv_format=qkv_format,
            attn_mask_type=attn_mask_type,
            softmax_scale=softmax_scale,
            tp_group=tp_group,
            tp_size=tp_size,
        )

    def _rope_tables_for(self, seq_len: int, device: torch.device):
        if (
            self._rope_tables is None
            or self._rope_tables[0].shape[0] < seq_len
            or self._rope_tables[0].device != device
        ):
            with torch.inference_mode(False), torch.no_grad():
                self._rope_tables = build_mla_rope_tables(
                    seq_len,
                    self.qk_rope_head_dim,
                    base=self.rotary_base,
                    device=device,
                    **self._yarn_kwargs,
                )
        cos, sin = self._rope_tables
        return cos[:seq_len], sin[:seq_len]

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        attn_mask_type: Optional[str] = None,
    ) -> torch.Tensor:
        """
        Parameters
        ----------
        hidden_states : torch.Tensor
                       input of shape ``[sq, b, h]`` (sbhd) or ``[b, sq, h]`` (bshd).
        attention_mask : torch.Tensor, optional
                        boolean mask passed to :class:`DotProductAttention`.
        attn_mask_type : str, optional
                        override of the constructor's mask type.
        """
        seq_dim = 0 if self.qkv_format == "sbhd" else 1
        seq_len = hidden_states.shape[seq_dim]
        heads = self.num_attention_heads_per_partition

        q = self.q_up_proj(self.q_down_proj(hidden_states))
        q = q.view(*q.shape[:-1], heads, self.qk_head_dim)

        kv_down = self.kv_down_proj(hidden_states)
        kv_latent, k_pos = torch.split(kv_down, [self.kv_lora_rank, self.qk_rope_head_dim], dim=-1)
        if self.kv_up_proj.tp_size > 1:
            # k_pos is shared across TP ranks; its attention gradients must be summed.
            k_pos = _ReduceGrad.apply(k_pos, self.kv_up_proj.tp_group)
        kv = self.kv_up_proj(kv_latent)
        kv = kv.view(*kv.shape[:-1], heads, self.qk_nope_head_dim + self.v_head_dim)

        cos, sin = self._rope_tables_for(seq_len, hidden_states.device)
        q = apply_mla_rope_q(
            q,
            head_dim_nope=self.qk_nope_head_dim,
            head_dim_rope=self.qk_rope_head_dim,
            cos_table=cos,
            sin_table=sin,
            tensor_format=self.qkv_format,
        )
        k, v = apply_mla_rope_kv(
            kv,
            k_pos.unsqueeze(-2),
            head_dim_nope=self.qk_nope_head_dim,
            head_dim_rope=self.qk_rope_head_dim,
            head_dim_v=self.v_head_dim,
            cos_table=cos,
            sin_table=sin,
            tensor_format=self.qkv_format,
        )

        context = self.core_attention(
            q,
            k,
            v,
            attention_mask=attention_mask,
            qkv_format=self.qkv_format,
            attn_mask_type=attn_mask_type,
        )
        return self.out_proj(context)
