# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.
"""Per-device FFI calls for the EP/GEMM overlap (FusedMoE) path.

Each function wraps one ``nvte_ep_*_gemm_*`` call of ``ep_gemm.h``: an NCCL EP dispatch or combine
overlapped with the CuTeDSL grouped GEMMs through device readiness signals, on XLA's stream.
They take and return *per-device* arrays and must be called inside ``shard_map`` (all mesh axes
manual), one call per device, in the same order on every rank.

Operands: a ``jax.Array`` is BF16; a TE :class:`~transformer_engine.jax.quantize.ScaledTensor`
is MXFP8 (``ScalingMode.MXFP8_1D_SCALING``, E4M3 data, E8M0 scales per 32 elements), and its data,
``scale_inv`` and scaling mode are what the call passes. Every quantized operand of a call shares
one scaling mode; the MXFP8-only outputs are zero-size under BF16. A ``ScaledTensor2x`` gives the
rowwise or columnwise tensor the call reads; a grouped tensor (from ``grouped_quantize``) its data
in its original shape, with its scales' padding tail dropped. MXFP8 operand forms follow
``ep_gemm.h``: tokens, received rows and dY carry compact rowwise scales ``[rows, cols / 32]``;
weights and GEMM inputs/outputs carry GEMM-swizzled scales; the backward reads the weights
columnwise.

The expert layout outputs are int32: per-expert row counts ``[E]``, the expert token offsets in
rows ``[E + 1]`` (expert 0's start, then each expert's padded row end; rows, not elements) and the
receive total ``[1]``.

Shapes (per device): T local tokens, K top-k, R recv capacity, E local experts, H hidden, F FFN.
FC1 weights are ``[E, 2F, H]`` with gate/up in alternating 32-row blocks
(:func:`transformer_engine.jax.cpp_extensions.pack_gated_activation_pair` on ``[E, H, 2F]`` then
transpose), FC2 weights are ``[E, H, F]``.
"""

import functools
import math

import jax
import jax.numpy as jnp
from jax import ffi

import transformer_engine_jax

from .misc import jax_dtype_to_te_dtype
from ..quantize import (
    GroupedScaledTensor1x,
    ScaledTensor,
    ScaledTensor1x,
    ScaledTensor2x,
    ScalingMode,
)

__all__ = [
    "ep_overlap_prepare",
    "ep_dispatch_gemm_fwd",
    "ep_combine_gemm_fwd",
    "ep_combine_gemm_bwd",
    "ep_dispatch_gemm_bwd",
]


@functools.lru_cache(maxsize=None)
def ep_overlap_prepare(
    hidden,
    ffn,
    num_local_experts,
    recv_capacity,
    top_k,
    alignment,
    topk_idx_dtype=jnp.int32,
    mxfp8=False,
):
    """Workspace bytes for every overlap call of a layer (``nvte_ep_overlap_workspace_size``).

    Runs at trace time, once per layer configuration and EP group (``ep_finalize`` clears the
    cache), after ep_bootstrap. The calls compile their CuTeDSL GEMMs on first use; TE's kernel
    cache lets one thread compile a kernel while the others wait, so XLA's per-device threads of a
    process may reach that first use together."""
    args = {
        "hidden_dim": int(hidden),
        "ffn_dim": int(ffn),
        "num_local_experts": int(num_local_experts),
        "recv_capacity": int(recv_capacity),
        "with_weight_grad": True,
        "top_k": int(top_k),
        "dispatch_output_per_expert_alignment": int(alignment),
        "topk_idx_dtype": int(jax_dtype_to_te_dtype(jnp.dtype(topk_idx_dtype))),
    }
    return int(
        transformer_engine_jax.ep_overlap_prepare(mxfp8=bool(mxfp8), **args)
    )  # workspace bytes


_E4M3 = jnp.float8_e4m3fn
_E8M0 = jnp.float8_e8m0fnu


def _attrs(top_k, alignment, topk_idx_dtype, scaling_mode):
    """The overlap handlers' attributes (TE/JAX GEMM style: ``scaling_mode`` as its int value)."""
    if scaling_mode not in (ScalingMode.NO_SCALING, ScalingMode.MXFP8_1D_SCALING):
        raise ValueError(f"EP overlap supports NO_SCALING or MXFP8_1D_SCALING, got {scaling_mode}")
    return {
        "top_k": int(top_k),
        "dispatch_output_per_expert_alignment": int(alignment),
        "topk_idx_dtype": int(jax_dtype_to_te_dtype(jnp.dtype(topk_idx_dtype))),
        "scaling_mode": int(scaling_mode.value),
    }


def _sds(shape, dtype):
    return jax.ShapeDtypeStruct(tuple(int(s) for s in shape), dtype)


def _no_scales():
    """The zero-size scales of a BF16 operand."""
    return jnp.zeros((0,), _E8M0)


def _operand(t, name, colwise=False, swizzled=None):
    """(data, scale_inv, scaling_mode) of an overlap operand.

    A ``jax.Array`` is BF16: no scales. A ``ScaledTensor2x`` gives its rowwise or (``colwise``)
    columnwise tensor. A grouped tensor gives its data in its original shape. The scales are flat,
    without the padding tail of a grouped allocation, in the layout the call reads (``swizzled``:
    a grouped tensor must say it holds GEMM-swizzled scales)."""
    if not isinstance(t, ScaledTensor):
        return t, _no_scales(), ScalingMode.NO_SCALING
    if isinstance(t, ScaledTensor2x):
        t = t.colwise_tensor if colwise else t.rowwise_tensor
    if not isinstance(t, ScaledTensor1x) or t.is_colwise != colwise:
        raise ValueError(
            f"EP overlap: {name} must be a {'columnwise' if colwise else 'rowwise'} ScaledTensor"
        )
    data = t.data
    if isinstance(t, GroupedScaledTensor1x):
        data = data.reshape(t.original_shape)
        if swizzled is not None and t.pre_swizzled != swizzled:
            raise ValueError(
                f"EP overlap: {name} needs {'GEMM-swizzled' if swizzled else 'compact'} scales"
            )
    if t.scaling_mode != ScalingMode.MXFP8_1D_SCALING:
        raise ValueError(
            f"EP overlap supports BF16 or MXFP8_1D_SCALING operands, got {t.scaling_mode} ({name})"
        )
    return data, t.scale_inv.reshape(-1)[: math.prod(data.shape) // 32], t.scaling_mode


def _scaling_mode(*modes):
    """The one scaling mode of a call's operands."""
    if len(set(modes)) != 1:
        raise ValueError(f"EP overlap: the operands of a call mix scaling modes {set(modes)}")
    return modes[0]


def ep_dispatch_gemm_fwd(topk_idx, tokens, topk_weights, w1, *, recv_capacity, alignment):
    """Dispatch || FC1 + SwiGLU. tokens [T,H] (MXFP8: rowwise, compact scales); w1 [E,2F,H] (MXFP8:
    rowwise, swizzled scales). Returns (recv_tokens [R,H], recv_scale_inv, recv_w [R] f32,
    gemm_out [R,2F] bf16, act_out [R,F], act_out_scale_inv, recv_tokens_per_expert [E] i32,
    expert_token_offsets [E+1] i32 (rows), total_recv_tokens [1] i32 (pre-drop, so it exposes an
    overflow), handle_mem). BF16: act_out = silu(gate)*up*prob and the scale outputs are zero-size.
    MXFP8: act_out = silu(gate)*up (the routing weight is applied to FC2's output); recv_scale_inv
    is compact [R,H/32], act_out_scale_inv swizzled (flat)."""
    tokens, tokens_scale_inv, tokens_mode = _operand(tokens, "tokens", swizzled=False)
    w1, w1_scale_inv, w1_mode = _operand(w1, "w1", swizzled=True)
    scaling_mode = _scaling_mode(tokens_mode, w1_mode)
    mx = scaling_mode.is_mxfp8_scaling
    H = tokens.shape[-1]
    K = topk_idx.shape[-1]
    E, F2, Hw = w1.shape
    assert Hw == H and F2 % 2 == 0, (w1.shape, tokens.shape)
    F = F2 // 2
    R = recv_capacity
    hm = int(transformer_engine_jax.ep_handle_mem_size(int(K), int(alignment)))
    ws = ep_overlap_prepare(H, F, E, R, K, alignment, topk_idx.dtype, mxfp8=mx)
    data = _E4M3 if mx else tokens.dtype
    outs = (
        _sds((R, H), data),
        _sds((R, H // 32) if mx else (0,), _E8M0),
        _sds((R,), jnp.float32),
        _sds((R, F2), jnp.bfloat16),
        _sds((R, F), data),
        _sds((R * F // 32,) if mx else (0,), _E8M0),
        _sds((E,), jnp.int32),
        _sds((E + 1,), jnp.int32),
        _sds((1,), jnp.int32),
        _sds((hm,), jnp.uint8),
        _sds((ws,), jnp.uint8),
    )
    res = ffi.ffi_call("te_ep_dispatch_gemm_fwd_ffi", outs)(
        topk_idx,
        tokens,
        tokens_scale_inv,
        topk_weights,
        w1,
        w1_scale_inv,
        **_attrs(K, alignment, topk_idx.dtype, scaling_mode),
    )
    return tuple(res[:10])


def ep_combine_gemm_fwd(
    handle_mem,
    act_out,
    recv_w,
    offsets,
    w2,
    *,
    num_tokens,
    top_k,
    alignment,
    topk_idx_dtype=jnp.int32,
):
    """FC2 || combine. act_out [R,F] (MXFP8: rowwise, swizzled scales); offsets: the
    expert_token_offsets of :func:`ep_dispatch_gemm_fwd`; w2 [E,H,F] (MXFP8: rowwise, swizzled).
    Returns result [T, H] bf16 (sum over top-k of prob * FFN(x)). BF16 reads the routing weights
    from act_out; MXFP8 applies recv_w to FC2's output."""
    act_out, act_out_scale_inv, act_mode = _operand(act_out, "act_out")
    w2, w2_scale_inv, w2_mode = _operand(w2, "w2", swizzled=True)
    scaling_mode = _scaling_mode(act_mode, w2_mode)
    mx = scaling_mode.is_mxfp8_scaling
    R, F = act_out.shape
    E, H, Fw = w2.shape
    assert Fw == F, (w2.shape, act_out.shape)
    ws = ep_overlap_prepare(H, F, E, R, top_k, alignment, topk_idx_dtype, mxfp8=mx)
    outs = (
        _sds((R, H), jnp.bfloat16),
        _sds((num_tokens, H), jnp.bfloat16),
        _sds((ws,), jnp.uint8),
    )
    _expert_out, result, _ws = ffi.ffi_call("te_ep_combine_gemm_fwd_ffi", outs)(
        handle_mem,
        act_out,
        act_out_scale_inv,
        recv_w,
        offsets,
        w2,
        w2_scale_inv,
        **_attrs(top_k, alignment, topk_idx_dtype, scaling_mode),
    )
    return result


def ep_combine_gemm_bwd(
    handle_mem,
    dy,
    gemm_out,
    recv_w,
    offsets,
    w2,
    *,
    top_k,
    alignment,
    wgrad_input=None,
    topk_idx_dtype=jnp.int32,
):
    """Combine bwd || FC2 dgrad + dSwiGLU, + FC2 wgrad. offsets: the expert_token_offsets of
    :func:`ep_dispatch_gemm_fwd`. BF16: w2 [E,H,F] and wgrad_input = the forward act_out. MXFP8:
    dy [T,H] rowwise with compact scales, w2 [E,H,F] columnwise (a ScaledTensor2x gives its
    columnwise tensor) with swizzled scales; the call writes the columnwise activation the wgrad
    reads. Returns (grad_gemm_out [R,2F], its scales, its columnwise copy, its scales (MXFP8;
    zero-size for BF16), grad_recv_w [R] f32, d_w2 [E,H,F] bf16)."""
    dy, dy_scale_inv, dy_mode = _operand(dy, "dy", swizzled=False)
    w2, w2_scale_inv, w2_mode = _operand(w2, "w2", colwise=True, swizzled=True)
    scaling_mode = _scaling_mode(dy_mode, w2_mode)
    mx = scaling_mode.is_mxfp8_scaling
    R, F2 = gemm_out.shape
    F = F2 // 2
    E, H, _ = w2.shape
    assert mx or wgrad_input is not None, "BF16 needs wgrad_input (the forward act_out)"
    ws = ep_overlap_prepare(H, F, E, R, top_k, alignment, topk_idx_dtype, mxfp8=mx)
    data = _E4M3 if mx else dy.dtype

    def mx_only(shape, dtype):
        return _sds(shape if mx else (0,), dtype)

    outs = (
        _sds((R, H), data),
        mx_only((R, H // 32), _E8M0),
        mx_only((R, H), _E4M3),
        mx_only((R * H // 32,), _E8M0),
        _sds((R, F2), data if mx else gemm_out.dtype),
        mx_only((R * F2 // 32,), _E8M0),
        mx_only((R, F2), _E4M3),
        mx_only((R * F2 // 32,), _E8M0),
        _sds((R,), jnp.float32),
        mx_only((R, F), _E4M3),
        mx_only((R * F // 32,), _E8M0),
        _sds((E, H, F), jnp.bfloat16),
        _sds((ws,), jnp.uint8),
    )
    res = ffi.ffi_call("te_ep_combine_gemm_bwd_ffi", outs)(
        handle_mem,
        dy,
        dy_scale_inv,
        gemm_out,
        recv_w,
        offsets,
        w2,
        w2_scale_inv,
        jnp.zeros((0,), data) if wgrad_input is None else wgrad_input,
        **_attrs(top_k, alignment, topk_idx_dtype, scaling_mode),
    )
    _geo, _geo_s, _geo_c, _geo_cs, ggo, ggo_s, ggo_c, ggo_cs, grad_recv_w, _ac, _acs, d_w2, _ = res
    return ggo, ggo_s, ggo_c, ggo_cs, grad_recv_w, d_w2


def ep_dispatch_gemm_bwd(
    handle_mem,
    grad_gemm_out,
    grad_recv_w,
    offsets,
    w1,
    recv_tokens,
    *,
    num_tokens,
    top_k,
    alignment,
    topk_idx_dtype=jnp.int32,
):
    """FC1 dgrad + FC1 wgrad || dispatch bwd. offsets: the expert_token_offsets of
    :func:`ep_dispatch_gemm_fwd`. BF16: w1 [E,2F,H]. MXFP8: grad_gemm_out a ScaledTensor2x
    (rowwise and columnwise, swizzled scales), w1 columnwise (a ScaledTensor2x gives its
    columnwise tensor), recv_tokens rowwise with the forward's compact scales. Returns
    (grad_tokens [T,H] bf16, grad_topk_weights [T,K] f32, d_w1 [E,2F,H] bf16)."""
    ggo, ggo_scale_inv, ggo_mode = _operand(grad_gemm_out, "grad_gemm_out")
    if ggo_mode.is_mxfp8_scaling:
        ggo_col, ggo_col_scale_inv, _ = _operand(grad_gemm_out, "grad_gemm_out", colwise=True)
    else:
        ggo_col, ggo_col_scale_inv = jnp.zeros((0,), _E4M3), _no_scales()
    w1, w1_scale_inv, w1_mode = _operand(w1, "w1", colwise=True, swizzled=True)
    recv_tokens, recv_scale_inv, recv_mode = _operand(recv_tokens, "recv_tokens", swizzled=False)
    scaling_mode = _scaling_mode(ggo_mode, w1_mode, recv_mode)
    mx = scaling_mode.is_mxfp8_scaling
    R, F2 = ggo.shape
    E, _, H = w1.shape
    ws = ep_overlap_prepare(H, F2 // 2, E, R, top_k, alignment, topk_idx_dtype, mxfp8=mx)
    outs = (
        _sds((R, H), jnp.bfloat16),
        _sds((num_tokens, H), jnp.bfloat16),
        _sds((num_tokens, top_k), jnp.float32),
        _sds((E, F2, H), jnp.bfloat16),
        _sds((R, H) if mx else (0,), _E4M3),
        _sds((R * H // 32,) if mx else (0,), _E8M0),
        _sds((ws,), jnp.uint8),
    )
    res = ffi.ffi_call("te_ep_dispatch_gemm_bwd_ffi", outs)(
        handle_mem,
        ggo,
        ggo_scale_inv,
        ggo_col,
        ggo_col_scale_inv,
        grad_recv_w,
        offsets,
        w1,
        w1_scale_inv,
        recv_tokens,
        recv_scale_inv,
        **_attrs(top_k, alignment, topk_idx_dtype, scaling_mode),
    )
    _grt, grad_tokens, grad_topk, d_w1, _rc, _rcs, _ws = res
    return grad_tokens, grad_topk, d_w1
