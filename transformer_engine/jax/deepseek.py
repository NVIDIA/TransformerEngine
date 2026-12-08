# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.
"""Per-kernel JAX APIs for DeepSeek-V4 CSA and HCA.

The cuDNN Frontend package owns only the raw CuTeDSL forward/backward calls.
Transformer Engine owns automatic differentiation and the public JAX contract.
These functions intentionally do not compose a higher-level attention module.

Requires cuDNN Frontend's ``cudnn.ops.dsa`` JAX operations and their JAX
dependencies. Sparse indexer KL requires ``indexer_backward_jax`` with
``clip_log=False`` support; packed THD also requires its sequence-prefix
and maximum-length arguments.
"""

from __future__ import annotations

from functools import partial

import jax
import jax.numpy as jnp
from jax.experimental.shard_map import shard_map
from jax.sharding import PartitionSpec as P, get_abstract_mesh

from .attention import AttnMaskType, QKVLayout, SequenceDescriptor
from .cpp_extensions.attention import generate_cu_seqlen
from .sharding import MeshResource, _get_mesh, _mesh_resource_snapshot, global_mesh_resource


def _batch_axes_from_resource(mesh_resource, *, use_global=True):
    """Resolve supported batch roles from an explicit or global mesh resource."""
    resource = _mesh_resource_snapshot(mesh_resource)
    if resource is None and not use_global:
        return ()
    mesh = _get_mesh()
    if mesh is None or mesh.empty or not any(size > 1 for size in mesh.shape.values()):
        return ()
    manual_axes = get_abstract_mesh().manual_axes
    if resource is None:
        if set(mesh.axis_names).issubset(manual_axes):
            return ()
        resource = _mesh_resource_snapshot(global_mesh_resource())

    def active_axes(axes):
        if axes is None:
            return ()
        axes = (axes,) if isinstance(axes, str) else axes
        return tuple(axis for axis in axes if axis in mesh.axis_names and mesh.shape[axis] > 1)

    for role in ("tp_resource", "tpsp_resource", "cp_resource"):
        if active_axes(getattr(resource, role)):
            raise ValueError(f"DeepSeek operations do not support active {role}")
    batch_axes = tuple(
        dict.fromkeys(
            axis
            for role in ("dp_resource", "fsdp_resource", "ep_resource")
            for axis in active_axes(getattr(resource, role))
        )
    )
    if use_global and manual_axes:
        if any(axis not in manual_axes for axis in batch_axes):
            raise ValueError(
                "DeepSeek batch axes must all be owned by the enclosing shard_map;"
                " mixed manual and automatic batch placement is unsupported"
            )
        return ()
    return batch_axes


def _batch_axes_spec(batch_axes: tuple[str, ...], rank: int) -> P:
    """Return a leading-dimension shard_map spec for active batch axes."""
    mesh = _get_mesh()
    active_axes = tuple(
        axis for axis in batch_axes if axis in mesh.axis_names and mesh.shape[axis] > 1
    )
    if not active_axes:
        return P(*((None,) * rank))
    leading_axis: str | tuple[str, ...] = active_axes[0] if len(active_axes) == 1 else active_axes
    return P(leading_axis, *((None,) * (rank - 1)))


def _batched_shard_map(fn, in_specs, out_spec, batch_axes):
    """Map a batched kernel locally over caller-supplied batch mesh axes.

    ``shard_map`` marks these axes manual inside the body.  Thus the opaque
    CuTe calls receive local packed tensors rather than inducing an all-gather
    to recover the global batch.
    """
    mesh = _get_mesh()
    if (
        mesh is None
        or mesh.empty
        or not any(axis in mesh.axis_names and mesh.shape[axis] > 1 for axis in batch_axes)
    ):
        return fn
    return shard_map(fn, mesh=mesh, in_specs=in_specs, out_specs=out_spec, check_rep=False)


def _cudnn_compressor_forward(
    kv, score, ape, cu_seqlens, cu_seqlens_comp, *, total_comp, ratio, coff
):
    from cudnn.ops import dsa

    return dsa.compressor_forward_jax(
        kv,
        score,
        ape,
        cu_seqlens,
        cu_seqlens_comp,
        total_comp=total_comp,
        ratio=ratio,
        coff=coff,
    )


def _cudnn_compressor_backward(
    kv, score, ape, cu_seqlens, cu_seqlens_comp, grad_out, *, ratio, coff
):
    from cudnn.ops import dsa

    return dsa.compressor_backward_jax(
        kv,
        score,
        ape,
        cu_seqlens,
        cu_seqlens_comp,
        grad_out,
        ratio=ratio,
        coff=coff,
    )


@partial(jax.custom_vjp, nondiff_argnums=(5, 6, 7))
def _csa_compressor(kv, score, ape, cu_seqlens, cu_seqlens_comp, total_comp, ratio, coff):
    return _csa_compressor_fwd(
        kv, score, ape, cu_seqlens, cu_seqlens_comp, total_comp, ratio, coff
    )[0]


def _csa_compressor_fwd(kv, score, ape, cu_seqlens, cu_seqlens_comp, total_comp, ratio, coff):
    out = _cudnn_compressor_forward(
        kv,
        score,
        ape,
        cu_seqlens,
        cu_seqlens_comp,
        total_comp=total_comp,
        ratio=ratio,
        coff=coff,
    )
    return out, (kv, score, ape, cu_seqlens, cu_seqlens_comp)


def _csa_compressor_bwd(total_comp, ratio, coff, residual, grad_out):
    del total_comp
    kv, score, ape, cu_seqlens, cu_seqlens_comp = residual
    grad_kv, grad_score, grad_ape = _cudnn_compressor_backward(
        kv,
        score,
        ape,
        cu_seqlens,
        cu_seqlens_comp,
        grad_out.astype(jnp.bfloat16),
        ratio=ratio,
        coff=coff,
    )
    return grad_kv, grad_score, grad_ape, None, None


_csa_compressor.defvjp(_csa_compressor_fwd, _csa_compressor_bwd)


def csa_compressor(
    kv: jnp.ndarray,
    score: jnp.ndarray,
    ape: jnp.ndarray,
    cu_seqlens: jnp.ndarray | None = None,
    cu_seqlens_comp: jnp.ndarray | None = None,
    *,
    total_comp: int | None = None,
    mesh_resource: MeshResource | None = None,
    ratio: int = 4,
    coff: int = 2,
) -> jnp.ndarray:
    """Differentiable SM100 CSA/HCA compressor kernel.

    ``kv`` and ``score`` are BF16 ``[T, coff * D]`` arrays; ``ape`` is FP32
    ``[ratio, coff * D]`` additive position bias applied to the pooling logits.
    ``ratio=4, coff=2`` selects overlapping CSA pooling; ``ratio=128, coff=1``
    selects non-overlapping HCA pooling. ``coff`` is the number of projected
    channel groups combined into each output row of width ``D``.

    ``cu_seqlens`` and ``cu_seqlens_comp`` are matching INT32 ``[M+1]``
    cumulative token/block counts starting at zero. Each sequence contributes
    ``length // ratio`` blocks; trailing partial blocks are dropped. Callers
    supply these counts and a static ``total_comp >= cu_seqlens_comp[-1]``
    allocation capacity. Returns BF16 ``[total_comp, D]``; only rows before
    ``cu_seqlens_comp[-1]`` represent valid blocks.

    Gradients are returned for ``kv``, ``score``, and ``ape``; metadata and
    configuration are not differentiated.

    Dense inputs instead have shape ``[B,S,coff*D]`` and return ``[B,S//ratio,D]``.
    Each batch row is one sequence; omit prefixes and ``total_comp``, which are
    inferred from the row dimensions. ``mesh_resource`` overrides the global
    mesh resource context. Its active DP, FSDP and EP axes shard the leading
    batch dimension in that order; other dimensions and position bias are
    replicated. With no active mesh the call is local. Active TP, TPSP and CP
    roles are unsupported. Inside an enclosing ``shard_map``, all requested
    batch axes must already be manual; the kernel then runs on the local batch.
    A fully manual mesh needs no global resource context when ``mesh_resource``
    is None. Mixed manual and automatic batch placement is unsupported.
    Flat inputs do not support batch sharding and,
    with ``mesh_resource=None``, retain caller-managed placement without
    consulting the global resource context.
    """
    batch_axes = _batch_axes_from_resource(mesh_resource, use_global=kv.ndim == 3)
    if kv.ndim == 3:
        if any(x is not None for x in (cu_seqlens, cu_seqlens_comp, total_comp)):
            raise ValueError("dense compressor infers prefixes and total_comp")
        return _csa_compressor_batched(
            kv, score, ape, batch_axes=batch_axes, ratio=ratio, coff=coff
        )
    if batch_axes:
        raise ValueError("flat compressor does not support batch sharding axes")
    if any(x is None for x in (cu_seqlens, cu_seqlens_comp, total_comp)):
        raise ValueError("flat compressor requires prefixes and total_comp")
    return _csa_compressor(kv, score, ape, cu_seqlens, cu_seqlens_comp, total_comp, ratio, coff)


def _csa_compressor_batched(
    kv: jnp.ndarray,
    score: jnp.ndarray,
    ape: jnp.ndarray,
    *,
    batch_axes: tuple[str, ...] = (),
    ratio: int = 4,
    coff: int = 2,
) -> jnp.ndarray:
    """Run dense compressor rows on local batch shards."""
    if kv.ndim != 3 or score.shape != kv.shape:
        raise ValueError("kv and score must have shape [batch, sequence, width]")
    if kv.shape[2] % coff:
        raise ValueError(f"compressor width {kv.shape[2]} is not divisible by coff={coff}")
    if kv.shape[1] < ratio:
        raise ValueError(f"compressor requires sequence >= ratio ({ratio})")
    batch_spec = _batch_axes_spec(batch_axes, 3)

    def body(local_kv, local_score, local_ape):
        batch, sequence, width = local_kv.shape
        blocks = sequence // ratio
        cu_seqlens = jnp.arange(batch + 1, dtype=jnp.int32) * sequence
        cu_seqlens_comp = jnp.arange(batch + 1, dtype=jnp.int32) * blocks
        out = _csa_compressor(
            local_kv.reshape(batch * sequence, width),
            local_score.reshape(batch * sequence, width),
            local_ape,
            cu_seqlens,
            cu_seqlens_comp,
            total_comp=batch * blocks,
            ratio=ratio,
            coff=coff,
        )
        return out.reshape(batch, blocks, width // coff)

    return _batched_shard_map(
        body,
        (batch_spec, batch_spec, P(None, None)),
        _batch_axes_spec(batch_axes, 3),
        batch_axes,
    )(kv, score, ape)


def hca_compressor(
    kv: jnp.ndarray,
    score: jnp.ndarray,
    ape: jnp.ndarray,
    *,
    mesh_resource: MeshResource | None = None,
    ratio: int = 128,
) -> jnp.ndarray:
    """DSv4 HCA compressor: non-overlapping softmax pooling over ``ratio`` tokens.

    ``kv``/``score`` are ``[batch, sequence, head_dim]`` and ``ape`` is
    ``[ratio, head_dim]``; returns ``[batch, sequence // ratio, head_dim]``.
    This is the dense :func:`csa_compressor` with ``coff=1``: the same dtypes,
    batch sharding, trailing-block behavior, and gradient contract apply.
    """
    return _csa_compressor_batched(
        kv, score, ape, batch_axes=_batch_axes_from_resource(mesh_resource), ratio=ratio, coff=1
    )


def _cudnn_indexer_forward(
    q,
    k,
    weights,
    *,
    ratio,
    sm_scale,
    cu_seqlens_q=None,
    cu_seqlens_k=None,
    max_seqlen_q=None,
    max_seqlen_k=None,
):
    from cudnn.ops import dsa

    return dsa.indexer_forward_jax(
        q,
        k,
        weights,
        ratio=ratio,
        sm_scale=sm_scale,
        cu_seqlens_q=cu_seqlens_q,
        cu_seqlens_k=cu_seqlens_k,
        max_seqlen_q=max_seqlen_q,
        max_seqlen_k=max_seqlen_k,
    )


def _indexer_prefixes(q, sequence_descriptor, max_seqlen_q, max_seqlen_k):
    """Share the contiguous-pack metadata contract between scores and sparse KL."""
    cu_q = cu_k = None
    if q.ndim == 3:
        if not isinstance(sequence_descriptor, SequenceDescriptor):
            raise ValueError("THD requires a SequenceDescriptor with explicit lengths and offsets")
        sd = sequence_descriptor
        if any(x.size for x in (*sd.segment_ids, *sd.segment_pos)):
            raise ValueError("THD indexer requires explicit lengths/offsets, not segment IDs")
        q_len, k_len = sd.seqlens
        q_off, k_off = sd.seq_offsets
        if q_len.ndim != 2 or q_len.shape[0] != 1 or q_len.shape[1] < 1:
            raise ValueError("THD descriptor requires INT32 lengths [1,M] and offsets [1,M+1]")
        if (
            k_len.shape != q_len.shape
            or q_off.shape != (1, q_len.shape[1] + 1)
            or k_off.shape != q_off.shape
            or any(x.dtype != jnp.int32 for x in (q_len, k_len, q_off, k_off))
        ):
            raise ValueError("THD descriptor requires INT32 lengths [1,M] and offsets [1,M+1]")
        (q_len, k_len), _ = sd.get_seqlens_and_offsets(
            AttnMaskType.PADDING_CAUSAL_MASK,
            QKVLayout.THD_THD_THD,
            (-1, -1),
            q_len.shape[1],
        )
        # For contiguous packs, lengths give native prefixes directly. The
        # existing utility maps unused -1 slots to repeated terminal offsets.
        cu_q, cu_k = generate_cu_seqlen(q_len.flatten()), generate_cu_seqlen(k_len.flatten())
    elif q.ndim != 4 or any(
        x is not None for x in (sequence_descriptor, max_seqlen_q, max_seqlen_k)
    ):
        raise ValueError("dense indexer requires BSHD inputs without packed metadata")
    return cu_q, cu_k


def dsa_indexer(
    q: jnp.ndarray,
    k: jnp.ndarray,
    weights: jnp.ndarray,
    *,
    mesh_resource: MeshResource | None = None,
    ratio: int = 4,
    sm_scale: float = 1.0,
    sequence_descriptor: SequenceDescriptor | None = None,
    max_seqlen_q: int | None = None,
    max_seqlen_k: int | None = None,
) -> jnp.ndarray:
    """Compute forward-only SM100 indexer scores using cuDNN.

    BF16 dense inputs are Q ``[B,Sq,64,128]``, K ``[B,Sk,1,128]``, and
    weights ``[B,Sq,64]``; returns FP32 scores ``[B,Sq,Sk]``. ``Sk`` must be
    a multiple of four. The supported ``ratio`` is 4. Scores sum the weighted
    per-head ReLU of Q/K dot products, scaled by ``sm_scale`` (default 1.0).
    Only completed compressed blocks are causally visible; invalid scores
    are ``-inf``.

    Dense inputs can shard the leading batch dimension using ``mesh_resource``,
    following :func:`csa_compressor`. Packed inputs do not accept these axes;
    ``None`` preserves caller-managed placement without global resource lookup.

    Packed BF16 inputs use Q [Tq,64,128], K [Tk,1,128], weights [Tq,64],
    and a caller-created SequenceDescriptor
    with explicit INT32 lengths [1,M] and offsets [1,M+1]. Only one contiguous
    pack is supported: valid offsets must equal cumulative lengths, segments
    start at position zero, and unused slots are trailing -1 entries. Callers
    own these values and valid endpoints within storage capacity; holes and
    segment-ID descriptors are not supported. This is not context parallelism.

    Packed calls require positive static maximum Q/K lengths, with maxK at
    least ceil(maxQ/ratio). Returns FP32 [Tq,ceil4(maxK)], with segment-local
    key columns and -inf for invalid entries; ceil4 rounds up to a multiple of
    four. Scores and metadata are not differentiated.

    Returns scores, not selected indices. The caller owns top-k selection and
    must detach selection inputs when tracing training. Train Q, K, and weights
    with :func:`dsa_indexer_sparse_kl_loss`; generic losses on scores have no
    backward implementation.
    """
    batch_axes = _batch_axes_from_resource(mesh_resource, use_global=q.ndim == 4)
    cu_q, cu_k = _indexer_prefixes(q, sequence_descriptor, max_seqlen_q, max_seqlen_k)
    if q.ndim == 4:
        return _dsa_indexer_batched(
            q, k, weights, batch_axes=batch_axes, ratio=ratio, sm_scale=sm_scale
        )
    if batch_axes:
        raise ValueError("THD indexer does not support batch sharding axes")
    return _cudnn_indexer_forward(
        q,
        k,
        weights,
        ratio=ratio,
        sm_scale=sm_scale,
        cu_seqlens_q=cu_q,
        cu_seqlens_k=cu_k,
        max_seqlen_q=max_seqlen_q,
        max_seqlen_k=max_seqlen_k,
    )


def _dsa_indexer_batched(
    q: jnp.ndarray,
    k: jnp.ndarray,
    weights: jnp.ndarray,
    *,
    batch_axes: tuple[str, ...] = (),
    ratio: int = 4,
    sm_scale: float = 1.0,
) -> jnp.ndarray:
    """Run dense indexer inputs on local batch shards."""
    batch_spec_q = _batch_axes_spec(batch_axes, q.ndim)
    batch_spec_k = _batch_axes_spec(batch_axes, k.ndim)
    batch_spec_w = _batch_axes_spec(batch_axes, weights.ndim)
    return _batched_shard_map(
        lambda local_q, local_k, local_weights: _cudnn_indexer_forward(
            local_q, local_k, local_weights, ratio=ratio, sm_scale=sm_scale
        ),
        (batch_spec_q, batch_spec_k, batch_spec_w),
        _batch_axes_spec(batch_axes, 3),
        batch_axes,
    )(q, k, weights)


def _cudnn_indexer_sparse_backward(
    q,
    k,
    weights,
    target,
    probabilities,
    indices,
    grad_loss,
    sm_scale,
    cu_q,
    cu_k,
    max_q,
    max_k,
):
    from cudnn.ops import dsa

    return dsa.indexer_backward_jax(
        q,
        k,
        weights,
        target,
        probabilities,
        indices,
        grad_loss,
        sm_scale=sm_scale,
        clip_log=False,
        cu_seqlens_q=cu_q,
        cu_seqlens_k=cu_k,
        max_seqlen_q=max_q,
        max_seqlen_k=max_k,
    )


@partial(jax.custom_vjp, nondiff_argnums=(8, 9, 10, 11))
def _indexer_sparse_kl(
    q, k, weights, scores, indices, target, cu_q, cu_k, sm_scale, eps, max_q, max_k
):
    return _indexer_sparse_kl_fwd(
        q, k, weights, scores, indices, target, cu_q, cu_k, sm_scale, eps, max_q, max_k
    )[0]


def _indexer_sparse_kl_fwd(
    q, k, weights, scores, indices, target, cu_q, cu_k, sm_scale, eps, max_q, max_k
):
    del sm_scale, max_q, max_k
    if cu_q is None:
        valid = (indices >= 0) & (indices < k.shape[1])
    else:
        rows = jnp.arange(q.shape[0], dtype=jnp.int32)
        segment = jnp.minimum(jnp.searchsorted(cu_q, rows, side="right") - 1, cu_q.size - 2)
        lengths = cu_k[segment + 1] - cu_k[segment]
        valid = (rows[:, None] < cu_q[-1]) & (indices >= 0) & (indices < lengths[:, None])
    selected = jnp.take_along_axis(scores, jnp.clip(indices, 0, scores.shape[-1] - 1), axis=-1)
    valid = valid & jnp.isfinite(selected)
    has_values = jnp.any(valid, axis=-1, keepdims=True)
    logits = jnp.where(valid, selected, -jnp.inf)
    # An empty query contributes zero; avoid log_softmax of an all-infinite row.
    logits = jnp.where(has_values, logits, 0.0)
    log_probs = jax.nn.log_softmax(logits, axis=-1)
    log_probs = jnp.where(valid, log_probs, 0.0)
    probabilities = jnp.where(valid, jnp.exp(log_probs), 0.0)
    target = jnp.where(valid, target, 0.0)
    loss = jnp.sum(jnp.where(target > 0, target * (jnp.log(target + eps) - log_probs), 0.0))
    return loss, (q, k, weights, target, probabilities, jnp.where(valid, indices, -1), cu_q, cu_k)


def _indexer_sparse_kl_bwd(sm_scale, eps, max_q, max_k, residual, grad_out):
    del eps
    q, k, weights, target, probabilities, indices, cu_q, cu_k = residual
    # FE averages over local physical query capacity; this API returns a sum.
    capacity = q.shape[0] if cu_q is not None else q.shape[0] * q.shape[1]
    grad_loss = jnp.asarray(grad_out * capacity, jnp.float32).reshape(1)
    dq, dw, dk = _cudnn_indexer_sparse_backward(
        q,
        k,
        weights,
        target,
        probabilities,
        indices,
        grad_loss,
        sm_scale,
        cu_q,
        cu_k,
        max_q,
        max_k,
    )
    return dq, dk.reshape(k.shape).astype(k.dtype), dw, None, None, None, None, None


_indexer_sparse_kl.defvjp(_indexer_sparse_kl_fwd, _indexer_sparse_kl_bwd)


def dsa_indexer_sparse_kl_loss(
    q: jnp.ndarray,
    k: jnp.ndarray,
    weights: jnp.ndarray,
    scores: jnp.ndarray,
    indices: jnp.ndarray,
    target: jnp.ndarray,
    *,
    sm_scale: float = 1.0,
    eps: float = 1e-8,
    mesh_resource: MeshResource | None = None,
    sequence_descriptor: SequenceDescriptor | None = None,
    max_seqlen_q: int | None = None,
    max_seqlen_k: int | None = None,
) -> jnp.ndarray:
    """Sum the sparse indexer KL, with native gradients for Q/K/weights only.

    BSHD Q/K/weights are BF16 [B,S,64,128]/[B,K,1,128]/[B,S,64]. Scores are
    FP32 [B,S,K] from these operands and ``sm_scale``. Unique local INT32
    indices and detached FP32 target have shape [B,S,512]; use -1/zero for
    inactive slots. Targets retain their mass. Empty rows contribute zero.
    The scalar sums the batch visible to this call, including shards mapped
    internally, without loss coefficient or token normalization. Inside an
    enclosing manual ``shard_map``, the caller must combine partition totals
    (e.g. with ``jax.lax.psum``) if a global sum is needed. Scores, indices and
    teacher receive no gradients.
    ``mesh_resource`` follows :func:`csa_compressor` for dense batch sharding.

    Packed THD uses Q [Tq,64,128], K [Tk,1,128], weights [Tq,64], scores
    [Tq,ceil4(maxK)] and indices/target [Tq,512]. The explicit contiguous-pack
    SequenceDescriptor and positive static max lengths follow :func:`dsa_indexer`;
    indices are segment-local compressed-key columns. Empty segments, invalid
    slots and unused capacity contribute zero gradients, even with poisoned
    unused storage. Active operands must be finite. THD does not accept batch
    sharding axes; ``mesh_resource=None`` retains caller-managed placement
    without global resource lookup. Requires FE ``indexer_backward_jax(..., clip_log=False)``
    with packed metadata support for THD.
    """
    batch_axes = _batch_axes_from_resource(mesh_resource, use_global=q.ndim == 4)
    cu_q, cu_k = _indexer_prefixes(q, sequence_descriptor, max_seqlen_q, max_seqlen_k)
    if q.shape[-2:] != (64, 128):
        raise ValueError("sparse KL requires indexer H64/D128")
    if cu_q is None:
        b, sq = q.shape[:2]
        if k.ndim != 4 or k.shape[0] != b or k.shape[2:] != (1, 128):
            raise ValueError("sparse KL requires BSHD K with one KV head")
        score_shape = (b, sq, k.shape[1])
    else:
        if batch_axes:
            raise ValueError("THD sparse KL does not support batch sharding axes")
        if k.ndim != 3 or k.shape[1:] != (1, 128) or not q.shape[0] or not k.shape[0]:
            raise ValueError("THD sparse KL requires nonempty Q/K capacity and one KV head")
        if any(
            not isinstance(n, int) or isinstance(n, bool) or n <= 0
            for n in (max_seqlen_q, max_seqlen_k)
        ):
            raise ValueError("THD sparse KL requires positive static max Q/K lengths")
        score_shape = (q.shape[0], -(-max_seqlen_k // 4) * 4)
    if weights.shape != q.shape[:-1] or scores.shape != score_shape:
        raise ValueError("sparse KL score/weight shape mismatch")
    if indices.shape != (*q.shape[:-2], 512) or target.shape != indices.shape:
        raise ValueError("sparse KL requires 512 selected slots, padded with -1/zero")
    if any(x.dtype != jnp.bfloat16 for x in (q, k, weights)):
        raise TypeError("sparse KL q/k/weights must be bfloat16")
    if scores.dtype != jnp.float32 or target.dtype != jnp.float32 or indices.dtype != jnp.int32:
        raise TypeError("sparse KL scores/target must be float32 and indices int32")
    operands = (q, k, weights, scores, indices, target)
    if cu_q is not None:
        return _indexer_sparse_kl(*operands, cu_q, cu_k, sm_scale, eps, max_seqlen_q, max_seqlen_k)
    partials = _batched_shard_map(
        lambda *xs: _indexer_sparse_kl(*xs, None, None, sm_scale, eps, None, None).reshape(1),
        tuple(_batch_axes_spec(batch_axes, x.ndim) for x in operands),
        _batch_axes_spec(batch_axes, 1),
        batch_axes,
    )(*operands)
    return jnp.sum(partials)


def _cudnn_sparse_attention_forward(
    q, kv, topk_indices, topk_length, attn_sink, *, indexer_topk, softmax_scale
):
    from cudnn.ops import dsa

    return dsa.sparse_attention_forward_jax(
        q,
        kv,
        topk_indices,
        topk_length,
        attn_sink,
        indexer_topk=indexer_topk,
        softmax_scale=softmax_scale,
    )


def _cudnn_sparse_attention_backward(
    q,
    kv,
    out,
    grad_out,
    lse,
    attn_sink,
    topk_indices,
    topk_length,
    *,
    softmax_scale,
):
    from cudnn.ops import dsa

    return dsa.sparse_attention_backward_jax(
        q,
        kv,
        out,
        grad_out,
        lse,
        attn_sink,
        topk_indices,
        topk_length,
        softmax_scale=softmax_scale,
    )


@partial(jax.custom_vjp, nondiff_argnums=(5, 6))
def _dsa_sparse_attention(q, kv, topk_indices, topk_length, attn_sink, indexer_topk, softmax_scale):
    return _dsa_sparse_attention_fwd(
        q, kv, topk_indices, topk_length, attn_sink, indexer_topk, softmax_scale
    )[0]


def _dsa_sparse_attention_fwd(
    q, kv, topk_indices, topk_length, attn_sink, indexer_topk, softmax_scale
):
    out, _, lse, _ = _cudnn_sparse_attention_forward(
        q,
        kv,
        topk_indices,
        topk_length,
        attn_sink,
        indexer_topk=indexer_topk,
        softmax_scale=softmax_scale,
    )
    return out, (q, kv, out, lse, attn_sink, topk_indices, topk_length)


def _dsa_sparse_attention_bwd(indexer_topk, softmax_scale, residual, grad_out):
    del indexer_topk
    q, kv, out, lse, attn_sink, topk_indices, topk_length = residual
    grad_q, grad_kv, grad_sink = _cudnn_sparse_attention_backward(
        q,
        kv,
        out,
        grad_out.astype(jnp.bfloat16),
        lse,
        attn_sink,
        topk_indices,
        topk_length,
        softmax_scale=softmax_scale,
    )
    return grad_q, grad_kv, None, None, grad_sink


_dsa_sparse_attention.defvjp(_dsa_sparse_attention_fwd, _dsa_sparse_attention_bwd)


def dsa_sparse_attention(
    q: jnp.ndarray,
    kv: jnp.ndarray,
    topk_indices: jnp.ndarray,
    topk_length: jnp.ndarray,
    attn_sink: jnp.ndarray,
    *,
    mesh_resource: MeshResource | None = None,
    indexer_topk: int = 512,
    softmax_scale: float = 1.0,
) -> jnp.ndarray:
    """Differentiable SM100 DSv4 sparse-attention kernel.

    ``q`` is BF16 ``[Tq,64,512]`` and shared ``kv`` is BF16 ``[Tkv,512]``.
    INT32 ``topk_indices`` is ``[Tq,N]``, with physical width ``N`` a multiple
    of 64. Indices address rows of the supplied flattened KV array; ``-1``
    marks an unused slot. INT32 ``topk_length`` is ``[Tq]`` and bounds the
    prefix of slots considered per query, with values in ``[0,N]``. Callers
    construct these lists, including causal and sequence-boundary masking.

    FP32 ``attn_sink`` is ``[64]``: a per-head logit contributing to the
    softmax denominator with zero value. ``softmax_scale`` multiplies Q/K
    logits and defaults to 1.0; no inverse-square-root scale is inferred.
    ``indexer_topk`` is the prefix width for cuDNN's auxiliary indexer LSE
    statistic (0, 512, 1024, or 2048, no larger than ``N``), not the total
    attended width. Use 0 for HCA. TE returns only the BF16 output matching
    Q's shape; the auxiliary statistic is not exposed.

    Gradients are returned for Q, KV, and the attention sink. Sparse indices,
    lengths, and configuration are not differentiated.

    Dense inputs instead use Q ``[B,S,64,512]``, KV ``[B,K,512]``, indices
    ``[B,S,N]`` and lengths ``[B,S]``; output matches Q. Nonnegative indices
    address KV rows within each batch element, not the flattened array.
    The batch offsets are added internally and ``-1`` padding is preserved.
    Callers still enforce causal and document boundaries through the indices.
    ``mesh_resource`` follows :func:`csa_compressor`; the sink is replicated.
    Flat inputs do not accept batch sharding axes; ``mesh_resource=None``
    retains caller-managed placement without global resource lookup.
    """
    batch_axes = _batch_axes_from_resource(mesh_resource, use_global=q.ndim == 4)
    if q.ndim == 4:
        return _dsa_sparse_attention_batched(
            q,
            kv,
            topk_indices,
            topk_length,
            attn_sink,
            batch_axes=batch_axes,
            indexer_topk=indexer_topk,
            softmax_scale=softmax_scale,
        )
    if batch_axes:
        raise ValueError("flat sparse attention does not support batch sharding axes")
    return _dsa_sparse_attention(
        q,
        kv,
        topk_indices,
        topk_length,
        attn_sink,
        indexer_topk,
        softmax_scale,
    )


def _dsa_sparse_attention_batched(
    q: jnp.ndarray,
    kv: jnp.ndarray,
    topk_indices: jnp.ndarray,
    topk_length: jnp.ndarray,
    attn_sink: jnp.ndarray,
    *,
    batch_axes: tuple[str, ...] = (),
    indexer_topk: int = 512,
    softmax_scale: float = 1.0,
) -> jnp.ndarray:
    """Run dense sparse attention with batch-local KV indices on local shards."""
    if q.ndim != 4 or kv.ndim != 3 or topk_indices.ndim != 3:
        raise ValueError("expected q=[B,S,H,D], kv=[B,K,D], and indices=[B,S,N]")
    if topk_length.shape != q.shape[:2]:
        raise ValueError("topk_length must have shape [batch, query_length]")
    q_spec = _batch_axes_spec(batch_axes, 4)
    kv_spec = _batch_axes_spec(batch_axes, 3)
    indices_spec = _batch_axes_spec(batch_axes, 3)
    lengths_spec = _batch_axes_spec(batch_axes, 2)

    def body(local_q, local_kv, local_indices, local_lengths, local_sink):
        batch, query_length, heads, head_dim = local_q.shape
        kv_length = local_kv.shape[1]
        # The kernel indexes the flattened [batch * kv_length] KV; shift each
        # row's valid (non-negative) indices into its batch element's KV rows.
        row_offset = (jnp.arange(batch, dtype=jnp.int32) * kv_length)[:, None, None]
        global_indices = jnp.where(local_indices >= 0, local_indices + row_offset, local_indices)
        out = _dsa_sparse_attention(
            local_q.reshape(batch * query_length, heads, head_dim),
            local_kv.reshape(batch * kv_length, head_dim),
            global_indices.reshape(batch * query_length, local_indices.shape[-1]),
            local_lengths.reshape(batch * query_length),
            local_sink,
            indexer_topk=indexer_topk,
            softmax_scale=softmax_scale,
        )
        return out.reshape(batch, query_length, heads, head_dim)

    return _batched_shard_map(
        body,
        (q_spec, kv_spec, indices_spec, lengths_spec, P(None)),
        _batch_axes_spec(batch_axes, 4),
        batch_axes,
    )(q, kv, topk_indices, topk_length, attn_sink)


__all__ = [
    "csa_compressor",
    "dsa_indexer",
    "dsa_indexer_sparse_kl_loss",
    "dsa_sparse_attention",
    "hca_compressor",
]
