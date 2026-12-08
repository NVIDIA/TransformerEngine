# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.
"""Parity checks for TE-owned DeepSeek-V4 CSA per-kernel VJPs."""

from importlib import import_module
from importlib.util import find_spec
from inspect import signature
from types import SimpleNamespace

import numpy as np
import pytest

jax = pytest.importorskip("jax")
import jax.numpy as jnp
from jax.experimental.shard_map import shard_map
from jax.sharding import Mesh, PartitionSpec as P

from transformer_engine.jax.deepseek import (
    csa_compressor,
    dsa_indexer,
    dsa_sparse_attention,
)
from transformer_engine.jax.sharding import MeshResource, global_shard_guard


def _require_sm100(*required_ops):
    if not any(device.platform == "gpu" for device in jax.devices()):
        pytest.skip("JAX has no CUDA device")
    # Check presence first; errors importing an installed package must still fail.
    for module in (
        "cudnn",
        "cutlass",
        "cuda",
        "tvm_ffi",
        "cudnn.ops",
        "cudnn.ops.dsa",
        "cudnn.tensor_adapter",
    ):
        if find_spec(module) is None:
            pytest.skip(f"DSv4 tests require optional module {module}")
    from cudnn.tensor_adapter import get_compute_capability

    if get_compute_capability()[0] != 10:
        pytest.skip("DSv4 CuTeDSL kernels require an SM100-family GPU")
    dsa = import_module("cudnn.ops.dsa")
    available = set(vars(dsa)) | set(getattr(dsa, "__all__", ()))
    for name in required_ops:
        if name not in available:
            pytest.skip(f"installed cuDNN Frontend lacks {name}")
        getattr(dsa, name)  # Resolve lazy exports without suppressing import errors.
    return dsa


def _indexer_scores_reference(q, keys, weights, relu_scale=1.0):
    """Weighted ReLU scores with leading axes broadcast across queries."""
    dots = jnp.einsum("...hd,...kd->...hk", q.astype(jnp.float32), keys.astype(jnp.float32))
    return jnp.einsum(
        "...hk,...h->...k", jax.nn.relu(dots) * relu_scale, weights.astype(jnp.float32)
    )


@pytest.mark.L0
@pytest.mark.parametrize("head_dim", [128, 512])
def test_csa_compressor_vjp(head_dim):
    _require_sm100("compressor_forward_jax", "compressor_backward_jax")
    key = jax.random.key(head_dim)
    kv = jax.random.normal(key, (16, 2 * head_dim), jnp.bfloat16)
    score = jax.random.normal(jax.random.fold_in(key, 1), kv.shape, jnp.bfloat16)
    ape = jax.random.normal(jax.random.fold_in(key, 2), (4, 2 * head_dim), jnp.float32)
    cu = jnp.array([0, 16], jnp.int32)
    cu_comp = jnp.array([0, 4], jnp.int32)

    def reference(x, scores, bias):
        a_kv, b_kv = jnp.split(x.reshape(4, 4, 2 * head_dim), 2, axis=-1)
        a_score, b_score = jnp.split(scores.reshape(4, 4, 2 * head_dim) + bias, 2, axis=-1)
        shifted_kv = jnp.concatenate([jnp.zeros_like(a_kv[:1]), a_kv[:-1]], axis=0)
        shifted_score = jnp.concatenate(
            [jnp.full_like(a_score[:1], -jnp.inf), a_score[:-1]], axis=0
        )
        values = jnp.concatenate([shifted_kv, b_kv], axis=1)
        logits = jnp.concatenate([shifted_score, b_score], axis=1)
        return jnp.sum(
            values * jax.nn.softmax(logits.astype(jnp.float32), axis=1).astype(values.dtype), axis=1
        )

    got = jax.jit(lambda x, s, a: csa_compressor(x, s, a, cu, cu_comp, total_comp=4))(
        kv, score, ape
    )
    np.testing.assert_allclose(
        np.asarray(got, np.float32),
        np.asarray(reference(kv, score, ape), np.float32),
        atol=8e-3,
        rtol=8e-3,
    )

    grads = jax.grad(
        lambda x, s, a: csa_compressor(x, s, a, cu, cu_comp, total_comp=4)
        .astype(jnp.float32)
        .sum(),
        argnums=(0, 1, 2),
    )(kv, score, ape)
    reference_grads = jax.grad(
        lambda x, s, a: reference(x, s, a).astype(jnp.float32).sum(), argnums=(0, 1, 2)
    )(kv, score, ape)
    for actual, expected in zip(grads, reference_grads, strict=True):
        np.testing.assert_allclose(np.asarray(actual), np.asarray(expected), atol=8e-3, rtol=8e-3)


@pytest.mark.L0
@pytest.mark.parametrize(
    "qkv_format,case",
    [
        pytest.param("bshd", None, id="BSHD"),
        pytest.param("thd", (21, 33), id="THD-unaligned"),
        pytest.param("thd", (3, 33), id="THD-no-keys"),
    ],
)
def test_dsa_indexer_forward(qkv_format, case):
    dsa = _require_sm100("indexer_forward_jax")
    scale = 128**-0.5
    kwargs = {}
    if qkv_format == "bshd":
        key = jax.random.key(4)
        q = jax.random.normal(key, (1, 16, 64, 128), jnp.bfloat16)
        k = jax.random.normal(jax.random.fold_in(key, 1), (1, 4, 1, 128), jnp.bfloat16)
        w = jax.random.normal(jax.random.fold_in(key, 2), (1, 16, 64), jnp.bfloat16)

        lengths = (q.shape[1],) * q.shape[0]
        counts = (k.shape[1],) * k.shape[0]
        bound = k.shape[1]

    else:
        required = {"cu_seqlens_q", "cu_seqlens_k", "max_seqlen_q", "max_seqlen_k"}
        if not required.issubset(signature(dsa.indexer_forward_jax).parameters):
            pytest.skip("installed cuDNN Frontend lacks THD indexer forward")
        from transformer_engine.jax.attention import SequenceDescriptor

        lengths = case
        counts = [n // 4 for n in lengths]
        descriptor = SequenceDescriptor.from_seqlens_and_offsets(
            (jnp.array([[*lengths, -1]], jnp.int32), jnp.array([[*counts, -1]], jnp.int32)),
            (
                jnp.array([[0, lengths[0], sum(lengths), -1]], jnp.int32),
                jnp.array([[0, counts[0], sum(counts), -1]], jnp.int32),
            ),
        )
        key = jax.random.key(19)
        q = jax.random.normal(key, (sum(lengths) + 1, 64, 128), jnp.bfloat16).at[-1].set(jnp.nan)
        k = (
            jax.random.normal(jax.random.fold_in(key, 1), (sum(counts) + 1, 1, 128), jnp.bfloat16)
            .at[-1]
            .set(jnp.nan)
        )
        w = (
            jax.random.normal(jax.random.fold_in(key, 2), q.shape[:2], jnp.bfloat16)
            .at[-1]
            .set(jnp.nan)
        )
        bound = (max(lengths) + 3) // 4
        kwargs = dict(sequence_descriptor=descriptor, max_seqlen_q=max(lengths), max_seqlen_k=bound)

    def reference(x, y, z):
        # Flatten only oracle views; native inputs retain their BSHD/THD layouts.
        width = (bound + 3) // 4 * 4
        output_shape = (*x.shape[:-2], width)
        x = x.reshape(-1, 64, 128)
        y = y.reshape(-1, 1, 128)
        z = z.reshape(-1, 64)
        rows = []
        qs = ks = 0
        for nq, nk in zip(lengths, counts):
            score = _indexer_scores_reference(
                x[qs : qs + nq], y[ks : ks + nk, 0], z[qs : qs + nq], relu_scale=scale
            )
            visible = 4 * (jnp.arange(nk)[None] + 1) <= jnp.arange(nq)[:, None] + 1
            rows.append(
                jnp.pad(
                    jnp.where(visible, score, -jnp.inf),
                    ((0, 0), (0, width - nk)),
                    constant_values=-jnp.inf,
                )
            )
            qs, ks = qs + nq, ks + nk
        return jnp.pad(
            jnp.concatenate(rows), ((0, x.shape[0] - qs), (0, 0)), constant_values=-jnp.inf
        ).reshape(output_shape)

    def native(x, y, z):
        return dsa_indexer(x, y, z, ratio=4, sm_scale=scale, **kwargs)

    got = jax.jit(native)(q, k, w) if qkv_format == "thd" else native(q, k, w)
    expected = reference(q, k, w)
    np.testing.assert_array_equal(np.isfinite(got), np.isfinite(expected))
    valid = np.isfinite(expected)
    np.testing.assert_allclose(
        np.asarray(got)[valid], np.asarray(expected)[valid], atol=2e-5, rtol=2e-5
    )
    if qkv_format == "thd":
        # Alter only the second segment: first-segment scores must remain unchanged.
        altered = native(q.at[lengths[0] : sum(lengths)].multiply(2), k, w)
        np.testing.assert_array_equal(got[: lengths[0]], altered[: lengths[0]])


@pytest.mark.L0
def test_dsa_sparse_attention_vjp():
    _require_sm100("sparse_attention_forward_jax", "sparse_attention_backward_jax")
    key = jax.random.key(5)
    q = jax.random.normal(key, (1, 64, 512), jnp.bfloat16) / jnp.sqrt(512)
    kv = jax.random.normal(jax.random.fold_in(key, 1), (640, 512), jnp.bfloat16)
    indices = jnp.arange(640, dtype=jnp.int32)[None]
    lengths = jnp.array([640], jnp.int32)
    sinks = jnp.zeros((64,), jnp.float32)
    got = dsa_sparse_attention(q, kv, indices, lengths, sinks)

    def reference(x, y, s):
        logits = jnp.einsum("thd,kd->thk", x.astype(jnp.float32), y.astype(jnp.float32))
        maximum = jnp.maximum(jnp.max(logits, axis=-1), s)
        probabilities = jnp.exp(logits - maximum[..., None])
        return (
            jnp.einsum("thk,kd->thd", probabilities, y.astype(jnp.float32))
            / (jnp.sum(probabilities, axis=-1) + jnp.exp(s - maximum))[..., None]
        )

    np.testing.assert_allclose(
        np.asarray(got, np.float32), np.asarray(reference(q, kv, sinks)), atol=1e-2, rtol=2e-2
    )
    grads = jax.grad(
        lambda x, y, s: dsa_sparse_attention(x, y, indices, lengths, s).astype(jnp.float32).sum(),
        argnums=(0, 1, 2),
    )(q, kv, sinks)
    expected_grads = jax.grad(lambda x, y, s: reference(x, y, s).sum(), argnums=(0, 1, 2))(
        q, kv, sinks
    )
    for actual, expected in zip(grads, expected_grads, strict=True):
        np.testing.assert_allclose(np.asarray(actual), np.asarray(expected), atol=4e-2, rtol=2e-2)


@pytest.mark.L0
@pytest.mark.parametrize("placement", ["local", "outer-shard-map"])
def test_dsa_sparse_attention_batched_matches_separate(placement):
    _require_sm100("sparse_attention_forward_jax", "sparse_attention_backward_jax")
    key = jax.random.key(59)
    q = jax.random.normal(key, (2, 1, 64, 512), jnp.bfloat16) / jnp.sqrt(512)
    q = q.at[1].set(jnp.abs(q[1]))
    kv = jax.random.normal(jax.random.fold_in(key, 1), (2, 64, 512), jnp.bfloat16)
    # If -1 is incorrectly offset for batch 1, it reads this excluded batch-0 row.
    kv = kv.at[0, 63].set(4)
    indices = jnp.full((2, 1, 64), -1, jnp.int32)
    indices = indices.at[0, 0, :3].set(jnp.array([0, 7, 13], jnp.int32))
    indices = indices.at[1, 0, :4].set(jnp.array([2, 5, 9, 15], jnp.int32))
    lengths = jnp.full((2, 1), 64, jnp.int32)
    sinks = jnp.zeros((64,), jnp.float32)
    cotangent = jax.random.normal(jax.random.fold_in(key, 2), q.shape, jnp.float32)

    def batched(x, y, sink):
        return dsa_sparse_attention(x, y, indices, lengths, sink, indexer_topk=0, softmax_scale=1.0)

    def separate(x, y, sink):
        return jnp.stack(
            [
                dsa_sparse_attention(
                    x[b], y[b], indices[b], lengths[b], sink, indexer_topk=0, softmax_scale=1.0
                )
                for b in range(2)
            ]
        )

    def loss(fn, x, y, sink):
        return jnp.sum(fn(x, y, sink).astype(jnp.float32) * cotangent)

    count = 2 if placement == "outer-shard-map" else 1
    if len(jax.devices()) < count:
        pytest.skip("outer-shard-map case requires two local CUDA devices")
    mesh = Mesh(np.array(jax.devices()[:count]), ("data",))
    if placement == "outer-shard-map":
        mapped = shard_map(
            lambda x, y, sink, ids, lens: dsa_sparse_attention(
                x, y, ids, lens, sink, indexer_topk=0, softmax_scale=1.0
            ),
            mesh=mesh,
            in_specs=(P("data"), P("data"), P(), P("data"), P("data")),
            out_specs=P("data"),
            check_rep=False,
        )

        def batched(x, y, sink):
            return mapped(x, y, sink, indices, lengths)

    with mesh:
        got = jax.jit(batched)(q, kv, sinks)
        expected = jax.jit(separate)(q, kv, sinks)
        actual_grads = jax.jit(jax.grad(lambda *xs: loss(batched, *xs), argnums=(0, 1, 2)))(
            q, kv, sinks
        )
        expected_grads = jax.jit(jax.grad(lambda *xs: loss(separate, *xs), argnums=(0, 1, 2)))(
            q, kv, sinks
        )
    np.testing.assert_allclose(
        np.asarray(got, np.float32), np.asarray(expected, np.float32), atol=1e-2, rtol=2e-2
    )
    for actual, ref in zip(actual_grads, expected_grads, strict=True):
        np.testing.assert_allclose(
            np.asarray(actual, np.float32), np.asarray(ref, np.float32), atol=4e-2, rtol=2e-2
        )


@pytest.mark.L0
def test_dense_manual_batch_ownership(monkeypatch):
    """Check wrapper placement and caller-owned loss reduction without cuDNN."""
    from transformer_engine.jax import deepseek

    if len(jax.devices()) < 4:
        pytest.skip("requires four devices (CPU devices are sufficient)")
    mesh = Mesh(np.array(jax.devices()[:4]).reshape(2, 2), ("fsdp", "expert"))
    resource = MeshResource(fsdp_resource="fsdp", ep_resource="expert")
    axes = ("fsdp", "expert")
    spec = P(axes)

    def native_scores(q, k, weights, **kwargs):
        del kwargs
        assert q.shape == (1, 4, 64, 128)
        assert k.shape == (1, 4, 1, 128)
        assert weights.shape == (1, 4, 64)
        return q.sum((-1, -2))[..., None] + k.sum((-1, -2))[:, None] + weights.sum(-1)[..., None]

    def native_loss(q, k, weights, *unused):
        del unused
        assert q.shape[0] == k.shape[0] == weights.shape[0] == 1
        return reference_loss(q, k, weights)

    def reference_loss(q, k, weights):
        return sum(
            factor * jnp.sum(x.astype(jnp.float32) ** 2)
            for factor, x in enumerate((q, k, weights), 1)
        )

    monkeypatch.setattr(deepseek, "_cudnn_indexer_forward", native_scores)
    monkeypatch.setattr(deepseek, "_indexer_sparse_kl", native_loss)
    q = (jnp.arange(4 * 4 * 64 * 128).reshape(4, 4, 64, 128) % 7 / 8).astype(jnp.bfloat16)
    k = q[:, :, :1, :]
    weights = q[..., 0]

    def loss(q, k, weights, mesh_resource=None):
        scores = jnp.zeros((q.shape[0], 4, 4), jnp.float32)
        indices = jnp.full((q.shape[0], 4, 512), -1, jnp.int32)
        target = jnp.zeros(indices.shape, jnp.float32)
        return deepseek.dsa_indexer_sparse_kl_loss(
            q, k, weights, scores, indices, target, mesh_resource=mesh_resource
        )

    expected = jax.value_and_grad(reference_loss, argnums=(0, 1, 2))(q, k, weights)
    with mesh, global_shard_guard(resource):
        scores = jax.jit(deepseek.dsa_indexer)(q, k, weights)
        actual = jax.jit(jax.value_and_grad(loss, argnums=(0, 1, 2)))(q, k, weights)
    for got, ref in zip(jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True):
        np.testing.assert_array_equal(got, ref)

    # No global_shard_guard: the fully manual caller already owns placement.
    with mesh:
        for explicit_resource in (resource, None):
            mapped_scores = shard_map(
                lambda q, k, w: deepseek.dsa_indexer(q, k, w, mesh_resource=explicit_resource),
                mesh=mesh,
                in_specs=(spec, spec, spec),
                out_specs=spec,
                check_rep=False,
            )
            mapped_loss = shard_map(
                lambda q, k, w: jax.lax.psum(loss(q, k, w, explicit_resource), axes),
                mesh=mesh,
                in_specs=(spec, spec, spec),
                out_specs=P(),
                check_rep=False,
            )
            np.testing.assert_array_equal(jax.jit(mapped_scores)(q, k, weights), scores)
            actual = jax.jit(jax.value_and_grad(mapped_loss, argnums=(0, 1, 2)))(q, k, weights)
            for got, ref in zip(jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True):
                np.testing.assert_array_equal(got, ref)

        # Exercise the ownership guard directly without version-specific partial-map APIs.
        monkeypatch.setattr(
            deepseek, "get_abstract_mesh", lambda: SimpleNamespace(manual_axes={"fsdp"})
        )
        for requested in (resource, MeshResource(ep_resource="expert")):
            with pytest.raises(ValueError, match="batch axes must all be owned"):
                deepseek._batch_axes_from_resource(requested)
        assert deepseek._batch_axes_from_resource(MeshResource(fsdp_resource="fsdp")) == ()
        with pytest.raises(ValueError, match="active tp_resource"):
            deepseek._batch_axes_from_resource(MeshResource(tp_resource="fsdp"))
        assert deepseek._batch_axes_from_resource(None, use_global=False) == ()
        assert deepseek._batch_axes_from_resource(resource, use_global=False) == axes


@pytest.mark.L0
def test_batched_csa_kernels_compound_fsdp_ep_batch_sharding():
    """FSDP and EP together form the local CSA batch dimension."""
    _require_sm100("compressor_forward_jax", "compressor_backward_jax", "indexer_forward_jax")
    if len(jax.devices()) < 4:
        pytest.skip("requires four local CUDA devices")
    mesh = Mesh(np.array(jax.devices()[:4]).reshape(2, 2), ("fsdp", "expert"))
    mesh_resource = MeshResource(fsdp_resource="fsdp", ep_resource="expert")
    key = jax.random.key(7)
    kv = jax.random.normal(key, (4, 16, 256), jnp.bfloat16)
    score = jax.random.normal(jax.random.fold_in(key, 1), kv.shape, jnp.bfloat16)
    ape = jax.random.normal(jax.random.fold_in(key, 2), (4, 256), jnp.float32)
    cu = jnp.arange(5, dtype=jnp.int32) * 16
    cu_comp = jnp.arange(5, dtype=jnp.int32) * 4
    indexer_inputs = (
        jax.random.normal(jax.random.fold_in(key, 3), (4, 16, 64, 128), jnp.bfloat16),
        jax.random.normal(jax.random.fold_in(key, 4), (4, 4, 1, 128), jnp.bfloat16),
        jax.random.normal(jax.random.fold_in(key, 5), (4, 16, 64), jnp.bfloat16),
    )

    with jax.set_mesh(mesh), global_shard_guard(mesh_resource):
        got_compressor = jax.jit(
            lambda x, s, a: csa_compressor(x, s, a, mesh_resource=mesh_resource)
        )(kv, score, ape)
        got_indexer = jax.jit(lambda q, k, w: dsa_indexer(q, k, w, ratio=4))(*indexer_inputs)

    expected_compressor = csa_compressor(
        kv.reshape(64, 256), score.reshape(64, 256), ape, cu, cu_comp, total_comp=16
    ).reshape(4, 4, 128)
    np.testing.assert_allclose(
        np.asarray(got_compressor, np.float32),
        np.asarray(expected_compressor, np.float32),
        atol=8e-3,
        rtol=8e-3,
    )
    assert got_compressor.sharding.spec[0] == ("fsdp", "expert")
    assert got_indexer.sharding.spec[0] == ("fsdp", "expert")

    def reference_loss(x, s, a):
        return (
            csa_compressor(x.reshape(64, 256), s.reshape(64, 256), a, cu, cu_comp, total_comp=16)
            .astype(jnp.float32)
            .sum()
        )

    expected_grads = jax.jit(jax.grad(reference_loss, argnums=(0, 1, 2)))(kv, score, ape)
    batch_spec = P(("fsdp", "expert"))
    with mesh:  # No global resource guard is needed inside the outer map.
        mapped_compressor = shard_map(
            csa_compressor,
            mesh=mesh,
            in_specs=(batch_spec, batch_spec, P()),
            out_specs=batch_spec,
            check_rep=False,
        )
        mapped_indexer = shard_map(
            lambda q, k, w: dsa_indexer(q, k, w, mesh_resource=mesh_resource),
            mesh=mesh,
            in_specs=(batch_spec, batch_spec, batch_spec),
            out_specs=batch_spec,
            check_rep=False,
        )
        nested_compressor = jax.jit(mapped_compressor)(kv, score, ape)
        nested_indexer = jax.jit(mapped_indexer)(*indexer_inputs)
        actual_grads = jax.jit(
            jax.grad(
                lambda x, s, a: mapped_compressor(x, s, a).astype(jnp.float32).sum(),
                argnums=(0, 1, 2),
            )
        )(kv, score, ape)
    np.testing.assert_allclose(
        np.asarray(nested_compressor, np.float32),
        np.asarray(expected_compressor, np.float32),
        atol=8e-3,
        rtol=8e-3,
    )
    np.testing.assert_allclose(nested_indexer, got_indexer, atol=8e-3, rtol=8e-3)
    for actual, expected in zip(actual_grads, expected_grads, strict=True):
        np.testing.assert_allclose(
            np.asarray(actual, np.float32),
            np.asarray(expected, np.float32),
            atol=8e-3,
            rtol=8e-3,
        )


@pytest.mark.L0
@pytest.mark.parametrize(
    "qkv_format,case",
    [
        pytest.param("bshd", 1, id="BSHD-B1"),
        pytest.param("bshd", 2, id="BSHD-B2"),
        pytest.param("thd", ((7, 0, 13, 2, 0), (1, 0, 3, 0, 0)), id="THD-mixed"),
        pytest.param("thd", ((0, 0), (0, 0)), id="THD-all-empty"),
    ],
)
def test_dsa_indexer_sparse_kl_loss_native_gradients(qkv_format, case):
    from transformer_engine.jax.deepseek import dsa_indexer_sparse_kl_loss

    dsa = _require_sm100("indexer_backward_jax")
    if "clip_log" not in signature(dsa.indexer_backward_jax).parameters:
        pytest.skip("installed cuDNN Frontend lacks unclipped indexer backward")
    kwargs = {}
    if qkv_format == "bshd":
        batch = case
        key = jax.random.key(31)
        q = jax.random.normal(key, (batch, 16, 64, 128), jnp.bfloat16)
        k = jax.random.normal(jax.random.fold_in(key, 1), (batch, 32, 1, 128), jnp.bfloat16)
        w = jax.random.normal(jax.random.fold_in(key, 2), (batch, 16, 64), jnp.bfloat16)
        ids = jnp.broadcast_to(jnp.arange(512), (batch, 16, 512))
        valid = ids < (jnp.arange(16)[None, :, None] % 9)
        ids = jnp.where(valid, ids, -1).astype(jnp.int32)
        target = jnp.where(valid, 0.7 / jnp.maximum(valid.sum(-1, keepdims=True), 1), 0).astype(
            jnp.float32
        )
        scale, coefficient, upstream = 0.17, 0.4, 1.7
        factor = upstream * coefficient
        count = jnp.maximum(jnp.sum(valid.any(-1)), 1)
        before = [np.asarray(x).copy() for x in (q, k, w, target)]

        def scores(x, y, weights):
            return _indexer_scores_reference(x, y[:, None, :, 0, :], weights) * scale

    else:
        required = {"cu_seqlens_q", "cu_seqlens_k", "max_seqlen_q", "max_seqlen_k"}
        if not required.issubset(signature(dsa.indexer_backward_jax).parameters):
            pytest.skip("installed cuDNN Frontend lacks unclipped THD indexer backward")
        from transformer_engine.jax.attention import SequenceDescriptor

        lengths, counts = case
        cq = np.cumsum((0,) + lengths).astype(np.int32)
        ck = np.cumsum((0,) + counts).astype(np.int32)
        tq, tk, width = int(cq[-1]) + 3, int(ck[-1]) + 2, 4
        key = jax.random.key(73)
        q = jax.random.normal(key, (tq, 64, 128), jnp.bfloat16).at[cq[-1] :].set(jnp.nan)
        k = (
            jax.random.normal(jax.random.fold_in(key, 1), (tk, 1, 128), jnp.bfloat16)
            .at[ck[-1] :]
            .set(jnp.nan)
        )
        w = (
            (jax.random.normal(jax.random.fold_in(key, 2), (tq, 64), jnp.bfloat16) * 0.125)
            .at[cq[-1] :]
            .set(jnp.nan)
        )
        descriptor = SequenceDescriptor.from_seqlens_and_offsets(
            (jnp.array([lengths], jnp.int32), jnp.array([counts], jnp.int32)),
            (jnp.array(cq[None]), jnp.array(ck[None])),
        )
        kwargs = dict(
            sequence_descriptor=descriptor,
            max_seqlen_q=max(max(lengths), 1),
            max_seqlen_k=width,
        )
        # Independent host construction maps selected columns to packed K for the oracle.
        row_counts = np.zeros(tq, np.int32)
        row_starts = np.zeros(tq, np.int32)
        for i in range(len(lengths)):
            row_counts[cq[i] : cq[i + 1]] = counts[i]
            row_starts[cq[i] : cq[i + 1]] = ck[i]
        valid_cols = jnp.arange(width)[None] < jnp.array(row_counts)[:, None]
        ids = jnp.broadcast_to(jnp.arange(512), (tq, 512))
        valid = ids < jnp.array(row_counts)[:, None]
        valid = valid.at[0].set(False)
        ids = jnp.where(valid, ids, -1).at[:, -1].set(jnp.array(row_counts)).astype(jnp.int32)
        # Invalid selected slots and physical capacity are poisoned deliberately.
        target = jnp.where(
            valid, 0.7 / jnp.maximum(valid.sum(-1, keepdims=True), 1), jnp.nan
        ).astype(jnp.float32)
        scale, factor, count = 0.13, 0.37, 1

        def scores(x, y, weights):
            active = jnp.any(valid_cols, -1)
            x = jnp.where(active[:, None, None], x, 0).astype(jnp.float32)
            weights = jnp.where(active[:, None], weights, 0).astype(jnp.float32)
            columns = jnp.array(row_starts)[:, None] + jnp.arange(width)[None]
            keys = y[jnp.clip(columns, 0, tk - 1), 0].astype(jnp.float32)
            keys = jnp.where(valid_cols[:, :, None], keys, 0)
            logits = _indexer_scores_reference(x, keys, weights) * scale
            return jnp.where(valid_cols, logits, jnp.nan)

    def reference(x, y, weights, teacher):
        # These synthetic selections need not satisfy forward's causal block mask.
        raw_scores = scores(x, y, weights)
        selected = jnp.take_along_axis(raw_scores, jnp.clip(ids, 0, raw_scores.shape[-1] - 1), -1)
        logits = jnp.where(valid, selected, -jnp.inf)
        logits = jnp.where(valid.any(-1, keepdims=True), logits, 0)
        log_probs = jnp.where(valid, jax.nn.log_softmax(logits), 0)
        teacher = jax.lax.stop_gradient(jnp.where(valid, teacher, 0))
        return (
            factor
            / count
            * jnp.sum(jnp.where(teacher > 0, teacher * (jnp.log(teacher + 1e-8) - log_probs), 0))
        )

    def native(x, y, weights, teacher):
        return (
            factor
            / count
            * dsa_indexer_sparse_kl_loss(
                x,
                y,
                weights,
                jax.lax.stop_gradient(scores(x, y, weights)),
                ids,
                teacher,
                sm_scale=scale,
                **kwargs,
            )
        )

    with Mesh(np.array(jax.devices()[:1]), ("data",)):
        value, actual = jax.jit(jax.value_and_grad(native, argnums=(0, 1, 2, 3)))(q, k, w, target)
        expected_value, expected = jax.jit(jax.value_and_grad(reference, argnums=(0, 1, 2, 3)))(
            q, k, w, target
        )
    np.testing.assert_allclose(np.asarray(value), np.asarray(expected_value), atol=2e-5, rtol=2e-5)
    for got, ref in zip(actual[:3], expected[:3], strict=True):
        a, r = np.asarray(got, np.float32).ravel(), np.asarray(ref, np.float32).ravel()
        assert np.isfinite(a).all()
        if np.any(r):
            cosine = a @ r / (np.linalg.norm(a) * np.linalg.norm(r))
            rms_relative = np.linalg.norm(a - r) / np.linalg.norm(r)
            assert cosine >= 0.999 and rms_relative <= 0.02, (cosine, rms_relative)
        else:
            np.testing.assert_array_equal(a, np.zeros_like(a))
    np.testing.assert_array_equal(np.asarray(actual[3]), np.zeros(target.shape, np.float32))
    if qkv_format == "thd":
        for got, end in zip(actual[:3], (cq[-1], ck[-1], cq[-1]), strict=True):
            np.testing.assert_array_equal(np.asarray(got[end:]), 0)
    else:
        for original, operand in zip(before, (q, k, w, target), strict=True):
            np.testing.assert_array_equal(original, np.asarray(operand))
