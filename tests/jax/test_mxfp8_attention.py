# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""MXFP8 attention preparation, numerical, and integration tests."""

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from test_fused_attn import attention_reference as _reference

from transformer_engine.common.cudnn import mxfp8_utils as mxfp8
from transformer_engine.common.cudnn.graph import mxfp8_scale_spec
from transformer_engine.jax.attention import (
    AttnBiasType,
    AttnMaskType,
    AttnSoftmaxType,
    QKVLayout,
    SequenceDescriptor,
    fused_attn,
    quantize_attention_qkv,
)
from transformer_engine.jax.cpp_extensions import cudnn_attention
from transformer_engine.jax.cpp_extensions import mxfp8_attention
from transformer_engine.jax.sharding import MeshResource, global_shard_guard


@pytest.mark.parametrize("columnwise", (False, True))
@pytest.mark.parametrize("dim", ((2, 3, 128, 64), (1, 4, 256, 96), (2, 1, 384, 160)))
def test_scale_reordering_matches_graph(dim, columnwise):
    """Preparation and cuDNN agree on scale tensor padding for each batch and head."""
    batch, heads, seqlen, head_dim = dim
    scale_shape = (
        (batch, heads, seqlen // 32, head_dim)
        if columnwise
        else (batch, heads, seqlen, head_dim // 32)
    )
    padded, tiled, permutation = mxfp8.scale_reordering(scale_shape, columnwise)
    assert padded == mxfp8_scale_spec(dim, "bhsd", columnwise).dim
    assert math.prod(tiled) == math.prod(padded)
    assert sorted(permutation) == list(range(len(tiled)))


@pytest.mark.parametrize("dim", ((2, 3, 256, 64), (2, 3, 256, 192), (1, 2, 384, 320)))
def test_columnwise_scale_layout_is_head_dim_tile_major(dim):
    """Columnwise scales put 128-wide head-dim tiles outermost, as cuDNN's backward expects."""
    batch, heads, seqlen, head_dim = dim
    shape = (batch, heads, seqlen // 32, head_dim)
    scale = np.arange(math.prod(shape), dtype=np.int64).reshape(shape)
    padded, tiled, permutation = mxfp8.scale_reordering(shape, columnwise=True)
    pad = tuple((0, target - size) for size, target in zip(shape, padded))
    storage = np.pad(scale, pad, constant_values=-1).swapaxes(-2, -1)
    storage = storage.reshape(tiled).transpose(permutation).reshape(-1)
    s_tiles = padded[2] // 4
    for b, h, s, d in np.ndindex(*shape):
        tile = ((d // 128 * batch + b) * heads + h) * s_tiles + s // 4
        offset = tile * 512 + (d % 32) * 16 + (d % 128 // 32) * 4 + s % 4
        assert storage[offset] == scale[b, h, s, d]


@pytest.mark.parametrize("num_gqa_groups", (4, 2))
@pytest.mark.parametrize("head_dims", ((192, 128), (128, 128)))
def test_mla_head_dimensions_fp8_backward(head_dims, num_gqa_groups, monkeypatch):
    """MXFP8 backward is accurate for MLA head dims (d_qk 192, d_v 128)."""
    _require_mxfp8()
    monkeypatch.setenv("NVTE_FP8_DPA_BWD", "1")
    dq, dv = head_dims
    keys = jax.random.split(jax.random.PRNGKey(0), 4)
    q = jax.random.normal(keys[0], (2, 256, 4, dq), jnp.float32).astype(jnp.bfloat16)
    k = jax.random.normal(keys[1], (2, 256, num_gqa_groups, dq), jnp.float32).astype(q.dtype)
    v = jax.random.normal(keys[2], (2, 256, num_gqa_groups, dv), jnp.float32).astype(q.dtype)
    do = jax.random.normal(keys[3], (2, 256, 4, dv), jnp.float32)
    inputs = (q, k, v)
    scale = dq**-0.5

    def mxfp8_loss(xs):
        return (_attention(xs, scaling_factor=scale).astype(jnp.float32) * do).sum()

    def reference_loss(xs):
        xs = tuple(x.astype(jnp.float32) for x in xs)
        return (_reference(xs, scaling_factor=scale) * do).sum()

    actual = jax.jit(jax.grad(mxfp8_loss))(inputs)
    expected = jax.jit(jax.grad(reference_loss))(inputs)
    for name, grad, ref in zip(("dq", "dk", "dv"), actual, expected):
        grad, ref = np.asarray(grad, np.float64), np.asarray(ref, np.float64)
        for start in range(0, grad.shape[-1], 32):
            g, r = grad[..., start : start + 32], ref[..., start : start + 32]
            rel = float(np.linalg.norm(g - r) / np.linalg.norm(r))
            assert rel < 0.15, f"{name} dims {start}-{start + 31}: relative L2 error {rel:.3f}"


def test_quantization_directions():
    """Forward V contracts over sequence; backward Q/K need both directions."""
    assert mxfp8.quantization_direction() == ((True, False), (True, False), (False, True))
    assert mxfp8.quantization_direction(True) == ((True, True), (True, True), (True, False))
    assert not mxfp8.shape_error(128, 256, 64, 96)
    assert mxfp8.shape_error(129, 256, 64, 96)
    assert mxfp8.shape_error(128, 256, 64, 80)


def _require_mxfp8():
    reason = mxfp8.support_error(
        cudnn_attention.device_capabilities()[0], cudnn_attention.cudnn_version(), "bshd"
    )
    if reason:
        pytest.skip(reason)


def _attention(qkv, **kwargs):
    options = dict(
        attn_bias_type=AttnBiasType.NO_BIAS,
        attn_mask_type=AttnMaskType.NO_MASK,
        softmax_type=AttnSoftmaxType.VANILLA_SOFTMAX,
        qkv_layout=QKVLayout.BSHD_BSHD_BSHD,
        scaling_factor=0.125,
        dropout_probability=0.0,
        is_training=True,
        fp8="mxfp8",
    )
    options.update(kwargs)
    descriptor = options.pop("sequence_descriptor", SequenceDescriptor())
    seed = options.pop("seed", None)
    return fused_attn(qkv, None, descriptor, seed, **options)


@pytest.mark.parametrize("dtype", (jnp.float16, jnp.bfloat16))
@pytest.mark.parametrize("fp8_backward", (False, True))
@pytest.mark.parametrize("is_training", (False, True))
def test_dense_forward_backward(dtype, fp8_backward, is_training, monkeypatch):
    """Exactly representable inputs/probabilities retain model-precision accuracy."""
    _require_mxfp8()
    monkeypatch.setenv("NVTE_FP8_DPA_BWD", "1" if fp8_backward else "0")
    q = jnp.full((1, 128, 2, 64), 0.5, dtype)
    k = jnp.full((1, 128, 1, 64), 0.5, dtype)
    v = jnp.zeros_like(k).at[:, ::2, :, 0].set(1.0)
    inputs = (q, k, v)
    attention = lambda xs: _attention(xs, is_training=is_training)
    actual = jax.jit(attention)(inputs)
    expected = jax.jit(_reference)(inputs)
    np.testing.assert_allclose(actual, expected, rtol=5e-3, atol=5e-4)
    assert actual.dtype == dtype
    grads = jax.jit(jax.grad(lambda xs: attention(xs).sum()))(inputs)
    reference_grads = jax.jit(jax.grad(lambda xs: _reference(xs).sum()))(inputs)
    for actual_grad, expected_grad in zip(grads, reference_grads):
        assert actual_grad.dtype == dtype
        np.testing.assert_allclose(actual_grad, expected_grad, rtol=1e-2, atol=1e-3)


def _pack(qkv, layout):
    q, k, v = qkv
    if layout.is_qkvpacked():
        return (jnp.stack((q, k, v), axis=-3),)
    if layout.is_kvpacked():
        return q, jnp.stack((k, v), axis=-3)
    return qkv


def _unpack(qkv, layout):
    if layout.is_qkvpacked():
        return tuple(qkv[0][..., i, :, :] for i in range(3))
    if layout.is_kvpacked():
        return qkv[0], qkv[1][..., 0, :, :], qkv[1][..., 1, :, :]
    return qkv


@pytest.mark.parametrize("layout", (QKVLayout.BS3HD, QKVLayout.BSHD_BS2HD))
@pytest.mark.parametrize("dtype", (jnp.float16, jnp.bfloat16))
@pytest.mark.parametrize("fp8_backward", (False, True))
def test_packed_forward_backward(layout, dtype, fp8_backward, monkeypatch):
    """Packed result storage preserves every gradient slice and original layout."""
    _require_mxfp8()
    monkeypatch.setenv("NVTE_FP8_DPA_BWD", "1" if fp8_backward else "0")
    q = jnp.full((2, 128, 2, 64), 0.5, dtype)
    kv = q if layout.is_qkvpacked() else q[:, :, :1]
    value = jnp.zeros_like(kv).at[:, ::2, :, 0].set(1.0)
    inputs = _pack((q, kv, value), layout)
    attention = lambda xs: _attention(xs, qkv_layout=layout)
    reference = lambda xs: _reference(_unpack(xs, layout))
    np.testing.assert_allclose(jax.jit(attention)(inputs), reference(inputs), rtol=5e-3, atol=5e-4)
    actual = jax.jit(jax.grad(lambda xs: attention(xs).sum()))(inputs)
    expected = jax.jit(jax.grad(lambda xs: reference(xs).sum()))(inputs)
    for grad, ref_grad, operand in zip(actual, expected, inputs):
        assert grad.shape == operand.shape
        assert grad.dtype == dtype
        np.testing.assert_allclose(grad, ref_grad, rtol=1e-2, atol=1e-3)


@pytest.mark.parametrize("kind", ("dense", "causal", "bottom_right", "padding", "window"))
@pytest.mark.parametrize("fp8_backward", (False, True))
def test_gqa_masks(kind, fp8_backward, monkeypatch):
    """Bound the error from cuDNN's internal FP8 probabilities and dP on nonuniform data."""
    _require_mxfp8()
    monkeypatch.setenv("NVTE_FP8_DPA_BWD", "1" if fp8_backward else "0")
    keys = jax.random.split(jax.random.key(123), 4)
    sq, sk = (128, 256) if kind == "bottom_right" else (128, 128)
    q = jax.random.choice(keys[0], jnp.array([-0.5, 0.5], jnp.bfloat16), (2, sq, 4, 64))
    k = jax.random.choice(keys[1], jnp.array([-0.5, 0.5], jnp.bfloat16), (2, sk, 2, 64))
    v = jax.random.choice(keys[2], jnp.array([-1.0, 1.0], jnp.bfloat16), k.shape)
    weight = jax.random.choice(keys[3], jnp.array([-1.0, 1.0], jnp.bfloat16), q.shape)
    qpos, kpos = jnp.arange(sq)[:, None], jnp.arange(sk)[None, :]
    mask = jnp.ones((2, sq, sk), jnp.bool_)
    options = {}
    if kind in ("causal", "bottom_right"):
        diagonal = sk - sq if kind == "bottom_right" else 0
        mask &= kpos <= qpos + diagonal
        options["attn_mask_type"] = (
            AttnMaskType.CAUSAL_BOTTOM_RIGHT_MASK if diagonal else AttnMaskType.CAUSAL_MASK
        )
    elif kind == "padding":
        qlength, klength = jnp.array([112, 96]), jnp.array([96, 80])
        mask &= (qpos[None] < qlength[:, None, None]) & (kpos[None] < klength[:, None, None])
        options.update(
            attn_mask_type=AttnMaskType.PADDING_MASK,
            sequence_descriptor=SequenceDescriptor.from_seqlens((qlength, klength)),
        )
    elif kind == "window":
        mask &= (kpos >= qpos - 31) & (kpos <= qpos + 15)
        options["window_size"] = (31, 15)
    inputs = (q, k, v)
    attention = lambda xs: _attention(xs, **options)
    reference = lambda xs: _reference(xs, mask)
    actual = jax.jit(attention)(inputs)
    expected = jax.jit(reference)(inputs)
    relative_error = lambda a, b: float(jnp.linalg.norm(a - b) / jnp.linalg.norm(b))
    assert relative_error(actual, expected) < 0.04
    actual_grads = jax.jit(jax.grad(lambda xs: (attention(xs) * weight).sum()))(inputs)
    expected_grads = jax.jit(jax.grad(lambda xs: (reference(xs) * weight).sum()))(inputs)
    for actual_grad, expected_grad in zip(actual_grads, expected_grads):
        assert relative_error(actual_grad, expected_grad) < 0.08


@pytest.mark.parametrize("softmax", tuple(AttnSoftmaxType))
@pytest.mark.parametrize("deterministic", (False, True))
def test_softmax_variants(softmax, deterministic, monkeypatch):
    """MXFP8 attention preserves attention-sink outputs and learnable-sink gradients."""
    _require_mxfp8()
    monkeypatch.setenv("NVTE_ALLOW_NONDETERMINISTIC_ALGO", "0" if deterministic else "1")
    q = jnp.zeros((1, 128, 2, 64), jnp.bfloat16)
    v = jnp.zeros_like(q).at[:, ::2, :, 0].set(1.0)
    sink = jnp.zeros((1, 2, 1, 1), jnp.float32)
    options = dict(softmax_type=softmax)
    if softmax == AttnSoftmaxType.LEARNABLE_SOFTMAX:
        options["softmax_offset"] = sink
    actual = jax.jit(lambda xs: _attention(xs, **options))((q, q, v))
    denominator = 128 if softmax == AttnSoftmaxType.VANILLA_SOFTMAX else 129
    expected = jnp.zeros_like(actual).at[..., 0].set(64 / denominator)
    np.testing.assert_allclose(actual, expected, rtol=1e-2, atol=5e-4)
    gradients = jax.jit(jax.grad(lambda xs: _attention(xs, **options).sum()))((q, q, v))
    assert all(bool(jnp.all(jnp.isfinite(grad))) for grad in gradients)
    np.testing.assert_allclose(gradients[2], 128 / denominator, rtol=1e-2, atol=5e-4)
    if softmax == AttnSoftmaxType.LEARNABLE_SOFTMAX:
        dsink = jax.jit(
            jax.grad(lambda s: _attention((q, q, v), softmax_type=softmax, softmax_offset=s).sum())
        )(sink)
        np.testing.assert_allclose(dsink, -128 * 64 / denominator**2, rtol=2e-2, atol=1e-3)


@pytest.mark.parametrize("head_dims", ((64, 128), (128, 64), (128, 128)))
def test_different_head_dimensions(head_dims):
    """Per-head scales retain their direction when QK and V dimensions differ."""
    _require_mxfp8()
    dq, dv = head_dims
    q = jnp.full((1, 128, 2, dq), 0.5, jnp.bfloat16)
    k = jnp.full((1, 256, 1, dq), 0.5, jnp.bfloat16)
    v = jnp.zeros((1, 256, 1, dv), jnp.bfloat16).at[:, ::2, :, 0].set(1.0)
    inputs = (q, k, v)
    np.testing.assert_allclose(jax.jit(_attention)(inputs), _reference(inputs), atol=5e-4)
    actual = jax.jit(jax.grad(lambda xs: _attention(xs).sum()))(inputs)
    expected = jax.jit(jax.grad(lambda xs: _reference(xs).sum()))(inputs)
    for grad, ref_grad in zip(actual, expected):
        np.testing.assert_allclose(grad, ref_grad, rtol=1e-2, atol=1e-3)


def test_large_head_model_precision_backward(monkeypatch):
    """Compare large-head model-precision gradients with the reference."""
    _require_mxfp8()
    q = jnp.full((1, 128, 2, 192), 0.5, jnp.bfloat16)
    k = jnp.full((1, 256, 1, 192), 0.5, q.dtype)
    v = jnp.zeros((1, 256, 1, 128), q.dtype).at[:, ::2, :, 0].set(1.0)
    inputs = (q, k, v)
    monkeypatch.setenv("NVTE_FP8_DPA_BWD", "0")
    np.testing.assert_allclose(jax.jit(_attention)(inputs), _reference(inputs), atol=5e-4)
    grads = jax.jit(jax.grad(lambda xs: _attention(xs).sum()))(inputs)
    reference = jax.jit(jax.grad(lambda xs: _reference(xs).sum()))(inputs)
    for grad, ref in zip(grads, reference):
        np.testing.assert_allclose(grad, ref, rtol=1e-2, atol=1e-3)


def test_checkpoint_and_dropout_guard(monkeypatch):
    """Recomputation preserves gradients and unsupported dropout has an actionable error."""
    _require_mxfp8()
    monkeypatch.setenv("NVTE_FP8_DPA_BWD", "0")
    q = jnp.zeros((1, 128, 2, 64), jnp.bfloat16)
    v = jnp.zeros_like(q).at[..., 0].set(1.0)
    inputs = (q, q, v)
    forward = lambda xs, key: _attention(xs, seed=key)
    key = jax.random.PRNGKey(41)
    actual = jax.jit(forward)(inputs, key)
    np.testing.assert_array_equal(actual, jax.jit(forward)(inputs, key))
    np.testing.assert_allclose(actual[..., 0], 1.0)
    plain = jax.jit(jax.value_and_grad(lambda xs: forward(xs, key).sum()))(inputs)
    recomputed = jax.jit(jax.value_and_grad(lambda xs: jax.checkpoint(forward)(xs, key).sum()))(
        inputs
    )
    for value, reference in zip(jax.tree.leaves(plain), jax.tree.leaves(recomputed)):
        assert bool(jnp.all(jnp.isfinite(value)))
        np.testing.assert_array_equal(value, reference)
    with pytest.raises(ValueError, match="MXFP8 attention does not support dropout"):
        jax.jit(lambda xs: _attention(xs, seed=key, dropout_probability=0.25))(inputs)
    # Inference ignores the configured training dropout probability.
    np.testing.assert_array_equal(
        actual,
        jax.jit(lambda xs: _attention(xs, dropout_probability=0.25, is_training=False))(inputs),
    )


@pytest.mark.parametrize(
    "layout", (QKVLayout.BS3HD, QKVLayout.BSHD_BS2HD, QKVLayout.BSHD_BSHD_BSHD)
)
@pytest.mark.parametrize("fp8_backward", (False, True))
def test_prequantized_inputs(layout, fp8_backward, monkeypatch):
    """Reuse supplied quantizations and return gradients to the model-precision arrays."""
    _require_mxfp8()
    monkeypatch.setenv("NVTE_FP8_DPA_BWD", "1" if fp8_backward else "0")
    q = jnp.full((1, 128, 2, 64), 0.5, jnp.bfloat16)
    v = jnp.zeros_like(q).at[:, ::2, :, 0].set(1.0)
    inputs = _pack((q, q, v), layout)
    prepared = jax.jit(quantize_attention_qkv)((q, q, v))
    reference = lambda xs: _attention(xs, qkv_layout=layout)
    expected = jax.jit(jax.value_and_grad(lambda xs: reference(xs).sum()))(inputs)

    def fail_requantization(*args, **kwargs):
        raise AssertionError("Supplied QKV must be consumed without requantization")

    monkeypatch.setattr(mxfp8_attention, "prepare_qkv", fail_requantization)
    forward = lambda xs, buffers: _attention(xs, qkv_layout=layout, quantized_qkv=buffers)
    actual = jax.jit(jax.value_and_grad(lambda xs, ys: forward(xs, ys).sum()))(inputs, prepared)
    for value, ref in zip(jax.tree.leaves(actual), jax.tree.leaves(expected)):
        assert value.dtype == ref.dtype
        np.testing.assert_array_equal(value, ref)
    # In one compiled training step, buffer preparation is non-differentiable
    # while the attention VJP still supplies model-precision QKV gradients.
    integrated = jax.jit(
        jax.value_and_grad(
            lambda xs: forward(xs, quantize_attention_qkv(_unpack(xs, layout))).sum()
        )
    )(inputs)
    for value, ref in zip(jax.tree.leaves(integrated), jax.tree.leaves(expected)):
        np.testing.assert_array_equal(value, ref)


def test_prequantized_values_and_validation():
    """Supplied FP8 values determine the output; incompatible modes fail at the API boundary."""
    _require_mxfp8()
    q = jnp.zeros((1, 128, 2, 64), jnp.bfloat16)
    v = q.at[..., 0].set(1.0)
    prepared = jax.jit(quantize_attention_qkv)((q, q, v))
    output = jax.jit(lambda xs, ys: _attention(xs, quantized_qkv=ys))((q, q, q), prepared)
    np.testing.assert_allclose(output, v)
    with pytest.raises(ValueError, match="requires fp8"):
        _attention((q, q, v), quantized_qkv=prepared, fp8=False)
    with pytest.raises(ValueError, match="three separate BSHD"):
        quantize_attention_qkv((q,))
    with pytest.raises(ValueError, match="FP16/BF16"):
        quantize_attention_qkv((q.astype(jnp.float32), q, v))
    with pytest.raises(ValueError, match="unswizzled E4M3"):
        swapped = prepared[0].__class__(prepared[2].colwise_tensor, prepared[2].rowwise_tensor)
        _attention((q, q, v), quantized_qkv=(prepared[0], prepared[0], swapped))
    mesh = jax.sharding.Mesh(np.asarray(jax.local_devices()[:2]), ("cp",))
    with jax.set_mesh(mesh), global_shard_guard(MeshResource(cp_resource="cp")):
        with pytest.raises(ValueError, match="does not support THD"):
            _attention((q, q, v), qkv_layout=QKVLayout.THD_THD_THD, context_parallel_axis="cp")


def test_prequantized_vmap_and_checkpoint():
    """Independent mapped attention calls retain scale boundaries and model gradients."""
    _require_mxfp8()
    q = jnp.full((2, 1, 128, 2, 64), 0.5, jnp.bfloat16)
    v = jnp.zeros_like(q).at[:, :, ::2, :, 0].set(1.0)
    inputs = q, q, v
    forward = lambda xs: _attention(xs, quantized_qkv=quantize_attention_qkv(xs))
    plain = jax.jit(jax.vmap(jax.value_and_grad(lambda xs: forward(xs).sum())))(inputs)
    remat = jax.jit(jax.vmap(jax.value_and_grad(lambda xs: jax.checkpoint(forward)(xs).sum())))(
        inputs
    )
    reference = jax.jit(jax.vmap(jax.value_and_grad(lambda xs: _reference(xs).sum())))(inputs)
    for value, recomputed, ref in zip(
        jax.tree.leaves(plain), jax.tree.leaves(remat), jax.tree.leaves(reference)
    ):
        np.testing.assert_array_equal(value, recomputed)
        np.testing.assert_allclose(value, ref, rtol=1e-2, atol=1e-3)


@pytest.mark.parametrize("transpose", (False, True))
def test_flax_prequantized_inputs(transpose):
    """BSHD and SBHD Flax calls consume the same prequantized BHSD operands."""
    from transformer_engine.jax.flax import DotProductAttention

    _require_mxfp8()
    q = jnp.full((1, 128, 2, 64), 0.5, jnp.bfloat16)
    v = jnp.zeros_like(q).at[:, ::2, :, 0].set(1.0)
    prepared = jax.jit(quantize_attention_qkv)((q, q, v))
    # A dropped quantized_qkv argument would produce zeros from the nominal V.
    v = jnp.zeros_like(v)
    if transpose:
        q, v = q.swapaxes(0, 1), v.swapaxes(0, 1)
    module = DotProductAttention(
        head_dim=64,
        num_attention_heads=2,
        attn_mask_type="no_mask",
        transpose_batch_sequence=transpose,
        fp8="mxfp8",
    )
    variables = module.init(
        jax.random.key(0), q, q, v, SequenceDescriptor(), quantized_qkv=prepared
    )
    forward = lambda xs: module.apply(variables, *xs, SequenceDescriptor(), quantized_qkv=prepared)
    actual = jax.jit(forward)((q, q, v))
    expected = jnp.zeros_like(actual).at[..., 0].set(0.5)
    np.testing.assert_allclose(actual, expected, atol=5e-4)
    grads = jax.jit(jax.grad(lambda xs: forward(xs).sum()))((q, q, v))
    np.testing.assert_allclose(grads[2], 1.0, atol=1e-3)
