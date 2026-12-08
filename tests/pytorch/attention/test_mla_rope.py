# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

import math

import pytest
import torch

from transformer_engine.pytorch.attention import rope as mla_rope
from transformer_engine.pytorch.module import LayerNormLinear


@pytest.mark.parametrize("nope,rope,vdim", [(64, 32, 64), (48, 32, 64), (64, 48, 64), (64, 32, 48)])
@pytest.mark.parametrize("fmt", ["sbhd", "bshd"])
def test_mla_rope_matches_pytorch(nope, rope, vdim, fmt):
    if mla_rope._triton_rope_module() is None:
        pytest.skip("Triton unavailable")
    s, b, h = 64, 2, 4
    cos, sin = mla_rope.build_mla_rope_tables(s, rope, device="cuda")

    torch.manual_seed(0)
    shape = (s, b, h) if fmt == "sbhd" else (b, s, h)
    pos_shape = (s, b, 1, rope) if fmt == "sbhd" else (b, s, 1, rope)
    q_leaf = torch.randn(*shape, nope + rope, device="cuda", requires_grad=True)
    kv_leaf = torch.randn(*shape, nope + vdim, device="cuda", requires_grad=True)
    pos_leaf = torch.randn(*pos_shape, device="cuda", requires_grad=True)
    grad_q = torch.randn(*shape, nope + rope, device="cuda")
    grad_k = torch.randn(*shape, nope + rope, device="cuda")
    grad_v = torch.randn(*shape, vdim, device="cuda")

    q, kv, pos = q_leaf * 1.0, kv_leaf * 1.0, pos_leaf * 1.0
    q_out = mla_rope.apply_mla_rope_q(
        q, head_dim_nope=nope, head_dim_rope=rope, cos_table=cos, sin_table=sin, tensor_format=fmt
    )
    k_out, v_out = mla_rope.apply_mla_rope_kv(
        kv,
        pos,
        head_dim_nope=nope,
        head_dim_rope=rope,
        head_dim_v=vdim,
        cos_table=cos,
        sin_table=sin,
        tensor_format=fmt,
    )
    torch.autograd.backward([q_out, k_out, v_out], [grad_q.clone(), grad_k.clone(), grad_v.clone()])
    grads_t = (q_leaf.grad.clone(), kv_leaf.grad.clone(), pos_leaf.grad.clone())
    q_leaf.grad = kv_leaf.grad = pos_leaf.grad = None

    seq_dim = 0 if fmt == "sbhd" else 1
    q_ref = torch.cat(
        (
            (q_leaf * 1.0)[..., :nope],
            mla_rope._rotate_mla_interleaved_to_neox((q_leaf * 1.0)[..., nope:], cos, sin, seq_dim),
        ),
        dim=-1,
    )
    k_ref = torch.cat(
        (
            (kv_leaf * 1.0)[..., :nope],
            mla_rope._rotate_mla_interleaved_to_neox(pos_leaf * 1.0, cos, sin, seq_dim).expand(
                *shape, rope
            ),
        ),
        dim=-1,
    )
    v_ref = (kv_leaf * 1.0)[..., nope:]
    torch.autograd.backward([q_ref, k_ref, v_ref], [grad_q.clone(), grad_k.clone(), grad_v.clone()])

    torch.testing.assert_close(q_out, q_ref, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(k_out, k_ref, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(v_out, v_ref, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(grads_t[0], q_leaf.grad, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(grads_t[1], kv_leaf.grad, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(grads_t[2], pos_leaf.grad, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("compiled", [False, True])
def test_mla_rope_q_preserves_input_and_gradient(compiled):
    if mla_rope._triton_rope_module() is None:
        pytest.skip("Triton unavailable")
    s, b, h, nope, rope = 8, 2, 4, 64, 32
    cos, sin = mla_rope.build_mla_rope_tables(s, rope, device="cuda")
    q = torch.randn(s, b, h, nope + rope, device="cuda", requires_grad=True)
    q_before = q.detach().clone()
    incoming_grad = torch.randn_like(q)
    grad_before = incoming_grad.clone()
    apply_rope = lambda x: mla_rope.apply_mla_rope_q(
        x, head_dim_nope=nope, head_dim_rope=rope, cos_table=cos, sin_table=sin
    )
    if compiled:
        apply_rope = torch.compile(apply_rope, fullgraph=True)

    aux = (q * q).sum()
    rotated = apply_rope(q)
    assert rotated.data_ptr() != q.data_ptr()
    torch.autograd.backward((rotated, aux), (incoming_grad, torch.ones_like(aux)))

    q_ref = q_before.requires_grad_()
    rotated_ref = torch.cat(
        (
            q_ref[..., :nope],
            mla_rope._rotate_mla_interleaved_to_neox(q_ref[..., nope:], cos, sin, 0),
        ),
        dim=-1,
    )
    torch.autograd.backward(
        (rotated_ref, (q_ref * q_ref).sum()), (grad_before, torch.ones_like(aux))
    )
    torch.testing.assert_close(q, q_before)
    torch.testing.assert_close(incoming_grad, grad_before)
    torch.testing.assert_close(rotated, rotated_ref)
    torch.testing.assert_close(q.grad, q_ref.grad)


def test_mla_rope_q_in_place_eager():
    if mla_rope._triton_rope_module() is None:
        pytest.skip("Triton unavailable")
    s, b, h, nope, rope = 8, 2, 4, 64, 32
    cos, sin = mla_rope.build_mla_rope_tables(s, rope, device="cuda")
    leaf = torch.randn(s, b, h, nope + rope, device="cuda", requires_grad=True)
    q = (leaf * 1).view(s, b, h, nope + rope)
    q_before = q.detach().clone()
    incoming_grad = torch.randn_like(q)
    grad_before = incoming_grad.clone()
    rotated = mla_rope.apply_mla_rope_q(
        q, head_dim_nope=nope, head_dim_rope=rope, cos_table=cos, sin_table=sin, in_place=True
    )
    assert rotated.data_ptr() == q.data_ptr()
    torch.autograd.backward(rotated, incoming_grad)

    q_ref = q_before.requires_grad_()
    rotated_ref = torch.cat(
        (
            q_ref[..., :nope],
            mla_rope._rotate_mla_interleaved_to_neox(q_ref[..., nope:], cos, sin, 0),
        ),
        dim=-1,
    )
    torch.autograd.backward(rotated_ref, grad_before)
    torch.testing.assert_close(rotated, rotated_ref)
    torch.testing.assert_close(incoming_grad, grad_before)
    torch.testing.assert_close(leaf.grad, q_ref.grad)


def test_mla_rope_q_in_place_rejects_compile():
    if mla_rope._triton_rope_module() is None:
        pytest.skip("Triton unavailable")
    s, b, h, nope, rope = 8, 2, 4, 64, 32
    cos, sin = mla_rope.build_mla_rope_tables(s, rope, device="cuda")
    q = torch.randn(s, b, h, nope + rope, device="cuda")
    compiled = torch.compile(
        lambda x: mla_rope.apply_mla_rope_q(
            x, head_dim_nope=nope, head_dim_rope=rope, cos_table=cos, sin_table=sin, in_place=True
        ),
        fullgraph=True,
    )
    with pytest.raises(RuntimeError, match="in_place=True is not supported under torch.compile"):
        compiled(q)


def test_mla_rope_q_layernormlinear_view():
    if mla_rope._triton_rope_module() is None:
        pytest.skip("Triton unavailable")
    s, b, h, nope, rope = 8, 2, 4, 64, 32
    cos, sin = mla_rope.build_mla_rope_tables(s, rope, device="cuda")
    projection = LayerNormLinear(
        64, h * (nope + rope), normalization="RMSNorm", params_dtype=torch.float32, device="cuda"
    )
    x = torch.randn(s, b, 64, device="cuda", requires_grad=True)
    q = projection(x).view(s, b, h, nope + rope)
    q_before = q.detach().clone()
    rotated = mla_rope.apply_mla_rope_q(
        q, head_dim_nope=nope, head_dim_rope=rope, cos_table=cos, sin_table=sin
    )
    rotated.sum().backward()

    rotated_ref = torch.cat(
        (
            q_before[..., :nope],
            mla_rope._rotate_mla_interleaved_to_neox(q_before[..., nope:], cos, sin, 0),
        ),
        dim=-1,
    )
    torch.testing.assert_close(q, q_before)
    torch.testing.assert_close(rotated, rotated_ref)
    assert x.grad is not None


def test_rope_tables_yarn():
    s, rope = 8192, 64
    cos, sin = mla_rope.build_mla_rope_tables(s, rope, device="cuda")
    cos_none, sin_none = mla_rope.build_mla_rope_tables(s, rope, device="cuda", scaling_factor=None)
    assert torch.equal(cos, cos_none) and torch.equal(sin, sin_none)

    yarn = dict(scaling_factor=40.0, original_max_position_embeddings=4096)
    cos_y, sin_y = mla_rope.build_mla_rope_tables(s, rope, device="cuda", **yarn)
    factor = mla_rope.yarn_concentration_factor(40.0, 1.0, 0.0)
    assert factor == pytest.approx(0.1 * math.log(40.0) + 1.0)
    # amplitude scaled by the concentration factor
    torch.testing.assert_close(cos_y**2 + sin_y**2, torch.full_like(cos_y, factor**2))
    # high-frequency dims untouched, low-frequency dims interpolated by 1/scaling_factor
    torch.testing.assert_close(cos_y[:, 0] / factor, cos[:, 0])
    angle_y = torch.atan2(sin_y[:, rope // 2 - 1], cos_y[:, rope // 2 - 1])
    angle = torch.atan2(sin[:, rope // 2 - 1], cos[:, rope // 2 - 1])
    torch.testing.assert_close(angle_y[:64], angle[:64] / 40.0, atol=1e-4, rtol=0)
