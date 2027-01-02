# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Fused BHSD permute + GEMM swizzle of MXFP8 attention scales (Triton) against the
separate permute and swizzle kernels."""

import copy
import pathlib
import sys

import pytest
import torch

import transformer_engine.pytorch as te
from transformer_engine.common.recipe import MXFP8BlockScaling
from transformer_engine.pytorch.attention.dot_product_attention import (
    _attention_backends,
    utils as dpa_utils,
)
from transformer_engine.pytorch.quantization import FP8GlobalStateManager
from transformer_engine.pytorch.tensor.mxfp8_tensor import MXFP8Quantizer
from transformer_engine.pytorch.triton import mxfp8_bhsd_swizzle as fused

_current_file = pathlib.Path(__file__).resolve()
sys.path = [str(_current_file.parent.parent)] + sys.path
from utils import ModelConfig, get_available_attention_backends

mxfp8_available, reason_for_no_mxfp8 = te.is_mxfp8_available(return_reason=True)
pytestmark = pytest.mark.skipif(not mxfp8_available, reason=reason_for_no_mxfp8)


def _quantize(src_format, S, B, H, dims, rowwise=True, columnwise=True, seed=0):
    """MXFP8 tensors with data and scales in src_format, not yet permuted or swizzled."""
    torch.manual_seed(seed)
    pairs = []
    for D in dims:
        shape = (S, B, H, D) if src_format == "sbhd" else (B, S, H, D)
        x = torch.randn(shape, device="cuda", dtype=torch.bfloat16)
        x = x * torch.rand(shape[:-1] + (1,), device="cuda") * 10
        quantizer = MXFP8Quantizer(
            fp8_dtype=te.DType.kFloat8E4M3, rowwise=rowwise, columnwise=columnwise
        )
        pairs.append((x, quantizer))
    return dpa_utils.mxfp8_quantize_only(pairs, src_format)


def _clone(tensors):
    out = []
    for t in tensors:
        c = copy.copy(t)
        for name in ("_rowwise_scale_inv", "_columnwise_scale_inv"):
            scale = getattr(t, name)
            setattr(c, name, None if scale is None else scale.clone())
        out.append(c)
    return out


def _assert_same_scales(ref, out):
    for a, b in zip(ref, out):
        assert a._with_gemm_swizzled_scales and b._with_gemm_swizzled_scales
        for name in ("_rowwise_scale_inv", "_columnwise_scale_inv"):
            x, y = getattr(a, name), getattr(b, name)
            if x is None:
                assert y is None, name
                continue
            assert x.shape == y.shape, (name, x.shape, y.shape)
            torch.testing.assert_close(y, x, atol=0, rtol=0, msg=name)


@pytest.mark.parametrize("src_format", ["sbhd", "bshd"])
@pytest.mark.parametrize(
    "S,B,H,dims",
    [
        (512, 2, 16, (192, 192, 128)),
        (256, 1, 128, (192, 128)),
        (384, 3, 8, (64, 96, 32)),
        (128, 1, 4, (160,)),
    ],
)
@pytest.mark.parametrize("rowwise,columnwise", [(True, True), (True, False), (False, True)])
def test_fused_transpose_swizzle(src_format, S, B, H, dims, rowwise, columnwise):
    """Byte-identical scales to the separate permute and swizzle kernels."""
    tensors = _quantize(src_format, S, B, H, dims, rowwise, columnwise)
    assert fused.can_fuse_transpose_swizzle(tensors, src_format)
    ref, out = _clone(tensors), _clone(tensors)
    dpa_utils._mxfp8_transpose_swizzle_unfused(ref, src_format)
    dpa_utils.mxfp8_transpose_swizzle(out, src_format)
    _assert_same_scales(ref, out)


def test_fused_transpose_swizzle_edge_cases():
    """Odd head counts, strided/unaligned scale views, and non-multiple-of-4 SC columnwise."""
    from types import SimpleNamespace

    # 1. Odd head count with D=192 (exercises u16_dr6 fallback instead of dr6_pair)
    for src_format in ("sbhd", "bshd"):
        tensors = _quantize(src_format, 256, 2, 7, (192, 128, 64))
        assert fused.can_fuse_transpose_swizzle(tensors, src_format)
        ref, out = _clone(tensors), _clone(tensors)
        dpa_utils._mxfp8_transpose_swizzle_unfused(ref, src_format)
        dpa_utils.mxfp8_transpose_swizzle(out, src_format)
        _assert_same_scales(ref, out)

    # 2. Columnwise-only with SC % 4 != 0 (S = 32, 64, 96 -> SC = 1, 2, 3)
    for S in (32, 64, 96):
        torch.manual_seed(S)
        x = torch.randn((S, 2, 4, 128), device="cuda", dtype=torch.bfloat16)
        q = MXFP8Quantizer(fp8_dtype=te.DType.kFloat8E4M3, rowwise=False, columnwise=True)
        t = dpa_utils.mxfp8_quantize_only([(x, q)], "sbhd")
        assert fused.can_fuse_transpose_swizzle(t, "sbhd")
        ref, out = _clone(t), _clone(t)
        dpa_utils._mxfp8_transpose_swizzle_unfused(ref, "sbhd")
        dpa_utils.mxfp8_transpose_swizzle(out, "sbhd")
        _assert_same_scales(ref, out)

    # 3. Strided and unaligned contiguous views (must fall back cleanly from vectorized paths)
    def _strided(raw, fmt):
        return raw[:, ::2, :, 3 : 3 + 6] if fmt == "bshd" else raw[::2, :, :, 3 : 3 + 6]

    def _unaligned(raw, fmt):
        return (
            raw[1 : 1 + 2 * 128 * 8 * 6].view(2, 128, 8, 6)
            if fmt == "bshd"
            else raw[1 : 1 + 128 * 2 * 8 * 6].view(128, 2, 8, 6)
        )

    for src_format in ("sbhd", "bshd"):
        raw_r_shape = (2, 256, 8, 12) if src_format == "bshd" else (256, 2, 8, 12)
        raw_c_shape = (2, 8, 8, 199) if src_format == "bshd" else (16, 2, 8, 199)
        for view_fn in (_strided, _unaligned):
            rs = view_fn(
                torch.randint(0, 256, raw_r_shape, dtype=torch.uint8, device="cuda"), src_format
            )
            cs_raw = torch.randint(0, 256, raw_c_shape, dtype=torch.uint8, device="cuda")
            cs = (
                cs_raw[:, ::2, :, 1 : 1 + 192]
                if src_format == "bshd"
                else cs_raw[::2, :, :, 1 : 1 + 192]
            )
            ts = [
                SimpleNamespace(
                    _rowwise_scale_inv=rs,
                    _columnwise_scale_inv=cs,
                    _with_gemm_swizzled_scales=False,
                )
            ]
            assert fused.can_fuse_transpose_swizzle(ts, src_format)
            ref, out = _clone(ts), _clone(ts)
            dpa_utils._mxfp8_transpose_swizzle_unfused(ref, src_format)
            dpa_utils.mxfp8_transpose_swizzle(out, src_format)
            _assert_same_scales(ref, out)


def test_fused_transpose_swizzle_fallback():
    """More than three tensors take the separate kernels."""
    tensors = _quantize("sbhd", 256, 1, 4, (64, 64, 64, 64))
    assert not fused.can_fuse_transpose_swizzle(tensors, "sbhd")
    ref, out = _clone(tensors), _clone(tensors)
    dpa_utils._mxfp8_transpose_swizzle_unfused(ref, "sbhd")
    dpa_utils.mxfp8_transpose_swizzle(out, "sbhd")
    _assert_same_scales(ref, out)


def test_fused_transpose_swizzle_cuda_graph():
    """A captured launch replays on new scales in the same buffers."""
    dims = (192, 192, 128)
    tensors = _clone(_quantize("sbhd", 256, 1, 8, dims, seed=3))
    sources = [(t._rowwise_scale_inv, t._columnwise_scale_inv) for t in tensors]
    fused.fused_transpose_swizzle(_clone(tensors), "sbhd")  # compile outside the capture
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fused.fused_transpose_swizzle(tensors, "sbhd")
    new = _quantize("sbhd", 256, 1, 8, dims, seed=4)
    for (rowwise, columnwise), t in zip(sources, new):
        rowwise.copy_(t._rowwise_scale_inv)
        columnwise.copy_(t._columnwise_scale_inv)
    graph.replay()
    ref = _clone(new)
    dpa_utils._mxfp8_transpose_swizzle_unfused(ref, "sbhd")
    torch.cuda.synchronize()
    _assert_same_scales(ref, tensors)


@pytest.mark.parametrize("qkv_format", ["sbhd", "bshd"])
def test_mxfp8_attention_fused_swizzle(monkeypatch, qkv_format):
    """MXFP8 DotProductAttention output and gradients do not change with the fused kernels."""
    S, B, H, D_QK, D_V = 512, 2, 16, 192, 128
    recipe = MXFP8BlockScaling(fp8_dpa=True)

    # The gradients are compared bitwise, so the cuDNN backward must be deterministic: by default
    # it may accumulate dQ with atomics. DotProductAttention reads this variable when constructed.
    monkeypatch.setenv("NVTE_ALLOW_NONDETERMINISTIC_ALGO", "0")
    config = ModelConfig(B, S, H, D_QK, head_dim_v=D_V, attn_mask_type="causal")
    (_, fused_attn_supported, _), _, _ = get_available_attention_backends(
        config,
        qkv_dtype=torch.float8_e4m3fn,
        qkv_layout="_".join([qkv_format] * 3),
        fp8=True,
        fp8_meta={"recipe": recipe},
        is_training=True,
        deterministic=True,
    )
    if not fused_attn_supported:
        pytest.skip("No deterministic fused MXFP8 attention backend for this configuration.")
    _attention_backends["backend_selection_requires_update"] = True

    torch.manual_seed(1234)
    dpa = te.DotProductAttention(
        num_attention_heads=H,
        kv_channels=(D_QK, D_V),
        attention_dropout=0.0,
        qkv_format=qkv_format,
        attn_mask_type="causal",
    ).cuda()

    def shape(d):
        return (S, B, H, d) if qkv_format == "sbhd" else (B, S, H, d)

    q, k = (torch.randn(shape(D_QK), dtype=torch.bfloat16, device="cuda") for _ in range(2))
    v = torch.randn(shape(D_V), dtype=torch.bfloat16, device="cuda")
    dout = torch.randn(shape(D_V), dtype=torch.bfloat16, device="cuda").flatten(-2)

    def run():
        inputs = [t.clone().requires_grad_() for t in (q, k, v)]
        with te.autocast(enabled=True, recipe=recipe):
            out = dpa(*inputs)
        out.backward(dout)
        FP8GlobalStateManager.reset()
        return [out] + [t.grad for t in inputs]

    # Reference: the separate permute and swizzle kernels.
    with monkeypatch.context() as m:
        m.setattr(fused, "can_fuse_transpose_swizzle", lambda *args: False)
        ref = run()

    calls = []
    fused_fn = fused.fused_transpose_swizzle

    def spy(*args):
        calls.append(1)
        fused_fn(*args)

    monkeypatch.setattr(fused, "fused_transpose_swizzle", spy)
    out = run()
    assert calls, "MXFP8 FusedAttention did not use the fused permute + swizzle"
    for name, a, b in zip(("out", "dq", "dk", "dv"), out, ref):
        torch.testing.assert_close(a, b, atol=0, rtol=0, msg=name)
