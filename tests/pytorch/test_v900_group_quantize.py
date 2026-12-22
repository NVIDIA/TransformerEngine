# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# See LICENSE for license information.

"""Exercise the public V900 grouped cast against TE's independent generic implementation."""

import pytest
import torch
import transformer_engine.pytorch as te
import transformer_engine_torch as tex
from transformer_engine.pytorch.utils import is_ppu_device

pytestmark = pytest.mark.skipif(
    not is_ppu_device() or torch.cuda.get_device_capability() != (9, 0), reason="requires V900"
)
_SWITCH = "NVTE_V900_MX_GROUP_QUANTIZE"
_FIELDS = ("rowwise_data", "scale_inv", "columnwise_data", "columnwise_scale_inv")


def _assert_bytes(actual, expected):
    for name in _FIELDS:
        a, b = getattr(actual, name), getattr(expected, name)
        if b is None:
            assert a is None
        else:
            assert a.dtype == b.dtype and torch.equal(a, b), name


@pytest.mark.parametrize("row,col", [(True, False), (False, True), (True, True)])
@pytest.mark.parametrize("swizzled", [False, True])
@pytest.mark.parametrize(
    "sizes,k,precompute",
    [
        ([0, 128, 0, 384, 0], 512, False),
        ([0] * 32 + [128, 256], 256, True),
        ([128, 896], 5120, False),
        ([128, 0, 3968], 5120, True),
    ],
)
def test_group_quantize_bytes(monkeypatch, row, col, swizzled, sizes, k, precompute):
    q = te.MXFP8Quantizer(te.DType.kFloat8E4M3, rowwise=row, columnwise=col)
    q.optimize_for_gemm = swizzled
    x = torch.randn(sum(sizes), k, device="cuda", dtype=torch.bfloat16)
    x[:32, :32] = -0.0
    x[32:64, :32] = float("nan")
    x[64:96, :32] = float("inf")
    x[96:128, :32] = 448.0
    x[96:128, 32:64] = 450.0
    dims = torch.tensor(sizes, device="cuda", dtype=torch.int64)
    offsets = None
    if precompute:
        offsets = torch.tensor([0, *sizes], device="cuda", dtype=torch.int64).cumsum(0) * k
    monkeypatch.setenv(_SWITCH, "0")
    ref = tex.group_quantize(x, q, len(sizes), dims, None, offsets)
    monkeypatch.setenv(_SWITCH, "1")
    _assert_bytes(tex.group_quantize(x, q, len(sizes), dims, None, offsets), ref)


def test_group_quantize_bf16_patterns(monkeypatch):
    """Make every BF16 encoding the only value in a 32-element scaling block."""
    q = te.MXFP8Quantizer(te.DType.kFloat8E4M3, rowwise=True, columnwise=True)
    q.optimize_for_gemm = True
    bits = torch.arange(65536, device="cuda", dtype=torch.int32).to(torch.int16)
    rows = bits.view(torch.bfloat16).repeat_interleave(32).view(2048, 1024)
    for x in (rows, rows.T.contiguous()):
        dims = torch.tensor([128, x.size(0) - 128], device="cuda", dtype=torch.int64)
        monkeypatch.setenv(_SWITCH, "0")
        ref = tex.group_quantize(x, q, 2, dims)
        monkeypatch.setenv(_SWITCH, "1")
        _assert_bytes(tex.group_quantize(x, q, 2, dims), ref)


def test_group_quantize_uniform(monkeypatch):
    """Omitting first_dims must still start new column scale panels per expert."""
    q = te.MXFP8Quantizer(te.DType.kFloat8E4M3, rowwise=True, columnwise=True)
    q.optimize_for_gemm = True
    x = torch.randn(1024, 512, device="cuda", dtype=torch.bfloat16)
    dims = torch.full((4,), 256, device="cuda", dtype=torch.int64)
    monkeypatch.setenv(_SWITCH, "0")
    ref = tex.group_quantize(x, q, 4, dims)
    monkeypatch.setenv(_SWITCH, "1")
    _assert_bytes(tex.group_quantize(x, q, 4, None), ref)


def test_group_quantize_graph_replay(monkeypatch):
    """Replay with changing active rows, empty experts and device-side weight caching."""
    q = te.MXFP8Quantizer(te.DType.kFloat8E4M3, rowwise=True, columnwise=True)
    q.optimize_for_gemm = True
    monkeypatch.setenv(_SWITCH, "1")
    with torch.cuda.stream(torch.cuda.Stream()):
        x = torch.randn(1024, 512, device="cuda", dtype=torch.bfloat16)
        dims = torch.tensor([256, 0, 768], device="cuda", dtype=torch.int64)
        noop = torch.zeros(1, device="cuda")
        tex.group_quantize(x, q, 3, dims, None, None, noop)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            out = tex.group_quantize(x, q, 3, dims, None, None, noop)

        monkeypatch.setenv(_SWITCH, "0")
        for sizes in ([256, 0, 768], [0, 128, 256], [0, 0, 0], [128, 640, 256]):
            dims.copy_(torch.tensor(sizes, device="cuda", dtype=torch.int64))
            for name in _FIELDS:
                getattr(out, name).fill_(37)
            graph.replay()
            ref = tex.group_quantize(x, q, 3, dims)
            for name in _FIELDS:
                a, b = getattr(out, name), getattr(ref, name)
                n = sum(sizes) * x.size(1) // (32 if "scale" in name else 1)
                assert torch.equal(a[:n], b[:n]), name
                assert (a[n:] == 37).all(), name

        noop.fill_(1)
        x.zero_()
        graph.replay()
        _assert_bytes(out, ref)
        noop.zero_()
        graph.replay()
        _assert_bytes(out, tex.group_quantize(x, q, 3, dims))
