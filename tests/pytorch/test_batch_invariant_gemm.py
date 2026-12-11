# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Tests for the dense BF16 batch-invariant linear forward."""

import pytest
import torch
from torch.nn import functional as F

import transformer_engine.pytorch as te


@pytest.fixture
def backend():
    cudnn = pytest.importorskip("cudnn")
    if not hasattr(cudnn.numerical_note, "BATCH_INVARIANT"):
        pytest.skip("Requires cuDNN Frontend with batch-invariant GEMM")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() not in (
        (10, 0),
        (10, 3),
        (10, 7),
    ):
        pytest.skip("Requires a supported Blackwell GPU")
    return cudnn


@pytest.mark.parametrize("layout", ["contiguous", "column_major", "padded", "unaligned", "strided"])
@pytest.mark.parametrize("biased", [False, True])
def test_functional_batch_invariant(backend, layout, biased):
    generator = torch.Generator(device="cuda").manual_seed(42)

    def rand(*shape):
        return torch.randn(shape, generator=generator, dtype=torch.bfloat16, device="cuda")

    x, w = rand(65, 512), rand(256, 512)
    bias = rand(256) if biased else None
    if layout == "column_major":
        w = rand(512, 256).T
    elif layout == "padded":
        x = rand(65, 520)[:, :512]
    elif layout == "unaligned":
        x, w = rand(65 * 512 + 1)[1:].view_as(x), rand(256 * 512 + 1)[1:].view_as(w)
        bias = rand(257)[1:] if biased else None
    elif layout == "strided":
        x, w = rand(65, 1024)[:, ::2], rand(256, 1024)[:, ::2]
        bias = rand(512)[::2] if biased else None

    full = te.functional.linear(x, w, bias, batch_invariant=True)
    single = te.functional.linear(x[32:33], w, bias, batch_invariant=True)
    assert torch.equal(full[32:33].view(torch.int16), single.view(torch.int16))
    expected = F.linear(x.cpu().double(), w.cpu().double(), bias.cpu().double() if biased else None)
    torch.testing.assert_close(full.cpu().double(), expected, rtol=0.005, atol=0.01)


@pytest.mark.parametrize("kind", ["functional", "module", "fusible"])
def test_public_linear_forward_and_backward(backend, kind):
    torch.manual_seed(42)
    x = torch.randn(2, 3, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    if kind == "functional":
        w = torch.randn(64, 128, device="cuda", dtype=x.dtype, requires_grad=True)
        b = torch.randn(64, device="cuda", dtype=x.dtype, requires_grad=True)

        def run(t):
            return te.functional.linear(t, w, b, batch_invariant=True)

    else:
        cls, dtype_arg = (
            (te.Linear, "params_dtype") if kind == "module" else (te.ops.Linear, "dtype")
        )
        run = cls(128, 64, device="cuda", batch_invariant=True, **{dtype_arg: x.dtype})
        w, b = run.weight, run.bias

        with torch.no_grad():
            b.normal_()

    y = run(x)
    expected_y = te.functional.linear(x, w, b, batch_invariant=True)
    assert torch.equal(y.view(torch.int16), expected_y.view(torch.int16))
    refs = tuple(t.detach().double().requires_grad_() for t in (x, w, b))
    ref = F.linear(*refs)
    torch.testing.assert_close(y.double(), ref, rtol=0.005, atol=0.01)
    assert torch.equal(y[1, :1].view(torch.int16), run(x[1, :1]).view(torch.int16))
    dy = torch.randn_like(y)
    y.backward(dy)
    grads = torch.autograd.grad(ref, refs, dy.double())
    for tensor, expected in zip((x, w, b), grads):
        torch.testing.assert_close(tensor.grad.double(), expected, rtol=0.006, atol=0.02)


def test_current_stream_on_cached_plan(backend, monkeypatch):
    x = torch.randn(32, 128, dtype=torch.bfloat16, device="cuda")
    w = torch.randn(64, 128, dtype=x.dtype, device=x.device)
    ref = te.functional.linear(x, w, batch_invariant=True)
    calls = []
    set_stream = backend.set_stream

    def record_stream(*, handle, stream):
        calls.append(stream)
        return set_stream(handle=handle, stream=stream)

    monkeypatch.setattr(backend, "set_stream", record_stream)
    for stream in (torch.cuda.Stream(), torch.cuda.Stream()):
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            y = te.functional.linear(x, w, batch_invariant=True)
        torch.cuda.current_stream().wait_stream(stream)
        assert calls.pop() == stream.cuda_stream
        assert torch.equal(y.view(torch.int16), ref.view(torch.int16))


def test_cuda_graph_replay(backend):
    x = torch.randn(3, 128, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(64, 128, device=x.device, dtype=x.dtype)
    te.functional.linear(x, w, batch_invariant=True)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = te.functional.linear(x, w, batch_invariant=True)
    x.neg_()
    graph.replay()
    expected = te.functional.linear(x, w, batch_invariant=True)
    assert torch.equal(captured.view(torch.int16), expected.view(torch.int16))


def test_functional_default_and_opt_in_error():
    x, w = torch.randn(3, 16), torch.randn(8, 16)
    torch.testing.assert_close(te.functional.linear(x, w), F.linear(x, w))
    with pytest.raises(ValueError, match="BF16"):
        te.functional.linear(x, w, batch_invariant=True)


@pytest.mark.parametrize("shape", [(128,), (0, 128), (2, 0, 128), (3, 0)])
def test_functional_shapes(backend, shape):
    x = torch.randn(shape, dtype=torch.bfloat16, device="cuda")
    w = torch.randn(64, shape[-1], dtype=x.dtype, device=x.device)
    b = torch.randn(64, dtype=x.dtype, device=x.device)
    y = te.functional.linear(x, w, b, batch_invariant=True)
    expected = F.linear(x.double(), w.double(), b.double())
    torch.testing.assert_close(y.double(), expected, rtol=0.005, atol=0.01)
