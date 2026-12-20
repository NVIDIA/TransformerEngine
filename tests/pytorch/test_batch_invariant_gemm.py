# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Tests for the dense BF16 batch-invariant linear forward."""

import gc
import weakref
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest
import torch
from torch.nn import functional as F

import transformer_engine.pytorch as te
from transformer_engine.pytorch.cpp_extensions import general_gemm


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


@pytest.fixture
def dense_graph_builds(backend, monkeypatch):
    from transformer_engine.pytorch.cpp_extensions import _batch_invariant_gemm as gemm

    # Use two real shapes to exercise eviction from the public cuDNN cache.
    uncached = gemm._build_dense_graph.__wrapped__
    monkeypatch.setattr(
        gemm, "_build_dense_graph", backend.graph_cache(gemm._graph_key, maxsize=1)(uncached)
    )
    builds = []
    build_plans = backend.pygraph.build_plans

    def record_build(graph, *args, **kwargs):
        result = build_plans(graph, *args, **kwargs)
        builds.append(id(graph))
        return result

    monkeypatch.setattr(backend.pygraph, "build_plans", record_build)
    return builds


@pytest.mark.parametrize("layout", ["contiguous", "column_major_weight", "padded_input"])
@pytest.mark.parametrize("biased", [False, True])
def test_general_gemm_batch_invariant(backend, layout, biased):
    generator = torch.Generator(device="cuda").manual_seed(42)

    def rand(*shape):
        return torch.randn(shape, generator=generator, dtype=torch.bfloat16, device="cuda")

    x, w = rand(65, 512), rand(256, 512)
    bias = rand(256) if biased else None
    if layout == "column_major_weight":
        w = rand(512, 256).T
    elif layout == "padded_input":
        x = rand(65, 520)[:, :512]

    full = general_gemm(w, x, bias=bias, batch_invariant=True)[0]
    single = general_gemm(w, x[32:33], bias=bias, batch_invariant=True)[0]
    assert torch.equal(full[32:33].view(torch.int16), single.view(torch.int16))
    expected = F.linear(x.cpu().double(), w.cpu().double(), bias.cpu().double() if biased else None)
    torch.testing.assert_close(full.cpu().double(), expected, rtol=0.005, atol=0.01)


@pytest.mark.parametrize(
    "operand,layout",
    [
        ("weight", "unaligned"),
        ("weight", "strided"),
        ("weight", "padded"),
        ("weight", "padded_column_major"),
        ("bias", "unaligned"),
        ("bias", "strided"),
    ],
)
def test_general_gemm_rejects_layout(backend, operand, layout):
    def tensor(*dims):
        return torch.empty(dims, dtype=torch.bfloat16, device="cuda")

    operands = {"input": tensor(33, 128), "weight": tensor(64, 128), "bias": tensor(64)}
    shape = operands[operand].shape
    if layout == "unaligned":
        value = tensor(shape.numel() + 1)[1:].view(shape)
    elif layout == "strided":
        value = tensor(*shape[:-1], 2 * shape[-1])[..., ::2]
    elif layout == "padded":
        value = tensor(shape[0], shape[1] + 8)[:, : shape[1]]
    else:
        value = tensor(shape[1], shape[0] + 8)[:, : shape[0]].T
    if layout == "unaligned":
        general_gemm(
            operands["weight"], operands["input"], bias=operands["bias"], batch_invariant=True
        )
    operands[operand] = value
    error = ValueError
    if operand == "weight":
        if layout == "unaligned":
            message = "UID 1.*aligned pointer"
        else:
            error = backend.cudnnGraphNotSupportedError
            message = "compact row-major or column-major B"
    else:
        message = (
            "UID 7.*aligned pointer" if layout == "unaligned" else "Bias must have unit stride"
        )
    with pytest.raises(error, match=message):
        general_gemm(
            operands["weight"], operands["input"], bias=operands["bias"], batch_invariant=True
        )


def test_layout_cache_evicts_oldest(backend):
    from transformer_engine.pytorch.cpp_extensions import _batch_invariant_gemm as gemm

    layouts = gemm._LayoutCache()
    for rows in range(1, 514):
        layouts.remember((rows, 128), (rows, 128, 64))
    assert len(layouts) == 512
    assert (1, 128) not in layouts
    assert layouts[(513, 128)] == (513, 128, 64)


def test_dense_geometry_rebinds_buffers(backend, monkeypatch):
    from transformer_engine.pytorch.cpp_extensions import _batch_invariant_gemm as gemm

    layouts = gemm._LayoutCache()
    monkeypatch.setattr(gemm, "_dense_layouts", layouts)
    x = torch.ones((3, 128), dtype=torch.bfloat16, device="cuda")
    w = torch.ones((64, 128), dtype=x.dtype, device=x.device)
    b = torch.ones(64, dtype=x.dtype, device=x.device)
    assert (general_gemm(w, x, bias=b, batch_invariant=True)[0] == 129).all()
    assert len(layouts) == 1

    def unexpected(*args):
        pytest.fail("Same-layout replacements must reuse validated geometry")

    monkeypatch.setattr(gemm, "_prepare_dense", unexpected)
    x2, w2, b2 = -x, w * 2, b * 4
    refs = tuple(weakref.ref(t) for t in (x, w, b))
    del x, w, b
    assert all(ref() is None for ref in refs)
    assert (general_gemm(w2, x2, bias=b2, batch_invariant=True)[0] == -252).all()
    reshaped = general_gemm(w2, x2.view(1, 3, 128), bias=b2, batch_invariant=True)[0]
    assert reshaped.shape == (1, 3, 64)
    assert (reshaped == -252).all()


@pytest.mark.parametrize("layout", ["unaligned", "strided", "overlap", "one_row"])
def test_dense_normalized_rows_bypass_geometry_cache(backend, monkeypatch, layout):
    from transformer_engine.pytorch.cpp_extensions import _batch_invariant_gemm as gemm

    layouts = gemm._LayoutCache()
    monkeypatch.setattr(gemm, "_dense_layouts", layouts)
    storage = torch.ones(3 * 256, dtype=torch.bfloat16, device="cuda")
    w = torch.ones((64, 128), dtype=storage.dtype, device=storage.device)
    aligned = storage[:384].view(3, 128)
    general_gemm(w, aligned, batch_invariant=True)
    if layout == "unaligned":
        x = storage[1:385].view(3, 128)
    elif layout == "strided":
        x = storage.view(3, 256)[:, ::2]
    elif layout == "overlap":
        x = storage.as_strided((3, 128), (0, 1))
    else:
        x = storage.as_strided((1, 128), (3, 1))
    for value in (2, 3):
        storage.fill_(value)
        y = general_gemm(w, x, batch_invariant=True)[0]
        assert (y == 128 * value).all()
    assert len(layouts) == 1


@pytest.mark.parametrize("rows", [7, 0], ids=["warm", "empty"])
@pytest.mark.parametrize("operand,uid", [("weight", 1), ("bias", 7)])
@pytest.mark.parametrize("mismatch", ["dtype", "device"])
def test_dense_operand_binding(backend, rows, operand, uid, mismatch):
    x = torch.empty((rows, 128), dtype=torch.bfloat16, device="cuda")
    w = torch.empty((64, 128), dtype=x.dtype, device=x.device)
    b = torch.empty(64, dtype=x.dtype, device=x.device)
    if rows:
        general_gemm(w, x, bias=b, batch_invariant=True)
    changed = w if operand == "weight" else b
    changed = changed.to(torch.float16) if mismatch == "dtype" else changed.cpu()
    message = f"UID {uid}.*device" if rows and mismatch == "device" else "BF16"
    with pytest.raises(ValueError, match=message):
        general_gemm(
            changed if operand == "weight" else w,
            x,
            bias=changed if operand == "bias" else b,
            batch_invariant=True,
        )


def test_dense_plan_reuse_for_exact_rows(dense_graph_builds):
    x = torch.randn(66, 128, dtype=torch.bfloat16, device="cuda")
    w = torch.randn(64, 128, dtype=x.dtype, device=x.device)
    bias = torch.randn(64, dtype=x.dtype, device=x.device)
    full = general_gemm(w, x, bias=bias, batch_invariant=True)[0]
    for _ in range(2):
        y = general_gemm(w, x[:65], bias=bias, batch_invariant=True)[0]
        assert y.shape == (65, 64)
        assert y.untyped_storage().nbytes() == y.numel() * y.element_size()
        assert torch.equal(y.view(torch.int16), full[:65].view(torch.int16))
    assert len(dense_graph_builds) == 2


@pytest.mark.parametrize("scaled", [False, True], ids=["bf16", "mxfp8"])
def test_plan_uses_operand_device(backend, scaled):
    devices = [
        i
        for i in range(torch.cuda.device_count())
        if torch.cuda.get_device_capability(i) in ((10, 0), (10, 3), (10, 7))
    ][:2]
    if len(devices) < 2:
        pytest.skip("Requires two supported Blackwell GPUs")
    operands = []
    for device in devices:
        with torch.cuda.device(device):
            rng = torch.Generator(device="cuda").manual_seed(device)
            x, w = (
                torch.randint(-4, 5, (rows, 128), device="cuda", generator=rng).bfloat16()
                for rows in (65, 64)
            )
            expected = (x.float() @ w.float().T).bfloat16()
            if scaled:
                q = te.MXFP8Quantizer(te.DType.kFloat8E4M3, rowwise=True, columnwise=False)
                x, w = q(x), q(w)
            operands.append((x, w, expected))

    for _ in range(2):
        for other_device, (x, w, expected) in zip(reversed(devices), operands):
            with torch.cuda.device(other_device):
                y = general_gemm(w, x, out_dtype=torch.bfloat16, batch_invariant=True)[0]
                assert torch.cuda.current_device() == other_device
                assert y.device == expected.device
                assert torch.equal(y.view(torch.int16), expected.view(torch.int16))


def test_general_gemm_requires_viewable_input(backend):
    x = torch.empty(4, 8, 128, dtype=torch.bfloat16, device="cuda").transpose(0, 1)
    w = torch.empty(64, 128, dtype=x.dtype, device=x.device)
    with pytest.raises(RuntimeError, match="view size"):
        general_gemm(w, x, batch_invariant=True)


@pytest.mark.parametrize("kind", ["module", "fusible"])
def test_public_linear_forward_and_backward(backend, kind):
    torch.manual_seed(42)
    x = torch.randn(2, 3, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    cls, dtype_arg = (te.Linear, "params_dtype") if kind == "module" else (te.ops.Linear, "dtype")
    run = cls(128, 64, device="cuda", batch_invariant=True, **{dtype_arg: x.dtype})
    w, b = run.weight, run.bias
    with torch.no_grad():
        b.normal_()

    y = run(x)
    expected_y = general_gemm(w, x, bias=b, batch_invariant=True)[0]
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


@pytest.mark.parametrize("param_dtype", [torch.float16, torch.float32])
@pytest.mark.parametrize("compiled", [False, True])
def test_fusible_linear_bf16_autocast_bias(backend, param_dtype, compiled):
    layer = te.ops.Linear(128, 64, device="cuda", dtype=param_dtype, batch_invariant=True)
    x = torch.randn(17, 128, device="cuda", dtype=param_dtype)
    with torch.no_grad():
        layer.bias.normal_()
        expected = general_gemm(
            layer.weight.bfloat16(), x.bfloat16(), bias=layer.bias.bfloat16(), batch_invariant=True
        )[0]
        forward = torch.compile(layer, backend="eager", fullgraph=True) if compiled else layer
        with torch.autocast("cuda", dtype=torch.bfloat16):
            y = forward(x)
            single = forward(x[8:9])
    assert y.dtype == torch.bfloat16
    assert torch.equal(y.view(torch.int16), expected.view(torch.int16))
    assert torch.equal(single.view(torch.int16), expected[8:9].view(torch.int16))


def test_current_stream_on_cached_plan(backend):
    x = torch.ones(32, 128, dtype=torch.bfloat16, device="cuda")
    w = torch.ones(64, 128, dtype=x.dtype, device=x.device)
    general_gemm(w, x, batch_invariant=True)
    for stream in (torch.cuda.Stream(), torch.cuda.Stream()):
        out = x.new_empty(32, 64)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            out.copy_(general_gemm(w, x, batch_invariant=True)[0])
        for value in (1, 3):
            with torch.cuda.stream(stream):
                x.fill_(value)
                graph.replay()
            torch.cuda.current_stream().wait_stream(stream)
            assert torch.equal(out, torch.full_like(out, value * 128))


def test_cached_plan_on_two_threads(dense_graph_builds):
    device = torch.device("cuda", torch.cuda.current_device())
    x = torch.ones(32, 128, dtype=torch.bfloat16, device=device)
    w = torch.ones(64, 128, dtype=x.dtype, device=device)
    general_gemm(w, x, batch_invariant=True)
    torch.cuda.current_stream().synchronize()
    ready = Barrier(2)

    def worker(sign):
        with torch.cuda.device(device), torch.cuda.stream(torch.cuda.Stream(device=device)):
            data = torch.empty_like(x)
            weight = torch.full_like(w, sign)
            outputs = []
            ready.wait(timeout=30)
            for value in range(1, 17):
                data.fill_(value)
                outputs.append(general_gemm(weight, data, batch_invariant=True)[0])
            result = torch.stack(outputs)
            ref = (torch.arange(1, 17, device=device) * (128 * sign)).bfloat16()
            assert torch.equal(result, ref[:, None, None].expand_as(result))

    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(worker, (2, -3)))
    assert len(dense_graph_builds) == 1


def test_cuda_graph_replay_after_plan_eviction(dense_graph_builds):
    x = torch.randn(3, 128, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(64, 128, device=x.device, dtype=x.dtype)
    bias = torch.randn(64, device=x.device, dtype=x.dtype)
    expected = general_gemm(w, -x, bias=bias, batch_invariant=True)[0]
    out = torch.empty_like(expected)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out.copy_(general_gemm(w, x, bias=bias, batch_invariant=True)[0])
    general_gemm(w, x[:2], bias=bias, batch_invariant=True)
    assert len(dense_graph_builds) == 2
    gc.collect()
    x.neg_()
    graph.replay()
    assert torch.equal(out.view(torch.int16), expected.view(torch.int16))
    general_gemm(w, x, bias=bias, batch_invariant=True)
    assert len(dense_graph_builds) == 3


def test_cold_cuda_graph_capture_requires_warmup(dense_graph_builds):
    x = torch.ones(3, 128, device="cuda", dtype=torch.bfloat16)
    w = torch.ones(64, 128, device=x.device, dtype=x.dtype)
    with torch.cuda.graph(torch.cuda.CUDAGraph()):
        with pytest.raises(RuntimeError, match="Warm up batch-invariant GEMM"):
            general_gemm(w, x, batch_invariant=True)


def test_general_gemm_rejects_addend():
    x, w = torch.ones(8, 8), torch.ones(8, 8)
    with pytest.raises(ValueError, match="C addend"):
        general_gemm(w, x, C=x, batch_invariant=True)


def test_general_gemm_requires_bf16_cuda():
    with pytest.raises(ValueError, match="BF16"):
        general_gemm(torch.randn(8, 16), torch.randn(3, 16), batch_invariant=True)


@pytest.mark.parametrize("shape", [(128,), (0, 128), (2, 0, 128), (3, 0)])
def test_general_gemm_shapes(backend, shape):
    x = torch.randn(shape, dtype=torch.bfloat16, device="cuda")
    w = torch.randn(64, shape[-1], dtype=x.dtype, device=x.device)
    b = torch.randn(64, dtype=x.dtype, device=x.device)
    y = general_gemm(w, x, bias=b, batch_invariant=True)[0]
    expected = F.linear(x.double(), w.double(), b.double())
    torch.testing.assert_close(y.double(), expected, rtol=0.005, atol=0.01)


@pytest.mark.parametrize("shape", [(128,), (3, 128), (1, 3, 128), (0, 128), (3, 0)])
def test_caller_output(backend, shape):
    x = torch.randn(shape, dtype=torch.bfloat16, device="cuda")
    weight = torch.randn(64, shape[-1], dtype=x.dtype, device=x.device)
    bias = torch.randn(64, dtype=x.dtype, device=x.device)
    expected = general_gemm(weight, x, bias=bias, batch_invariant=True)[0]
    out = torch.empty_like(expected)
    actual = general_gemm(weight, x, bias=bias, out=out, batch_invariant=True)[0]
    assert actual is out
    assert torch.equal(out.view(torch.int16), expected.view(torch.int16))


def test_warm_output_alias(backend):
    storage = torch.ones((8, 128), device="cuda", dtype=torch.bfloat16)
    x, out = storage.chunk(2)
    weight = torch.ones((128, 128), device=x.device, dtype=x.dtype)
    assert general_gemm(weight, x, out=out, batch_invariant=True)[0] is out
    assert torch.all(out == 128)
    with pytest.raises(ValueError, match="disjoint"):
        general_gemm(weight, x, out=x, batch_invariant=True)
    # Normalization copies this activation. Its original storage still overlaps out.
    with pytest.raises(ValueError, match="disjoint"):
        general_gemm(weight, x[:1].expand_as(x), out=x, batch_invariant=True)
    assert torch.all(x == 1)


def test_caller_output_layout(backend):
    x = torch.ones((4, 2, 128), device="cuda", dtype=torch.bfloat16)
    w = torch.ones((64, 128), device=x.device, dtype=x.dtype)
    out = torch.empty((4, 2, 64), device=x.device, dtype=x.dtype)
    for invalid in (
        out.float(),
        out.cpu(),
        out[:2],
        out.transpose(0, 1).contiguous().transpose(0, 1),
    ):
        with pytest.raises(ValueError, match="out"):
            general_gemm(w, x, out=invalid, batch_invariant=True)


@pytest.mark.parametrize("rows", [37, 513])
def test_workspace_prefix_and_cuda_graph(backend, rows):
    from transformer_engine.pytorch.cpp_extensions import _batch_invariant_gemm as gemm

    x = torch.randn(rows, 8192, device="cuda", dtype=torch.bfloat16)
    weight = torch.randn(128, 8192, device=x.device, dtype=x.dtype)
    bias = torch.randn(128, device=x.device, dtype=x.dtype)
    expected = general_gemm(weight, x, bias=bias, batch_invariant=True)[0]
    _, size = gemm._build_dense_graph(
        x.shape, x.stride(), weight.T.shape, weight.T.stride(), bias.shape, bias.stride()
    )
    scratch = torch.full((size // 4 + 8,), float("nan"), dtype=torch.float32, device=x.device)
    out = torch.empty_like(expected)

    def launch(workspace):
        return general_gemm(
            weight, x, bias=bias, out=out, workspace=workspace, batch_invariant=True
        )[0]

    if size:
        with pytest.raises(ValueError, match="workspace"):
            launch(scratch[:0])
        with pytest.raises(ValueError, match="workspace"):
            launch(scratch[1:])
        storage = torch.zeros(
            max(size, out.numel() * 2) // 4 + 4, dtype=torch.float32, device=x.device
        )
        alias = storage.view(x.dtype)[: out.numel()].view_as(out)
        with pytest.raises(ValueError, match="disjoint"):
            general_gemm(weight, x, bias=bias, out=alias, workspace=storage, batch_invariant=True)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        assert launch(scratch[4:]) is out
    out.fill_(float("nan"))
    graph.replay()
    assert torch.equal(out.view(torch.int16), expected.view(torch.int16))
    assert torch.isnan(scratch[:4]).all() and torch.isnan(scratch[4 + size // 4 :]).all()
