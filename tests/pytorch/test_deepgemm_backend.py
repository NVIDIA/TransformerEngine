# Copyright (c) 2026, Alibaba Group.
# SPDX-License-Identifier: Apache-2.0
"""Tests for the optional DeepGEMM dense-GEMM backend."""

import json
import os
import subprocess
import sys

import pytest
import torch

from transformer_engine.pytorch import deepgemm_backend
from transformer_engine.pytorch.deepgemm_backend import availability, dispatch, env, scale_layout
from transformer_engine.pytorch.cpp_extensions.gemm import (
    general_gemm,
    general_grouped_gemm_for_grouped_tensor,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")

_cap = torch.cuda.get_device_capability() if torch.cuda.is_available() else (0, 0)
_avail = availability.is_available() if torch.cuda.is_available() else False
_tier_b = pytest.mark.skipif(not _avail, reason="DeepGEMM backend unavailable on this device")
_nvidia_only = pytest.mark.skipif(
    not _avail or availability.vendor() != "upstream", reason="NVIDIA-only feature"
)


def _enable(monkeypatch):
    monkeypatch.setenv("NVTE_DEEPGEMM_BACKEND", "1")
    monkeypatch.setenv("NVTE_DEEPGEMM_DEBUG", "1")


def test_scale_layout_roundtrip():
    rows, k = 256, 512
    k_blocks = k // 32
    sf = torch.randint(120, 135, (384, ((k_blocks + 3) // 4) * 4), dtype=torch.uint8, device="cuda")
    out = scale_layout.rowwise_scales_to_fp32(sf, rows, k)
    ref = torch.pow(2.0, sf[:rows, :k_blocks].int().float() - 127.0)
    torch.testing.assert_close(out, ref)


def test_dispatch_rejects_unsupported(monkeypatch):
    _enable(monkeypatch)
    a = torch.randn(64, 128, dtype=torch.bfloat16, device="cuda")
    b = torch.randn(32, 128, dtype=torch.bfloat16, device="cuda")
    out = torch.empty(64, 32, dtype=torch.bfloat16, device="cuda")
    base = dict(
        out_dtype=torch.bfloat16,
        quantization_params=None,
        gelu=False,
        gelu_in=None,
        alpha=1.0,
        beta=None,
        accumulate=False,
        layout="TN",
        grad=False,
        ub=None,
        extra_output=None,
        bulk_overlap=False,
        bias=None,
    )
    assert dispatch.try_gemm(a, b, out, **{**base, "bias": torch.zeros(32, device="cuda")}) is None
    assert dispatch.try_gemm(a, b, out, **{**base, "gelu": True}) is None
    assert dispatch.try_gemm(a, b, out, **{**base, "layout": "TT"}) is None


def test_env_off_does_not_import(monkeypatch):
    env_vars = {k: v for k, v in os.environ.items() if not k.startswith("NVTE_DEEPGEMM")}
    code = "import sys; import transformer_engine.pytorch.cpp_extensions.gemm; print('deep_gemm' in sys.modules)"
    res = subprocess.run(
        [sys.executable, "-c", code], env=env_vars, capture_output=True, text=True, timeout=600
    )
    assert res.returncode == 0, res.stderr[-2000:]
    assert res.stdout.strip() == "False"


def _reference_bf16(a, b, layout):
    # TE returns the column-major result transposed to row-major: [n, m].
    if layout == "TN":
        return b @ a.T
    if layout == "NN":
        return b @ a
    return b.T @ a


@_tier_b
@pytest.mark.parametrize(
    "layout,grad,shape_a,shape_b",
    [
        ("TN", False, (256, 512), (128, 512)),
        ("NN", True, (128, 256), (16, 128)),
        ("NT", True, (16, 256), (16, 128)),
    ],
)
def test_bf16_layouts(monkeypatch, layout, grad, shape_a, shape_b):
    if layout != "TN" and availability.vendor() != "upstream":
        pytest.skip("Sail DeepGEMM only supports dense NT (fprop)")
    _enable(monkeypatch)
    a = torch.randn(*shape_a, dtype=torch.bfloat16, device="cuda")
    b = torch.randn(*shape_b, dtype=torch.bfloat16, device="cuda")
    dispatch.STATS["bf16"] = 0
    out, *_ = general_gemm(a, b, layout=layout, grad=grad)
    assert dispatch.STATS["bf16"] == 1
    ref = _reference_bf16(a, b, layout)
    assert tuple(out.shape) == tuple(ref.shape), (out.shape, ref.shape)
    torch.testing.assert_close(out.float(), ref.float(), rtol=2e-2, atol=2e-2)


@_tier_b
def test_fallback_identical_with_bias(monkeypatch):
    a = torch.randn(256, 512, dtype=torch.bfloat16, device="cuda")
    b = torch.randn(128, 512, dtype=torch.bfloat16, device="cuda")
    bias = torch.randn(128, dtype=torch.bfloat16, device="cuda")

    monkeypatch.setenv("NVTE_DEEPGEMM_BACKEND", "0")
    ref, *_ = general_gemm(a, b, bias=bias)
    _enable(monkeypatch)
    got, *_ = general_gemm(a, b, bias=bias)
    torch.testing.assert_close(got, ref)


@_nvidia_only
def test_linear_mxfp8_hits_backend(monkeypatch):
    _enable(monkeypatch)
    import transformer_engine.pytorch as te  # pylint: disable=import-outside-toplevel
    from transformer_engine.common.recipe import (  # pylint: disable=import-outside-toplevel
        MXFP8BlockScaling,
    )

    torch.manual_seed(0)
    layer = te.Linear(512, 256, params_dtype=torch.bfloat16, bias=False).cuda()
    x = torch.randn(256, 512, device="cuda", dtype=torch.bfloat16)

    def _run():
        with torch.no_grad(), te.fp8_autocast(enabled=True, fp8_recipe=MXFP8BlockScaling()):
            return layer(x)

    with torch.no_grad():
        bf16_ref = layer(x)
    monkeypatch.setenv("NVTE_DEEPGEMM_BACKEND", "0")
    cublas_ref = _run()
    _enable(monkeypatch)
    dispatch.STATS["mxfp8"] = 0
    out = _run()

    assert dispatch.STATS["mxfp8"] >= 1
    # Same quantization, different GEMM order: only accumulation noise remains.
    torch.testing.assert_close(out.float(), cublas_ref.float(), rtol=2e-2, atol=2e-2)
    # Against the unquantized BF16 reference, allow MXFP8 quantization noise.
    torch.testing.assert_close(out.float(), bf16_ref.float(), rtol=1e-1, atol=1e-1)


@_nvidia_only
@pytest.mark.parametrize("x_shape", [(128, 512), (2, 64, 512)])
def test_linear_mxfp8_fwd_bwd(monkeypatch, x_shape):
    _enable(monkeypatch)
    import transformer_engine.pytorch as te  # pylint: disable=import-outside-toplevel
    from transformer_engine.common.recipe import (  # pylint: disable=import-outside-toplevel
        MXFP8BlockScaling,
    )

    torch.manual_seed(0)
    layer = te.Linear(512, 256, params_dtype=torch.bfloat16, bias=False).cuda()
    x = torch.randn(*x_shape, device="cuda", dtype=torch.bfloat16, requires_grad=True)

    def _run(enabled):
        monkeypatch.setenv("NVTE_DEEPGEMM_BACKEND", "1" if enabled else "0")
        x.grad = None
        layer.weight.grad = None
        with te.autocast(enabled=True, recipe=MXFP8BlockScaling()):
            y = layer(x)
        y.sum().backward()
        return y.detach().clone(), x.grad.detach().clone(), layer.weight.grad.detach().clone()

    y_ref, gx_ref, gw_ref = _run(False)
    dispatch.STATS["mxfp8"] = 0
    y, gx, gw = _run(True)

    assert dispatch.STATS["mxfp8"] >= 3  # fprop + dgrad + wgrad
    for got, ref in ((y, y_ref), (gx, gx_ref), (gw, gw_ref)):
        torch.testing.assert_close(got.float(), ref.float(), rtol=5e-2, atol=5e-2)


@_tier_b
def test_linear_bf16_fwd_bwd(monkeypatch):
    import transformer_engine.pytorch as te  # pylint: disable=import-outside-toplevel

    torch.manual_seed(0)
    layer = te.Linear(512, 256, params_dtype=torch.bfloat16, bias=False).cuda()
    x = torch.randn(128, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)

    def _run(enabled):
        monkeypatch.setenv("NVTE_DEEPGEMM_BACKEND", "1" if enabled else "0")
        x.grad = None
        layer.weight.grad = None
        y = layer(x)
        y.sum().backward()
        return y.detach().clone(), x.grad.detach().clone(), layer.weight.grad.detach().clone()

    y_ref, gx_ref, gw_ref = _run(False)
    dispatch.STATS["bf16"] = 0
    y, gx, gw = _run(True)
    assert dispatch.STATS["bf16"] >= 2
    for got, ref in ((y, y_ref), (gx, gx_ref), (gw, gw_ref)):
        torch.testing.assert_close(got.float(), ref.float(), rtol=3e-2, atol=3e-2)


@_tier_b
def test_cuda_graph_capture(monkeypatch):
    import transformer_engine.pytorch as te  # pylint: disable=import-outside-toplevel

    _enable(monkeypatch)
    layer = te.Linear(512, 256, params_dtype=torch.bfloat16, bias=False).cuda()
    x = torch.randn(64, 512, device="cuda", dtype=torch.bfloat16)
    with torch.no_grad():
        for _ in range(3):  # warm up JIT before capture
            layer(x)
        graph = torch.cuda.CUDAGraph()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(2):
                layer(x)
        torch.cuda.current_stream().wait_stream(stream)
        with torch.cuda.graph(graph):
            out = layer(x)
        graph.replay()
    assert tuple(out.shape) == (64, 256)
    torch.testing.assert_close(out, layer(x), rtol=2e-2, atol=2e-2)


@_tier_b
def test_bf16_multidim_fprop(monkeypatch):
    _enable(monkeypatch)
    a = torch.randn(3072, 2048, dtype=torch.bfloat16, device="cuda")
    b = torch.randn(32, 1, 2048, dtype=torch.bfloat16, device="cuda")
    dispatch.STATS["bf16"] = 0
    out, *_ = general_gemm(a, b)
    assert tuple(out.shape) == (32, 1, 3072)
    assert dispatch.STATS["bf16"] == 1
    ref = b.reshape(32, 2048) @ a.T
    torch.testing.assert_close(out.reshape(32, 3072).float(), ref.float(), rtol=2e-2, atol=2e-2)


def test_backend_support_matrix():
    from transformer_engine.pytorch.deepgemm_backend.backends.sail import (  # pylint: disable=import-outside-toplevel
        SailBackend,
    )
    from transformer_engine.pytorch.deepgemm_backend.backends.upstream import (  # pylint: disable=import-outside-toplevel
        UpstreamBackend,
    )

    upstream = UpstreamBackend(None)
    sail = SailBackend(None)
    assert upstream.supports(op="nt", dtype="bf16", grad=False)
    assert upstream.supports(op="tn", dtype="bf16", grad=True)
    assert upstream.supports(op="nt", dtype="mxfp8", grad=False)
    assert upstream.supports(op="nt", dtype="mxfp8", grad=True)
    assert not upstream.supports(op="tn", dtype="mxfp8", grad=False)
    assert sail.supports(op="nt", dtype="bf16", grad=False)
    assert not sail.supports(op="nt", dtype="bf16", grad=True)
    assert not sail.supports(op="tn", dtype="bf16", grad=True)
    assert not sail.supports(op="nt", dtype="mxfp8", grad=False)


def _grouped_rows(rows):
    return torch.tensor(rows, dtype=torch.int64, device="cuda")


def _make_grouped(rows, last, init=None):
    from transformer_engine.pytorch.tensor.storage.grouped_tensor_storage import (  # pylint: disable=import-outside-toplevel
        GroupedTensorStorage,
    )

    total = sum(rows)
    buf = torch.zeros((total, last), dtype=torch.bfloat16, device="cuda") if init is None else init.contiguous()
    fd = _grouped_rows(rows)
    offsets = torch.cat(
        [torch.zeros(1, dtype=torch.int64, device="cuda"),
         torch.cumsum(fd * last, 0, dtype=torch.int64)]
    )
    return GroupedTensorStorage(
        shape=(total, last),
        dtype=torch.bfloat16,
        num_tensors=len(rows),
        quantizer=None,
        data=buf.reshape(-1),
        first_dims=fd,
        tensor_offsets=offsets,
    )


def _rel(out, ref):
    return (out.float() - ref.float()).norm().item() / max(ref.float().norm().item(), 1e-6)


@_nvidia_only
@pytest.mark.parametrize("layout", ["TN", "NN", "NT"])
@pytest.mark.parametrize("accumulate", [False, True])
def test_grouped_bf16_layouts(monkeypatch, layout, accumulate):
    if accumulate and layout != "NT":
        pytest.skip("accumulate only applies to wgrad")
    _enable(monkeypatch)
    rows = [256, 512, 256, 768]
    n_out, n_in = 512, 1024
    g = len(rows)
    x = torch.randn(sum(rows), n_in, device="cuda", dtype=torch.bfloat16)
    dy = torch.randn(sum(rows), n_out, device="cuda", dtype=torch.bfloat16)
    x_list = list(x.split(rows, 0))
    dy_list = list(dy.split(rows, 0))
    weights = [torch.randn(n_out, n_in, device="cuda", dtype=torch.bfloat16) for _ in range(g)]

    if layout == "TN":
        out = _make_grouped(rows, n_out)
        general_grouped_gemm_for_grouped_tensor(weights, _make_grouped(rows, n_in, x), out, layout="TN")
        ref = [x_list[i] @ weights[i].T for i in range(g)]
        got = out.split_into_quantized_tensors()
    elif layout == "NN":
        out = _make_grouped(rows, n_in)
        general_grouped_gemm_for_grouped_tensor(weights, _make_grouped(rows, n_out, dy), out, layout="NN")
        ref = [dy_list[i] @ weights[i] for i in range(g)]
        got = out.split_into_quantized_tensors()
    else:
        init = torch.randn(g, n_out, n_in, device="cuda", dtype=torch.bfloat16) * 0.1
        init_ref = init.clone()
        buf = init.contiguous()
        out = [buf[i] for i in range(g)]
        general_grouped_gemm_for_grouped_tensor(
            _make_grouped(rows, n_in, x), _make_grouped(rows, n_out, dy), out,
            layout="NT", accumulate=accumulate,
        )
        ref = [dy_list[i].T @ x_list[i] for i in range(g)]
        if accumulate:
            ref = [ref[i] + init_ref[i] for i in range(g)]
        got = out

    assert dispatch.STATS.get("grouped_bf16", 0) >= 1
    assert max(_rel(o, r) for o, r in zip(got, ref)) < 2e-2


@_nvidia_only
@pytest.mark.parametrize("layout", ["TN", "NN", "NT"])
def test_grouped_mxfp8_layouts(monkeypatch, layout):
    import transformer_engine.pytorch.cpp_extensions as tex  # pylint: disable=import-outside-toplevel
    from transformer_engine.pytorch.tensor.mxfp8_tensor import (  # pylint: disable=import-outside-toplevel
        MXFP8Quantizer,
    )

    _enable(monkeypatch)
    rows = [256, 512, 256, 768]
    n_out, n_in = 512, 1024
    g = len(rows)
    x = torch.randn(sum(rows), n_in, device="cuda", dtype=torch.bfloat16)
    dy = torch.randn(sum(rows), n_out, device="cuda", dtype=torch.bfloat16)
    x_list = list(x.split(rows, 0))
    dy_list = list(dy.split(rows, 0))
    weights = [torch.randn(n_out, n_in, device="cuda", dtype=torch.bfloat16) for _ in range(g)]

    def grouped(tensors, rowwise, columnwise, is_weight):
        q = MXFP8Quantizer(fp8_dtype=tex.DType.kFloat8E4M3, rowwise=rowwise, columnwise=columnwise)
        q.optimize_for_gemm = not is_weight
        fd = None if is_weight else _grouped_rows([t.shape[0] for t in tensors])
        return tex.group_quantize(torch.cat(tensors, 0).contiguous(), q, len(tensors), fd)

    if layout == "TN":
        out = _make_grouped(rows, n_out)
        general_grouped_gemm_for_grouped_tensor(
            grouped(weights, True, False, True), grouped(x_list, True, False, False),
            out, layout="TN",
        )
        ref = [x_list[i] @ weights[i].T for i in range(g)]
        got = out.split_into_quantized_tensors()
    elif layout == "NN":
        out = _make_grouped(rows, n_in)
        general_grouped_gemm_for_grouped_tensor(
            grouped(weights, False, True, True), grouped(dy_list, True, False, False),
            out, layout="NN",
        )
        ref = [dy_list[i] @ weights[i] for i in range(g)]
        got = out.split_into_quantized_tensors()
    else:
        buf = torch.zeros(g, n_out, n_in, device="cuda", dtype=torch.bfloat16)
        out = [buf[i] for i in range(g)]
        general_grouped_gemm_for_grouped_tensor(
            grouped(x_list, False, True, False), grouped(dy_list, False, True, False),
            out, layout="NT",
        )
        ref = [dy_list[i].T @ x_list[i] for i in range(g)]
        got = out

    assert dispatch.STATS.get("grouped_mxfp8", 0) >= 1
    assert max(_rel(o, r) for o, r in zip(got, ref)) < 0.08


@_nvidia_only
def test_dense_wgrad_accumulate_bf16(monkeypatch):
    _enable(monkeypatch)
    a = torch.randn(64, 512, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(64, 256, device="cuda", dtype=torch.bfloat16)
    out = torch.randn(256, 512, device="cuda", dtype=torch.bfloat16)
    ref = (b.T @ a) + out
    got, *_ = general_gemm(
        a, b, out=out, layout="NT", grad=True, accumulate=True, beta=1.0
    )
    assert got.data_ptr() == out.data_ptr()
    torch.testing.assert_close(got.float(), ref.float(), rtol=3e-2, atol=3e-2)


@_nvidia_only
def test_dense_wgrad_accumulate_mxfp8(monkeypatch):
    import transformer_engine.pytorch.cpp_extensions as tex  # pylint: disable=import-outside-toplevel
    from transformer_engine.pytorch.tensor.mxfp8_tensor import (  # pylint: disable=import-outside-toplevel
        MXFP8Quantizer,
    )

    _enable(monkeypatch)
    a = torch.randn(64, 512, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(64, 256, device="cuda", dtype=torch.bfloat16)
    qa = MXFP8Quantizer(fp8_dtype=tex.DType.kFloat8E4M3, rowwise=False, columnwise=True)
    qb = MXFP8Quantizer(fp8_dtype=tex.DType.kFloat8E4M3, rowwise=False, columnwise=True)
    a_q, b_q = qa(a), qb(b)
    out = torch.randn(256, 512, device="cuda", dtype=torch.bfloat16)
    ref = (b_q.dequantize(dtype=torch.float32).T @ a_q.dequantize(dtype=torch.float32)) + out
    got, *_ = general_gemm(
        a_q, b_q, out=out, layout="NT", grad=True, accumulate=True, beta=1.0
    )
    assert got.data_ptr() == out.data_ptr()
    torch.testing.assert_close(got.float(), ref.float(), rtol=1e-1, atol=1e-1)


@_nvidia_only
def test_grouped_force_path_override(monkeypatch):
    from transformer_engine.pytorch.module.grouped_linear import (  # pylint: disable=import-outside-toplevel
        _GroupedLinear,
    )

    _enable(monkeypatch)
    monkeypatch.setenv("NVTE_DEEPGEMM_GROUPED", "1")
    monkeypatch.setenv("NVTE_DEEPGEMM_GROUPED_FORCE_PATH", "1")

    def supported(dtype):
        return _GroupedLinear._is_grouped_tensor_path_supported(
            fp8=False,
            fp8_calibration=False,
            debug=False,
            cpu_offloading=False,
            backward_override=None,
            save_original_input=False,
            activation_dtype=dtype,
            input_quantizers=[None],
            output_quantizers=[None],
        )

    assert supported(torch.bfloat16)
    assert not supported(torch.float16)


def test_grouped_scale_bytes_are_pack_safe():
    from transformer_engine.pytorch.deepgemm_backend.grouped import (  # pylint: disable=import-outside-toplevel
        _to_fp32_pow2,
    )

    u8 = torch.tensor([0, 1, 127, 255], dtype=torch.uint8, device="cuda")
    out = _to_fp32_pow2(u8)
    assert torch.isfinite(out).all()
    assert out[0].item() == 2.0 ** -126
    assert out[1].item() == 2.0 ** -126
    assert out[2].item() == 1.0
    assert out[3].item() == 1.0


def test_grouped_backend_support_matrix():
    from transformer_engine.pytorch.deepgemm_backend.backends.sail import (  # pylint: disable=import-outside-toplevel
        SailBackend,
    )
    from transformer_engine.pytorch.deepgemm_backend.backends.upstream import (  # pylint: disable=import-outside-toplevel
        UpstreamBackend,
    )

    upstream = UpstreamBackend(None)
    sail = SailBackend(None)
    for layout in ("TN", "NN", "NT"):
        for dtype in ("bf16", "mxfp8"):
            assert upstream.supports_grouped(layout=layout, dtype=dtype)
            assert not sail.supports_grouped(layout=layout, dtype=dtype)


def test_grouped_rejects_bias(monkeypatch):
    from transformer_engine.pytorch.deepgemm_backend import grouped  # pylint: disable=import-outside-toplevel

    _enable(monkeypatch)
    rows = [256, 256]
    a = _make_grouped([512, 512], 512)
    b = _make_grouped(rows, 512)
    out = _make_grouped(rows, 512)
    assert grouped.try_grouped_gemm(a, b, out, layout="TN", bias=_make_grouped([1, 1], 512)) is None
    assert any("grouped: bias" in e["reason"] for e in dispatch.MISSING.values())


def test_strict_mode_raises_and_reports(monkeypatch, tmp_path):
    monkeypatch.setenv("NVTE_DEEPGEMM_BACKEND", "1")
    monkeypatch.setenv("NVTE_DEEPGEMM_STRICT", "1")
    report = tmp_path / "missing.json"
    monkeypatch.setenv("NVTE_DEEPGEMM_MISSING_REPORT", str(report))

    a = torch.randn(32, 64, dtype=torch.bfloat16, device="cuda")
    b = torch.randn(16, 64, dtype=torch.bfloat16, device="cuda")
    bias = torch.randn(16, dtype=torch.bfloat16, device="cuda")
    with pytest.raises(RuntimeError, match=r"\[NVTE deepgemm\]\[strict\]"):
        general_gemm(a, b, bias=bias)

    assert report.exists()
    payload = json.loads(report.read_text())
    assert payload["missing_total"] >= 1
    assert any("epilogue" in e["reason"] for e in payload["missing"])


def _round_up_host(value, multiple):
    return ((value + multiple - 1) // multiple) * multiple


def _ref_pack_ue8m0(sf_logical, mn, k):
    """Reference for DeepGEMM-for-sail prepacked UE8M0 int32 (host_permute_pack_ue8m0)."""
    kb = (k + 31) // 32
    kb_pad = _round_up_host(kb, 4)
    mn_pad = _round_up_host(mn, 128)
    assert tuple(sf_logical.shape) == (mn, kb)
    sf_pad = torch.zeros((mn_pad, kb_pad), dtype=torch.uint8, device=sf_logical.device)
    sf_pad[:mn, :kb] = sf_logical
    e = sf_pad.view(mn_pad, kb_pad // 4, 4).to(torch.int32)
    packed = e[..., 0] | (e[..., 1] << 8) | (e[..., 2] << 16) | (e[..., 3] << 24)
    packed = packed.view(mn_pad // 128, 4, 32, kb_pad // 4)
    packed = packed.permute(0, 3, 2, 1).contiguous()
    return packed.view(mn_pad, kb_pad // 4)


def _rand_scales(shape, lo=118, hi=138):
    return torch.randint(lo, hi, shape, dtype=torch.uint8, device="cuda")


def test_prepacked_rowwise_scale_layouts():
    # Dense / grouped activation rowwise: compact needs one permutation, swizzled is a view.
    rows = [256, 512]
    k = 512
    kb, kb_pad = k // 32, _round_up_host(k // 32, 4)
    logical = torch.cat([_rand_scales((r, kb)) for r in rows], dim=0)
    compact = torch.zeros((sum(rows), kb_pad), dtype=torch.uint8, device="cuda")
    compact[:, :kb] = logical
    ref = _ref_pack_ue8m0(logical, sum(rows), k)
    out = scale_layout.grouped_activation_rowwise_prepacked(
        compact.reshape(-1), rows, k, swizzled=False
    )
    assert out is not None and out.dtype == torch.int32
    assert torch.equal(out, ref)
    swizzled = ref.view(torch.uint8).reshape(-1)
    out_sw = scale_layout.grouped_activation_rowwise_prepacked(
        swizzled, rows, k, swizzled=True
    )
    assert out_sw is not None and torch.equal(out_sw, ref)

    # Ungrouped rows stay on the fallback path.
    mixed = [192, 256]
    assert (
        scale_layout.grouped_activation_rowwise_prepacked(
            compact.reshape(-1), mixed, k, swizzled=False
        )
        is None
    )

    # Grouped weights rowwise: N does not need to be 128-aligned (padded per expert).
    w_rows = [192, 192]
    w_logicals = _rand_scales((len(w_rows), 192, kb))
    w_ref = torch.stack(
        [_ref_pack_ue8m0(w_logicals[i], 192, k) for i in range(len(w_rows))]
    )
    chunks = []
    for i in range(len(w_rows)):
        pad = torch.zeros((256, kb_pad), dtype=torch.uint8, device="cuda")
        pad[:192, :kb] = w_logicals[i]
        chunks.append(pad.reshape(-1))
    w_compact = torch.cat(chunks)
    out_w = scale_layout.grouped_weights_rowwise_prepacked(
        w_compact, w_rows, k, swizzled=False
    )
    assert out_w is not None and tuple(out_w.shape) == tuple(w_ref.shape)
    assert torch.equal(out_w, w_ref)
    w_swizzled = torch.cat(
        [w_ref[i].view(torch.uint8).reshape(-1) for i in range(len(w_rows))]
    )
    out_w_sw = scale_layout.grouped_weights_rowwise_prepacked(
        w_swizzled, w_rows, k, swizzled=True
    )
    assert out_w_sw is not None and torch.equal(out_w_sw, w_ref)


def test_prepacked_columnwise_scale_layouts():
    # Dense / single-group activation columnwise: logical [row_blocks, K].
    rows, k = 256, 512
    row_blocks, k_pad = rows // 32, _round_up_host(k, 128)
    logical = _rand_scales((row_blocks, k_pad))
    ref = _ref_pack_ue8m0(logical.t().contiguous(), k_pad, rows)
    out = scale_layout.grouped_activation_columnwise_prepacked(
        logical.reshape(-1), [rows], k_pad, swizzled=False
    )
    assert out is not None and tuple(out.shape) == tuple(ref.shape)
    assert torch.equal(out, ref)

    # Grouped activation columnwise, compact: concatenated chunks are dense.
    rows = [256, 512]
    k = 1024
    total_rows = sum(rows)
    logical = _rand_scales((total_rows // 32, k))
    ref = _ref_pack_ue8m0(logical.t().contiguous(), k, total_rows)
    out = scale_layout.grouped_activation_columnwise_prepacked(
        logical.reshape(-1), rows, k, swizzled=False
    )
    assert out is not None and tuple(out.shape) == tuple(ref.shape)
    assert torch.equal(out, ref)
    # Multi-group swizzled columnwise restarts swizzle per group; regroup tiles.
    swizzled_chunks, offset = [], 0
    for r in rows:
        rb = r // 32
        group_ref = _ref_pack_ue8m0(logical[offset: offset + rb].t().contiguous(), k, r)
        swizzled_chunks.append(group_ref.view(torch.uint8).reshape(-1))
        offset += rb
    out_sw = scale_layout.grouped_activation_columnwise_prepacked(
        torch.cat(swizzled_chunks), rows, k, swizzled=True
    )
    assert out_sw is not None and torch.equal(out_sw, ref)

    # Grouped weights columnwise: per-group padded to multiples of [4, 128].
    rows = [512, 512]
    k = 1024
    rb = rows[0] // 32
    logicals = _rand_scales((len(rows), rb, k))
    ref = torch.stack(
        [_ref_pack_ue8m0(logicals[i].t().contiguous(), k, rows[0]) for i in range(len(rows))],
        dim=0,
    )
    compact = logicals.reshape(-1)
    out = scale_layout.grouped_weights_columnwise_prepacked(
        compact, rows, k, swizzled=False
    )
    assert out is not None and tuple(out.shape) == tuple(ref.shape)
    assert torch.equal(out, ref)
    swizzled = torch.cat([ref[i].view(torch.uint8).reshape(-1) for i in range(len(rows))])
    out_sw = scale_layout.grouped_weights_columnwise_prepacked(
        swizzled, rows, k, swizzled=True
    )
    assert out_sw is not None and torch.equal(out_sw, ref)


def test_prepacked_te_scales_detection(monkeypatch):
    from transformer_engine.pytorch.deepgemm_backend.backends.sail import (  # pylint: disable=import-outside-toplevel
        SailBackend,
    )
    from transformer_engine.pytorch.deepgemm_backend.backends.upstream import (  # pylint: disable=import-outside-toplevel
        UpstreamBackend,
    )

    class _PpuModule:
        ppu0017_fp8_gemm_nt = object()

    class _UpstreamModule:
        fp8_gemm_nt = object()

    monkeypatch.delenv("NVTE_DEEPGEMM_PREPACKED_SCALES", raising=False)
    assert UpstreamBackend(_PpuModule()).prepacked_te_scales()
    assert not UpstreamBackend(_UpstreamModule()).prepacked_te_scales()
    assert SailBackend(None).prepacked_te_scales()

    monkeypatch.setenv("NVTE_DEEPGEMM_PREPACKED_SCALES", "0")
    assert not UpstreamBackend(_PpuModule()).prepacked_te_scales()
    assert not SailBackend(None).prepacked_te_scales()

    monkeypatch.setenv("NVTE_DEEPGEMM_PREPACKED_SCALES", "1")
    assert UpstreamBackend(_UpstreamModule()).prepacked_te_scales()


class _FakeMXFP8Grouped:
    def __init__(self, rows, last, *, data=None, scales=None, columnwise=False):
        self.num_tensors = len(rows)
        self.logical_shape = (sum(rows), last)
        self.first_dims = torch.tensor(rows, dtype=torch.int64, device="cuda")
        self._with_gemm_swizzled_scales = False
        self.rowwise_data = None if columnwise else data
        self.rowwise_scale_inv = None if columnwise else scales
        self.columnwise_data = data if columnwise else None
        self.columnwise_scale_inv = scales if columnwise else None


def test_grouped_dispatch_passes_prepacked_scales(monkeypatch):
    from transformer_engine.pytorch.deepgemm_backend import grouped  # pylint: disable=import-outside-toplevel

    class _FakeBackend:
        name = "fake"
        module = None

        def __init__(self):
            self.last_call = None

        def supports_grouped(self, *, layout, dtype):
            return True

        def prepacked_te_scales(self):
            return True

        def grouped_gemm(self, **kwargs):
            self.last_call = kwargs

    _enable(monkeypatch)
    fake_bk = _FakeBackend()
    monkeypatch.setattr(grouped, "backend", lambda: fake_bk)

    rows = [256, 512]
    k = n_out = 512
    kb, kb_pad = k // 32, _round_up_host(k // 32, 4)
    act_scales = torch.zeros((sum(rows), kb_pad), dtype=torch.uint8, device="cuda")
    w_scales = torch.zeros(
        (len(rows), n_out, kb_pad), dtype=torch.uint8, device="cuda"
    )
    act = _FakeMXFP8Grouped(
        rows,
        k,
        data=torch.zeros((sum(rows) * k,), dtype=torch.uint8, device="cuda"),
        scales=act_scales.reshape(-1),
    )
    weights = _FakeMXFP8Grouped(
        [n_out] * len(rows),
        k,
        data=torch.zeros((len(rows) * n_out * k,), dtype=torch.uint8, device="cuda"),
        scales=w_scales.reshape(-1),
    )
    out = _FakeMXFP8Grouped(
        rows,
        n_out,
        data=torch.zeros((sum(rows) * n_out,), dtype=torch.bfloat16, device="cuda"),
    )

    res = grouped.try_grouped_gemm(weights, act, out, layout="TN")
    assert res is out
    assert fake_bk.last_call is not None
    a_data, a_scale = fake_bk.last_call["a"]
    b_data, b_scale = fake_bk.last_call["b"]
    assert a_scale.dtype == torch.int32
    assert tuple(a_scale.shape) == (sum(rows), kb_pad // 4)
    assert b_scale.dtype == torch.int32
    assert tuple(b_scale.shape) == (len(rows), n_out, kb_pad // 4)


def test_prepacked_dense_scale_layouts():
    # Rowwise: shell [align(rows,128), align(kb,4)//4].
    for rows, k in [(128, 128), (256, 512), (64, 320)]:
        kb, kb_pad = (k + 31) // 32, _round_up_host((k + 31) // 32, 4)
        rows_pad = _round_up_host(rows, 128)
        logical = _rand_scales((rows, kb))
        compact = torch.zeros((rows_pad, kb_pad), dtype=torch.uint8, device="cuda")
        compact[:rows, :kb] = logical
        ref = _ref_pack_ue8m0(logical, rows, k)
        out = scale_layout.dense_rowwise_prepacked(
            compact, rows, k, swizzled=False
        )
        assert out is not None and tuple(out.shape) == tuple(ref.shape)
        assert torch.equal(out, ref)
        swizzled = ref.view(torch.uint8).reshape(-1)
        out_sw = scale_layout.dense_rowwise_prepacked(
            swizzled, rows, k, swizzled=True
        )
        assert out_sw is not None and torch.equal(out_sw, ref)

    # Columnwise: TE [align(rows/32,4), align(k,128)] -> prepacked transposed
    # view [align(k,128), align(rows/32,4)//4].
    for rows, k in [(128, 256), (256, 512), (128, 128)]:
        row_blocks = (rows + 31) // 32
        blocks_pad = _round_up_host(row_blocks, 4)
        k_pad = _round_up_host(k, 128)
        logical = _rand_scales((row_blocks, k))
        compact = torch.zeros((blocks_pad, k_pad), dtype=torch.uint8, device="cuda")
        compact[:row_blocks, :k] = logical
        ref = _ref_pack_ue8m0(logical.t().contiguous(), k, rows)
        out = scale_layout.dense_columnwise_prepacked(
            compact, rows, k, swizzled=False
        )
        assert out is not None and tuple(out.shape) == tuple(ref.shape)
        assert torch.equal(out, ref)
        swizzled = ref.view(torch.uint8).reshape(-1)
        out_sw = scale_layout.dense_columnwise_prepacked(
            swizzled, rows, k, swizzled=True
        )
        assert out_sw is not None and torch.equal(out_sw, ref)


class _FakeMXFP8Dense:
    def __init__(self, shape):
        self.shape = tuple(shape)
        self.device = torch.empty(0, device="cuda").device
        self._rowwise_data = None
        self._rowwise_scale_inv = None
        self._columnwise_data = None
        self._columnwise_scale_inv = None

    def get_metadata(self):
        return {"with_gemm_swizzled_scales": False}


def test_dense_dispatch_passes_prepacked_scales(monkeypatch):
    class _FakeBackend:
        name = "fake"
        module = None

        def __init__(self):
            self.last_call = None

        def supports(self, *, op, dtype, grad):
            return op == "nt" and dtype == "mxfp8"

        def prepacked_te_scales(self):
            return True

        def gemm(self, **kwargs):
            self.last_call = kwargs

    _enable(monkeypatch)
    fake_bk = _FakeBackend()
    monkeypatch.setattr(dispatch, "backend", lambda: fake_bk)

    m, n, k = 128, 256, 256
    kb_pad = _round_up_host((k + 31) // 32, 4)
    a = _FakeMXFP8Dense((m, k))
    b = _FakeMXFP8Dense((n, k))
    a._rowwise_data = torch.zeros((m, k), dtype=torch.uint8, device="cuda")
    b._rowwise_data = torch.zeros((n, k), dtype=torch.uint8, device="cuda")
    a._rowwise_scale_inv = _rand_scales((_round_up_host(m, 128), kb_pad))
    b._rowwise_scale_inv = _rand_scales((_round_up_host(n, 128), kb_pad))
    out = torch.empty((n, m), dtype=torch.bfloat16, device="cuda")
    res = dispatch.try_gemm(
        a, b, out, torch.bfloat16, None, False, None, 1.0, None, False,
        "TN", None, False, None, None, False,
    )
    assert res is not None and fake_bk.last_call is not None
    a_data, a_scale = fake_bk.last_call["a"]
    b_data, b_scale = fake_bk.last_call["b"]
    assert a_scale.dtype == b_scale.dtype == torch.int32
    assert tuple(a_scale.shape) == (_round_up_host(n, 128), kb_pad // 4)
    assert tuple(b_scale.shape) == (_round_up_host(m, 128), kb_pad // 4)
    assert a_data.is_contiguous() and b_data.is_contiguous()


def test_upstream_backend_ppu_prepacked_calls_ppu_api(monkeypatch):
    from transformer_engine.pytorch.deepgemm_backend.backends.upstream import (  # pylint: disable=import-outside-toplevel
        UpstreamBackend,
    )

    calls = []

    class _PpuModule:
        @staticmethod
        def ppu0017_fp8_gemm_nt(*args, **kwargs):
            calls.append(("ppu_nt", args, kwargs))

        @staticmethod
        def ppu0017_fp8_gemm_nn(*args, **kwargs):
            calls.append(("ppu_nn", args, kwargs))

        @staticmethod
        def ppu0017_fp8_gemm_tn(*args, **kwargs):
            calls.append(("ppu_tn", args, kwargs))

        @staticmethod
        def fp8_gemm_nt(*args, **kwargs):
            calls.append(("fp8", args, kwargs))

    monkeypatch.delenv("NVTE_DEEPGEMM_PREPACKED_SCALES", raising=False)
    bk = UpstreamBackend(_PpuModule())
    a_data = torch.zeros((256, 128), dtype=torch.uint8, device="cuda").view(torch.float8_e4m3fn)
    b_data = torch.zeros((128, 128), dtype=torch.uint8, device="cuda").view(torch.float8_e4m3fn)
    a_scale = torch.zeros((256, 1), dtype=torch.int32, device="cuda")
    b_scale = torch.zeros((128, 1), dtype=torch.int32, device="cuda")
    out = torch.empty((256, 128), dtype=torch.bfloat16, device="cuda")
    bk.gemm(
        op="nt", dtype="mxfp8", a=(a_data, a_scale), b=(b_data, b_scale),
        out=out, accumulate=False,
    )
    assert len(calls) == 1 and calls[0][0] == "ppu_nt"
    assert calls[0][2]["recipe"] == (1, 1, 32)

    # NN: normalized nt with a transposed b view maps to ppu0017_fp8_gemm_nn.
    calls.clear()
    b_t = torch.zeros((128, 256), dtype=torch.uint8, device="cuda").view(torch.float8_e4m3fn).t()
    out_nn = torch.empty((256, 256), dtype=torch.bfloat16, device="cuda")
    bk.gemm(
        op="nt", dtype="mxfp8", a=(a_data, a_scale), b=(b_t, b_scale),
        out=out_nn, accumulate=False,
    )
    assert len(calls) == 1 and calls[0][0] == "ppu_nn"
    assert calls[0][1][1][0].is_contiguous()

    # NT: both operands are transposed views -> ppu0017_fp8_gemm_tn.
    calls.clear()
    a_t = torch.zeros((128, 256), dtype=torch.uint8, device="cuda").view(torch.float8_e4m3fn).t()
    bk.gemm(
        op="nt", dtype="mxfp8", a=(a_t, a_scale), b=(b_t, b_scale),
        out=out, accumulate=False,
    )
    assert len(calls) == 1 and calls[0][0] == "ppu_tn"
    assert calls[0][1][0][0].is_contiguous()
