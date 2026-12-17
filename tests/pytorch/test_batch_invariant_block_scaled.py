# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Test batch-invariant forwards with native TE block-scaled operands."""

import gc
import weakref

import pytest
import torch

import transformer_engine.pytorch as te
from transformer_engine.common.recipe import MXFP8BlockScaling
from transformer_engine.pytorch.cpp_extensions import general_gemm
from transformer_engine.pytorch.tensor.mxfp4_tensor import MXFP4Quantizer


@pytest.fixture(autouse=True)
def backend():
    cudnn = pytest.importorskip("cudnn")
    if not hasattr(cudnn.numerical_note, "BATCH_INVARIANT"):
        pytest.skip("Requires cuDNN Frontend with batch-invariant GEMM")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() not in (
        (10, 0),
        (10, 3),
        (10, 7),
    ):
        pytest.skip("Requires Blackwell batch-invariant GEMM support")
    return cudnn


def quantizer(fmt, *, weight=False, swizzled=False):
    args = dict(rowwise=True, columnwise=False)
    if fmt == "mxfp8":
        q = te.MXFP8Quantizer(te.DType.kFloat8E4M3, **args)
    elif fmt == "mxfp4":
        q = MXFP4Quantizer(**args)
    elif fmt == "nvfp4":
        q = te.NVFP4Quantizer(**args)
    elif fmt == "groupwise":
        q = te.Float8BlockQuantizer(
            te.DType.kFloat8E4M3, block_scaling_dim=2 if weight else 1, **args
        )
    else:
        raise ValueError(fmt)
    q.optimize_for_gemm = swizzled
    return q


def operands(rows=320):
    gen = torch.Generator(device="cuda").manual_seed(171)
    x, weight = (
        torch.empty(m, 256, device="cuda", dtype=torch.bfloat16).uniform_(-1, 1, generator=gen)
        for m in (rows, 256)
    )
    x[:, 128:] *= 4
    weight[128:, :128] *= 0.125
    # Keep NVFP4's tensor-wide amax fixed when quantizing a shorter prefix.
    x[0, 0] = 8
    return x, weight


def run(weight, x, dtype):
    y, db, gelu, extra = general_gemm(weight, x, out_dtype=dtype, batch_invariant=True)
    assert db is None and gelu is None and extra is None
    assert y.dtype == dtype
    assert y.untyped_storage().nbytes() == y.numel() * y.element_size()
    return y


@pytest.mark.parametrize(
    "act_fmt,weight_fmt",
    [
        ("mxfp8", "mxfp8"),
        ("mxfp8", "mxfp4"),
        ("mxfp4", "mxfp4"),
        ("groupwise", "groupwise"),
        ("nvfp4", "nvfp4"),
    ],
)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_block_scaled_batch_invariance(act_fmt, weight_fmt, dtype):
    x, weight = operands()
    qx, qw = quantizer(act_fmt), quantizer(weight_fmt, weight=True)
    a, b = qx(x), qw(weight)
    ref = a.dequantize(dtype=torch.float32).double() @ b.dequantize(dtype=torch.float32).double().T
    full = run(b, a, dtype)
    torch.testing.assert_close(full.double(), ref, rtol=0.004, atol=0.002)
    # The native MXFP4 quantizer needs M divisible by 32.
    rows = (32, 96, 288) if act_fmt == "mxfp4" else (1, 3, 65, 66, 129)
    for m in rows:
        small = qx(x[:m])
        y = run(b, small, dtype)
        assert y.shape == (m, weight.shape[0])
        assert torch.equal(y.view(torch.int16), full[:m].view(torch.int16))


@pytest.mark.parametrize("fmt", ["mxfp8", "mxfp4", "nvfp4"])
def test_swizzled_scales_and_plan_reuse(fmt, backend, monkeypatch):
    x, weight = operands()
    a = quantizer(fmt, swizzled=True)
    b = quantizer(fmt, weight=True, swizzled=True)(weight)
    short, long = (288, 320) if fmt == "mxfp4" else (65, 66)
    plain = run(quantizer(fmt, weight=True)(weight), quantizer(fmt)(x[:long]), torch.bfloat16)
    y_short = run(b, a(x[:short]), torch.bfloat16)
    a_long = a(x[:long])
    assert a_long._with_gemm_swizzled_scales and b._with_gemm_swizzled_scales
    y_long = run(b, a_long, torch.bfloat16)
    assert torch.equal(y_short.view(torch.int16), plain[:short].view(torch.int16))
    assert torch.equal(y_long.view(torch.int16), plain.view(torch.int16))

    def unexpected_build(*args, **kwargs):
        pytest.fail("Rebuilding the graph for a change to scale values")

    monkeypatch.setattr(backend.pygraph, "build_plans", unexpected_build)
    a.update_quantized(2 * x[:long], a_long)
    changed = run(b, a_long, torch.bfloat16)
    assert torch.equal(changed.view(torch.int16), (2 * plain).view(torch.int16))


@pytest.mark.parametrize("fmt", ["mxfp8", "nvfp4"])
def test_swizzled_layout_binds_new_storage(fmt, monkeypatch):
    from transformer_engine.pytorch.cpp_extensions import _batch_invariant_block_scaled as scaled

    x, w = operands(rows=65)
    q = quantizer(fmt, swizzled=True)
    a, b = q(x), q(w)
    outputs = run(b, a, torch.bfloat16)
    buffers = [
        weakref.ref(buf)
        for tensor in (a, b)
        for buf in (
            tensor._rowwise_data,
            tensor._rowwise_scale_inv,
            getattr(tensor, "_amax_rowwise", None),
        )
        if buf is not None
    ]
    del a, b
    gc.collect()
    assert all(ref() is None for ref in buffers)

    x, w = 3 * x.roll(1, dims=1), -w.roll(1, dims=0)
    expected = run(quantizer(fmt)(w), quantizer(fmt)(x), torch.bfloat16)

    def unexpected_validation(*args, **kwargs):
        pytest.fail("Revalidating a previously accepted pre-swizzled layout")

    monkeypatch.setattr(scaled, "_operand", unexpected_validation)
    actual = run(q(w), q(x), torch.bfloat16)
    assert not torch.equal(outputs, actual)
    assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))


@pytest.mark.parametrize("invalid", ["scale_shape", "scale_dtype", "amax", "mixed_alignment"])
def test_swizzled_layout_rechecks_replacements(invalid):
    if invalid == "mixed_alignment" and torch.cuda.get_device_capability() == (10, 7):
        pytest.skip("SM107 accepts a 16-byte mixed-weight base")
    fmt = "nvfp4" if invalid == "amax" else "mxfp8"
    x, w = operands(rows=64)
    a = quantizer(fmt, swizzled=True)(x)
    b = quantizer("mxfp4" if invalid == "mixed_alignment" else fmt, swizzled=True)(w)
    run(b, a, torch.bfloat16)
    if invalid == "scale_shape":
        a._rowwise_scale_inv = a._rowwise_scale_inv.unsqueeze(0)
        message = "padded rowwise"
    elif invalid == "scale_dtype":
        a._rowwise_scale_inv = a._rowwise_scale_inv.float()
        message = "padded rowwise"
    elif invalid == "amax":
        a._amax_rowwise = a._amax_rowwise.expand(2)
        message = "one FP32"
    else:
        data = b._rowwise_data
        storage = data.new_empty(data.numel() + 16)
        b._rowwise_data = storage[16:].view_as(data)
        b._rowwise_data.copy_(data)
        assert b._rowwise_data.data_ptr() % 32 == 16
        message = "aligned pointer"
    with pytest.raises(ValueError, match=message):
        run(b, a, torch.bfloat16)


def test_mxfp8_partial_scale_tile():
    x, w = operands(rows=1025)
    a, b = quantizer("mxfp8")(x), quantizer("mxfp8")(w)
    y = run(b, a, torch.bfloat16)
    last = run(b, quantizer("mxfp8")(x[-1:]), torch.bfloat16)
    assert torch.equal(y[-1:].view(torch.int16), last.view(torch.int16))


@pytest.mark.parametrize("unit_input,unit_weight", [(True, True), (True, False), (False, True)])
def test_nvfp4_optional_global_scale(unit_input, unit_weight):
    x, w = operands(rows=65)
    a, b = (
        te.NVFP4Quantizer(rowwise=True, columnwise=False, disable_second_level_scale=unit)(tensor)
        for tensor, unit in ((x, unit_input), (w, unit_weight))
    )
    assert (a._amax_rowwise is None) == unit_input
    assert (b._amax_rowwise is None) == unit_weight
    y = run(b, a, torch.bfloat16)
    ref = a.dequantize(dtype=torch.float32).double() @ b.dequantize(dtype=torch.float32).double().T
    torch.testing.assert_close(y.double(), ref, rtol=0.004, atol=0.002)


def test_block_scaled_cuda_graph_replay():
    x, w = operands(rows=65)
    q = quantizer("mxfp8")
    a, b = q(x), q(w)
    before = run(b, a, torch.bfloat16)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = run(b, a, torch.bfloat16)
    graph.replay()
    assert torch.equal(captured.view(torch.int16), before.view(torch.int16))

    old_data = a._rowwise_data.clone()
    old_scales = a._rowwise_scale_inv.clone()
    q.update_quantized(2 * x.roll(1, dims=1), a)
    assert not torch.equal(a._rowwise_data, old_data)
    assert not torch.equal(a._rowwise_scale_inv, old_scales)
    after = run(b, a, torch.bfloat16)
    graph.replay()
    assert torch.equal(captured.view(torch.int16), after.view(torch.int16))
    assert not torch.equal(captured.view(torch.int16), before.view(torch.int16))


@pytest.mark.parametrize("fmt", ["mxfp8", "groupwise", "mxfp4", "nvfp4", "mixed"])
def test_scaled_caller_output_and_workspace(fmt):
    x, w = operands(rows=64)
    act_fmt, weight_fmt = ("mxfp8", "mxfp4") if fmt == "mixed" else (fmt, fmt)
    a = quantizer(act_fmt)(x.reshape(2, 32, 256))
    b = quantizer(weight_fmt, weight=True)(w)
    expected = run(b, a, torch.float16)
    out = torch.full_like(expected, float("nan"))
    workspace = torch.empty(1 << 20, dtype=torch.float32, device=x.device)
    actual, *_ = general_gemm(
        b, a, out_dtype=torch.float16, out=out, workspace=workspace, batch_invariant=True
    )
    assert actual is out
    assert torch.equal(out.view(torch.int16), expected.view(torch.int16))


@pytest.mark.parametrize("source", ["data", "plain_scales", "amax"])
def test_scaled_output_rejects_original_storage(source):
    x, w = operands(rows=1)
    fmt = "nvfp4" if source == "amax" else "mxfp8"
    a, b = quantizer(fmt)(x), quantizer(fmt, weight=True)(w)
    out = torch.empty_like(w[:1])
    if source == "data":
        out = b._rowwise_data.flatten()[:512].view(torch.bfloat16).view_as(out)
    elif source == "plain_scales":
        out = a._rowwise_scale_inv.flatten()[:512].view(torch.bfloat16).view_as(out)
    else:
        a._amax_rowwise = out.view(torch.float32).flatten()[:1].fill_(8)
    before = out.view(torch.int16).clone()
    with pytest.raises(ValueError, match="disjoint"):
        general_gemm(b, a, out_dtype=out.dtype, out=out, batch_invariant=True)
    assert torch.equal(out.view(torch.int16), before)


def test_scaled_empty_product_preserves_caller_storage():
    q = quantizer("mxfp8")

    def empty(rows, scales):
        data = torch.empty((rows, 0), device="cuda", dtype=torch.uint8)
        return q.create_tensor_from_data(data, scales, torch.bfloat16)

    out = torch.ones((2, 8), device="cuda", dtype=torch.bfloat16)
    row_scales = torch.empty((128, 0), device="cuda", dtype=torch.uint8)
    a, b = empty(2, row_scales), empty(8, row_scales)
    actual, *_ = general_gemm(b, a, out=out, batch_invariant=True)
    assert actual is out
    assert torch.count_nonzero(out) == 0
    out.fill_(1)
    a._rowwise_scale_inv = out.view(torch.uint8)
    with pytest.raises(ValueError, match="disjoint"):
        general_gemm(b, a, out=out, batch_invariant=True)
    assert torch.all(out == 1)


@pytest.mark.parametrize("kind", ["module", "ops"])
def test_linear_mxfp8_batch_invariant(kind):
    x, weight = operands()
    kwargs = {"params_dtype": x.dtype} if kind == "module" else {"dtype": x.dtype}
    cls = te.Linear if kind == "module" else te.ops.Linear
    layer = cls(256, 256, bias=False, device="cuda", batch_invariant=True, **kwargs)
    with torch.no_grad():
        layer.weight.copy_(weight)
        with te.autocast(recipe=MXFP8BlockScaling()):
            actual = layer(x[:128].view(2, 64, 256))
            shorter = layer(x[:64])
    expected = run(quantizer("mxfp8")(weight), quantizer("mxfp8")(x[:128]), x.dtype)
    assert actual.shape == (2, 64, 256)
    assert torch.equal(actual.reshape_as(expected).view(torch.int16), expected.view(torch.int16))
    assert torch.equal(shorter.view(torch.int16), expected[:64].view(torch.int16))


@pytest.mark.parametrize(
    "case,message",
    [
        ("bias", "bias"),
        ("quantized_output", "output quantization"),
        ("mixed_pairs", "format pair"),
        ("fp32", "BF16 or FP16"),
        ("e5m2", "E4M3"),
        ("row_amax", "global scale"),
        ("groupwise_weight", "128x128"),
    ],
)
def test_unsupported_block_scaled(case, message):
    x, w = operands()
    a = quantizer("mxfp8")(x)
    b = quantizer("mxfp8")(w)
    kwargs = {"out_dtype": torch.bfloat16}
    if case == "bias":
        kwargs["bias"] = w[0]
    elif case == "quantized_output":
        kwargs["quantization_params"] = quantizer("mxfp8")
    elif case == "mixed_pairs":
        b = quantizer("nvfp4")(w)
    elif case == "fp32":
        kwargs["out_dtype"] = torch.float32
    elif case == "e5m2":
        a = te.MXFP8Quantizer(te.DType.kFloat8E5M2, rowwise=True, columnwise=False)(x)
    elif case == "row_amax":
        a = te.NVFP4Quantizer(rowwise=True, columnwise=False, row_scaled_nvfp4=True)(x)
        b = quantizer("nvfp4")(w)
    elif case == "groupwise_weight":
        a = quantizer("groupwise")(x)
        b = quantizer("groupwise")(w)

    with pytest.raises(ValueError, match=message):
        general_gemm(b, a, batch_invariant=True, **kwargs)


@pytest.fixture(scope="module")
def flashinfer_gemm():
    gemm = pytest.importorskip("flashinfer.gemm")
    yield gemm
    # Release FlashInfer's compiled graphs before cuDNN shuts down.
    clear_cache = getattr(getattr(gemm, "gemm_base", None), "clear_cudnn_graph_cache", None)
    if clear_cache is not None:
        clear_cache()


@pytest.mark.parametrize(
    "act_fmt,weight_fmt,api",
    [
        ("bf16", "bf16", "mm_bf16"),
        ("mxfp8", "mxfp8", "mm_mxfp8"),
        ("mxfp8", "mxfp4", "mm_mxfp8_mxfp4"),
        ("mxfp4", "mxfp4", "mm_fp4"),
        ("nvfp4", "nvfp4", "mm_fp4"),
        ("groupwise", "groupwise", "gemm_fp8_nt_groupwise"),
    ],
)
def test_matches_flashinfer_batch_invariant(flashinfer_gemm, act_fmt, weight_fmt, api):
    """Compare one set of operand and scale bytes through both public forwards."""
    import inspect

    reference = getattr(flashinfer_gemm, api, None)
    if reference is None or "batch_invariant" not in inspect.signature(reference).parameters:
        pytest.skip(f"Requires FlashInfer {api} with batch-invariant support")

    x, w = operands(rows=256 if act_fmt == "mxfp4" else 65)
    opts = {"out_dtype": torch.bfloat16, "batch_invariant": True}
    if act_fmt == "bf16":
        bias = w[:, 0].contiguous()
        expected = reference(x, w.T, bias=bias, backend="auto", **opts)
        actual = general_gemm(w, x, bias=bias, **opts)[0]
    else:
        a = quantizer(act_fmt, swizzled=act_fmt != "groupwise")(x)
        b = quantizer(weight_fmt, weight=True, swizzled=weight_fmt != "groupwise")(w)
        av, bv = a._rowwise_data, b._rowwise_data
        sa, sb = a._rowwise_scale_inv, b._rowwise_scale_inv
        if act_fmt in ("mxfp8", "groupwise"):
            av = av.view(torch.float8_e4m3fn)
        if weight_fmt in ("mxfp8", "groupwise"):
            bv = bv.view(torch.float8_e4m3fn)
        if act_fmt == "groupwise":
            # FlashInfer's NT operator takes row-major weights and K-major scale matrices.
            m, k = x.shape
            sa = sa[: k // 128, :m].T.contiguous()
            sb = sb[: (w.size(0) + 127) // 128, : k // 128].contiguous()
            expected = reference(av, bv, sa, sb, scale_major_mode="K", backend="auto", **opts)
        else:
            args = (av, bv.T, sa.view(torch.uint8), sb.view(torch.uint8))
            if api == "mm_fp4":
                nvfp4 = act_fmt == "nvfp4"
                opts_fp4 = {"block_size": 16 if nvfp4 else 32, "use_nvfp4": nvfp4}
                if nvfp4:
                    limit = (6 * (a._nvfp4_e4m3_max or 448)) * (6 * (b._nvfp4_e4m3_max or 448))
                    opts_fp4["alpha"] = (a._amax_rowwise * b._amax_rowwise) * (1.0 / limit)
                expected = reference(*args, backend="auto", **opts_fp4, **opts)
            elif api == "mm_mxfp8":
                expected = reference(*args, backend="auto", **opts)
            else:
                expected = reference(*args, **opts)
        actual = general_gemm(b, a, **opts)[0]
    assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))
