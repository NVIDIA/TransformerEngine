# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Test batch-invariant forwards with native TE block-scaled operands."""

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
def test_block_scaled_batch_invariance(act_fmt, weight_fmt, dtype, monkeypatch):
    from transformer_engine.pytorch.cpp_extensions import (
        _batch_invariant_block_scaled as backend,
    )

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
    with monkeypatch.context() as patch:
        patch.setattr(backend, "_bucket_rows", lambda n: n)
        exact_m = run(b, small, dtype)
    assert torch.equal(y.view(torch.int16), exact_m.view(torch.int16))


@pytest.mark.parametrize("fmt", ["mxfp8", "mxfp4", "nvfp4"])
def test_swizzled_scales_and_plan_reuse(fmt):
    from transformer_engine.pytorch.cpp_extensions import (
        _batch_invariant_block_scaled as backend,
    )

    x, weight = operands()
    a = quantizer(fmt, swizzled=True)
    b = quantizer(fmt, weight=True, swizzled=True)(weight)
    short, long = (288, 320) if fmt == "mxfp4" else (65, 66)
    plain = run(quantizer(fmt, weight=True)(weight), quantizer(fmt)(x[:long]), torch.bfloat16)
    backend._block_scaled_plan.cache_clear()
    y_short = run(b, a(x[:short]), torch.bfloat16)
    a_long = a(x[:long])
    assert a_long._with_gemm_swizzled_scales and b._with_gemm_swizzled_scales
    y_long = run(b, a_long, torch.bfloat16)
    assert backend._block_scaled_plan.cache_info().misses == 1
    assert torch.equal(y_short.view(torch.int16), plain[:short].view(torch.int16))
    assert torch.equal(y_long.view(torch.int16), plain.view(torch.int16))
    a.update_quantized(2 * x[:long], a_long)
    changed = run(b, a_long, torch.bfloat16)
    assert backend._block_scaled_plan.cache_info().misses == 1
    assert torch.equal(changed.view(torch.int16), (2 * plain).view(torch.int16))


def test_bucket_adds_scale_tiles(monkeypatch):
    from transformer_engine.pytorch.cpp_extensions import _batch_invariant_block_scaled as backend

    # MXFP8 pads the native scales to 1152 rows. The GEMM bucket needs 1280.
    x, w = operands(rows=1025)
    a, b = quantizer("mxfp8")(x), quantizer("mxfp8")(w)
    y = run(b, a, torch.bfloat16)
    monkeypatch.setattr(backend, "_bucket_rows", lambda n: n)
    exact = run(b, a, torch.bfloat16)
    assert torch.equal(y.view(torch.int16), exact.view(torch.int16))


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
