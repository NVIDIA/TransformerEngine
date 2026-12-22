# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Validate V900 dense RTC dispatch and gradients against FP32 references."""

import pytest
import torch

from transformer_engine.pytorch import DType, MXFP8Quantizer
from transformer_engine.pytorch.cpp_extensions import v900_gemm
from transformer_engine.pytorch.cpp_extensions.gemm import general_gemm
from transformer_engine.pytorch.utils import is_ppu_device


pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or not is_ppu_device()
    or torch.cuda.get_device_capability() != (9, 0),
    reason="requires V900",
)


@pytest.fixture(autouse=True)
def _enable_v900(monkeypatch):
    monkeypatch.delenv("NVTE_USE_CUTLASS_GROUPED_GEMM", raising=False)
    monkeypatch.delenv("NVTE_USE_CUTLASS_GROUPED_GEMM_RTC", raising=False)
    monkeypatch.setenv("NVTE_FORCE_RTC_NO_FALLBACK", "1")
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        torch.manual_seed(401)
        yield


def decode(q, col):
    data = q._columnwise_data if col else q._rowwise_data
    scale = q._columnwise_scale_inv if col else q._rowwise_scale_inv
    dtype = torch.float8_e5m2 if q._fp8_dtype == DType.kFloat8E5M2 else torch.float8_e4m3fn
    values = data.view(dtype).float()
    s = (2.0 ** (scale.float() - 127)).repeat_interleave(32, dim=int(not col))
    return values * s[: values.size(0), : values.size(1)]


def relative(name, got, ref):
    assert got.shape == ref.shape, (name, got.shape, ref.shape)
    err = (got.detach().float().cpu() - ref.float()).norm() / ref.float().norm()
    assert err < 2e-4, (name, err)


def random_bf16(*shape):
    return torch.randn(*shape, device="cuda", dtype=torch.bfloat16)


def decoded(x, col=False):
    q = MXFP8Quantizer(DType.kFloat8E4M3, rowwise=True, columnwise=True)
    q.optimize_for_gemm = False
    return decode(q(x.detach().contiguous()), col).cpu()


@pytest.mark.parametrize("mode", ["bf16", "mxfp8", "hybrid"])
def test_automatic_dense_rtc(mode, monkeypatch):
    # No settings required. Verify actual kernels rather than a Python call counter.
    monkeypatch.delenv("NVTE_FORCE_RTC_NO_FALLBACK")
    x, w, g = random_bf16(2, 64, 128), random_bf16(96, 128), random_bf16(2, 64, 96)
    if mode == "bf16":
        a, b, dy = w, x, g
        wr = wc = w.float().cpu()
        xr = xc = x.flatten(0, 1).float().cpu()
        gr = gc = g.flatten(0, 1).float().cpu()
    else:
        q = MXFP8Quantizer(DType.kFloat8E4M3, rowwise=True, columnwise=True)
        q.optimize_for_gemm = False
        a, b = q(w), q(x)
        if mode == "hybrid":
            q = MXFP8Quantizer(DType.kFloat8E5M2, rowwise=True, columnwise=True)
            q.optimize_for_gemm = False
        dy = q(g)
        wr, wc = (decode(a, col).cpu() for col in (False, True))
        xr, xc = (decode(b.view((128, 128)), col).cpu() for col in (False, True))
        gr, gc = (decode(dy.view((128, 96)), col).cpu() for col in (False, True))

    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
        y = general_gemm(a, b, layout="TN", out_dtype=torch.float32)[0]
        dx = general_gemm(a, dy, layout="NN", out_dtype=torch.float32, grad=True)[0]
        dw = general_gemm(b, dy, layout="NT", out_dtype=torch.float32, grad=True)[0]
        torch.cuda.synchronize()
    kernels = [
        e.name
        for e in prof.events()
        if e.device_type == torch.autograd.DeviceType.CUDA
        and e.name.startswith("nvte_grouped_gemm3_")
    ]
    assert len(kernels) == 3, kernels
    assert all(("bf16" if mode == "bf16" else "mxfp8") in k for k in kernels)
    relative("TN", y, (xr @ wr.T).view(2, 64, 96))
    relative("NN", dx, (gr @ wc).view(2, 64, 128))
    relative("NT", dw, gc.T @ xc)


@pytest.mark.parametrize(
    "layout,m,n,k,accumulate,mode",
    [
        # PyTorch layout, output dimensions, reduction length and expected RTC vector mode.
        ("NN", 4096, 5120, 512, False, 3),
        ("NN", 4096, 5120, 1280, False, 3),
        ("NN", 4096, 2304, 5120, False, 4),
        ("TN", 4096, 1024, 4096, False, 3),
        ("TN", 4096, 5120, 2304, False, 9),
        ("TN", 4096, 512, 5120, False, 4),
        ("TN", 4096, 1280, 5120, False, 4),
        ("NT", 1280, 5120, 4096, False, 4),
        ("NT", 512, 5120, 8192, False, 8),
        ("NT", 5120, 2304, 4096, False, 9),
        # Accumulation and an incomplete N tile must retain ordinary list dispatch.
        ("TN", 4096, 1024, 4096, True, None),
        ("TN", 4096, 960, 4096, False, None),
    ],
)
def test_dense_mxfp8_rtc_tiles(layout, m, n, k, accumulate, mode):
    """Check full BF16 outputs, including the last split tile and a cached relaunch."""
    q = MXFP8Quantizer(DType.kFloat8E4M3, rowwise=True, columnwise=True)
    q.optimize_for_gemm = False
    col_a, col_b = layout[0] == "N", layout[1] == "T"
    a = q(random_bf16(*((k, n) if col_a else (n, k))))
    b = q(random_bf16(*((k, m) if col_b else (m, k))))
    left, right = decode(b, col_b), decode(a, col_a)
    ref = (left.T if col_b else left) @ (right if col_a else right.T)
    if accumulate:
        ref.add_(0.25)

    def run():
        out = torch.full(
            (m, n), 0.25 if accumulate else float("nan"), device="cuda", dtype=torch.bfloat16
        )
        return general_gemm(
            a,
            b,
            layout=layout,
            out=out,
            out_dtype=out.dtype,
            grad=layout != "TN",
            accumulate=accumulate,
        )[0]

    first = run()
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
        second = run()
        torch.cuda.synchronize()
    kernels = [
        e.name
        for e in prof.events()
        if e.device_type == torch.autograd.DeviceType.CUDA
        and e.name.startswith("nvte_grouped_gemm3_mxfp8")
    ]
    assert len(kernels) == 1, kernels
    if mode is None:
        assert "_dmx_" not in kernels[0]
    else:
        assert f"_vec{mode}_dmx_" in kernels[0]
    assert first.data_ptr() != second.data_ptr()
    assert torch.equal(first, second)
    error = (second.float() - ref).norm() / ref.norm()
    assert error < 0.004, (layout, error)


@pytest.mark.parametrize(
    "flag", ["NVTE_USE_CUTLASS_GROUPED_GEMM", "NVTE_USE_CUTLASS_GROUPED_GEMM_RTC"]
)
def test_explicit_opt_out(monkeypatch, flag):
    monkeypatch.setenv(flag, "0")
    monkeypatch.setattr(v900_gemm, "dense_gemm", None)
    x, w = random_bf16(32, 64), random_bf16(128, 64)
    y = general_gemm(w, x)[0]
    torch.testing.assert_close(y, x @ w.T)


def test_dense_guards(monkeypatch):
    x, w = random_bf16(32, 64), random_bf16(128, 64)
    with pytest.raises(ValueError, match="contiguous output"):
        general_gemm(w, x, out=random_bf16(128, 32).T)
    with pytest.raises(ValueError, match="dtype"):
        general_gemm(w, x, out=random_bf16(32, 128), out_dtype=torch.float32)
    q = MXFP8Quantizer(DType.kFloat8E4M3, rowwise=True, columnwise=False)
    a, b = q(w), q(x)
    with pytest.raises(NotImplementedError, match="unfused"):
        general_gemm(a, b, bias=random_bf16(128))
    with pytest.raises(ValueError, match="Missing MXFP8"):
        general_gemm(a, q(random_bf16(32, 128)), layout="NN")
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    with pytest.raises(NotImplementedError, match="eager"):
        general_gemm(a, b)


def test_empty_reduction():
    x, w = random_bf16(2, 16, 0), random_bf16(32, 0)
    out = random_bf16(2, 16, 32)
    ref = out * -2
    y = general_gemm(w, x, out=out, beta=-2, accumulate=True)[0]
    assert y is out
    torch.testing.assert_close(y, ref)
    assert general_gemm(w, x)[0].count_nonzero() == 0


def test_dense_forward_dgrad_wgrad():
    for m, n, k in ((8192, 128, 256), (288, 96, 160), (128, 64, 128)):
        x, w, dy = [
            torch.randn(*s, device="cuda", dtype=torch.bfloat16) for s in ((m, k), (n, k), (m, n))
        ]
        q = MXFP8Quantizer(DType.kFloat8E4M3, rowwise=True, columnwise=True)
        refx, refw, refdy = map(q, (x, w, dy))
        refs = {
            "TN": decode(refx, False) @ decode(refw, False).T,
            "NN": decode(refdy, False) @ decode(refw, True),
            "NT": decode(refdy, True).T @ decode(refx, True),
        }
        for swizzle in (False, True):
            q.optimize_for_gemm = swizzle
            a, b, g = map(q, (x, w, dy))
            for layout, left, right in (("TN", b, a), ("NN", b, g), ("NT", a, g)):
                out = torch.full_like(refs[layout], 0.25)
                got = general_gemm(
                    left,
                    right,
                    layout=layout,
                    out_dtype=torch.float32,
                    out=out,
                    accumulate=True,
                    grad=layout != "TN",
                )[0]
                ref = refs[layout] + 0.25
                err = (got - ref).norm() / ref.norm()
                assert got.data_ptr() == out.data_ptr()
                assert err < 2e-4, (m, n, k, swizzle, layout, err)


@pytest.mark.parametrize("mxfp8", [False, True])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_batched_input_scaled_accumulation(mxfp8, dtype):
    x, w = random_bf16(2, 64, 128), random_bf16(96, 128)
    if mxfp8:
        q = MXFP8Quantizer(DType.kFloat8E4M3, rowwise=True, columnwise=True)
        a, b = q(w), q(x)
        ref = (decoded(x.flatten(0, 1)) @ decoded(w).T).view(2, 64, 96)
    else:
        a, b = w, x
        ref = x.float().cpu() @ w.float().cpu().T
    out = torch.full((2, 64, 96), 0.25, dtype=dtype, device="cuda")
    y = general_gemm(a, b, out=out, out_dtype=dtype, alpha=0.5, beta=-2, accumulate=True)[0]
    assert y.data_ptr() == out.data_ptr()
    relative("scaled", y, (ref * 0.5 - 0.5).to(dtype))


@pytest.mark.parametrize("mxfp8", [False, True])
@pytest.mark.parametrize("out_width", [64, 256])
def test_grouped_projection_gradients(mxfp8, out_width):
    def ref(t, col=False):
        return decoded(t, col) if mxfp8 else t.detach().float().cpu()

    # Verify grouping and flattened weight gradients with non-square matrices.
    x = random_bf16(64, 4, 4, 128).requires_grad_()
    w = random_bf16(4 * out_width, 128).requires_grad_()
    dy = random_bf16(64, 4, 4, out_width)
    y = v900_gemm.grouped_projection(x, w, mxfp8=mxfp8)
    dx, dw = torch.autograd.grad(y, (x, w), dy)
    ref_y, ref_dx, ref_dw = [], [], []
    for a, b, g in zip(
        x.flatten(0, 1).unbind(1), w.chunk(4), dy.flatten(0, 1).unbind(1), strict=True
    ):
        ref_y.append((ref(a) @ ref(b).T).bfloat16())
        ref_dx.append((ref(g) @ ref(b, True)).bfloat16())
        ref_dw.append((ref(g, True).T @ ref(a, True)).bfloat16())
    relative("proj.y", y, torch.stack(ref_y, 1).reshape(y.shape))
    relative("proj.dx", dx, torch.stack(ref_dx, 1).reshape(x.shape))
    relative("proj.dw", dw, torch.cat(ref_dw))


def test_indexer_tail_and_batch_isolation():
    # Odd query and key lengths force tail handling. Each batch owns a separate key set.
    query = random_bf16(65, 4, 8, 128)
    key = random_bf16(37, 4, 128)
    coeff = random_bf16(65, 4, 8).float()
    scores = v900_gemm.indexer_scores(query, key, coeff)
    refs = []
    for batch in range(4):
        q_ref = decoded(torch.nn.functional.pad(query[:, batch].reshape(-1, 128), (0, 0, 0, 24)))
        k_ref = decoded(torch.nn.functional.pad(key[:, batch], (0, 0, 0, 27)))
        dots = (q_ref[:520] @ k_ref[:37].T).reshape(65, 8, 37).relu()
        refs.append((dots * coeff[:, batch, :, None].cpu()).sum(dim=1))
    relative("indexer.scores", scores, torch.stack(refs))


@pytest.mark.parametrize("token_major", [False, True])
def test_v900_group_scale_and_transpose_bytes(token_major, monkeypatch):
    import transformer_engine_torch as tex

    x = random_bf16(256, 4, 512).transpose(0, 1)
    if not token_major:
        x = x.contiguous()
    row, col, sr, sc = tex._v900_mxfp8_quantize_transpose(x)
    # Use TE's separate grouped quantizer and explicit per-matrix transpose.
    q = MXFP8Quantizer(DType.kFloat8E4M3, rowwise=True, columnwise=True)
    q.optimize_for_gemm = True
    sizes = torch.full((4,), 256, device=x.device, dtype=torch.int64)
    monkeypatch.setenv("NVTE_V900_MX_GROUP_QUANTIZE", "0")
    ref = tex.group_quantize(x.reshape(-1, 512), q, 4, sizes)
    assert torch.equal(row, ref.rowwise_data)
    assert torch.equal(col, ref.columnwise_data.view_as(x).transpose(1, 2).reshape(-1))
    assert torch.equal(sr, ref.scale_inv)
    assert torch.equal(sc, ref.columnwise_scale_inv)


@pytest.mark.parametrize("width", [2048, 4096])
def test_v900_indexer_reduction(monkeypatch, width):
    """Keep the FP32 selection scores identical across the fused reduction."""
    query = random_bf16(32, 2, 32, 128)
    key = random_bf16(width, 2, 128)
    weights = torch.randn(32, 2, 32, device="cuda")
    monkeypatch.setenv("NVTE_V900_INDEXER", "0")
    expected = v900_gemm.indexer_scores(query, key, weights)
    monkeypatch.setenv("NVTE_V900_INDEXER", "1")
    assert torch.equal(v900_gemm.indexer_scores(query, key, weights), expected)


@pytest.mark.parametrize("width", [2048, 4096])
def test_v900_indexer_selection_ties(width):
    """Keep stable ties, padding holes and empty rows in the hard Top-K."""
    pytest.importorskip("deep_select")
    from transformer_engine.pytorch.cpp_extensions.v900_indexer import select

    scores = torch.randint(-4, 4, (64, width), device="cuda").float()
    scores[0] = -torch.inf
    scores[1:5, ::2] = -torch.inf
    scores[1:3, 300:] = -torch.inf
    scores[5:10] = 0
    ids = scores.argsort(dim=-1, descending=True, stable=True)[:, :512].sort(-1).values
    expected = ids.masked_fill(~scores.gather(1, ids).isfinite(), -1).int()
    assert torch.equal(select(scores, 512), expected)


def test_v900_main_grad_guards(monkeypatch):
    """Only use an eligible MCore FP32 buffer for direct accumulation."""
    w = torch.nn.Parameter(random_bf16(256, 128))
    monkeypatch.setenv("NVTE_V900_MAIN_GRAD", "1")
    w.main_grad = torch.zeros_like(w, dtype=torch.float32)
    assert not v900_gemm.has_main_grad(w)
    w.grad_added_to_main_grad = False
    assert v900_gemm.has_main_grad(w)
    w.zero_out_wgrad = True
    assert not v900_gemm.has_main_grad(w)
    w.zero_out_wgrad = False
    w.main_grad = torch.zeros_like(w)
    assert not v900_gemm.has_main_grad(w)
