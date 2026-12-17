# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""EP overlap tests of the signal-aware grouped GEMMs loaded through TVM-FFI."""

# pylint: disable=wrong-import-position

import os

import pytest
import torch

# The optional CuTeDSL dependencies are imported only when the overlapped ops can run, so this test
# collects (and skips) rather than erroring when they are unavailable.
OVERLAP = os.environ.get("NVTE_MOE_OVERLAP", "0") != "0"
_OVERLAP_AVAILABLE = False
if OVERLAP:
    import ctypes

    import tvm_ffi

    import transformer_engine.pytorch  # pylint: disable=unused-import
    from transformer_engine.pytorch.ep import _moe_overlap_available

    if _moe_overlap_available():
        try:
            from transformer_engine.common.CuTeDSL.ep_gemm import (
                combine_gemm,
                dispatch_gemm,
                wgrad_gemm,
            )
            from transformer_engine.common.CuTeDSL.utils import (
                DELAYED_TENSOR_SCALING,
                INT32,
                INT64,
                MXFP8_1D_SCALING,
            )

            _OVERLAP_AVAILABLE = True
        except ImportError:
            # The nvidia-cutlass-dsl backend is not installed.
            _OVERLAP_AVAILABLE = False

requires_kernels = pytest.mark.skipif(
    not _OVERLAP_AVAILABLE,
    reason=(
        "the overlapped MoE GEMMs need NVTE_MOE_OVERLAP=1, SM 10.0, 10.3 or 10.7, "
        "nvidia-cudnn-frontend 1.35.1 or newer and the nvidia-cutlass-dsl backend"
    ),
)

TILE = dispatch_gemm.ROWS_PER_TILE if _OVERLAP_AVAILABLE else 128
# Expert rows: an empty expert, and experts shorter than the others.
ROWS = [2 * TILE, TILE, 0, 3 * TILE]
ROWS_SHORT = [TILE, 0, 2 * TILE, TILE]
# SM 10.7 has no MXFP8 tail tiles.
MXFP8_TAILS = torch.cuda.is_available() and torch.cuda.get_device_capability() != (10, 7)


def _unit_e8m0(count, device):
    """``count`` unit E8M0 scales (127), which read the same in any scale layout."""
    return torch.full((count,), 127, dtype=torch.uint8, device=device).view(torch.float8_e8m0fnu)


def _nvte_dtype(dtype):
    """The NVTEDType value of a torch int32 or int64 dtype."""
    return INT64 if dtype == torch.int64 else INT32


def _row_ends(rows_per_expert, device, row_ends_dtype=torch.int64, with_start=False):
    """Per-expert row ends (cumulative expert token offsets in rows), int64 or int32. With
    ``with_start``, as the tail of an expert layout led by expert 0's offset: int64 ends start
    16-byte aligned, int32 ones right after the int32 start (4-byte aligned), as the GEMMs take
    them."""
    dtype = row_ends_dtype
    ends = torch.tensor(rows_per_expert, device=device).cumsum(0).to(dtype)
    if not with_start:
        return ends
    pad = 16 // ends.element_size() if dtype == torch.int64 else 1
    layout = torch.zeros(pad + len(rows_per_expert), dtype=dtype, device=device)
    layout[pad:] = ends
    return layout[pad:]


def _run_dispatch_gemm(
    rows_per_expert, rows_alignment, mxfp8, tail_clusters, device_layout, row_ends_dtype=torch.int64
):
    """Launch the forward GEMM with every row tile ready, and with ``tail_clusters`` a second
    launch behind it on the same workspace; return (a, b, alpha, prob, c, d, claims) with MXFP8
    operands at unit scales in float32, the MXFP8 ``d`` dequantized and the final claim counter.
    ``device_layout``: the row ends follow expert 0's offset, as the dispatch writes them.
    ``row_ends_dtype``: the row ends' dtype, torch.int64 or torch.int32."""
    device = torch.device("cuda")
    hidden, n, experts = 1024, 1024, len(rows_per_expert)
    rows = sum(rows_per_expert) + TILE  # spare tile: the capacity exceeds the rows in use
    scaling_mode = MXFP8_1D_SCALING if mxfp8 else DELAYED_TENSOR_SCALING
    cfg = dispatch_gemm.DispatchGemmConfig(
        rows,
        hidden,
        n,
        experts,
        num_clusters=8,
        scaling_mode=scaling_mode,
        token_alignment=rows_alignment,
        device_layout=device_layout,
        row_ends_dtype=_nvte_dtype(row_ends_dtype),
    )
    launches = []
    for num_clusters in (cfg.num_clusters, tail_clusters):
        if num_clusters == 0:
            continue
        name = (
            f"test_ep_gemm_{rows}_{rows_alignment}_{int(mxfp8)}_{num_clusters}_{int(device_layout)}"
            f"_{_nvte_dtype(row_ends_dtype)}"
        )
        assert dispatch_gemm.get_ep_dispatch_gemm_function(
            name,
            rows,
            hidden,
            n,
            experts,
            num_clusters,
            False,
            mxfp8,
            rows_alignment,
            device_layout,
            True,
            True,
            False,
            False,
            _nvte_dtype(row_ends_dtype),
        )
        launches.append(tvm_ffi.get_global_func(name))

    gen = torch.Generator(device=device).manual_seed(7)
    dtype = torch.float8_e4m3fn if mxfp8 else torch.bfloat16
    a = torch.rand(rows, hidden, device=device, generator=gen).to(dtype)
    b = (torch.rand(experts, n, hidden, device=device, generator=gen) * 2 * hidden**-0.5).to(dtype)
    # Powers of two: alpha and prob cost no tolerance.
    alpha = torch.pow(2.0, (torch.arange(experts, device=device) % 5 - 2).float())
    prob = torch.pow(2.0, (torch.arange(rows, device=device) % 3 - 1).float())
    # device_layout: offsets then the total; expert 0's offset is the entry before the ends.
    ends = _row_ends(rows_per_expert, device, row_ends_dtype, with_start=device_layout)
    d_cols = n // 2
    c = torch.zeros(rows, n, dtype=torch.bfloat16, device=device)
    d = torch.zeros(rows, d_cols, dtype=dtype, device=device)
    ws_bytes, counter_offset, signal_offset, _ = dispatch_gemm.workspace_layout(cfg)
    workspace = torch.zeros(ws_bytes, dtype=torch.uint8, device=device)
    words = workspace.view(torch.int32)
    # Slot s is ready once signal[s] == s.
    words[signal_offset // 4 :][: cfg.signal_capacity] = torch.arange(
        cfg.signal_capacity, dtype=torch.int32, device=device
    )
    counter = words[counter_offset // 4]
    stream = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
    if not mxfp8:
        for gemm in launches:
            gemm(a, b, c, d, ends, alpha, prob, workspace, stream)
        torch.cuda.synchronize()
        return a.float(), b.float(), alpha, prob, c, d.float(), counter.item()

    # The forward takes no prob.
    sfd = torch.zeros(rows * d_cols // 32, dtype=torch.uint8, device=device)
    norm_const = torch.ones(1, dtype=torch.float32, device=device)
    for gemm in launches:
        gemm(
            a, b, _unit_e8m0(experts * n * hidden // 32, device),
            _unit_e8m0(rows * hidden // 32, device), c, d,
            sfd.view(torch.float8_e8m0fnu), ends, alpha, norm_const, workspace, stream,
        )  # fmt: skip
    torch.cuda.synchronize()
    # GEMM-swizzled scales of [rows, d_cols]: 128 x 4 atoms, rows 32 apart interleaved.
    scale_cols = d_cols // 32
    scales = sfd.view(rows // 128, scale_cols // 4, 32, 4, 4).permute(0, 3, 2, 1, 4)
    scales = torch.pow(2.0, scales.reshape(rows, scale_cols).float() - 127)
    d_float = d.float() * scales.repeat_interleave(32, dim=1)
    return a.float(), b.float(), alpha, torch.ones_like(prob), c, d_float, counter.item()


@pytest.mark.parametrize("mxfp8", [False, True])
@pytest.mark.parametrize("device_layout", [False, True])
@pytest.mark.parametrize("row_ends_dtype", [torch.int64, torch.int32], ids=["int64", "int32"])
@requires_kernels
def test_dispatch_gemm_matches_reference(mxfp8, device_layout, row_ends_dtype):
    """Grouped GEMM over padded slabs matches a float32 reference, alone and with a tail launch
    sharing the tiles, also with the dispatch-written layout, with int64 or int32 row ends; rows
    past the last expert stay 0."""
    rows_per_expert = ROWS
    runs = [
        _run_dispatch_gemm(
            rows_per_expert, TILE, mxfp8, tail_clusters, device_layout, row_ends_dtype
        )
        for tail_clusters in (0, 4)
    ]
    # The tail's schedulers claimed from the counter they share with the base's.
    assert runs[1][-1] > runs[0][-1]
    used = sum(rows_per_expert)
    # Both runs draw the same seeded inputs, so one reference serves both.
    a, b, alpha, prob = runs[0][:4]
    ref_c = torch.zeros(a.shape[0], b.shape[1], dtype=torch.float32, device=a.device)
    start = 0
    for e, count in enumerate(rows_per_expert):
        ref_c[start : start + count] = a[start : start + count] @ b[e].t() * alpha[e]
        start += count
    col = torch.arange(b.shape[1] // 2, device=a.device)
    gate = 64 * (col // 32) + col % 32
    ref_d = ref_c[:, gate + 32] * torch.nn.functional.silu(ref_c[:, gate]) * prob[:, None]
    for run in runs:
        c, d = run[4:6]
        # BF16 outputs round once; the MXFP8 d may round to either neighbor of its E4M3 value.
        for got, ref, tol in ((c, ref_c, 2.0**-8), (d, ref_d, 2.0**-3 if mxfp8 else 2.0**-8)):
            err = (got[:used].float() - ref[:used]).abs() / ref[:used].abs().clamp_min(1e-6)
            assert err.max() <= tol
            assert torch.count_nonzero(got[used:]) == 0


def _run_combine(rows_per_expert, mxfp8, backward, row_ends_dtype=torch.int64):
    """Launch the combine GEMM over padded slabs and return (a, b, alpha, prob, d, used) with
    MXFP8 operands at unit scales in float32. The forward weight is [E, n, k], backward [E, k, n];
    ``d`` [rows, n] is BF16 in both recipes. Rows past the last expert stay 0."""
    device = torch.device("cuda")
    k, n, experts = 1024, 1024, len(rows_per_expert)
    rows = sum(rows_per_expert) + TILE  # spare tile: the capacity exceeds the rows in use
    name = f"test_ep_combine_gemm_{rows}_{int(mxfp8)}_{int(backward)}_{_nvte_dtype(row_ends_dtype)}"
    assert combine_gemm.get_ep_combine_gemm_function(
        name, rows, k, n, experts, 8, 0, False, backward, mxfp8, 0, _nvte_dtype(row_ends_dtype)
    )
    gemm = tvm_ffi.get_global_func(name)

    gen = torch.Generator(device=device).manual_seed(7)
    dtype = torch.float8_e4m3fn if mxfp8 else torch.bfloat16
    w_shape = (experts, k, n) if backward else (experts, n, k)
    a = torch.rand(rows, k, device=device, generator=gen).to(dtype)
    b = (torch.rand(w_shape, device=device, generator=gen) * 2 * k**-0.5).to(dtype)
    # Powers of two: alpha and prob cost no tolerance.
    alpha = torch.pow(2.0, (torch.arange(experts, device=device) % 5 - 2).float())
    prob = torch.pow(2.0, (torch.arange(rows, device=device) % 3 - 1).float())
    ends = _row_ends(rows_per_expert, device, row_ends_dtype, with_start=True)
    d = torch.zeros(rows, n, dtype=torch.bfloat16, device=device)
    ws_bytes = combine_gemm.get_ep_combine_gemm_workspace_layout(
        rows, k, n, experts, 8, 0, False, backward, mxfp8
    )[0]
    workspace = torch.zeros(ws_bytes, dtype=torch.uint8, device=device)
    stream = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
    if mxfp8:
        gemm(
            a, b, _unit_e8m0(experts * n * k // 32, device),
            _unit_e8m0(rows * k // 32, device), d, ends, alpha, prob, workspace, stream,
        )  # fmt: skip
    else:
        gemm(a, b, d, ends, alpha, prob, workspace, stream)
    torch.cuda.synchronize()
    return a.float(), b.float(), alpha, prob, d, sum(rows_per_expert)


@pytest.mark.parametrize("backward", [False, True])
@pytest.mark.parametrize("mxfp8", [False, True])
@pytest.mark.parametrize("row_ends_dtype", [torch.int64, torch.int32], ids=["int64", "int32"])
@requires_kernels
def test_combine_gemm_matches_reference(backward, mxfp8, row_ends_dtype):
    """Grouped combine GEMM over padded slabs, per expert ``d = (a @ weight) * alpha * prob``,
    matches a float32 reference with int64 or int32 row ends; rows past the last expert stay 0."""
    rows_per_expert = ROWS
    a, b, alpha, prob, d, used = _run_combine(rows_per_expert, mxfp8, backward, row_ends_dtype)
    ref = torch.zeros(a.shape[0], b.shape[2] if backward else b.shape[1], device=a.device)
    start = 0
    for e, count in enumerate(rows_per_expert):
        sl = slice(start, start + count)
        weight = b[e] if backward else b[e].t()
        ref[sl] = a[sl] @ weight * alpha[e] * prob[sl, None]
        start += count
    # BF16 output rounds once, whether the operands are BF16 or MXFP8.
    err = (d[:used].float() - ref[:used]).abs() / ref[:used].abs().clamp_min(1e-6)
    assert err.max() <= 2.0**-8
    assert torch.count_nonzero(d[used:]) == 0


def _run_wgrad(
    rows_per_expert,
    mxfp8,
    fp32_out,
    accumulate,
    n=512,
    kernel_class=None,
    dependents_at_entry=False,
    row_ends_dtype=torch.int64,
):
    """Run one weight-gradient kernel and return its operands, initial gradient and result."""
    device = torch.device("cuda")
    m, experts = 256, len(rows_per_expert)
    rows = sum(rows_per_expert) + TILE  # spare tile: the capacity exceeds the rows in use
    routed = sum(rows_per_expert)
    args = (rows, m, n, experts, 8, fp32_out, accumulate, dependents_at_entry, mxfp8, TILE, routed)
    args += (_nvte_dtype(row_ends_dtype),)
    if kernel_class is not None:
        assert isinstance(wgrad_gemm.build_kernel(wgrad_gemm.WgradConfig(*args)), kernel_class)
    name = (
        f"test_ep_wgrad_{rows}_{n}_{int(mxfp8)}_{int(fp32_out)}_{int(accumulate)}"
        f"_{int(dependents_at_entry)}_{_nvte_dtype(row_ends_dtype)}"
    )
    assert wgrad_gemm.get_ep_wgrad_function(name, *args)
    launch = tvm_ffi.get_global_func(name)

    gen = torch.Generator(device=device).manual_seed(7)
    dtype = torch.float8_e4m3fn if mxfp8 else torch.bfloat16
    # Powers of two keep every product and sum exact in float32; signs on grad add cancellation.
    signs = 1 - 2 * torch.randint(0, 2, (rows, m), device=device, generator=gen)
    grad = (
        signs
        * torch.pow(2.0, -torch.randint(0, 2, (rows, m), device=device, generator=gen).float())
    ).to(dtype)
    x = torch.pow(2.0, -torch.randint(0, 2, (rows, n), device=device, generator=gen).float()).to(
        dtype
    )
    out_dtype = torch.float32 if fp32_out else torch.bfloat16
    init = torch.pow(2.0, (torch.arange(experts * m * n, device=device) % 3 - 1).float()).reshape(
        experts, m, n
    )
    weight_grad = (init if accumulate else torch.zeros_like(init)).to(out_dtype, copy=True)
    ends = _row_ends(rows_per_expert, device, row_ends_dtype, with_start=True)
    ws_bytes = wgrad_gemm.get_ep_wgrad_workspace_layout(*args)[0]
    workspace = torch.zeros(ws_bytes, dtype=torch.uint8, device=device)
    # Tile counter in the workspace; the kernel does not reset it.
    counter = torch.zeros(1, dtype=torch.int32, device=device)
    stream = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
    if mxfp8:
        launch(
            grad, x, _unit_e8m0(rows * m // 32, device), _unit_e8m0(rows * n // 32, device),
            weight_grad, ends, workspace, counter, stream,
        )  # fmt: skip
    else:
        launch(grad, x, weight_grad, ends, workspace, counter, stream)
    torch.cuda.synchronize()
    base = init if accumulate else torch.zeros_like(init)
    return grad.float(), x.float(), base, weight_grad.float()


@pytest.mark.parametrize(
    "mxfp8,fp32_out,accumulate,rows_per_expert",
    [
        (False, False, False, ROWS),  # BF16 written
        (False, True, False, ROWS),  # FP32 written
        (False, False, True, ROWS_SHORT),  # BF16 accumulated
        (True, False, False, ROWS),  # MXFP8 operands
        (True, True, False, ROWS),  # MXFP8, FP32 written
        (True, False, True, ROWS_SHORT),  # MXFP8, BF16 accumulated
        (True, True, True, ROWS_SHORT),  # MXFP8, FP32 accumulated
    ],
)
@pytest.mark.parametrize(
    "dependents_at_entry,row_ends_dtype",
    [(False, torch.int64), (True, torch.int64), (False, torch.int32)],
    ids=["int64", "int64-dependents_at_entry", "int32"],
)
@requires_kernels
def test_wgrad_gemm_matches_reference(
    mxfp8, fp32_out, accumulate, rows_per_expert, dependents_at_entry, row_ends_dtype
):
    """Grouped weight gradient matches a float32 reference with int64 or int32 row ends; empty
    experts keep their input."""
    grad, x, base, weight_grad = _run_wgrad(
        rows_per_expert,
        mxfp8,
        fp32_out,
        accumulate,
        dependents_at_entry=dependents_at_entry,
        row_ends_dtype=row_ends_dtype,
    )
    ref = base.clone()
    start = 0
    for e, count in enumerate(rows_per_expert):
        sl = slice(start, start + count)
        ref[e] += grad[sl].t() @ x[sl]
        start += count
    # A written FP32 gradient is exact; a BF16 one rounds once.
    tol = 2.0**-16 if fp32_out else 2.0**-8
    err = (weight_grad - ref).abs() / ref.abs().clamp_min(1e-6)
    assert err.max() <= tol


@requires_kernels
def test_wgrad_gemm_reuse_matches_reference():
    """An MXFP8 weight gradient written in BF16 over short experts, with three or more units of N
    tiles per M tile, keeps A across the N tiles of an expert (the A-reuse kernel) and matches a
    float32 reference."""
    rows_per_expert = ROWS
    reuse = wgrad_gemm._mxfp8_kernels()[2]
    grad, x, _, weight_grad = _run_wgrad(rows_per_expert, True, False, False, 3072, reuse)
    ref = torch.zeros_like(weight_grad)
    start = 0
    for e, count in enumerate(rows_per_expert):
        ref[e] = grad[start : start + count].t() @ x[start : start + count]
        start += count
    err = (weight_grad - ref).abs() / ref.abs().clamp_min(1e-6)
    assert err.max() <= 2.0**-8


@pytest.mark.parametrize("mxfp8", [False, True])
@pytest.mark.parametrize("fp32_out", [False, True])
@pytest.mark.parametrize("dependents_at_entry", [False, True])
@requires_kernels
def test_wgrad_pdl_options(mxfp8, fp32_out, dependents_at_entry):
    """A weight gradient is a plain launch that lets the kernel behind it start at entry only when
    asked."""
    cfg = wgrad_gemm.WgradConfig(
        2 * TILE, 256, 512, 2, 8, fp32_out, False, dependents_at_entry, mxfp8, TILE, 2 * TILE
    )
    kernel = wgrad_gemm.build_kernel(cfg)
    assert not kernel.use_pdl
    assert kernel.launch_pdl_dependents_at_entry == dependents_at_entry


@requires_kernels
def test_ep_gemm_config_field_order():
    """The get_ep_* entry points pass the C++ EpGemmConfig args() straight into each dataclass, so
    its positional fields (all but the trailing device capability) must stay in that order. Update
    the expected names here and the C++ args() together when a field changes."""
    import dataclasses

    # fmt: off
    expected = {
        dispatch_gemm.DispatchGemmConfig: [
            "rows", "k", "n", "num_experts", "num_clusters", "backward", "scaling_mode",
            "token_alignment", "device_layout", "d_col", "h", "deterministic", "glu_gate_then_up",
            "row_ends_dtype",
        ],
        combine_gemm.CombineGemmConfig: [
            "rows", "k", "n", "num_experts", "num_clusters", "n_chunk", "dependents_at_entry",
            "backward", "scaling_mode", "grid_clusters", "row_ends_dtype",
        ],
        wgrad_gemm.WgradConfig: [
            "rows", "m", "n", "num_experts", "num_clusters", "fp32_out", "accumulate",
            "dependents_at_entry", "scaling_mode", "token_alignment", "routed_tokens",
            "row_ends_dtype",
        ],
    }
    # fmt: on
    for cls, names in expected.items():
        positional = [f.name for f in dataclasses.fields(cls) if f.name != "capability"]
        assert positional == names, cls.__name__


@pytest.mark.parametrize("supported", [False, True])
def test_ep_gemm_requires_cudnn_frontend(monkeypatch, supported):
    common = pytest.importorskip("transformer_engine.common.CuTeDSL.ep_gemm._common")
    monkeypatch.setattr(common, "_cudnn_frontend_at_least", lambda minimum: supported)
    if supported:
        common.require_cudnn_frontend()
    else:
        with pytest.raises(ImportError, match="nvidia-cudnn-frontend"):
            common.require_cudnn_frontend()
