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
                shared_gemm,
            )
            from transformer_engine.common.CuTeDSL.utils import (
                DELAYED_TENSOR_SCALING,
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


def _run_dispatch_gemm(rows_per_expert, rows_alignment, mxfp8, tail_clusters, device_layout):
    """Launch the forward GEMM with every row tile ready, and with ``tail_clusters`` a second
    launch behind it on the same workspace; return (a, b, alpha, prob, c, d, claims) with MXFP8
    operands at unit scales in float32, the MXFP8 ``d`` dequantized and the final claim counter.
    ``device_layout``: the row ends follow expert 0's offset, as the dispatch writes them."""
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
    )
    launches = []
    for num_clusters in (cfg.num_clusters, tail_clusters):
        if num_clusters == 0:
            continue
        name = (
            f"test_ep_gemm_{rows}_{rows_alignment}_{int(mxfp8)}_{num_clusters}_{int(device_layout)}"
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
        )
        launches.append(tvm_ffi.get_global_func(name))

    gen = torch.Generator(device=device).manual_seed(7)
    dtype = torch.float8_e4m3fn if mxfp8 else torch.bfloat16
    a = torch.rand(rows, hidden, device=device, generator=gen).to(dtype)
    b = (torch.rand(experts, n, hidden, device=device, generator=gen) * 2 * hidden**-0.5).to(dtype)
    # Powers of two: alpha and prob cost no tolerance.
    alpha = torch.pow(2.0, (torch.arange(experts, device=device) % 5 - 2).float())
    prob = torch.pow(2.0, (torch.arange(rows, device=device) % 3 - 1).float())
    ends = torch.tensor(rows_per_expert, device=device).cumsum(0).to(torch.int64)
    if device_layout:
        # Offsets then the total: expert 0's offset is the entry before the 16-byte aligned ends.
        pad = 16 // ends.element_size()
        layout = torch.zeros(pad + experts, dtype=torch.int64, device=device)
        layout[pad:] = ends
        ends = layout[pad:]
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
@requires_kernels
def test_dispatch_gemm_matches_reference(mxfp8, device_layout):
    """Grouped GEMM over padded slabs matches a float32 reference, alone and with a tail launch
    sharing the tiles, also with the dispatch-written layout; rows past the last expert stay 0."""
    rows_per_expert = ROWS
    runs = [
        _run_dispatch_gemm(rows_per_expert, TILE, mxfp8, tail_clusters, device_layout)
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


def _run_combine(rows_per_expert, mxfp8, backward, *, caller_initialized=False, n_chunk=0):
    """Launch the combine GEMM over padded slabs and return (a, b, alpha, prob, d, used) with
    MXFP8 operands at unit scales in float32. The forward weight is [E, n, k], backward [E, k, n];
    ``d`` [rows, n] is BF16 in both recipes. Rows past the last expert stay 0."""
    device = torch.device("cuda")
    k, n, experts = 1024, 1024, len(rows_per_expert)
    rows = sum(rows_per_expert) + TILE  # spare tile: the capacity exceeds the rows in use
    name = (
        f"test_ep_combine_gemm_{rows}_{int(mxfp8)}_{int(backward)}_"
        f"{int(caller_initialized)}_{n_chunk}"
    )
    args = (
        rows,
        k,
        n,
        experts,
        8,
        n_chunk,
        n_chunk > 0,
        backward,
        mxfp8,
        0,
        caller_initialized,
        caller_initialized,
    )
    assert combine_gemm.get_ep_combine_gemm_function(name, *args)
    gemm = tvm_ffi.get_global_func(name)

    gen = torch.Generator(device=device).manual_seed(7)
    dtype = torch.float8_e4m3fn if mxfp8 else torch.bfloat16
    w_shape = (experts, k, n) if backward else (experts, n, k)
    a = torch.rand(rows, k, device=device, generator=gen).to(dtype)
    b = (torch.rand(w_shape, device=device, generator=gen) * 2 * k**-0.5).to(dtype)
    # Powers of two: alpha and prob cost no tolerance.
    alpha = torch.pow(2.0, (torch.arange(experts, device=device) % 5 - 2).float())
    prob = torch.pow(2.0, (torch.arange(rows, device=device) % 3 - 1).float())
    ends = torch.tensor(rows_per_expert, device=device).cumsum(0).to(torch.int64)
    d = torch.zeros(rows, n, dtype=torch.bfloat16, device=device)
    ws_bytes, signal_offset, capacity = combine_gemm.get_ep_combine_gemm_workspace_layout(*args)
    workspace = torch.zeros(ws_bytes, dtype=torch.uint8, device=device)
    stream = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
    # Reusing a caller-initialized workspace must reset the consumed counter and readiness
    # words before each chain. A stale counter would silently skip output tiles on replay.
    for _ in range(2 if caller_initialized else 1):
        d.zero_()
        workspace.zero_()
        if n_chunk:
            signals = workspace[signal_offset : signal_offset + capacity * 4].view(torch.int32)
            signals.fill_(-1)
        if mxfp8:
            gemm(
                a, b, _unit_e8m0(experts * n * k // 32, device),
                _unit_e8m0(rows * k // 32, device), d, ends, alpha, prob, workspace, stream,
            )  # fmt: skip
        else:
            gemm(a, b, d, ends, alpha, prob, workspace, stream)
        torch.cuda.synchronize()
        if n_chunk:
            torch.testing.assert_close(
                signals, torch.arange(capacity, device=device, dtype=torch.int32)
            )
    return a.float(), b.float(), alpha, prob, d, sum(rows_per_expert)


@pytest.mark.parametrize("backward", [False, True])
@pytest.mark.parametrize("mxfp8", [False, True])
@requires_kernels
def test_combine_gemm_matches_reference(backward, mxfp8):
    """Grouped combine GEMM over padded slabs, per expert ``d = (a @ weight) * alpha * prob``,
    matches a float32 reference; rows past the last expert stay 0."""
    rows_per_expert = ROWS
    a, b, alpha, prob, d, used = _run_combine(rows_per_expert, mxfp8, backward)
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
):
    """Run one weight-gradient kernel and return its operands, initial gradient and result."""
    device = torch.device("cuda")
    m, experts = 256, len(rows_per_expert)
    rows = sum(rows_per_expert) + TILE  # spare tile: the capacity exceeds the rows in use
    routed = sum(rows_per_expert)
    args = (rows, m, n, experts, 8, fp32_out, accumulate, dependents_at_entry, mxfp8, TILE, routed)
    if kernel_class is not None:
        assert isinstance(wgrad_gemm.build_kernel(wgrad_gemm.WgradConfig(*args)), kernel_class)
    name = (
        f"test_ep_wgrad_{rows}_{n}_{int(mxfp8)}_{int(fp32_out)}_{int(accumulate)}"
        f"_{int(dependents_at_entry)}"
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
    ends = torch.tensor(rows_per_expert, device=device).cumsum(0).to(torch.int64)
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
@pytest.mark.parametrize("dependents_at_entry", [False, True])
@requires_kernels
def test_wgrad_gemm_matches_reference(
    mxfp8, fp32_out, accumulate, rows_per_expert, dependents_at_entry
):
    """Grouped weight gradient matches a float32 reference; empty experts keep their input."""
    grad, x, base, weight_grad = _run_wgrad(
        rows_per_expert, mxfp8, fp32_out, accumulate, dependents_at_entry=dependents_at_entry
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
            "swiglu_limit", "activation", "probability_in_fc2",
        ],
        combine_gemm.CombineGemmConfig: [
            "rows", "k", "n", "num_experts", "num_clusters", "n_chunk", "dependents_at_entry",
            "backward", "scaling_mode", "grid_clusters",
            "use_pdl", "caller_initialized_scheduler",
        ],
        wgrad_gemm.WgradConfig: [
            "rows", "m", "n", "num_experts", "num_clusters", "fp32_out", "accumulate",
            "dependents_at_entry", "scaling_mode", "token_alignment", "routed_tokens",
        ],
    }
    # fmt: on
    for cls, names in expected.items():
        positional = [f.name for f in dataclasses.fields(cls) if f.name != "capability"]
        assert positional == names, cls.__name__


@pytest.mark.parametrize("backward,n_chunk", [(False, 256), (True, 0), (True, 256)])
@requires_kernels
def test_shared_compute_prefix_combine_workspace_and_replay(backward, n_chunk):
    """S1 and both S3 forms reuse existing workspace layouts and retain every output/readiness word."""
    import dataclasses

    cfg = combine_gemm.CombineGemmConfig(
        7 * TILE, 1024, 1024, 4, 8, n_chunk, n_chunk > 0, backward=backward
    )
    prefix = dataclasses.replace(cfg, use_pdl=True, caller_initialized_scheduler=True)
    assert combine_gemm.workspace_layout(prefix) == combine_gemm.workspace_layout(cfg)
    old = combine_gemm.build_kernel(cfg)
    new = combine_gemm.build_kernel(prefix)
    assert not old.use_pdl and not old.caller_initialized_scheduler
    assert new.use_pdl and new.caller_initialized_scheduler
    baseline = _run_combine(ROWS, False, backward, n_chunk=n_chunk)
    scheduled = _run_combine(ROWS, False, backward, caller_initialized=True, n_chunk=n_chunk)
    assert torch.equal(baseline[4].view(torch.uint8), scheduled[4].view(torch.uint8))
    used = scheduled[-1]
    assert torch.count_nonzero(scheduled[4][:used]) > 0
    assert torch.count_nonzero(scheduled[4][used:]) == 0


@requires_kernels
def test_shared_compute_prefix_combine_config_contract():
    with pytest.raises(ValueError, match="caller_initialized_scheduler"):
        combine_gemm.CombineGemmConfig(256, 512, 512, 1, 1, 256, True, use_pdl=True)
    with pytest.raises(ValueError, match="BF16"):
        combine_gemm.CombineGemmConfig(
            256,
            512,
            512,
            1,
            1,
            256,
            True,
            scaling_mode=MXFP8_1D_SCALING,
            use_pdl=True,
            caller_initialized_scheduler=True,
        )


@pytest.mark.parametrize("supported", [False, True])
def test_ep_gemm_requires_cudnn_frontend(monkeypatch, supported):
    common = pytest.importorskip("transformer_engine.common.CuTeDSL.ep_gemm._common")
    monkeypatch.setattr(common, "_cudnn_frontend_at_least", lambda minimum: supported)
    if supported:
        common.require_cudnn_frontend()
    else:
        with pytest.raises(ImportError, match="nvidia-cudnn-frontend"):
            common.require_cudnn_frontend()


@pytest.mark.parametrize("gate_then_up", [False, True])
@requires_kernels
def test_bf16_clamped_swiglu_v41_forward(gate_then_up):
    """V4.1 widths: fused activation uses FP32 gate/up, including saturation."""
    hidden, ffn, experts, rows = 5120, 2304, 3, 3 * TILE
    cfg = dispatch_gemm.DispatchGemmConfig(
        rows,
        hidden,
        2 * ffn,
        experts,
        8,
        glu_gate_then_up=gate_then_up,
        swiglu_limit=10.0,
    )
    gen = torch.Generator(device="cuda").manual_seed(310)
    a = torch.randn(rows, hidden, generator=gen, device="cuda").bfloat16()
    b = (
        torch.randn(experts, 2 * ffn, hidden, generator=gen, device="cuda") * (7 / hidden**0.5)
    ).bfloat16()
    c = torch.zeros(rows, 2 * ffn, dtype=torch.bfloat16, device="cuda")
    d = torch.zeros(rows, ffn, dtype=torch.bfloat16, device="cuda")
    # The middle expert is empty, and the last capacity tile is outside all experts.
    ends = torch.tensor([TILE, TILE, 2 * TILE], dtype=torch.int64, device="cuda")
    alpha = torch.ones(experts, device="cuda")
    prob = torch.ones(rows, device="cuda")
    _launch_bf16_dispatch_test(cfg, a, b, c, d, ends, alpha, prob)
    used = 2 * TILE
    # BF16 operands are exactly representable in FP32. Use double for the independent dot.
    raw = torch.cat(
        [a[:TILE].double() @ b[0].double().T, a[TILE:used].double() @ b[2].double().T]
    ).float()
    torch.testing.assert_close(c[:used].float(), raw, rtol=2**-8, atol=2e-4)
    if gate_then_up:
        gate, up = raw.chunk(2, dim=1)
    else:
        paired = raw.reshape(used, ffn // 32, 2, 32)
        gate, up = paired[:, :, 0].flatten(1), paired[:, :, 1].flatten(1)
    assert (gate > 10).any() and (up < -10).any() and (up > 10).any()
    ref = torch.nn.functional.silu(gate.clamp(max=10)) * up.clamp(-10, 10)
    error = (d[:used].float() - ref).abs()
    assert torch.all(error <= ref.abs() * 2**-8 + 1e-3)
    assert torch.count_nonzero(c[used:]) == 0
    assert torch.count_nonzero(d[used:]) == 0


@pytest.mark.parametrize("gate_then_up", [False, True])
@requires_kernels
def test_bf16_clamped_swiglu_v41_backward(gate_then_up):
    """V4.1 dGLU retains FP32 dactivation and uses inclusive masks at both clamp boundaries."""
    hidden, ffn, experts, rows = 5120, 2304, 3, 3 * TILE
    cfg = dispatch_gemm.DispatchGemmConfig(
        rows,
        hidden,
        ffn,
        experts,
        8,
        backward=True,
        h=False,
        glu_gate_then_up=gate_then_up,
        swiglu_limit=10.0,
    )
    gen = torch.Generator(device="cuda").manual_seed(311)
    a = torch.randn(rows, hidden, generator=gen, device="cuda").bfloat16()
    b = (torch.randn(experts, hidden, ffn, generator=gen, device="cuda") / hidden**0.5).bfloat16()
    boundaries = torch.tensor(
        [-11, -10.0625, -10, -9.9375, -1, 0, 1, 9.9375, 10, 10.0625, 11],
        device="cuda",
        dtype=torch.bfloat16,
    )
    col = torch.arange(ffn, device="cuda")
    gate = boundaries[col % boundaries.numel()].expand(rows, -1)
    up = boundaries[(col // boundaries.numel()) % boundaries.numel()].expand(rows, -1)
    if gate_then_up:
        c = torch.cat((gate, up), dim=1).contiguous()
    else:
        c = torch.stack((gate.reshape(rows, -1, 32), up.reshape(rows, -1, 32)), dim=2)
        c = c.reshape(rows, 2 * ffn).contiguous()
    d = torch.zeros_like(c)
    dprob = torch.zeros(rows, device="cuda")
    ends = torch.tensor([TILE, TILE, 2 * TILE], dtype=torch.int64, device="cuda")
    alpha = torch.ones(experts, device="cuda")
    prob = torch.ones(rows, device="cuda")
    _launch_bf16_dispatch_test(cfg, a, b, c, d, ends, alpha, prob, dprob)
    used = 2 * TILE
    previous_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        da = torch.cat((a[:TILE].float() @ b[0].float(), a[TILE:used].float() @ b[2].float()))
    finally:
        torch.backends.cuda.matmul.allow_tf32 = previous_tf32
    raw_g, raw_u = gate[:used].float(), up[:used].float()
    g, u = raw_g.clamp(max=10), raw_u.clamp(-10, 10)
    sigmoid = torch.sigmoid(g)
    silu = g * sigmoid
    dg = da * u * sigmoid * (1 + g * (1 - sigmoid)) * (raw_g <= 10)
    du = da * silu * ((raw_u >= -10) & (raw_u <= 10))
    if gate_then_up:
        ref_d = torch.cat((dg, du), dim=1)
    else:
        ref_d = torch.stack((dg.reshape(used, -1, 32), du.reshape(used, -1, 32)), dim=2)
        ref_d = ref_d.reshape(used, 2 * ffn)
    error = (d[:used].float() - ref_d).abs()
    assert torch.all(error <= ref_d.abs() * 2**-8 + 2e-4)
    ref_dp = (da * silu * u).sum(dim=1)
    torch.testing.assert_close(dprob[:used], ref_dp, rtol=2e-4, atol=0.05)
    assert torch.count_nonzero(d[used:]) == 0
    assert torch.count_nonzero(dprob[used:]) == 0


@requires_kernels
def test_situ_bf16_dprob_and_weighted_activation():
    """A zero probability erases h and dGateUp but leaves dP intact."""
    rows, n = TILE, 512
    cfg = dispatch_gemm.DispatchGemmConfig(
        rows, n, n, 1, 8, backward=True, h=True, activation=1, glu_gate_then_up=True
    )
    gen = torch.Generator(device="cuda").manual_seed(417)
    c = torch.randn(rows, 2 * n, generator=gen, device="cuda", dtype=torch.bfloat16)
    a = torch.randn(rows, n, generator=gen, device="cuda", dtype=torch.bfloat16)
    b = torch.eye(n, device="cuda", dtype=torch.bfloat16)[None]
    prob = torch.tensor([0.0, 0.375, 0.75, 1.0], device="cuda").repeat(rows // 4)
    dp = torch.zeros_like(prob)
    d, h = torch.empty_like(c), torch.empty_like(a)
    a[1].zero_()
    _launch_bf16_dispatch_test(
        cfg,
        a,
        b,
        c,
        d,
        torch.tensor([rows], device="cuda", dtype=torch.int64),
        torch.ones(1, device="cuda"),
        prob,
        dp,
        h,
    )
    raw = c.double().requires_grad_()
    gate, up = raw.chunk(2, dim=1)
    act = 4 * torch.tanh(gate / 4) * torch.sigmoid(gate) * 25 * torch.tanh(up / 25)
    ref = prob[:, None] * act
    (grad,) = torch.autograd.grad(ref, raw, a.double())
    torch.testing.assert_close(h.float(), ref.float(), rtol=2**-8, atol=1e-5)
    torch.testing.assert_close(d.float(), grad.float(), rtol=2**-8, atol=2e-5)
    # dP is a signed dot product. Account for FP32 fast tanh and the reduction
    # tree using the size of the summands, including rows with cancellation.
    terms = a.double() * act
    eps = torch.finfo(torch.float32).eps
    # tanh.approx contributes more error than the FP32 reduction itself.
    # On SM100 the observed error is below 21 eps times the L1 norm.
    bound = 32 * eps * terms.abs().sum(1)
    torch.testing.assert_close(
        ((dp.double() - terms.sum(1)).abs() - bound).clamp_min(0),
        torch.zeros_like(bound),
        rtol=0,
        atol=0,
    )
    assert torch.count_nonzero(h[0]) == 0 and dp[0] != 0
    assert torch.count_nonzero(h[1]) > 0 and dp[1] == 0

    # Changing only P must leave dP intact on every row.
    replay = torch.zeros_like(dp)
    _launch_bf16_dispatch_test(
        cfg,
        a,
        b,
        c,
        d,
        torch.tensor([rows], device="cuda", dtype=torch.int64),
        torch.ones(1, device="cuda"),
        torch.zeros_like(prob),
        replay,
        h,
    )
    assert torch.equal(dp, replay)
    assert torch.count_nonzero(h) == 0 and torch.count_nonzero(d) == 0


def _launch_bf16_dispatch_test(cfg, a, b, c, d, ends, alpha, prob, dprob=None, h=None):
    """Run one fused dispatch-side GEMM with ready signals and unused capacity."""
    from dataclasses import fields

    args = tuple(getattr(cfg, field.name) for field in fields(cfg) if field.name != "capability")
    name = f"test_ep_glu_{cfg.activation}_{int(cfg.backward)}_{int(cfg.glu_gate_then_up)}"
    assert dispatch_gemm.get_ep_dispatch_gemm_function(name, *args)
    launch = tvm_ffi.get_global_func(name)
    ws_bytes, _, signal_offset, _ = dispatch_gemm.workspace_layout(cfg)
    workspace = torch.zeros(ws_bytes, dtype=torch.uint8, device="cuda")
    workspace.view(torch.int32)[signal_offset // 4 :][: cfg.signal_capacity] = torch.arange(
        cfg.signal_capacity, dtype=torch.int32, device="cuda"
    )
    stream = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
    if cfg.backward:
        launch(a, b, c, d, dprob, h, ends, alpha, prob, workspace, stream)
    else:
        launch(a, b, c, d, ends, alpha, prob, workspace, stream)
    torch.cuda.synchronize()


@requires_kernels
def test_shared_elected_exit_join_follows_stage_pdl():
    """Each stage/PDL configuration determines its independent shared-kernel specialization."""
    for use_pdl in (False, True):
        for stage, kind in ((0, "fc1"), (1, "gemm"), (2, "dglu"), (3, "gemm")):
            cfg = shared_gemm.SharedGemmConfig(stage, 257, 512, 256, 8, use_pdl, 10.0)
            kernel = shared_gemm._gemm_kernel(cfg, kind)
            assert kernel.pdl_elected_exit_join == use_pdl
            if stage == 2:
                assert not kernel.generate_dprob
            if stage >= 2:
                assert shared_gemm._wgrad_kernel(cfg).pdl_elected_exit_join == use_pdl


def _shared_stage_launch(stage, operands, rows, hidden, ffn, use_pdl, workspace_cache=None):
    """Initialize metadata outside the PDL chain, then run one local stage through its FFI."""
    args = (stage, rows, hidden, ffn, 8, use_pdl, 10.0, False)
    name = f"test_ep_shared_{stage}_{rows}_{hidden}_{ffn}_{int(use_pdl)}"
    assert shared_gemm.get_ep_shared_gemm_function(name, *args)
    size, counter, row_end, alpha = shared_gemm.get_ep_shared_gemm_workspace_layout(*args)
    # Guard the final ragged tile as well as checking the numerical outputs. Global
    # atomic add flushes this FP32 subnormal sentinel to zero even when adding zero.
    guard_words = 256 * -(-ffn // 256)
    key = (stage, rows, hidden, ffn)
    if workspace_cache is not None and key in workspace_cache:
        storage = workspace_cache[key]
        storage.zero_()
    else:
        storage = torch.zeros(size + 4 * guard_words, dtype=torch.uint8, device="cuda")
        if workspace_cache is not None:
            workspace_cache[key] = storage
    workspace = storage[:size]
    guard = storage[size:].view(torch.int32)
    guard.fill_(1)
    workspace[row_end : row_end + 8].view(torch.int64).fill_(rows)
    workspace[alpha : alpha + 4].view(torch.float32).fill_(1)
    workspace[counter : counter + 4].view(torch.int32).zero_()
    assert size == 128  # Metadata only, including the dGLU stage.
    stream = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
    tvm_ffi.get_global_func(name)(*operands, workspace, stream)
    # Stages have data dependencies; the EP API normally places routed work between them.
    torch.cuda.synchronize()
    assert torch.all(guard == 1), f"shared stage {stage} wrote outside its workspace"


def _shared_outputs(x, w1, w2, dy, use_pdl):
    rows, hidden = x.shape
    ffn = w2.shape[-1]
    gate_up = torch.empty(rows, 2 * ffn, dtype=torch.bfloat16, device=x.device)
    activation = torch.empty(rows, ffn, dtype=torch.bfloat16, device=x.device)
    y, dx_gate, dx_up = (torch.empty_like(x) for _ in range(3))
    dgate_up, dw1, dw2 = torch.empty_like(gate_up), torch.empty_like(w1), torch.empty_like(w2)
    stages = (
        (x, w1, gate_up, activation),
        (activation, w2, y),
        (dy, w2, gate_up, activation, dgate_up, dw2),
        (x, w1, dgate_up, dx_gate, dx_up, dw1),
    )
    for stage, operands in enumerate(stages):
        _shared_stage_launch(stage, operands, rows, hidden, ffn, use_pdl)
    return gate_up, activation, y, dgate_up, dx_gate, dx_up, dw1, dw2


@pytest.mark.parametrize(
    "rows,hidden,ffn", [(1, 512, 256), (257, 512, 256), (1024, 512, 256), (256, 5120, 2304)]
)
@requires_kernels
def test_shared_gemm_reference_and_pdl_replay(rows, hidden, ffn):
    """All local stages retain native shared BF16 boundaries and PDL changes no output bytes."""
    gen = torch.Generator(device="cuda").manual_seed(312)
    x = torch.randn(rows, hidden, device="cuda", generator=gen).bfloat16()
    w1 = (
        torch.randn(1, 2 * ffn, hidden, device="cuda", generator=gen) * (7 / hidden**0.5)
    ).bfloat16()

    # Products are multiples of 2**-15 and every partial sum fits in FP32 exactly. This isolates
    # the FP32 dactivation path from accumulation order near ties.
    def signed_powers(shape, low, high):
        signs = 2 * torch.randint(0, 2, shape, device="cuda", generator=gen) - 1
        exponents = torch.randint(low, high, shape, device="cuda", generator=gen)
        return (signs * torch.exp2(-exponents.float())).bfloat16()

    w2 = signed_powers((1, hidden, ffn), 7, 12)
    dy = signed_powers(x.shape, 0, 5)
    serial = _shared_outputs(x, w1, w2, dy, False)
    for _ in range(2):
        scheduled = _shared_outputs(x, w1, w2, dy, True)
        for actual, expected in zip(scheduled, serial):
            assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))

    gate_up, activation, y, dgate_up, dx_gate, dx_up, dw1, dw2 = serial
    previous_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        ref_gu = x.float() @ w1[0].float().T
        # Check each GEMM against its FP32 result before propagating local approximation error.
        torch.testing.assert_close(gate_up.float(), ref_gu, rtol=2**-8, atol=2e-4)
        raw_gate, raw_up = gate_up.float().chunk(2, dim=1)
        gate, up = raw_gate.clamp(max=10), raw_up.clamp(-10, 10)
        sigmoid = torch.sigmoid(gate)
        g_acc, u_acc = ref_gu.chunk(2, dim=1)
        ref_act = torch.nn.functional.silu(g_acc.clamp(max=10)) * u_acc.clamp(-10, 10)
        torch.testing.assert_close(activation.float(), ref_act, rtol=2**-8, atol=1e-3)
        torch.testing.assert_close(
            y.float(), activation.float() @ w2[0].float().T, rtol=2**-8, atol=2e-4
        )
        dact = dy.float() @ w2[0].float()
        dg = dact * up * sigmoid * (1 + gate * (1 - sigmoid)) * (raw_gate <= 10)
        du = dact * gate * sigmoid * ((raw_up >= -10) & (raw_up <= 10))
        ref_dgu = torch.cat((dg, du), dim=1)
        torch.testing.assert_close(dgate_up.float(), ref_dgu, rtol=2**-8, atol=2e-4)
        dg_actual, du_actual = dgate_up.float().chunk(2, dim=1)
        torch.testing.assert_close(
            dx_gate.float(), dg_actual @ w1[0, :ffn].float(), rtol=2**-8, atol=2e-3
        )
        torch.testing.assert_close(
            dx_up.float(), du_actual @ w1[0, ffn:].float(), rtol=2**-8, atol=2e-3
        )
        torch.testing.assert_close(
            dw1[0].float(), dgate_up.float().T @ x.float(), rtol=2**-8, atol=2e-3
        )
        torch.testing.assert_close(
            dw2[0].float(), dy.float().T @ activation.float(), rtol=2**-8, atol=2e-3
        )
    finally:
        torch.backends.cuda.matmul.allow_tf32 = previous_tf32


@requires_kernels
def test_ep_gemm_bf16_probability_controls_reject_mxfp8():
    with pytest.raises(ValueError, match="BF16"):
        dispatch_gemm.DispatchGemmConfig(
            256, 512, 512, 1, 1, scaling_mode=MXFP8_1D_SCALING, probability_in_fc2=True
        )
    # The C++ workspace query calls these registered Python functions, not embedded source.
    import dataclasses

    configs = [
        (
            dispatch_gemm.DispatchGemmConfig(256, 512, 512, 1, 1, scaling_mode=MXFP8_1D_SCALING),
            "probability_in_fc2",
            "get_ep_dispatch_gemm_workspace_layout",
        ),
    ]
    for cfg, field, name in configs:
        names = [f.name for f in dataclasses.fields(cfg) if f.name != "capability"]
        args = [getattr(cfg, key) for key in names]
        args[names.index(field)] = True
        with pytest.raises(Exception, match="BF16"):
            tvm_ffi.get_global_func(name)(*args)


@requires_kernels
def test_shared_elected_exit_join_reversed_backward_workspace_reuse():
    """Two saved forwards run backward in reverse order, reusing each stage's counter/scratch."""
    rows, hidden, ffn = 257, 512, 256
    gen = torch.Generator(device="cuda").manual_seed(421)
    w1 = (torch.randn(1, 2 * ffn, hidden, device="cuda", generator=gen) / hidden**0.5).bfloat16()
    w2 = (torch.randn(1, hidden, ffn, device="cuda", generator=gen) / ffn**0.5).bfloat16()
    inputs = [
        (
            torch.randn(rows, hidden, device="cuda", generator=gen).bfloat16(),
            torch.randn(rows, hidden, device="cuda", generator=gen).bfloat16(),
        )
        for _ in range(2)
    ]
    expected = [_shared_outputs(x, w1, w2, dy, False) for x, dy in inputs]
    workspace_cache = {}
    for flags in ((True, False), (False, True), (True, True)):
        # Saved forward tensors remain distinct while backward reuses caller-owned workspaces.
        saved = []
        for x, _ in inputs:
            gu = torch.empty(rows, 2 * ffn, dtype=torch.bfloat16, device="cuda")
            act = torch.empty(rows, ffn, dtype=torch.bfloat16, device="cuda")
            _shared_stage_launch(0, (x, w1, gu, act), rows, hidden, ffn, False, workspace_cache)
            saved.append((gu, act))
        for index in (1, 0, 1):
            x, dy = inputs[index]
            gu, act = saved[index]
            dgu, dw2 = torch.empty_like(gu), torch.empty_like(w2)
            dxg, dxu, dw1 = torch.empty_like(x), torch.empty_like(x), torch.empty_like(w1)
            _shared_stage_launch(
                2, (dy, w2, gu, act, dgu, dw2), rows, hidden, ffn, flags[0], workspace_cache
            )
            _shared_stage_launch(
                3, (x, w1, dgu, dxg, dxu, dw1), rows, hidden, ffn, flags[1], workspace_cache
            )
            for actual, want in zip((dgu, dxg, dxu, dw1, dw2), expected[index][3:]):
                assert torch.equal(actual.view(torch.uint8), want.view(torch.uint8))


@requires_kernels
def test_deferred_shared_fc1_scheduler():
    cfg = shared_gemm.SharedGemmConfig(0, 257, 512, 256, 8, True, 10.0, True)
    kernel = shared_gemm._gemm_kernel(cfg, "fc1")
    assert kernel.caller_initialized_scheduler
    for stage in (1, 2, 3):
        with pytest.raises(ValueError, match="atomic_counter_claim"):
            shared_gemm.SharedGemmConfig(stage, 257, 512, 256, 8, True, 10.0, True)


@requires_kernels
def test_shared_fc2_releases_reduce_after_waiting_for_fc1():
    cfg = shared_gemm.SharedGemmConfig(1, 257, 512, 256, 8, False, release_fc2_dependents=True)
    kernel = shared_gemm._gemm_kernel(cfg, "fc2")
    assert not kernel.use_pdl
    assert kernel.launch_pdl_dependents_at_entry
    for stage, use_pdl in ((0, False), (1, True), (2, False), (3, False)):
        with pytest.raises(ValueError, match="ordinary shared FC2"):
            shared_gemm.SharedGemmConfig(
                stage, 257, 512, 256, 8, use_pdl, release_fc2_dependents=True
            )


@pytest.mark.parametrize("situ", [False, True], ids=["clamped", "situ"])
@requires_kernels
def test_ep_mxfp8_routed(situ):
    """Check both probability placements, the saved BF16 state and columnwise dW2 input."""
    from dataclasses import fields

    if torch.cuda.get_device_capability() not in ((10, 0), (10, 3)):
        pytest.skip("The clamped and SiTU providers require SM100 or SM103")
    FP8, SF = torch.float8_e4m3fn, torch.float8_e8m0fnu
    T = dispatch_gemm.ROWS_PER_TILE
    M, N, E, R, LIVE = 1024, 512, 3, 3 * T, 2 * T

    def _pack(scale):
        """SM100 scale atom, 32 adjacent K elements per scale, 128 rows by four scale columns."""
        m, n = scale.shape
        return (
            scale.reshape(m // 128, 4, 32, n // 4, 4).permute(0, 3, 2, 1, 4).contiguous().flatten()
        )

    def _join(parts, stack=False):
        # Reinterpret the one-byte formats so this also works on Torch without E8M0 cat.
        dtype = parts[0].dtype
        join = torch.stack if stack else torch.cat
        if dtype in (FP8, SF):
            return join([p.view(torch.uint8) for p in parts]).view(dtype)
        return join(parts)

    def _q(x, *, column=False, compact=False):
        """Blockwise absmax, power-of-two round-up, nearest even E4M3 with independently laid out scales."""
        if x.ndim == 3:
            blocks = [_q(t, column=column, compact=compact) for t in x]
            return tuple(_join([z[i] for z in blocks], stack=i != 1) for i in range(3))
        src = x.T if column else x
        grouped = src.float().reshape(src.shape[0], -1, 32)
        amax = grouped.abs().amax(-1)
        exponents = (amax / 448).log2().ceil().clamp(-127, 127)
        exponents.masked_fill_(amax == 0, 0)
        scale = torch.exp2(exponents)[:, :, None]
        bits = (exponents + 127).to(torch.uint8)
        q = (grouped / scale).to(FP8)
        deq = (q.float() * scale).view_as(src)
        q = q.view_as(src)
        if column:
            q, deq = q.T.contiguous(), deq.T.contiguous()
        return q, (bits.flatten() if compact else _pack(bits)).view(SF), deq

    def _qcols(t):
        pieces = [_q(b, column=True) for b in t.split(T)]
        return tuple(_join([z[i] for z in pieces]) for i in range(3))

    def _decode(q, sf, column=False):
        src = q.float().T if column else q.float()
        m, n = src.shape
        b = sf.view(torch.uint8).reshape(m // 128, n // 128, 32, 4, 4)
        b = b.permute(0, 3, 2, 1, 4).reshape(m, n // 32)
        value = src * torch.exp2(b.float() - 127).repeat_interleave(32, dim=1)
        return value.T if column else value

    def _uncol(q, sf):
        return torch.cat(
            [
                _decode(b, scales, True)
                for b, scales in zip(q.split(T), sf.split(T * q.shape[1] // 32), strict=True)
            ]
        )

    def _grouped(a, b):
        return torch.cat(
            [a[:T].double() @ b[0].double(), a[T:LIVE].double() @ b[2].double()]
        ).float()

    def _launch(cfg, *args):
        fields_ = [getattr(cfg, field.name) for field in fields(cfg) if field.name != "capability"]
        name = f"test_ep_mx_ref_{cfg.activation}_{cfg.backward}_{cfg.glu_gate_then_up}"
        assert dispatch_gemm.get_ep_dispatch_gemm_function(name, *fields_)
        size, _, offset, _ = dispatch_gemm.workspace_layout(cfg)
        workspace = torch.zeros(size, dtype=torch.uint8, device="cuda")
        workspace.view(torch.int32)[offset // 4 :][: cfg.signal_capacity] = torch.arange(
            cfg.signal_capacity, device="cuda", dtype=torch.int32
        )
        tvm_ffi.get_global_func(name)(
            *args, workspace, ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
        )
        torch.cuda.synchronize()

    def _act(c, situ):
        gate, up = c.chunk(2, 1)
        if situ:
            return (4 * torch.tanh(gate / 4) * torch.sigmoid(gate)) * (25 * torch.tanh(up / 25))
        return torch.nn.functional.silu(gate.clamp(max=10)) * up.clamp(-10, 10)

    stream = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
    gen = torch.Generator(device="cuda").manual_seed(184)

    def zeros(*dims, dtype=torch.float32):
        return torch.zeros(*dims, device="cuda", dtype=dtype)

    def values(levels, *dims):
        return torch.tensor(levels, device="cuda", dtype=torch.float32)[
            torch.randint(len(levels), dims, generator=gen, device="cuda")
        ]

    # Independent, varying compact dispatch scales and expert-local swizzled weight scales.
    x = values([-14, -10, -7, -2, -0.5, 0.25, 1, 2, 3, 4, 10, 12], R, M)
    x *= values([0.25, 0.5, 1, 2], R, 1)
    xq, xs, xr = _q(x, compact=True)
    assert xs.view(torch.uint8).unique().numel() >= 4
    identity = torch.eye(M, device="cuda")
    w1 = torch.stack([(identity + identity.roll(3, 1) / 64) * a for a in (1.0, 0.5, 2.0)])
    w1q, w1s, w1r = _q(w1)
    eye = torch.eye(N, device="cuda").repeat(2, 1)
    w2 = torch.stack(
        [
            (eye * 1.125 + eye.roll(1, 1) * 0.1875 - eye.roll(8, 1) * 0.75) * a
            for a in (1.0, 0.5, 2.0)
        ]
    )
    w2q, w2s, w2r = _q(w2)
    w2c, w2cs, w2cr = _q(w2, column=True)
    ends = torch.tensor([T, T, LIVE], device="cuda", dtype=torch.int64)
    alpha = torch.ones(E, device="cuda")
    norm = torch.ones(1, device="cuda")
    cfg = dict(
        num_clusters=8,
        scaling_mode=MXFP8_1D_SCALING,
        activation=int(situ),
        glu_gate_then_up=True,
        swiglu_limit=0.0 if situ else 10.0,
    )
    saved = zeros(R, 2 * N, dtype=torch.bfloat16)
    a = zeros(R, N, dtype=FP8)
    sa = zeros(R * N // 32, dtype=torch.uint8).view(SF)
    _launch(
        dispatch_gemm.DispatchGemmConfig(R, M, 2 * N, E, **cfg),
        xq,
        w1q,
        w1s,
        xs,
        saved,
        a,
        sa,
        ends,
        alpha,
        norm,
    )
    expected = _grouped(xr, w1r.mT)
    torch.testing.assert_close(saved[:LIVE], expected.bfloat16(), rtol=0, atol=0)
    assert saved[LIVE:].count_nonzero() == 0
    act = _act(expected, situ)
    aq, asf, ar = _q(act)
    actual = _decode(a, sa)[:LIVE]
    torch.testing.assert_close(
        sa[: asf.numel()].view(torch.uint8), asf.view(torch.uint8), rtol=0, atol=0
    )
    assert (aq.float() != a[:LIVE].float()).sum() < 1e-4 * ar.numel()
    assert (_q(_act(saved[:LIVE].float(), situ))[2] != ar).any()
    # Reuse real FC1 outputs as FC2 inputs. Weight once on the FP32 result before BF16 storage.
    p = torch.tensor([0.0, 0.375, 0.75, 1.0, 0.37, 0.71, 0.11, 0.91], device="cuda").repeat(R // 8)
    args = (R, N, M, E, 8, 0, False, False, MXFP8_1D_SCALING)
    name = f"test_ep_mx_fc2_{situ}"
    assert combine_gemm.get_ep_combine_gemm_function(name, *args)
    ws = zeros(combine_gemm.get_ep_combine_gemm_workspace_layout(*args)[0], dtype=torch.uint8)
    y = zeros(R, M, dtype=torch.bfloat16)
    tvm_ffi.get_global_func(name)(a, w2q, w2s, sa, y, ends, alpha, p, ws, stream)
    acc = _grouped(actual, w2r.mT)
    y_ref = (acc * p[:LIVE, None]).bfloat16()
    assert ((acc.bfloat16().float() * p[:LIVE, None]).bfloat16() != y_ref).any()
    torch.testing.assert_close(y[:LIVE], y_ref, rtol=0, atol=0)
    assert y[LIVE:].count_nonzero() == 0
    dy = values([-1, -0.75, -0.25, 0, 0.125, 0.25, 0.75, 1], R, M) * values([0.5, 1.0, 2.0], R, 1)
    dy[1].zero_()
    dyq, dys, dyr = _q(dy, compact=True)
    dyc, dycs, dycr = _qcols(dy)
    da = _grouped(dyr, w2cr)
    c = saved[:LIVE].float().requires_grad_()
    backward_act = _act(c, situ)
    terms = da.double() * backward_act.double()
    dot = terms.sum(1)
    # The SiTU epilogue uses approximate tanh. Use a cancellation-aware
    # envelope for these inputs, and independently check dP invariance below.
    eps = torch.finfo(torch.float32).eps
    bound = eps * (32 if situ else N.bit_length() + 4) * terms.abs().sum(1)
    d = zeros(R, 2 * N, dtype=FP8)
    dc = torch.zeros_like(d)
    sd = zeros(R * 2 * N // 32, dtype=torch.uint8).view(SF)
    sdc = torch.zeros_like(sd.view(torch.uint8)).view(SF)
    h = zeros(R, N, dtype=FP8)
    sh = zeros(R * N // 32, dtype=torch.uint8).view(SF)
    dprob = torch.zeros_like(p)
    for iteration, prob in enumerate((p, p.roll(3))):
        dprob.zero_()
        _launch(
            dispatch_gemm.DispatchGemmConfig(R, M, N, E, backward=True, h=True, d_col=True, **cfg),
            dyq,
            w2c,
            w2cs,
            dys,
            saved,
            d,
            dc,
            sd,
            sdc,
            h,
            sh,
            dprob,
            ends,
            alpha,
            prob,
            norm,
        )
        href = backward_act.detach() * prob[:LIVE, None]
        _, hs, hr = _qcols(href)
        observed = _uncol(h, sh)[:LIVE]
        (grad,) = torch.autograd.grad(backward_act, c, da * prob[:LIVE, None], retain_graph=True)
        dp_error = (dprob[:LIVE].double() - dot).abs()
        assert (dp_error <= bound).all()
        torch.testing.assert_close(
            sh[: hs.numel()].view(torch.uint8), hs.view(torch.uint8), rtol=0, atol=0
        )
        for got, want in (
            (observed, hr),
            (_decode(d, sd)[:LIVE], _q(grad)[2]),
            (_uncol(dc, sdc)[:LIVE], _qcols(grad)[2]),
        ):
            if situ:
                assert (got - want).norm() < 1e-3 * want.norm()
            else:
                torch.testing.assert_close(got, want, rtol=0, atol=0)
        if not iteration:
            first_dp = dprob[:LIVE].clone()
        else:
            assert (
                (dprob[:LIVE] - first_dp).abs()
                <= 2 * eps * (N.bit_length() + 4) * terms.abs().sum(1)
            ).all()
        assert h[LIVE:].float().count_nonzero() == 0 and dprob[LIVE:].count_nonzero() == 0
        assert observed[1].count_nonzero() > 0 and dprob[1] == 0
        if not iteration:
            assert observed[0].count_nonzero() == 0 and dprob[0] != 0
            first = observed.clone()
        else:
            assert (first != observed).any()
        # dW2 consumes this very h, including its per-expert column scales.
        wargs = (R, M, N, E, 8, True, False, False, MXFP8_1D_SCALING, T, LIVE)
        name = f"test_ep_mx_dw2_{situ}_{iteration}"
        assert wgrad_gemm.get_ep_wgrad_function(name, *wargs)
        wws = zeros(wgrad_gemm.get_ep_wgrad_workspace_layout(*wargs)[0], dtype=torch.uint8)
        counter = zeros(1, dtype=torch.int32)
        dw = zeros(E, M, N)
        tvm_ffi.get_global_func(name)(dyc, h, dycs, sh, dw, ends, wws, counter, stream)
        refs = torch.stack(
            [
                dycr[:T].double().T @ observed[:T].double(),
                torch.zeros_like(dw[1]).double(),
                dycr[T:LIVE].double().T @ observed[T:].double(),
            ]
        )
        scale = torch.stack(
            [
                dycr[:T].double().abs().T @ observed[:T].double().abs(),
                torch.zeros_like(dw[1]).double(),
                dycr[T:LIVE].double().abs().T @ observed[T:].double().abs(),
            ]
        )
        independent = torch.stack(
            [
                dycr[:T].double().T @ hr[:T].double(),
                torch.zeros_like(dw[1]).double(),
                dycr[T:LIVE].double().T @ hr[T:].double(),
            ]
        )
        assert (dw.double() - independent).norm() < 1e-3 * independent.norm()
        assert (
            (dw.double() - refs).abs() <= torch.finfo(torch.float32).eps * (T // 32) * scale
        ).all()
