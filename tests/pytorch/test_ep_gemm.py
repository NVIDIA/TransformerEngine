# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""EP overlap tests: the signal-aware grouped GEMMs loaded through TVM-FFI, and the CPU checks of
the NCCL EP library discovery, the overlap toggle and the FusedMoE support rules."""

# pylint: disable=wrong-import-position

import os

import pytest
import torch

import transformer_engine
from transformer_engine.common.recipe import (
    DelayedScaling,
    Float8CurrentScaling,
    Format,
    MXFP8BlockScaling,
)

# The optional CuTeDSL dependencies are imported only when the overlap is requested, where a
# missing one fails the module.
OVERLAP = os.environ.get("NVTE_MOE_OVERLAP", "0") != "0"
if OVERLAP:
    import ctypes

    import tvm_ffi

    import transformer_engine.pytorch  # pylint: disable=unused-import
    from transformer_engine.common.CuTeDSL.ep_gemm import (
        combine_gemm,
        dispatch_gemm,
        wgrad_gemm,
    )

requires_kernels = pytest.mark.skipif(
    not OVERLAP
    or not torch.cuda.is_available()
    or torch.cuda.get_device_capability() not in ((10, 0), (10, 3), (10, 7)),
    reason="the kernels need NVTE_MOE_OVERLAP=1 and SM 10.0, 10.3 or 10.7",
)

TILE = dispatch_gemm.ROWS_PER_TILE if OVERLAP else 128
# Expert rows: an empty expert, and experts shorter than the others.
ROWS = [2 * TILE, TILE, 0, 3 * TILE]
ROWS_SHORT = [TILE, 0, 2 * TILE, TILE]
# SM 10.7 has no MXFP8 tail tiles.
MXFP8_TAILS = torch.cuda.is_available() and torch.cuda.get_device_capability() != (10, 7)


def _unit_e8m0(count, device):
    """``count`` unit E8M0 scales (127), which read the same in any scale layout."""
    return torch.full((count,), 127, dtype=torch.uint8, device=device).view(torch.float8_e8m0fnu)


def _run_gemm(rows_per_expert, rows_alignment, mxfp8, tail_clusters, device_layout):
    """Launch the forward GEMM with every row tile ready, and with ``tail_clusters`` a second
    launch behind it on the same workspace; return (a, b, alpha, prob, c, d, claims) with MXFP8
    operands at unit scales in float32, the MXFP8 ``d`` dequantized and the final claim counter.
    ``device_layout``: the row ends follow expert 0's offset, as the dispatch writes them."""
    device = torch.device("cuda")
    hidden, n, experts = 1024, 1024, len(rows_per_expert)
    rows = sum(rows_per_expert) + TILE  # spare tile: the capacity exceeds the rows in use
    scaling_mode = dispatch_gemm.MXFP8_1D_SCALING if mxfp8 else dispatch_gemm.DELAYED_TENSOR_SCALING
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
    ws_bytes = dispatch_gemm.workspace_layout(cfg)[0]
    workspace = torch.zeros(ws_bytes, dtype=torch.uint8, device=device)
    _, counter_offset, signal_offset, _ = dispatch_gemm.workspace_layout(cfg)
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
@pytest.mark.parametrize("tail_clusters", [0, 4])
@pytest.mark.parametrize("device_layout", [False, True])
@requires_kernels
def test_dispatch_gemm_matches_reference(mxfp8, tail_clusters, device_layout):
    """Grouped GEMM over padded slabs matches a float32 reference, also with a tail launch sharing
    the tiles and with the dispatch-written layout; rows past the last expert stay 0."""
    rows_per_expert = ROWS
    args = (rows_per_expert, TILE, mxfp8)
    a, b, alpha, prob, c, d, claims = _run_gemm(*args, tail_clusters, device_layout)
    if tail_clusters:
        # The tail's schedulers claimed from the counter they share with the base's.
        assert claims > _run_gemm(*args, 0, device_layout)[-1]
    used = sum(rows_per_expert)
    ref_c = torch.zeros(a.shape[0], b.shape[1], dtype=torch.float32, device=a.device)
    start = 0
    for e, count in enumerate(rows_per_expert):
        ref_c[start : start + count] = a[start : start + count] @ b[e].t() * alpha[e]
        start += count
    col = torch.arange(b.shape[1] // 2, device=a.device)
    gate = 64 * (col // 32) + col % 32
    ref_d = ref_c[:, gate + 32] * torch.nn.functional.silu(ref_c[:, gate]) * prob[:, None]
    # BF16 outputs round once; the MXFP8 d may round to either neighbor of its E4M3 value.
    for got, ref, tol in ((c, ref_c, 2.0**-8), (d, ref_d, 2.0**-3 if mxfp8 else 2.0**-8)):
        err = (got[:used].float() - ref[:used]).abs() / ref[:used].abs().clamp_min(1e-6)
        assert err.max() <= tol
        assert torch.count_nonzero(got[used:]) == 0


def _run_combine(rows_per_expert, rows_alignment, mxfp8, backward):
    """Launch the combine GEMM over padded slabs and return (a, b, alpha, prob, d, used) with
    MXFP8 operands at unit scales in float32. The forward weight is [E, n, k], backward [E, k, n];
    ``d`` [rows, n] is BF16 in both recipes. Rows past the last expert stay 0."""
    device = torch.device("cuda")
    k, n, experts = 1024, 1024, len(rows_per_expert)
    rows = sum(rows_per_expert) + TILE  # spare tile: the capacity exceeds the rows in use
    name = f"test_ep_combine_gemm_{rows}_{rows_alignment}_{int(mxfp8)}_{int(backward)}"
    assert combine_gemm.get_ep_combine_gemm_function(
        name, rows, k, n, experts, 8, 0, False, backward, mxfp8, rows_alignment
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
    ends = torch.tensor(rows_per_expert, device=device).cumsum(0).to(torch.int64)
    d = torch.zeros(rows, n, dtype=torch.bfloat16, device=device)
    ws_bytes = combine_gemm.get_ep_combine_gemm_workspace_layout(
        rows, k, n, experts, 8, 0, False, backward, mxfp8, rows_alignment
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
@requires_kernels
def test_combine_gemm_matches_reference(backward, mxfp8):
    """Grouped combine GEMM over padded slabs, per expert ``d = (a @ weight) * alpha * prob``,
    matches a float32 reference; rows past the last expert stay 0."""
    rows_per_expert = ROWS
    a, b, alpha, prob, d, used = _run_combine(rows_per_expert, TILE, mxfp8, backward)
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


def _run_wgrad(rows_per_expert, mxfp8, fp32_out, accumulate, n=512, kernel_class=None):
    """Launch the weight gradient over padded slabs and return (grad, x, init, weight_grad) with
    MXFP8 operands at unit scales in float32. ``weight_grad[e] = grad[e]^T @ x[e]``, written or
    added to ``init``. With ``kernel_class``, the configuration must build that kernel."""
    device = torch.device("cuda")
    m, experts = 256, len(rows_per_expert)
    rows = sum(rows_per_expert) + TILE  # spare tile: the capacity exceeds the rows in use
    routed = sum(rows_per_expert)
    args = (rows, m, n, experts, 8, fp32_out, accumulate, False, 0, mxfp8, TILE, routed)
    if kernel_class is not None:
        assert isinstance(wgrad_gemm.build_kernel(wgrad_gemm._config(*args)), kernel_class)
    name = f"test_ep_wgrad_{rows}_{n}_{int(mxfp8)}_{int(fp32_out)}_{int(accumulate)}"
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
    # Shared tile counter the launches claim from; the kernel does not reset it.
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
@requires_kernels
def test_wgrad_gemm_matches_reference(mxfp8, fp32_out, accumulate, rows_per_expert):
    """Grouped weight gradient matches a float32 reference; empty experts keep their input."""
    grad, x, base, weight_grad = _run_wgrad(rows_per_expert, mxfp8, fp32_out, accumulate)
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


@requires_kernels
def test_mxfp8_wgrad_rejects_dispatch_flags():
    """An MXFP8 weight gradient waits on the GEMM before it, not on the dispatch flags."""
    with pytest.raises(ValueError, match="takes no dispatch flags"):
        wgrad_gemm.WgradConfig(
            rows=2 * TILE,
            m=256,
            n=256,
            num_experts=2,
            num_clusters=1,
            scaling_mode=wgrad_gemm.MXFP8_1D_SCALING,
            signal_unit_tokens=TILE,
        )


# CPU-only checks, run without NVTE_MOE_OVERLAP.


def _hide_packaged_library(monkeypatch):
    def _missing_library(_):
        raise FileNotFoundError

    monkeypatch.setattr(
        transformer_engine.common,
        "_get_shared_object_file",
        _missing_library,
    )


def test_nccl_ep_library_found_from_home(monkeypatch, tmp_path):
    home = tmp_path / "nccl_ep"
    library_dir = home / "lib"
    library_dir.mkdir(parents=True)
    (library_dir / "libnccl_ep.so.0.1").touch()

    monkeypatch.setenv("NCCL_EP_HOME", str(home))
    _hide_packaged_library(monkeypatch)
    monkeypatch.setattr(transformer_engine, "find_library", lambda _: None)

    assert transformer_engine._nccl_ep_library_installed()


def test_nccl_ep_library_found_in_package(monkeypatch, tmp_path):
    library = tmp_path / "libnccl_ep.so"
    library.touch()

    monkeypatch.delenv("NCCL_EP_HOME", raising=False)
    monkeypatch.setattr(
        transformer_engine.common,
        "_get_shared_object_file",
        lambda _: library,
    )
    monkeypatch.setattr(transformer_engine, "find_library", lambda _: None)

    assert transformer_engine._nccl_ep_library_installed()


def test_nccl_ep_library_found_by_dynamic_loader(monkeypatch):
    monkeypatch.delenv("NCCL_EP_HOME", raising=False)
    _hide_packaged_library(monkeypatch)
    monkeypatch.setattr(transformer_engine, "find_library", lambda _: "libnccl_ep.so.0")

    assert transformer_engine._nccl_ep_library_installed()


def test_nccl_ep_library_not_found(monkeypatch):
    monkeypatch.delenv("NCCL_EP_HOME", raising=False)
    _hide_packaged_library(monkeypatch)
    monkeypatch.setattr(transformer_engine, "find_library", lambda _: None)

    assert not transformer_engine._nccl_ep_library_installed()


@pytest.mark.parametrize("value,expected", [(None, False), ("0", False), ("1", True)])
def test_moe_overlap_toggle(monkeypatch, value, expected):
    from transformer_engine.pytorch import ep

    monkeypatch.setattr(ep.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(ep, "get_device_compute_capability", lambda: (10, 0))
    monkeypatch.setattr(ep, "cutedsl_backend_built", lambda: True)
    monkeypatch.setenv("NVTE_ENABLE_CUTEDSL_BACKEND", "1")
    if value is None:
        monkeypatch.delenv("NVTE_MOE_OVERLAP", raising=False)
    else:
        monkeypatch.setenv("NVTE_MOE_OVERLAP", value)
    assert ep._moe_overlap_available() is expected


def _overlap_ep_config(**overrides):
    from transformer_engine.pytorch.ep import EpConfig

    fields = dict(
        top_k=2,
        hidden_dim=1024,
        num_local_experts=4,
        max_tokens_per_rank=256,
        recv_capacity_per_rank=1024,
        ep_group=None,
        alignment=256,
    )
    fields.update(overrides)
    return EpConfig(**fields)


@pytest.mark.parametrize(
    "config_overrides,reason_overrides,expected",
    [
        ({}, {}, None),
        ({"zero_copy": True}, {}, "zero-copy"),
        ({"recv_capacity_per_rank": 1152}, {}, "recv_capacity_per_rank must be a multiple of 256"),
        ({"alignment": 128}, {}, "alignment"),
        ({}, {"bias": True}, "biases are not supported"),
        ({}, {"single_grouped_weight": False}, "single_grouped_weight=True"),
        ({}, {"activation": "ScaledGeGLU"}, "SwiGLU"),
        ({}, {"glu_interleave_size": 16}, "glu_interleave_size 32"),
        ({}, {"glu_interleave_size": None}, "glu_interleave_size 32"),
        ({}, {"recipe": MXFP8BlockScaling()}, None),
        (
            {
                "dispatch_fwd_quant_recipe": MXFP8BlockScaling(),
                "combine_bwd_quant_recipe": MXFP8BlockScaling(),
            },
            {"recipe": MXFP8BlockScaling()},
            None,
        ),
        (
            {"dispatch_fwd_quant_recipe": Float8CurrentScaling()},
            {"recipe": MXFP8BlockScaling()},
            "dispatch_fwd_quant_recipe",
        ),
        (
            {"combine_bwd_quant_recipe": Float8CurrentScaling()},
            {"recipe": MXFP8BlockScaling()},
            "combine_bwd_quant_recipe",
        ),
        ({}, {"recipe": DelayedScaling()}, "other than MXFP8BlockScaling"),
        ({}, {"recipe": MXFP8BlockScaling(fp8_format=Format.HYBRID)}, "E4M3"),
        ({"hidden_dim": 768}, {"recipe": MXFP8BlockScaling()}, "multiple of 512"),
        (
            {"dispatch_fwd_quant_recipe": MXFP8BlockScaling()},
            {},
            "BF16 FusedMoE cannot use a quantized EP transport recipe",
        ),
    ],
)
def test_moe_overlap_unsupported_reason(monkeypatch, config_overrides, reason_overrides, expected):
    """A window FusedMoE cannot run names the unsupported setting; a supported one has no reason."""
    import torch
    from transformer_engine.pytorch.ops.fused import moe_overlap

    monkeypatch.setattr(moe_overlap.FusedMoE, "is_supported", classmethod(lambda cls: True))
    kwargs = dict(params_dtype=torch.bfloat16, glu_interleave_size=32, single_grouped_weight=True)
    kwargs.update(reason_overrides)
    reason = moe_overlap._moe_overlap_unsupported_reason(
        _overlap_ep_config(**config_overrides), 1024, **kwargs
    )
    if expected is None:
        assert reason is None
    else:
        assert reason is not None and expected in reason


@pytest.mark.parametrize(
    "config",
    [
        {"sm_config": ("EpSmConfig", {"dispatch_fwd_num_sms": -1})},
        {"sm_config": ("EpSmConfig", {"combine_bwd_num_sms": -4})},
        {"overlap_config": ("EpOverlapConfig", {"combine_chunk_hidden": -256})},
        {"overlap_config": ("EpOverlapConfig", {"combine_push_last_chunk_sms": -1})},
        {"overlap_config": ("EpOverlapConfig", {"combine_reduce_last_chunk_sms": -1})},
        {"overlap_config": ("EpOverlapConfig", {"dispatch_chunk_tokens": -256})},
    ],
)
def test_ep_bootstrap_rejects_negative_budgets(config):
    """Negative SM budgets and chunk sizes are rejected before the EP group is touched."""
    from transformer_engine.pytorch import ep

    kwargs = {name: getattr(ep, cls)(**fields) for name, (cls, fields) in config.items()}
    with pytest.raises(ValueError, match="negative"):
        ep.ep_bootstrap(
            None,
            num_experts=8,
            max_tokens_per_rank=64,
            hidden_dim=512,
            num_topk=2,
            **kwargs,
        )
