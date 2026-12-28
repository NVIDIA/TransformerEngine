# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.
"""Tests for NVFP4 RHT quantization with a deferred global scale (NVTE_NVFP4_DEFERRED_SCALE).

With the deferred scale, the fused row-wise cast / column-wise RHT cast kernel computes the
amaxes itself and the global encode scale is rounded down to a power of two. The result must be
bitwise equal to the default quantization with each amax first rounded up to
``448 * 6 * 2^-k``, where ``2^k`` is the largest power of two with ``amax * 2^k <= 448 * 6``.
"""

import math
import os
import tempfile

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

import transformer_engine.pytorch as te
import transformer_engine_torch as tex
from transformer_engine.pytorch import NVFP4Quantizer

recipe_available, reason_for_no_recipe = te.is_nvfp4_available(return_reason=True)

_ENV = "NVTE_NVFP4_DEFERRED_SCALE"
_FP4_E4M3_MAX = 448.0 * 6.0


def _round_amax_to_pow2_scale(amax: torch.Tensor) -> torch.Tensor:
    """Round an amax up so that its NVFP4 global encode scale is a power of two."""
    a = float(amax.item())
    if not (a > 0.0) or not math.isfinite(a):
        return amax.clone()
    k = math.floor(math.log2(_FP4_E4M3_MAX / a))
    while math.ldexp(a, k) > _FP4_E4M3_MAX:
        k -= 1
    while math.ldexp(a, k + 1) <= _FP4_E4M3_MAX:
        k += 1
    k = max(min(k, 126), -126)
    return torch.full_like(amax, math.ldexp(_FP4_E4M3_MAX, -k))


def _make_quantizer(rowwise, columnwise, stochastic_rounding, optimize_for_gemm=False, group=None):
    quantizer = NVFP4Quantizer(
        rowwise=rowwise,
        columnwise=columnwise,
        with_amax_reduction=group is not None,
        amax_reduction_group=group,
        with_rht=True,
        with_post_rht_amax=True,
        with_random_sign_mask=True,
        stochastic_rounding=stochastic_rounding,
    )
    quantizer.optimize_for_gemm = optimize_for_gemm
    return quantizer


def _quantize(quantizer, x, deferred, seed, amaxes=None):
    """Quantize with the deferred scale on or off, or with given (rowwise, columnwise) amaxes."""
    old = os.environ.get(_ENV)
    os.environ[_ENV] = "1" if deferred else "0"
    try:
        # Same RNG state for stochastic rounding in every call
        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)
        if amaxes is None:
            return quantizer(x)
        return tex.nvfp4_quantize_with_amax(x, quantizer, amaxes[0], amaxes[1])
    finally:
        if old is None:
            del os.environ[_ENV]
        else:
            os.environ[_ENV] = old


def _assert_bitwise_equal(out, ref, rows, cols, rowwise, columnwise, full_scales):
    def check(a, b, name):
        assert a.dtype == b.dtype and a.shape == b.shape, name
        assert torch.equal(a.view(torch.uint8), b.view(torch.uint8)), f"{name} differs"

    if rowwise:
        check(out._rowwise_data, ref._rowwise_data, "rowwise data")
        check(out._amax_rowwise, ref._amax_rowwise, "rowwise amax")
        s, r = out._rowwise_scale_inv, ref._rowwise_scale_inv
        if not full_scales:
            # Padding of the scale tensor is not written by the kernels
            s, r = s[:rows, : cols // 16], r[:rows, : cols // 16]
        check(s, r, "rowwise scales")
    if columnwise:
        check(out._columnwise_data, ref._columnwise_data, "columnwise data")
        check(out._amax_columnwise, ref._amax_columnwise, "columnwise amax")
        s, r = out._columnwise_scale_inv, ref._columnwise_scale_inv
        if not full_scales:
            s, r = s[:cols, : rows // 16], r[:cols, : rows // 16]
        check(s, r, "columnwise scales")


def _make_input(rows, cols, scale, outlier, dtype=torch.bfloat16, seed=0):
    torch.manual_seed(seed)
    x = torch.randn((rows, cols), dtype=torch.float32, device="cuda") * scale
    if outlier:
        x[:, 7] *= 50
    return x.to(dtype)


def _check_against_pow2_reference(
    x, rowwise, columnwise, stochastic_rounding, optimize_for_gemm=False, full_scales=False
):
    rows, cols = x.shape
    quantizer = _make_quantizer(rowwise, columnwise, stochastic_rounding, optimize_for_gemm)
    seed = 1234

    # Exact amaxes from the default path, rounded up so the global scale is a power of two
    default = _quantize(quantizer, x, deferred=False, seed=seed)
    dummy = torch.zeros(1, dtype=torch.float32, device="cuda")
    amax_row = _round_amax_to_pow2_scale(default._amax_rowwise) if rowwise else dummy
    amax_col = _round_amax_to_pow2_scale(default._amax_columnwise) if columnwise else dummy
    ref = _quantize(quantizer, x, deferred=False, seed=seed, amaxes=(amax_row, amax_col))

    out = _quantize(quantizer, x, deferred=True, seed=seed)
    _assert_bitwise_equal(out, ref, rows, cols, rowwise, columnwise, full_scales)


@pytest.mark.skipif(not recipe_available, reason=reason_for_no_recipe)
@pytest.mark.parametrize(
    "rows, cols",
    [(128, 128), (256, 1024), (1024, 14336), (2048, 3072), (8192, 4096)],
)
@pytest.mark.parametrize("scale, outlier", [(1.0, False), (1e-3, True), (1e3, True)])
@pytest.mark.parametrize(
    "rowwise, columnwise", [(True, True), (True, False), (False, True)], ids=["rc", "r", "c"]
)
@pytest.mark.parametrize("stochastic_rounding", [False, True], ids=["rn", "sr"])
def test_deferred_scale_matches_pow2_amax(
    rows, cols, scale, outlier, rowwise, columnwise, stochastic_rounding
):
    x = _make_input(rows, cols, scale, outlier)
    _check_against_pow2_reference(x, rowwise, columnwise, stochastic_rounding)


@pytest.mark.skipif(not recipe_available, reason=reason_for_no_recipe)
@pytest.mark.parametrize("rows, cols", [(256, 1024), (2048, 3072)])
@pytest.mark.parametrize("stochastic_rounding", [False, True], ids=["rn", "sr"])
def test_deferred_scale_swizzled_scales(rows, cols, stochastic_rounding):
    """Scales emitted directly in the GEMM-swizzled layout (no padding for these shapes)."""
    x = _make_input(rows, cols, 1.0, True)
    _check_against_pow2_reference(
        x, True, True, stochastic_rounding, optimize_for_gemm=True, full_scales=True
    )


@pytest.mark.skipif(not recipe_available, reason=reason_for_no_recipe)
@pytest.mark.parametrize("value", [0.0, 2688.0, 1.0])
def test_deferred_scale_constant_input(value):
    """Zero input (amax 0) and amaxes that are already on the power-of-two grid."""
    x = torch.full((256, 1024), value, dtype=torch.bfloat16, device="cuda")
    _check_against_pow2_reference(x, True, True, False)


@pytest.mark.skipif(not recipe_available, reason=reason_for_no_recipe)
@pytest.mark.parametrize(
    "rows, cols, disable_fusion",
    [(48, 4096, False), (256, 1056, False), (256, 1024, True)],
    ids=["rows_unaligned", "cols_unaligned", "fusion_disabled"],
)
def test_deferred_scale_falls_back_without_rht_cast_fusion(rows, cols, disable_fusion, monkeypatch):
    """When the fused RHT cast kernel is not used, the default path runs unchanged."""
    if disable_fusion:
        monkeypatch.setenv("NVTE_NVFP4_DISABLE_RHT_CAST_FUSION", "1")
    x = _make_input(rows, cols, 1.0, True)
    quantizer = _make_quantizer(True, True, False)
    ref = _quantize(quantizer, x, deferred=False, seed=0)
    out = _quantize(quantizer, x, deferred=True, seed=0)
    _assert_bitwise_equal(out, ref, rows, cols, True, True, full_scales=False)


def _run_amax_reduction(rank, world_size, init_file):
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    dist.init_process_group(
        backend="nccl",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=world_size,
        device_id=device,
    )
    try:
        group = dist.group.WORLD
        rows, cols = 1024, 4096
        for stochastic_rounding in (False, True):
            # Different magnitude on each rank so that the reduced amax differs from the local one
            x = _make_input(rows, cols, 10.0 ** (rank - 1), rank == 0, seed=rank)
            seed = 77 + rank
            local = _make_quantizer(True, True, stochastic_rounding)
            default = _quantize(local, x, deferred=False, seed=seed)
            amaxes = torch.cat([default._amax_rowwise, default._amax_columnwise])
            dist.all_reduce(amaxes, op=dist.ReduceOp.MAX)
            amax_row = _round_amax_to_pow2_scale(amaxes[0:1])
            amax_col = _round_amax_to_pow2_scale(amaxes[1:2])
            ref = _quantize(local, x, deferred=False, seed=seed, amaxes=(amax_row, amax_col))

            reduced = _make_quantizer(True, True, stochastic_rounding, group=group)
            out = _quantize(reduced, x, deferred=True, seed=seed)
            _assert_bitwise_equal(out, ref, rows, cols, True, True, full_scales=False)
            # The final amax is the same on every rank
            amaxes_out = torch.cat([out._amax_rowwise, out._amax_columnwise])
            gathered = [torch.empty_like(amaxes_out) for _ in range(world_size)]
            dist.all_gather(gathered, amaxes_out)
            for g in gathered:
                assert torch.equal(g, amaxes_out)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not recipe_available, reason=reason_for_no_recipe)
@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="Requires at least 2 GPUs")
def test_deferred_scale_amax_reduction():
    """The amaxes are reduced across ranks between the cast and the scale finalization."""
    world_size = 2
    with tempfile.TemporaryDirectory() as temp_dir:
        init_file = os.path.join(temp_dir, "distributed_init")
        mp.spawn(
            _run_amax_reduction,
            args=(world_size, init_file),
            nprocs=world_size,
            join=True,
        )
