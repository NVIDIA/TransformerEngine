# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Unit tests for FP8 tensor comparison in tests/pytorch/utils.py::compare_and_assert."""

from __future__ import annotations

import pathlib
import sys
from unittest.mock import MagicMock, patch

import pytest
import torch

_CURRENT_DIR = pathlib.Path(__file__).resolve().parent
if str(_CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(_CURRENT_DIR))

try:
    from utils import compare_and_assert
except (ImportError, ModuleNotFoundError, OSError, AssertionError) as _exc:
    if isinstance(_exc, AssertionError) and "transformer-engine" not in str(_exc):
        raise
    _mock_te_modules = {
        name: MagicMock()
        for name in (
            "transformer_engine",
            "transformer_engine.common",
            "transformer_engine.common.recipe",
            "transformer_engine.pytorch",
            "transformer_engine.pytorch.attention",
            "transformer_engine.pytorch.attention.dot_product_attention",
            "transformer_engine.pytorch.attention.dot_product_attention.utils",
            "transformer_engine.pytorch.constants",
        )
    }
    with patch.dict(sys.modules, _mock_te_modules):
        sys.modules.pop("utils", None)
        from utils import compare_and_assert

        sys.modules.pop("utils", None)


def _quantize_dequantize_fp8(x: torch.Tensor, fp8_dtype: torch.dtype) -> torch.Tensor:
    """Simulate per-tensor dynamic FP8 quantization and dequantization."""
    amax = x.float().abs().max().clamp(min=1e-12)
    scale = torch.finfo(fp8_dtype).max / amax
    quantized = (x.float() * scale).to(fp8_dtype)
    return (quantized.float() / scale).to(x.dtype)


def _compute_causal_sdpa_grads(device: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute realistic heavy-tailed causal attention backward gradients."""
    torch.manual_seed(0)
    b, h, s, d = 2, 8, 1024, 64
    q, k, v, dout = (
        torch.randn(b, h, s, d, device=device, dtype=torch.float32).clamp(-1, 1) for _ in range(4)
    )
    for tensor in (q, k, v):
        tensor.requires_grad_()
    out = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)
    out.backward(dout)
    return q.grad.detach(), k.grad.detach(), v.grad.detach()


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"),
        ),
    ],
)
def test_fp8_attention_grads_accept_fp8_rounding_and_reject_corrupted_grads(
    device: str,
) -> None:
    """Verify FP8 rounding passes while zero, 2x, missing-rank, and wrong-chunk grads fail."""
    dq, dk, dv = _compute_causal_sdpa_grads(device)
    atol, rtol, rmse_tol = 5e-1, 5e-1, 0.15

    for name, ref in (("dq", dq), ("dk", dk), ("dv", dv)):
        # Legitimate FP8 E4M3 and E5M2 quantized gradients must pass.
        for fp8_dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
            rounded = _quantize_dequantize_fp8(ref, fp8_dtype)
            compare_and_assert(rounded, ref, f"{name}_fp8", name, atol, rtol, rmse_tol, True)

        # Direct float8 tensor vs bf16 reference with unit scale must also work.
        unit_ref = ref / ref.abs().max().clamp(min=1e-6)
        compare_and_assert(
            unit_ref.to(torch.float8_e4m3fn),
            unit_ref.to(torch.bfloat16),
            f"{name}_native_fp8",
            name,
            atol,
            rtol,
            rmse_tol,
            True,
        )

        # Zeroed and doubled gradients (#4146) must be rejected regardless of argument order.
        with pytest.raises(AssertionError, match="RMSE"):
            compare_and_assert(
                torch.zeros_like(ref), ref, f"{name}_zero", name, atol, rtol, rmse_tol, True
            )
        with pytest.raises(AssertionError, match="RMSE"):
            compare_and_assert(
                ref, torch.zeros_like(ref), name, f"{name}_zero", atol, rtol, rmse_tol, True
            )
        with pytest.raises(AssertionError, match="RMSE"):
            compare_and_assert(2.0 * ref, ref, f"{name}_2x", name, atol, rtol, rmse_tol, True)
        with pytest.raises(AssertionError, match="RMSE"):
            compare_and_assert(ref, 2.0 * ref, name, f"{name}_2x", atol, rtol, rmse_tol, True)

        # Missing CP rank contribution and wrong-chunk reduction (#4063 / #4146) must be rejected.
        half_seq = ref.shape[2] // 2
        missing_rank = ref.clone()
        missing_rank[:, :, :half_seq, :] = 0
        with pytest.raises(AssertionError, match="RMSE"):
            compare_and_assert(
                missing_rank, ref, f"{name}_missing_rank", name, atol, rtol, rmse_tol, True
            )

        wrong_chunks = torch.cat([ref[:, :, half_seq:, :], ref[:, :, :half_seq, :]], dim=2)
        with pytest.raises(AssertionError, match="RMSE"):
            compare_and_assert(
                wrong_chunks, ref, f"{name}_wrong_chunks", name, atol, rtol, rmse_tol, True
            )


def test_fp8_compare_and_assert_edge_cases() -> None:
    """Verify None handling, shape checks, zero references, NaNs, and non-FP8 delegation."""
    compare_and_assert(None, None, "a", "b", 5e-1, 5e-1, 0.15, True)
    with pytest.raises(AssertionError):
        compare_and_assert(None, torch.ones(4), "a", "b", 5e-1, 5e-1, 0.15, True)
    with pytest.raises(AssertionError):
        compare_and_assert(torch.ones(4), None, "a", "b", 5e-1, 5e-1, 0.15, True)
    with pytest.raises(AssertionError, match="shape mismatch"):
        compare_and_assert(torch.ones(4), torch.ones(5), "a", "b", 5e-1, 5e-1, 0.15, True)
    compare_and_assert(torch.empty(0), torch.empty(0), "a", "b", 5e-1, 5e-1, 0.15, True)

    zeros = torch.zeros(64, dtype=torch.bfloat16)
    compare_and_assert(zeros, zeros, "zeros_a", "zeros_b", 5e-1, 5e-1, 0.15, True)
    tiny_noise = torch.full((64,), 1e-6, dtype=torch.float32)
    compare_and_assert(tiny_noise, zeros.float(), "tiny", "zeros", 5e-1, 5e-1, 0.15, True)
    with pytest.raises(AssertionError, match="RMSE"):
        compare_and_assert(
            torch.full((64,), 1e-2), zeros.float(), "bad", "zeros", 5e-1, 5e-1, 0.15, True
        )

    ref = torch.ones(16)
    with pytest.raises(AssertionError, match="non-finite"):
        compare_and_assert(
            torch.full((16,), float("nan")), ref, "nan", "ref", 5e-1, 5e-1, 0.15, True
        )
    compare_and_assert(ref + 1e-4, ref, "bf16_a", "bf16_b", 1e-3, 1e-3, 0.01, False)
    with pytest.raises(AssertionError):
        compare_and_assert(ref + 1e-1, ref, "bf16_a", "bf16_b", 1e-3, 1e-3, 0.01, False)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() < (8, 9),
    reason="SM89+ FP8 Tensor Core required",
)
def test_sm89_fp8_scaled_mm_vs_bf16_reference() -> None:
    """Verify real SM89+ FP8 Tensor Core GEMM output passes while corrupted outputs fail."""
    torch.manual_seed(0)
    a = torch.randn(512, 512, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(512, 512, device="cuda", dtype=torch.bfloat16)
    fp8_max = torch.finfo(torch.float8_e4m3fn).max
    scale_a = (a.float().abs().max() / fp8_max).to(torch.float32)
    scale_b = (b.float().abs().max() / fp8_max).to(torch.float32)
    a_fp8 = (a.float() / scale_a).to(torch.float8_e4m3fn)
    b_fp8_col = (b.float() / scale_b).to(torch.float8_e4m3fn).t().contiguous().t()

    out_fp8 = torch._scaled_mm(
        a_fp8, b_fp8_col, scale_a=scale_a, scale_b=scale_b, out_dtype=torch.bfloat16
    )
    out_ref = a @ b

    compare_and_assert(out_fp8, out_ref, "sm89_fp8_mm", "bf16_mm", 5e-1, 5e-1, 0.15, True)
    with pytest.raises(AssertionError, match="RMSE"):
        compare_and_assert(
            torch.zeros_like(out_ref), out_ref, "zero_mm", "bf16_mm", 5e-1, 5e-1, 0.15, True
        )
    with pytest.raises(AssertionError, match="RMSE"):
        compare_and_assert(2.0 * out_fp8, out_ref, "doubled_mm", "bf16_mm", 5e-1, 5e-1, 0.15, True)
