# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Fidelity tests for NVFP4 single-tensor RHT cast-fusion swizzled SF output.

Mirrors ``tests/pytorch/mxfp8/test_mxfp8_quantize_swizzle_fusion.py``: when
the quantizer has ``optimize_for_gemm=True`` and the input is eligible for
the RHT cast-fusion kernel (bf16, rows%64==0, cols%64==0 on SM 100/110), the
kernel should emit scale factors directly in the GEMM-swizzled layout
``cuBLAS LT`` consumes, eliminating the otherwise-required
``nvte_swizzle_scaling_factors`` pass between quantize and GEMM.

The fidelity contract is: ``quantizer_swizzle_fusion(x)`` produces SF that
are byte-equal to ``swizzle_nvfp4_scale(quantizer(x).sx)``. The
``_rowwise_data`` / ``_columnwise_data`` quantized FP4 buffers and amaxes
must also be byte-equal (the swizzle optimization changes only the SF
layout, not the FP4 data itself).
"""

import transformer_engine.pytorch as te
from transformer_engine.pytorch import NVFP4Quantizer
from transformer_engine.pytorch.tensor.storage.nvfp4_tensor_storage import (
    NVFP4TensorStorage,
)

import pytest
import torch

from typing import Tuple

from nvfp4_utils import (
    swizzle_nvfp4_scale,
    get_nvfp4_scale_shape_no_padding,
)

recipe_available, reason_for_no_recipe = te.is_nvfp4_available(return_reason=True)


def _unpack_quantized_tensor(
    quantized_tensor: NVFP4TensorStorage,
) -> Tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """Extract the six tensors we want to compare in byte-equal form.

    Returns ``(qx, sx, amax_row, qx_t, sx_t, amax_col)``, with any of these
    set to ``None`` when the quantizer did not request that direction.
    """
    qx, sx, amax_row = None, None, None
    qx_t, sx_t, amax_col = None, None, None
    if quantized_tensor._rowwise_data is not None:
        qx = quantized_tensor._rowwise_data.view(dtype=torch.uint8)
    if quantized_tensor._rowwise_scale_inv is not None:
        sx = quantized_tensor._rowwise_scale_inv
    if quantized_tensor._amax_rowwise is not None:
        amax_row = quantized_tensor._amax_rowwise
    if quantized_tensor._columnwise_data is not None:
        qx_t = quantized_tensor._columnwise_data.view(dtype=torch.uint8)
    if quantized_tensor._columnwise_scale_inv is not None:
        sx_t = quantized_tensor._columnwise_scale_inv
    if quantized_tensor._amax_columnwise is not None:
        amax_col = quantized_tensor._amax_columnwise
    return qx, sx, amax_row, qx_t, sx_t, amax_col


def _check_nvfp4_rht_quantize_swizzle_fusion(
    x_dtype: torch.dtype,
    M: int,
    N: int,
    return_rowwise: bool,
    return_transpose: bool,
    with_random_sign_mask: bool,
) -> None:
    te_dtype = te.DType.kFloat4E2M1

    device = "cuda"
    seed = 0
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)

    x = torch.randn((M, N), dtype=x_dtype, device=device)

    # Reference quantizer (compact SF, default behavior).
    quantizer = NVFP4Quantizer(
        fp4_dtype=te_dtype,
        rowwise=return_rowwise,
        columnwise=return_transpose,
        with_amax_reduction=False,
        amax_reduction_group=None,
        with_rht=True,
        with_post_rht_amax=True,
        with_random_sign_mask=with_random_sign_mask,
    )

    # SUT: same quantizer but with swizzled-SF emission enabled.
    quantizer_swizzle_fusion = quantizer.copy()
    quantizer_swizzle_fusion.optimize_for_gemm = True

    qx_swf, sx_swf, amax_row_swf, qx_t_swf, sx_t_swf, amax_col_swf = _unpack_quantized_tensor(
        quantizer_swizzle_fusion(x)
    )
    qx_ref, sx_ref, amax_row_ref, qx_t_ref, sx_t_ref, amax_col_ref = _unpack_quantized_tensor(
        quantizer(x)
    )

    if return_rowwise:
        # FP4 data buffer and amax must be byte-equal (swizzle only changes SF
        # layout, not the quantized data).
        torch.testing.assert_close(qx_swf, qx_ref, atol=0.0, rtol=0.0)
        torch.testing.assert_close(amax_row_swf, amax_row_ref, atol=0.0, rtol=0.0)

        # SF tensor must match the swizzle of the reference compact SF.
        valid_scale_shape = get_nvfp4_scale_shape_no_padding(x.shape, False)
        assert valid_scale_shape == sx_swf.shape, (
            "rowwise SF shape mismatch; this test assumes the input shape needs no "
            f"SF padding (got valid={valid_scale_shape}, got_swf={sx_swf.shape})."
        )
        sx_ref_swizzled = swizzle_nvfp4_scale(M, N, sx_ref, columnwise=False)
        torch.testing.assert_close(sx_swf, sx_ref_swizzled, atol=0.0, rtol=0.0)

    if return_transpose:
        torch.testing.assert_close(qx_t_swf, qx_t_ref, atol=0.0, rtol=0.0)
        torch.testing.assert_close(amax_col_swf, amax_col_ref, atol=0.0, rtol=0.0)

        valid_scale_shape = get_nvfp4_scale_shape_no_padding(x.shape, True)
        assert valid_scale_shape == sx_t_swf.shape, (
            "columnwise SF shape mismatch; this test assumes the input shape needs no "
            f"SF padding (got valid={valid_scale_shape}, got_swf={sx_t_swf.shape})."
        )
        sx_t_ref_swizzled = swizzle_nvfp4_scale(M, N, sx_t_ref, columnwise=True)
        torch.testing.assert_close(sx_t_swf, sx_t_ref_swizzled, atol=0.0, rtol=0.0)


@pytest.mark.skipif(not recipe_available, reason=reason_for_no_recipe)
@pytest.mark.parametrize(
    "M, N",
    [
        # Full tile cases (rows%64==0 and cols%128==0 to be eligible for the
        # RHT cast-fusion kernel; also sized so no SF padding is needed).
        (128, 128),
        (256, 256),
        (1024, 256),
        # Production-like shapes.
        (2048, 2048),
        (8192, 1024),
        (8192, 5120),
        (8192, 10240),
        (16384, 8192),
        (16384, 16384),
    ],
)
@pytest.mark.parametrize("x_dtype", [torch.bfloat16], ids=str)
@pytest.mark.parametrize("quantize_mode", ["rowwise_only", "both_directions", "columnwise_only"])
@pytest.mark.parametrize(
    "with_random_sign_mask", [True, False], ids=["with_random_sign_mask", "no_random_sign_mask"]
)
def test_nvfp4_rht_quantize_swizzle_fusion(
    x_dtype: torch.dtype,
    M: int,
    N: int,
    quantize_mode: str,
    with_random_sign_mask: bool,
) -> None:
    if quantize_mode == "rowwise_only":
        return_rowwise = True
        return_transpose = False
    elif quantize_mode == "both_directions":
        return_rowwise = True
        return_transpose = True
    elif quantize_mode == "columnwise_only":
        return_rowwise = False
        return_transpose = True
    else:
        raise ValueError(f"Invalid quantize mode: {quantize_mode}")

    _check_nvfp4_rht_quantize_swizzle_fusion(
        x_dtype=x_dtype,
        M=M,
        N=N,
        return_rowwise=return_rowwise,
        return_transpose=return_transpose,
        with_random_sign_mask=with_random_sign_mask,
    )


def _make_swizzle_fusion_quantizer() -> NVFP4Quantizer:
    """RHT NVFP4 quantizer configured to request GEMM-swizzled SF output."""
    quantizer = NVFP4Quantizer(
        fp4_dtype=te.DType.kFloat4E2M1,
        rowwise=True,
        columnwise=True,
        with_amax_reduction=False,
        amax_reduction_group=None,
        with_rht=True,
        with_post_rht_amax=True,
        with_random_sign_mask=True,
    )
    quantizer.optimize_for_gemm = True
    return quantizer


@pytest.mark.skipif(not recipe_available, reason=reason_for_no_recipe)
@pytest.mark.parametrize(
    "M, N",
    [
        # Eligible shapes (fused cast-fusion kernel bakes swizzled SF in).
        (64, 128),
        (64, 192),
        (128, 192),
        (128, 256),
        # Ineligible shapes (cols%64 != 0 / rows%64 != 0): the fused kernel is
        # gated off, so they take the unfused quantize path and their compact SF
        # are swizzled afterwards. (8192, 11328)-class production shapes.
        (64, 144),
        (128, 144),
        (48, 128),
    ],
)
def test_nvfp4_rht_swizzle_fusion_end_to_end_swizzled(M: int, N: int) -> None:
    """End-to-end quantize must never crash and must always yield swizzled SF.

    With ``optimize_for_gemm=True`` the contract is that the produced tensor
    carries GEMM-swizzled SF regardless of shape, so the GEMM can skip its own
    swizzle pass. Eligible shapes get this from the fused cast-fusion kernel in
    one pass; ineligible shapes are gated off the fused kernel (avoiding the
    ``NVTE_CHECK`` hard-abort in ``quantize_with_rht_unfused_helper``) and
    instead write compact SF to scratch buffers, which are then swizzled into the
    output. Either way ``quantizer(x)`` must not raise and the final
    ``_with_gemm_swizzled_scales`` must be True.
    """
    quantizer = _make_swizzle_fusion_quantizer()
    x = torch.randn((M, N), dtype=torch.bfloat16, device="cuda")

    # Must not raise on ineligible shapes (gate keeps them off the fused
    # kernel; the unfused path + swizzle run cleanly).
    result = quantizer(x)
    assert result._with_gemm_swizzled_scales is True, (
        "End-to-end quantize expected _with_gemm_swizzled_scales=True for shape "
        f"({M}, {N}) with optimize_for_gemm=True + with_rht=True, "
        f"got {result._with_gemm_swizzled_scales}"
    )


@pytest.mark.skipif(not recipe_available, reason=reason_for_no_recipe)
@pytest.mark.parametrize(
    "M, N",
    [
        (64, 64),
        (64, 192),
        (128, 192),
        (192, 192),
        (256, 320),
        (256, 61760),
    ],
)
@pytest.mark.parametrize("quantize_mode", ["rowwise_only", "both_directions", "columnwise_only"])
def test_nvfp4_rht_quantize_swizzle_fusion_64_aligned_padded(
    M: int,
    N: int,
    quantize_mode: str,
) -> None:
    """In-kernel swizzled SF output matches zero-padded reference swizzle for 64-aligned shapes."""
    return_rowwise = quantize_mode in ("rowwise_only", "both_directions")
    return_transpose = quantize_mode in ("columnwise_only", "both_directions")

    torch.manual_seed(0)
    x = torch.randn((M, N), dtype=torch.bfloat16, device="cuda")

    quantizer = NVFP4Quantizer(
        fp4_dtype=te.DType.kFloat4E2M1,
        rowwise=return_rowwise,
        columnwise=return_transpose,
        with_amax_reduction=False,
        amax_reduction_group=None,
        with_rht=True,
        with_post_rht_amax=True,
        with_random_sign_mask=True,
    )
    quantizer_swf = quantizer.copy()
    quantizer_swf.optimize_for_gemm = True

    out_swf = quantizer_swf(x)
    assert out_swf._with_gemm_swizzled_scales is True

    if (10, 0) <= torch.cuda.get_device_capability() <= (11, 0) and (M, N) == (128, 192):
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
            quantizer_swf(x)
        names = [event.name for event in prof.events()]
        assert any("row_col_rht_gemm_device" in name for name in names)
        assert not any(
            "swizzle_row_scaling" in name for name in names
        ), f"Unexpected separate swizzle kernel launched for (128, 192): {names}"

    qx_swf, sx_swf, amax_row_swf, qx_t_swf, sx_t_swf, amax_col_swf = _unpack_quantized_tensor(
        out_swf
    )
    qx_ref, sx_ref, amax_row_ref, qx_t_ref, sx_t_ref, amax_col_ref = _unpack_quantized_tensor(
        quantizer(x)
    )

    if return_rowwise:
        torch.testing.assert_close(qx_swf, qx_ref, atol=0.0, rtol=0.0)
        torch.testing.assert_close(amax_row_swf, amax_row_ref, atol=0.0, rtol=0.0)
        sx_ref_padded = torch.zeros_like(sx_ref)
        sx_ref_padded[:M, : N // 16] = sx_ref[:M, : N // 16]
        sx_ref_swizzled = swizzle_nvfp4_scale(
            sx_ref_padded.shape[0], sx_ref_padded.shape[1] * 16, sx_ref_padded, columnwise=False
        )
        torch.testing.assert_close(sx_swf, sx_ref_swizzled, atol=0.0, rtol=0.0)

    if return_transpose:
        torch.testing.assert_close(qx_t_swf, qx_t_ref, atol=0.0, rtol=0.0)
        torch.testing.assert_close(amax_col_swf, amax_col_ref, atol=0.0, rtol=0.0)
        sx_t_ref_padded = torch.zeros_like(sx_t_ref)
        sx_t_ref_padded[:N, : M // 16] = sx_t_ref[:N, : M // 16]
        sx_t_ref_swizzled = swizzle_nvfp4_scale(
            sx_t_ref_padded.shape[0],
            sx_t_ref_padded.shape[1] * 16,
            sx_t_ref_padded,
            columnwise=False,
        )
        torch.testing.assert_close(sx_t_swf, sx_t_ref_swizzled, atol=0.0, rtol=0.0)
