# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

import pytest
import torch

import transformer_engine.pytorch as te
from transformer_engine.pytorch.custom_recipes import reference_utils
from transformer_engine.pytorch.custom_recipes.reference_nvfp4 import NVFP4QuantizerRef
from transformer_engine.pytorch.tensor.mxfp4_tensor import MXFP4Quantizer, MXFP4Tensor
from transformer_engine.pytorch.tensor.storage.mxfp4_tensor_storage import MXFP4TensorStorage

from mxfp4_utils import (
    BLOCK_SIZE,
    dequantize_mxfp4_columnwise,
    dequantize_mxfp4_rowwise,
    e2m1_codes_to_float,
    pack_e2m1,
    quantize_mxfp4_columnwise,
    quantize_mxfp4_rowwise,
    unpack_e2m1,
)

mxfp4_available, reason_for_no_mxfp4 = te.is_mxfp4_available(return_reason=True)
pytestmark = pytest.mark.skipif(not mxfp4_available, reason=reason_for_no_mxfp4)


def _normalize_negative_zero(codes: torch.Tensor) -> torch.Tensor:
    return torch.where(codes == 0x8, torch.zeros_like(codes), codes)


def _make_input(shape, dtype, seed=0):
    torch.manual_seed(seed)
    x = torch.randn(shape, dtype=torch.float32, device="cuda")
    row_scale = torch.logspace(-3, 3, shape[0], device="cuda").unsqueeze(1)
    col_scale = torch.logspace(-2, 2, shape[1], device="cuda").unsqueeze(0)
    x = x * row_scale * col_scale
    x[0, :BLOCK_SIZE] = 0
    return x.to(dtype)


@pytest.mark.parametrize("shape", [(32, 32), (128, 256), (96, 160), (256, 1024), (1024, 4096)])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32, torch.float16])
@pytest.mark.parametrize("swizzled", [False, True])
def test_mxfp4_quantize_matches_reference(shape, dtype, swizzled):
    x = _make_input(shape, dtype)
    quantizer = MXFP4Quantizer(rowwise=True, columnwise=True)
    quantizer.optimize_for_gemm = swizzled
    qx = quantizer(x)
    assert isinstance(qx, MXFP4Tensor)
    assert qx.shape == x.shape
    assert qx._rowwise_data.shape == (shape[0], shape[1] // 2)
    assert qx._columnwise_data.shape == (shape[0], shape[1] // 2)
    assert qx._with_gemm_swizzled_scales == swizzled

    ref_row_codes, ref_row_scales = quantize_mxfp4_rowwise(x)
    ref_col_codes, ref_col_scales = quantize_mxfp4_columnwise(x)

    row_codes = unpack_e2m1(qx._rowwise_data)
    col_codes = unpack_e2m1(qx._columnwise_data)
    torch.testing.assert_close(_normalize_negative_zero(row_codes), ref_row_codes, rtol=0, atol=0)
    torch.testing.assert_close(_normalize_negative_zero(col_codes), ref_col_codes, rtol=0, atol=0)

    if not swizzled:
        rows, cols = shape
        row_scales = qx._rowwise_scale_inv[:rows, : cols // BLOCK_SIZE]
        col_scales = qx._columnwise_scale_inv[: rows // BLOCK_SIZE, :cols]
        torch.testing.assert_close(row_scales, ref_row_scales, rtol=0, atol=0)
        torch.testing.assert_close(col_scales, ref_col_scales, rtol=0, atol=0)

    ref_row = dequantize_mxfp4_rowwise(ref_row_codes, ref_row_scales)
    ref_col = dequantize_mxfp4_columnwise(ref_col_codes, ref_col_scales)
    torch.testing.assert_close(qx.dequantize(dtype=torch.float32), ref_row, rtol=0, atol=0)

    col_quantizer = MXFP4Quantizer(rowwise=False, columnwise=True)
    col_quantizer.optimize_for_gemm = swizzled
    qx_col = col_quantizer(x)
    assert qx_col._rowwise_data is None
    torch.testing.assert_close(qx_col.dequantize(dtype=torch.float32), ref_col, rtol=0, atol=0)


def _e8m0_from_power_of_two(scale: torch.Tensor) -> torch.Tensor:
    """Biased E8M0 exponent of an FP32 power of two."""
    return (torch.log2(scale).to(torch.int32) + 127).to(torch.uint8)


def _assert_matches_custom_recipe_reference(x: torch.Tensor) -> None:
    """Native MXFP4 quantization of `x` is bitwise identical to the custom-recipe reference.

    The reference stores the columnwise data and scales transposed, (K, M/2) and (K, M/32),
    while the native tensor keeps them untransposed, (M, K/2) and (M/32, K).
    """
    quantizer = MXFP4Quantizer(rowwise=True, columnwise=True)
    quantizer.optimize_for_gemm = False
    qx = quantizer(x)

    ref_quantizer = NVFP4QuantizerRef(
        dtype=reference_utils.Fp4Formats.E2M1,
        rowwise=True,
        columnwise=True,
        pow_2_scales=True,
        quant_tile_shape=(1, BLOCK_SIZE),
    )
    qx_ref = ref_quantizer.quantize(x)

    rows, cols = x.shape
    row_codes = _normalize_negative_zero(unpack_e2m1(qx._rowwise_data))
    row_codes_ref = _normalize_negative_zero(unpack_e2m1(qx_ref.data))
    torch.testing.assert_close(row_codes, row_codes_ref, rtol=0, atol=0)
    row_scales = qx._rowwise_scale_inv[:rows, : cols // BLOCK_SIZE]
    torch.testing.assert_close(row_scales, _e8m0_from_power_of_two(qx_ref.scale), rtol=0, atol=0)

    col_codes = _normalize_negative_zero(unpack_e2m1(qx._columnwise_data))
    col_codes_ref = _normalize_negative_zero(unpack_e2m1(qx_ref.data_t)).t()
    torch.testing.assert_close(col_codes, col_codes_ref, rtol=0, atol=0)
    col_scales = qx._columnwise_scale_inv[: rows // BLOCK_SIZE, :cols]
    col_scales_ref = _e8m0_from_power_of_two(qx_ref.scale_t).t()
    torch.testing.assert_close(col_scales, col_scales_ref, rtol=0, atol=0)


@pytest.mark.parametrize("shape", [(32, 32), (128, 256), (96, 160), (256, 1024), (1024, 4096)])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32, torch.float16])
def test_mxfp4_quantize_matches_custom_recipe_reference(shape, dtype):
    """Native MXFP4 quantization is bitwise identical to the custom-recipe reference quantizer."""
    _assert_matches_custom_recipe_reference(_make_input(shape, dtype))


def test_mxfp4_quantize_matches_custom_recipe_reference_at_scale_boundaries():
    """Blocks whose FP32 amax is at, one ulp below, or one ulp above 6 * 2^k.

    One ulp above 6 * 2^k the E8M0 scale must round up to 2^(k+1). Random inputs essentially
    never land there, and an FP32 ceil(log2(.)) rounds them down for |k| >= 4. Column 0 holds
    the boundary amaxes, so the columnwise blocks reach the same boundaries.
    """
    torch.manual_seed(0)
    amax = []
    for k in range(-20, 21):
        boundary = torch.tensor(6.0 * 2.0**k, dtype=torch.float32)
        amax += [
            torch.nextafter(boundary, torch.tensor(0.0)),
            boundary,
            torch.nextafter(boundary, torch.tensor(float("inf"))),
        ]
    amax.append(torch.tensor(0.0))
    rows = -(-len(amax) // BLOCK_SIZE) * BLOCK_SIZE
    amax = torch.stack(amax + [torch.tensor(1.0)] * (rows - len(amax))).cuda()
    x = (torch.rand(rows, BLOCK_SIZE, device="cuda") - 0.5) * amax[:, None]
    x[:, 0] = amax
    _assert_matches_custom_recipe_reference(x)


@pytest.mark.parametrize("shape", [(64, 96), (8, 4, 128)])
def test_mxfp4_quantize_rowwise_only_and_internal(shape):
    x = torch.randn(shape, dtype=torch.bfloat16, device="cuda")
    quantizer = MXFP4Quantizer(rowwise=True, columnwise=False)
    quantizer.internal = True
    qx = quantizer(x)
    assert type(qx) is MXFP4TensorStorage
    assert qx._columnwise_data is None
    assert qx.size() == x.shape
    x2d = x.reshape(-1, shape[-1])
    ref_codes, ref_scales = quantize_mxfp4_rowwise(x2d)
    ref = dequantize_mxfp4_rowwise(ref_codes, ref_scales).view(shape)
    torch.testing.assert_close(qx.dequantize(dtype=torch.float32), ref, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32, torch.float16])
@pytest.mark.parametrize("layout", ["rowwise", "columnwise", "unaligned_rowwise"])
def test_mxfp4_dequantize_packed_extreme_scales(dtype, layout):
    shape = (2, 48, 160)
    rows, cols = shape[0] * shape[1], shape[2]
    codes = torch.arange(cols, dtype=torch.uint8).expand(rows, cols) % 16
    scale_bytes = torch.tensor([0, 1, 99, 123, 127, 143, 253, 254, 255], dtype=torch.uint8)
    rowwise = layout != "columnwise"
    scale_shape = (rows, cols // BLOCK_SIZE) if rowwise else (rows // BLOCK_SIZE, cols)
    scale_ids = torch.arange(scale_shape[0] * scale_shape[1]).reshape(scale_shape)
    scales = scale_bytes[scale_ids % len(scale_bytes)]
    # Decode on the host in FP64 to cover subnormals and output overflow independently.
    factors = torch.ldexp(torch.ones_like(scales, dtype=torch.float64), scales.int() - 127)
    factors.masked_fill_(scales == 255, float("nan"))
    factors = factors.repeat_interleave(BLOCK_SIZE, dim=1 if rowwise else 0)
    expected = (e2m1_codes_to_float(codes) * factors).to(dtype).reshape(shape)

    qx = MXFP4Quantizer(rowwise=rowwise, columnwise=not rowwise)(
        torch.zeros(shape, device="cuda", dtype=dtype)
    )
    packed = pack_e2m1(codes).reshape(*shape[:-1], cols // 2).cuda()
    if rowwise:
        if layout == "unaligned_rowwise":
            unaligned = torch.empty(packed.numel() + 1, dtype=torch.uint8, device="cuda")[1:]
            qx._rowwise_data = unaligned.view_as(packed)
        qx._rowwise_data.copy_(packed)
        qx._rowwise_scale_inv[:rows, : cols // BLOCK_SIZE].copy_(scales)
    else:
        qx._columnwise_data.copy_(packed)
        qx._columnwise_scale_inv[: rows // BLOCK_SIZE, :cols].copy_(scales)

    actual = qx.dequantize(dtype=dtype).cpu()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0, equal_nan=True)
    zeros = expected == 0
    torch.testing.assert_close(torch.signbit(actual[zeros]), torch.signbit(expected[zeros]))


def test_mxfp4_quantize_in_place_update():
    x = torch.randn((128, 256), dtype=torch.bfloat16, device="cuda")
    y = torch.randn((128, 256), dtype=torch.bfloat16, device="cuda")
    quantizer = MXFP4Quantizer()
    qx = quantizer(x)
    qx.quantize_(y)
    ref_codes, ref_scales = quantize_mxfp4_rowwise(y)
    ref = dequantize_mxfp4_rowwise(ref_codes, ref_scales)
    torch.testing.assert_close(qx.dequantize(dtype=torch.float32), ref, rtol=0, atol=0)

    noop = torch.ones(1, dtype=torch.float32, device="cuda")
    quantizer.update_quantized(x, qx, noop_flag=noop)
    torch.testing.assert_close(qx.dequantize(dtype=torch.float32), ref, rtol=0, atol=0)


@pytest.mark.parametrize("swizzled", [False, True])
def test_mxfp4_tensor_view(swizzled):
    x = _make_input((1024, 128), torch.bfloat16)
    quantizer = MXFP4Quantizer()
    quantizer.optimize_for_gemm = swizzled
    qx = quantizer(x).requires_grad_()
    ref = qx.dequantize(dtype=torch.float32).detach()

    for qy in (qx.view((32, 32, 128)), qx.view(32, -1, 128), qx.reshape(32, 32, 128)):
        assert isinstance(qy, MXFP4Tensor)
        assert qy.shape == (32, 32, 128)
        assert qy._with_gemm_swizzled_scales == swizzled
        torch.testing.assert_close(
            qy.dequantize(dtype=torch.float32), ref.view(32, 32, 128), rtol=0, atol=0
        )

    qx.view(-1, 128).dequantize(dtype=torch.float32).sum().backward()
    assert qx.grad is not None
    assert qx.grad.shape == qx.shape

    with pytest.raises(RuntimeError):
        qx.view(2048, 64)


def test_mxfp4_quantize_rejects_misaligned_shape():
    quantizer = MXFP4Quantizer()
    with pytest.raises(RuntimeError):
        quantizer(torch.randn((64, 48), dtype=torch.bfloat16, device="cuda"))
