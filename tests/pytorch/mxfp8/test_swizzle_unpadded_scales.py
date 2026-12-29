# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# See LICENSE for license information.

"""Compact scale swizzling and preallocated scale refresh."""

import pytest
import torch
from mxfp8_utils import swizzle_mxfp8_scale

import transformer_engine.pytorch as te
import transformer_engine_torch as tex
from transformer_engine.pytorch.tensor.mxfp8_tensor import MXFP8Quantizer, MXFP8Tensor
from transformer_engine.pytorch.tensor.nvfp4_tensor import NVFP4Quantizer
from transformer_engine.pytorch.tensor.grouped_tensor import GroupedTensor


def _round_up(value, multiple):
    return (value + multiple - 1) // multiple * multiple


def _scale_shape(rows, cols, rowwise, compact):
    if rowwise:
        return (
            rows if compact else _round_up(rows, 128),
            _round_up((cols + 31) // 32, 4),
        )
    return (
        (rows + 31) // 32 if compact else _round_up((rows + 31) // 32, 4),
        _round_up(cols, 128),
    )


def _make_tensor_and_reference(shape, rowwise):
    rows, cols = shape
    compact_shape = _scale_shape(rows, cols, rowwise, compact=True)
    logical_shape = (rows, (cols + 31) // 32) if rowwise else ((rows + 31) // 32, cols)
    scales = torch.zeros(compact_shape, dtype=torch.uint8, device="cuda")
    scales[: logical_shape[0], : logical_shape[1]] = torch.randint(
        1, 256, logical_shape, dtype=torch.uint8, device="cuda"
    )

    padded_rows, padded_cols = _round_up(rows, 128), _round_up(cols, 128)
    padded_shape = _scale_shape(padded_rows, padded_cols, rowwise, compact=False)
    padded = torch.zeros(padded_shape, dtype=torch.uint8, device="cuda")
    padded[: compact_shape[0], : compact_shape[1]].copy_(scales)
    reference = swizzle_mxfp8_scale(padded_rows, padded_cols, padded, columnwise=not rowwise)

    tensor = MXFP8Tensor(
        shape=shape,
        dtype=torch.bfloat16,
        device="cuda",
        rowwise_data=torch.empty(shape, dtype=torch.uint8, device="cuda") if rowwise else None,
        columnwise_data=None if rowwise else torch.empty(shape, dtype=torch.uint8, device="cuda"),
        rowwise_scale_inv=scales if rowwise else None,
        columnwise_scale_inv=None if rowwise else scales,
        fp8_dtype=te.DType.kFloat8E4M3,
        quantizer=MXFP8Quantizer(te.DType.kFloat8E4M3, rowwise=rowwise, columnwise=not rowwise),
        with_gemm_swizzled_scales=False,
    )
    return tensor, reference


def _make_swizzled_destination(tensor):
    destination = type(tensor).make_like(tensor)
    tex.swizzle_scales_for_gemm_(destination)
    return destination


@pytest.mark.skipif(not te.is_mxfp8_available(), reason="MXFP8 requires Blackwell")
@pytest.mark.parametrize("shape", [(32, 32), (160, 96), (288, 224), (4096, 4128)])
@pytest.mark.parametrize("rowwise", [False, True])
def test_compact_scale_swizzle(shape, rowwise):
    """Single-tensor swizzle pads compact scales and zero-fills the missing outer extent."""
    tensor, reference = _make_tensor_and_reference(shape, rowwise)
    tex.swizzle_scales_for_gemm_(tensor)
    actual = tensor._rowwise_scale_inv if rowwise else tensor._columnwise_scale_inv
    torch.testing.assert_close(actual, reference, rtol=0, atol=0)
    assert tensor._with_gemm_swizzled_scales


@pytest.mark.skipif(not te.is_mxfp8_available(), reason="MXFP8 requires Blackwell")
@pytest.mark.parametrize("rowwise", [False, True])
@pytest.mark.parametrize("num_tensors", [3, 64, 130])
def test_multi_tensor_compact_scale_swizzle(rowwise, num_tensors):
    """Multi-tensor swizzle handles compact and already outer-aligned inputs in one batch."""
    shapes = ((160, 96), (256, 128), (288, 224))
    tensors_and_references = [
        _make_tensor_and_reference(shapes[index % len(shapes)], rowwise)
        for index in range(num_tensors)
    ]
    tensors = [item[0] for item in tensors_and_references]
    destinations = [_make_swizzled_destination(tensor) for tensor in tensors]
    for destination in destinations:
        scales = destination._rowwise_scale_inv if rowwise else destination._columnwise_scale_inv
        scales.fill_(0xAB)
    for outputs in (destinations, None):
        tex.multi_tensor_swizzle_scales_for_gemm_(tensors, True, True, out=outputs)
        for tensor, (_, reference) in zip(outputs or tensors, tensors_and_references):
            actual = tensor._rowwise_scale_inv if rowwise else tensor._columnwise_scale_inv
            torch.testing.assert_close(actual, reference, rtol=0, atol=0)
            assert tensor._with_gemm_swizzled_scales


@pytest.mark.parametrize("quantization", ["mxfp8", "mxfp8-grouped", "nvfp4", "nvfp4-grouped"])
def test_swizzle_out(quantization):
    """Supplied destinations preserve compact sources and expose refreshed GEMM-ready scales."""
    available, reason = (
        te.is_mxfp8_available(return_reason=True)
        if quantization.startswith("mxfp8")
        else te.is_nvfp4_available(return_reason=True)
    )
    if not available:
        pytest.skip(reason)
    quantizer = (
        MXFP8Quantizer(te.DType.kFloat8E4M3, rowwise=True, columnwise=True)
        if quantization.startswith("mxfp8")
        else NVFP4Quantizer(with_2d_quantization=True)
    )
    quantizer.optimize_for_gemm = False
    quantizer.internal = False
    grouped = quantization.endswith("-grouped")
    source = torch.randn(320, 96, dtype=torch.bfloat16, device="cuda")
    if grouped:
        tensor = GroupedTensor.make_grouped_tensor(
            num_tensors=2,
            first_dims=None,
            last_dims=None,
            logical_first_dim=source.shape[0],
            logical_last_dim=source.shape[1],
            quantizer=quantizer,
            device=source.device,
            dtype=source.dtype,
        )
        tensor.quantize(list(source.chunk(2)))
        source_members = tensor.split_into_quantized_tensors()
        tensor.quantized_tensors = source_members
        tensors = [tensor]
        attributes = ("scale_inv", "columnwise_scale_inv")
    else:
        tensors = [quantizer(source), quantizer(source * 2)]
        attributes = ("_rowwise_scale_inv", "_columnwise_scale_inv")

    def make_destination(tensor):
        if not grouped:
            return _make_swizzled_destination(tensor)
        destination = tensor.detach()
        tex.grouped_swizzle_for_gemm(destination, True, True)
        for name in attributes:
            setattr(destination, name, getattr(destination, name).flatten())
        return destination

    def scales_of(values):
        return [getattr(value, name).view(torch.uint8) for value in values for name in attributes]

    destinations = [make_destination(tensor) for tensor in tensors]
    source_snapshot = [(scales.data_ptr(), scales.clone()) for scales in scales_of(tensors)]
    output_scales = scales_of(destinations)
    pointers = [scales.data_ptr() for scales in output_scales]
    expected = [scales.clone() for scales in output_scales]
    for scales in output_scales:
        scales.fill_(0xAB)
    if grouped:
        tex.grouped_swizzle_for_gemm(tensors[0], True, True, out=destinations[0])
    else:
        tex.multi_tensor_swizzle_scales_for_gemm_(tensors, True, True, out=destinations)
    for scales, reference in zip(scales_of(destinations), expected):
        torch.testing.assert_close(scales, reference, rtol=0, atol=0)
    assert pointers == [scales.data_ptr() for scales in scales_of(destinations)]
    for scales, (pointer, reference) in zip(scales_of(tensors), source_snapshot):
        assert scales.data_ptr() == pointer
        torch.testing.assert_close(scales, reference, rtol=0, atol=0)
    assert all(not tensor._with_gemm_swizzled_scales for tensor in tensors)
    if grouped:
        assert tensors[0].quantized_tensors is source_members
        assert destinations[0].quantized_tensors is None
        for actual, original in zip(destinations[0].split_into_quantized_tensors(), source_members):
            reference = _make_swizzled_destination(original)
            assert actual._with_gemm_swizzled_scales
            for name in ("_rowwise_scale_inv", "_columnwise_scale_inv"):
                torch.testing.assert_close(
                    getattr(actual, name).view(torch.uint8),
                    getattr(reference, name).view(torch.uint8),
                    rtol=0,
                    atol=0,
                )
