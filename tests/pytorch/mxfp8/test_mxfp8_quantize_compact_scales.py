# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

import io
from types import SimpleNamespace

import pytest
import torch
from torch.distributed.fsdp._fully_shard._fsdp_common import TrainingState

import transformer_engine.pytorch as te
import transformer_engine_torch as tex
from transformer_engine.pytorch import MXFP8Quantizer, MXFP8Tensor

recipe_available, reason_for_no_recipe = te.is_mxfp8_available(return_reason=True)

CANARY = 0xAA
GUARD = 256  # Bytes on each side of a scale view that quantization must leave untouched.


def _make_quantizer(rowwise, columnwise, with_2d_quantization):
    quantizer = MXFP8Quantizer(
        te.DType.kFloat8E4M3,
        rowwise=rowwise,
        columnwise=columnwise,
        with_2d_quantization=with_2d_quantization,
    )
    quantizer.optimize_for_gemm = False
    return quantizer


def _make_output(shape, scale_shapes, rowwise, columnwise, with_2d_quantization, scale_offset=0):
    """MXFP8 tensor whose unswizzled scales are views guarded by canary bytes on both sides."""
    guards = {}

    def scale_view(name):
        numel = scale_shapes[name][0] * scale_shapes[name][1]
        start = GUARD + scale_offset
        buf = torch.full((start + numel + GUARD,), CANARY, dtype=torch.uint8, device="cuda")
        guards[name] = buf, start, numel
        return buf[start : start + numel].view(scale_shapes[name])

    def data():
        return torch.empty(shape, dtype=torch.uint8, device="cuda")

    out = MXFP8Tensor(
        shape=shape,
        dtype=torch.bfloat16,
        device="cuda",
        rowwise_data=data() if rowwise else None,
        rowwise_scale_inv=scale_view("rowwise") if rowwise else None,
        columnwise_data=data() if columnwise else None,
        columnwise_scale_inv=scale_view("columnwise") if columnwise else None,
        fp8_dtype=te.DType.kFloat8E4M3,
        quantizer=_make_quantizer(rowwise, columnwise, with_2d_quantization),
        with_gemm_swizzled_scales=False,
    )
    return out, guards


def _check_quantized(out, ref, guards, shape):
    """Compare with TE's own quantization into padded scales, byte by byte.

    Only the leading entry of each scale row per block is compared, and no byte around a
    scale view may change.
    """
    rows, cols = shape
    for name, (buf, start, numel) in guards.items():
        outside = torch.cat([buf[:start], buf[start + numel :]])
        assert torch.all(outside == CANARY), f"{name} scales were written outside their buffer"
    if out._rowwise_data is not None:
        torch.testing.assert_close(out._rowwise_data, ref._rowwise_data, rtol=0, atol=0)
        torch.testing.assert_close(
            out._rowwise_scale_inv[:, : (cols + 31) // 32],
            ref._rowwise_scale_inv[:rows, : (cols + 31) // 32],
            rtol=0,
            atol=0,
        )
    if out._columnwise_data is not None:
        torch.testing.assert_close(out._columnwise_data, ref._columnwise_data, rtol=0, atol=0)
        torch.testing.assert_close(
            out._columnwise_scale_inv[:, :cols],
            ref._columnwise_scale_inv[: (rows + 31) // 32, :cols],
            rtol=0,
            atol=0,
        )


@pytest.mark.skipif(not recipe_available, reason=reason_for_no_recipe)
@pytest.mark.parametrize(
    "shape",
    # Row and column counts that are not multiples of the kernels' 64- and 128-element
    # tiles, with canonical inner-dimension padding and compact outer dimensions.
    [
        (32, 256),
        (96, 128),
        (64, 64),
        (512, 96),
        (160, 224),
        (32, 32),
        (1, 16),
        (33, 48),
        (65, 144),
        (64, 256),
        (96, 384),
        (64, 2048),
        (64, 4096),
    ],
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("usage", ["rowwise", "columnwise", "both"])
@pytest.mark.parametrize("with_2d_quantization", [False, True])
@pytest.mark.parametrize("scale_offset", [0, 1, 4], ids=["aligned", "unaligned1", "unaligned4"])
def test_quantize_into_compact_scales(shape, dtype, usage, with_2d_quantization, scale_offset):
    """Scales without outer padding hold the same values as TE's fully padded scales.

    Quantization must not write past either end of a compact scale buffer, which may be one
    of several planes packed into a larger allocation.
    """
    rows, cols = shape
    rowwise = usage in ("rowwise", "both")
    columnwise = usage in ("columnwise", "both")
    torch.manual_seed(1234)
    src = (8 * torch.randn(shape, device="cuda")).to(dtype)

    ref, _ = _make_output(
        shape,
        {
            "rowwise": ((rows + 127) // 128 * 128, (cols + 127) // 128 * 4),
            "columnwise": ((rows + 127) // 128 * 4, (cols + 127) // 128 * 128),
        },
        rowwise,
        columnwise,
        with_2d_quantization,
    )
    ref.quantize_(src)
    out, guards = _make_output(
        shape,
        {
            "rowwise": (rows, (cols + 127) // 128 * 4),
            "columnwise": ((rows + 31) // 32, (cols + 127) // 128 * 128),
        },
        rowwise,
        columnwise,
        with_2d_quantization,
        scale_offset,
    )
    out.quantize_(src)
    _check_quantized(out, ref, guards, shape)


@pytest.mark.skipif(not recipe_available, reason=reason_for_no_recipe)
@pytest.mark.parametrize("usage", ["rowwise", "columnwise"])
def test_quantize_rejects_undersized_scales(usage):
    """Scales one block short of the tensor are rejected instead of being partially written."""
    shape = (64, 128)
    rowwise = usage == "rowwise"
    out, _ = _make_output(
        shape,
        {"rowwise": (63, 4), "columnwise": (1, 128)},
        rowwise,
        not rowwise,
        with_2d_quantization=False,
    )
    with pytest.raises(RuntimeError, match="scale_inv must have at least"):
        out.quantize_(torch.randn(shape, device="cuda"))


@pytest.mark.skipif(not recipe_available, reason=reason_for_no_recipe)
@pytest.mark.parametrize(
    "shape,compact_shapes,padded_shapes",
    [
        ((32, 80), ((32, 4), (1, 128)), ((128, 4), (4, 128))),
        ((3, 16, 80), ((48, 4), (2, 128)), ((128, 4), (4, 128))),
        ((0, 80), ((0, 4), (0, 128)), ((0, 4), (0, 128))),
        ((16, 0), ((16, 0), (1, 0)), ((128, 0), (4, 0))),
    ],
)
@pytest.mark.parametrize("usage", ["rowwise", "columnwise", "both"])
@pytest.mark.parametrize("optimize_for_gemm", [False, True])
def test_scale_allocation_layout(shape, compact_shapes, padded_shapes, usage, optimize_for_gemm):
    """Native, Python, and zero allocations agree on the actual scale layout."""
    rowwise = usage in ("rowwise", "both")
    columnwise = usage in ("columnwise", "both")
    quantizer = _make_quantizer(rowwise, columnwise, False)
    quantizer.optimize_for_gemm = optimize_for_gemm
    expected_shapes = padded_shapes if optimize_for_gemm else compact_shapes
    specs = quantizer.inner_tensor_specs(shape)
    empty = quantizer.make_empty(shape, dtype=torch.bfloat16, device="cuda")
    quantized = quantizer(torch.zeros(shape, dtype=torch.bfloat16, device="cuda"))
    empty._quantizer.optimize_for_gemm = not optimize_for_gemm
    zeros = empty.new_zeros(shape)

    for tensor in (empty, quantized, zeros):
        assert tensor._with_gemm_swizzled_scales == optimize_for_gemm
        for direction, enabled, expected in zip(
            ("rowwise", "columnwise"), (rowwise, columnwise), expected_shapes
        ):
            scale_name = f"_{direction}_scale_inv"
            scales = getattr(tensor, scale_name)
            if enabled:
                assert scales.shape == expected
                assert specs[scale_name] == (expected, torch.uint8)
            else:
                assert scales is None
                assert scale_name not in specs
    torch.testing.assert_close(
        zeros.dequantize(), torch.zeros(shape, dtype=torch.bfloat16, device="cuda"), rtol=0, atol=0
    )


@pytest.mark.skipif(not recipe_available, reason=reason_for_no_recipe)
@pytest.mark.parametrize("usage", ["rowwise", "columnwise", "both"])
def test_requantize_reuses_output_across_scale_layouts(usage):
    """Reusing an output across swizzle transitions resizes its scale buffers."""
    quantizer = _make_quantizer(usage != "columnwise", usage != "rowwise", False)
    source = torch.randn((96, 80), dtype=torch.bfloat16, device="cuda")
    output = quantizer(source)
    for optimize_for_gemm in (True, False):
        quantizer.optimize_for_gemm = optimize_for_gemm
        reference = quantizer(source)
        assert quantizer.quantize(source, out=output) is output
        assert output._with_gemm_swizzled_scales == optimize_for_gemm
        for direction in ("rowwise", "columnwise"):
            scales = getattr(output, f"_{direction}_scale_inv")
            expected_scales = getattr(reference, f"_{direction}_scale_inv")
            if scales is not None:
                assert scales.shape == expected_scales.shape
        torch.testing.assert_close(output.dequantize(), reference.dequantize(), rtol=0, atol=0)


@pytest.mark.skipif(not recipe_available, reason=reason_for_no_recipe)
@pytest.mark.parametrize(
    "shape,split_size",
    [((192, 80), 64), ((4, 16, 80), 2), ((0, 80), 32), ((4, 0, 80), 2), ((4, 32, 0), 2)],
)
@pytest.mark.parametrize("usage", ["rowwise", "columnwise", "both"])
def test_split_new_zeros_copy_compact_scales(shape, split_size, usage):
    """FSDP shard creation and allocation preserve matching compact scale shapes."""
    quantizer = _make_quantizer(usage != "columnwise", usage != "rowwise", False)
    source = torch.randn(shape, dtype=torch.bfloat16, device="cuda")
    tensor = quantizer(source)
    pieces = torch.split(tensor, split_size, dim=0)
    source_pieces = torch.split(source, split_size, dim=0)
    assert len(pieces) == len(source_pieces)
    for piece, source_piece in zip(pieces, source_pieces):
        assert isinstance(piece, MXFP8Tensor)
        reference = quantizer(source_piece)
        copied = piece.new_zeros(piece.shape)
        copied.copy_(piece)
        for direction in ("rowwise", "columnwise"):
            scales = getattr(piece, f"_{direction}_scale_inv")
            if scales is not None:
                assert scales.shape == getattr(reference, f"_{direction}_scale_inv").shape
                assert scales.shape == getattr(copied, f"_{direction}_scale_inv").shape
                assert (
                    scales.untyped_storage().data_ptr()
                    == getattr(tensor, f"_{direction}_scale_inv").untyped_storage().data_ptr()
                )
        torch.testing.assert_close(piece.dequantize(), reference.dequantize(), rtol=0, atol=0)
        torch.testing.assert_close(copied.dequantize(), reference.dequantize(), rtol=0, atol=0)


@pytest.mark.skipif(not recipe_available, reason=reason_for_no_recipe)
def test_rowwise_split_without_block_alignment():
    """Rowwise scaling does not require shards to contain complete columnwise blocks."""
    quantizer = _make_quantizer(True, False, False)
    source = torch.randn((4, 3, 80), dtype=torch.bfloat16, device="cuda")
    pieces = torch.split(quantizer(source), 2, dim=0)
    for piece, reference in zip(pieces, source.split(2, dim=0)):
        assert isinstance(piece, MXFP8Tensor)
        assert piece._rowwise_scale_inv.shape == (6, 4)
        torch.testing.assert_close(
            piece.dequantize(), quantizer(reference).dequantize(), rtol=0, atol=0
        )


@pytest.mark.skipif(not recipe_available, reason=reason_for_no_recipe)
def test_split_removes_legacy_outer_padding():
    """Splitting legacy padded tensors produces ordinary compact shards."""
    source = torch.randn((96, 80), dtype=torch.bfloat16, device="cuda")
    tensor, _ = _make_output(
        source.shape,
        {"rowwise": (128, 4), "columnwise": (4, 128)},
        True,
        True,
        False,
    )
    tensor.quantize_(source)
    pieces = torch.split(tensor, 32, dim=0)
    assert len(pieces) == 3
    for piece, source_piece in zip(pieces, source.split(32, dim=0)):
        assert piece._rowwise_scale_inv.shape == (32, 4)
        assert piece._columnwise_scale_inv.shape == (1, 128)
        reference = tensor._quantizer(source_piece)
        torch.testing.assert_close(piece.dequantize(), reference.dequantize(), rtol=0, atol=0)
        copied = piece.new_zeros(piece.shape)
        copied.copy_(piece)
        torch.testing.assert_close(copied.dequantize(), reference.dequantize(), rtol=0, atol=0)


@pytest.mark.skipif(not recipe_available, reason=reason_for_no_recipe)
@pytest.mark.parametrize("usage", ["rowwise", "columnwise", "both"])
@pytest.mark.parametrize("map_location", ["cpu", "cuda"])
@pytest.mark.parametrize("optimize_for_gemm", [False, True])
def test_legacy_checkpoint_scale_layout(usage, map_location, optimize_for_gemm):
    """Legacy checkpoints load into ordinary parameters without changing copy behavior."""
    shape = (3, 16, 80)
    quantizer = _make_quantizer(usage != "columnwise", usage != "rowwise", False)
    quantizer.optimize_for_gemm = optimize_for_gemm
    tensor = quantizer(torch.randn(shape, dtype=torch.bfloat16, device="cuda"))
    if not optimize_for_gemm:
        for direction in ("rowwise", "columnwise"):
            scale_name = f"_{direction}_scale_inv"
            scales = getattr(tensor, scale_name)
            if scales is not None:
                padded = torch.zeros(
                    quantizer.get_scale_shape(shape, columnwise=direction == "columnwise"),
                    dtype=scales.dtype,
                    device=scales.device,
                )
                padded[: scales.shape[0]].copy_(scales)
                setattr(tensor, scale_name, padded)

    checkpoint = io.BytesIO()
    torch.save({"weight": tensor}, checkpoint)
    checkpoint.seek(0)
    state_dict = torch.load(checkpoint, map_location=map_location, weights_only=False)
    rebuilt = MXFP8Tensor._make_in_reduce_ex(*tensor.__reduce_ex__(4)[1])
    module = torch.nn.Module()
    module.register_parameter(
        "weight", torch.nn.Parameter(quantizer.make_empty(shape, dtype=tensor.dtype, device="cuda"))
    )
    module.load_state_dict(state_dict, assign=False)

    assert state_dict["weight"].device.type == map_location
    for output in (state_dict["weight"], rebuilt, module.weight):
        assert output._with_gemm_swizzled_scales == optimize_for_gemm
        for direction in ("rowwise", "columnwise"):
            data = getattr(output, f"_{direction}_data")
            scales = getattr(output, f"_{direction}_scale_inv")
            if data is None:
                assert scales is None
                continue
            expected_shape = quantizer.get_scale_shape(
                shape, columnwise=direction == "columnwise", pad_outer_dim=optimize_for_gemm
            )
            assert scales.shape == expected_shape
            torch.testing.assert_close(
                data, getattr(tensor, f"_{direction}_data").to(data.device), rtol=0, atol=0
            )
            torch.testing.assert_close(
                scales,
                getattr(tensor, f"_{direction}_scale_inv")[: expected_shape[0]].to(scales.device),
                rtol=0,
                atol=0,
            )
    torch.testing.assert_close(module.weight.dequantize(), tensor.dequantize(), rtol=0, atol=0)


@pytest.mark.skipif(not recipe_available, reason=reason_for_no_recipe)
@pytest.mark.parametrize("usage", ["rowwise", "columnwise", "both"])
@pytest.mark.parametrize("legacy_padding", [False, True])
def test_fsdp_gather_keeps_compact_scale_buffers(usage, legacy_padding, monkeypatch):
    """FSDP hooks and storage reconstruction retain the gathered compact buffers."""
    rowwise = usage != "columnwise"
    columnwise = usage != "rowwise"
    quantizer = _make_quantizer(rowwise, columnwise, False)
    source = torch.randn((32, 80), dtype=torch.bfloat16, device="cuda")
    if legacy_padding:
        tensor, _ = _make_output(
            source.shape,
            {"rowwise": (128, 4), "columnwise": (4, 128)},
            rowwise,
            columnwise,
            False,
        )
        tensor.quantize_(source)
    else:
        tensor = quantizer(source)
    param_group = SimpleNamespace(
        _reshard_after_forward=usage == "columnwise", _training_state=TrainingState.PRE_BACKWARD
    )
    monkeypatch.setattr(
        "transformer_engine.pytorch.distributed._get_module_fsdp_state",
        lambda module: SimpleNamespace(_fsdp_param_group=param_group),
    )
    buffers, metadata = tensor.fsdp_pre_all_gather(None, tensor.shape, tensor.stride(), None, None)
    storage_buffers, storage_metadata = tensor.fsdp_extract_buffers()
    for buffer, storage_buffer in zip(buffers, storage_buffers):
        torch.testing.assert_close(buffer, storage_buffer, rtol=0, atol=0)
    gathered = tuple(torch.cat((buffer, buffer), dim=0) for buffer in buffers)
    output, retained = tensor.fsdp_post_all_gather(gathered, metadata, tensor.dtype)
    assert retained is gathered
    reused, _ = tensor.fsdp_post_all_gather(gathered, metadata, tensor.dtype, out=output)
    assert reused is output
    for name, buffer in zip(storage_metadata["field_names"], gathered):
        assert getattr(output, name) is buffer
    reference = quantizer(torch.cat((source, source), dim=0)).dequantize()
    torch.testing.assert_close(output.dequantize(), reference, rtol=0, atol=0)

    storage_output = quantizer.make_empty((64, 80), dtype=tensor.dtype, device="cuda")
    storage_output.fsdp_assign_gathered(gathered, storage_metadata)
    for name, buffer in zip(storage_metadata["field_names"], gathered):
        assert getattr(storage_output, name) is buffer
    torch.testing.assert_close(storage_output.dequantize(), reference, rtol=0, atol=0)
    shard = torch.split(output, 32, dim=0)[0]
    shard.new_zeros(shard.shape).copy_(shard)


@pytest.mark.skipif(not recipe_available, reason=reason_for_no_recipe)
@pytest.mark.parametrize("operation", ["multi_tensor_quantize", "split_bulk", "split_individual"])
@pytest.mark.parametrize("usage", ["rowwise", "columnwise", "both"])
@pytest.mark.parametrize("optimize_for_gemm", [False, True])
def test_batched_quantization_scale_shapes(operation, usage, optimize_for_gemm):
    """Batched ordinary tensors use the same scale extents as single allocations."""
    quantizers = [
        _make_quantizer(usage != "columnwise", usage != "rowwise", False) for _ in range(2)
    ]
    for quantizer in quantizers:
        quantizer.optimize_for_gemm = optimize_for_gemm
    inputs = [torch.randn((rows, 80), dtype=torch.bfloat16, device="cuda") for rows in (64, 192)]
    if operation == "multi_tensor_quantize":
        outputs = tex.multi_tensor_quantize(inputs, quantizers)
    else:
        outputs = tex.split_quantize(
            torch.cat(inputs),
            [source.shape[0] for source in inputs],
            quantizers,
            disable_bulk_allocation=operation == "split_individual",
        )
    for output, quantizer, source in zip(outputs, quantizers, inputs):
        reference = quantizer(source)
        assert output._with_gemm_swizzled_scales == optimize_for_gemm
        for direction in ("rowwise", "columnwise"):
            scales = getattr(output, f"_{direction}_scale_inv")
            if scales is not None:
                assert scales.shape == getattr(reference, f"_{direction}_scale_inv").shape
        torch.testing.assert_close(
            output.dequantize(dtype=source.dtype), reference.dequantize(), rtol=0, atol=0
        )
