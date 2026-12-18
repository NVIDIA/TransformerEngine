# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

import pytest
import torch

import transformer_engine.pytorch as te
import transformer_engine_torch as tex
from transformer_engine_torch import multi_tensor_compute_scale_inv_e8m0
from transformer_engine.pytorch import is_mxfp8_available
from transformer_engine.pytorch.custom_recipes.reference_nvfp4 import cast_to_fp4x2
from transformer_engine.pytorch.optimizers.multi_tensor_apply import multi_tensor_applier


mxfp8_available, reason_for_no_mxfp8 = is_mxfp8_available(return_reason=True)


def compute_partial_amax_reference(inp, amax_rowwise, amax_colwise, h, w, start_offset):
    n = inp.view(-1).size(0)
    if n == h * w:
        full = inp.view(-1)
    else:
        full = torch.zeros(h * w, dtype=inp.dtype, device=inp.device)
        full[start_offset : start_offset + n].copy_(inp)
    full = torch.abs(full)
    _amax_rowwise, _ = torch.max(full.view(h, w // 32, 32), dim=2)
    amax_rowwise[:h, : (w // 32)].copy_(_amax_rowwise)
    _amax_colwise, _ = torch.max(full.view(h // 32, 32, w), dim=1)
    amax_colwise[: (h // 32), :w].copy_(_amax_colwise)


def partial_cast_reference(
    inp, rowwise_out, colwise_out, rowwise_inv_scale, colwise_inv_scale, h, w, start_offset
):
    rowwise_scale = ((254 - rowwise_inv_scale.int()) * 2**23).view(torch.float32)
    colwise_scale = ((254 - colwise_inv_scale.int()) * 2**23).view(torch.float32)
    n = inp.view(-1).size(0)
    if n == h * w:
        full = inp
    else:
        full = torch.empty(h * w, dtype=inp.dtype, device=inp.device)
        full[start_offset : start_offset + n].copy_(inp)
    full = full.float()
    rowwise_scale = rowwise_scale[:h, : (w // 32)].contiguous().float()
    colwise_scale = colwise_scale[: (h // 32), :w].contiguous().float()
    scaled = (full.view(-1, 32) * rowwise_scale.view(-1, 1)).view(-1)
    rowwise_out.copy_(
        scaled[start_offset : start_offset + n].to(torch.float8_e4m3fn).view(rowwise_out.dtype)
    )
    scaled = (full.view(h // 32, 32, w) * colwise_scale.view(h // 32, 1, w)).view(-1)
    colwise_out.copy_(
        scaled[start_offset : start_offset + n].to(torch.float8_e4m3fn).view(colwise_out.dtype)
    )


def run_one_case(n, h, w, start_offset):
    inp = torch.randn(n, dtype=torch.bfloat16, device="cuda")

    rowwise_padding = [128, 4]
    colwise_padding = [4, 128]

    def _pad(x, padding):
        return (x + padding - 1) // padding * padding

    rowwise_shape = [_pad(h, rowwise_padding[0]), _pad(w // 32, rowwise_padding[1])]
    colwise_shape = [_pad(h // 32, colwise_padding[0]), _pad(w, colwise_padding[1])]

    # Partial amax cuda kernel
    amax_rowwise = torch.zeros(*rowwise_shape, dtype=inp.dtype, device=inp.device)
    amax_colwise = torch.zeros(*colwise_shape, dtype=inp.dtype, device=inp.device)
    tex.mxfp8_scaling_compute_partial_amax(inp, amax_rowwise, amax_colwise, h, w, start_offset)

    # Partial amax pytorch reference
    amax_rowwise_ref = torch.zeros(*rowwise_shape, dtype=inp.dtype, device=inp.device)
    amax_colwise_ref = torch.zeros(*colwise_shape, dtype=inp.dtype, device=inp.device)
    compute_partial_amax_reference(inp, amax_rowwise_ref, amax_colwise_ref, h, w, start_offset)

    # Check partial amax
    torch.testing.assert_close(amax_rowwise, amax_rowwise_ref, atol=0, rtol=0)
    torch.testing.assert_close(amax_colwise, amax_colwise_ref, atol=0, rtol=0)

    # Calculate scales and scale_invs
    scale_inv_rowwise = torch.empty_like(amax_rowwise).to(torch.uint8)
    scale_inv_colwise = torch.empty_like(amax_colwise).to(torch.uint8)
    multi_tensor_applier(
        multi_tensor_compute_scale_inv_e8m0,
        None,
        [
            [amax_rowwise, amax_colwise],
            [scale_inv_rowwise, scale_inv_colwise],
        ],
    )

    # Partial cast cuda kernel
    output_rowwise = torch.empty_like(inp).to(torch.uint8)
    output_colwise = torch.empty_like(inp).to(torch.uint8)
    tex.mxfp8_scaling_partial_cast(
        inp,
        output_rowwise,
        output_colwise,
        scale_inv_rowwise,
        scale_inv_colwise,
        h,
        w,
        start_offset,
    )

    # Partial cast pytorch reference
    output_rowwise_ref = torch.empty_like(inp).to(torch.uint8)
    output_colwise_ref = torch.empty_like(inp).to(torch.uint8)
    partial_cast_reference(
        inp,
        output_rowwise_ref,
        output_colwise_ref,
        scale_inv_rowwise,
        scale_inv_colwise,
        h,
        w,
        start_offset,
    )

    # Check partial cast results
    torch.testing.assert_close(output_rowwise, output_rowwise_ref, atol=0, rtol=0)
    torch.testing.assert_close(output_colwise, output_colwise_ref, atol=0, rtol=0)


@pytest.mark.skipif(not mxfp8_available, reason=reason_for_no_mxfp8)
def test_mxfp8_scaling_partial_cast():
    torch.cuda.manual_seed(1234)

    run_one_case(0, 64, 64, 0)
    run_one_case(3, 32, 64, 31)
    run_one_case(64 * 64 - 2, 64, 64, 1)
    run_one_case(16384 * 6144, 16384, 6144, 0)
    run_one_case(32768, 256, 128, 0)
    run_one_case(131072, 768, 256, 0)
    run_one_case(65536, 768, 256, 131072)
    run_one_case(98304, 128, 768, 0)


@pytest.mark.skipif(not mxfp8_available, reason=reason_for_no_mxfp8)
@pytest.mark.parametrize("with_columnwise", [False, True])
@pytest.mark.parametrize(
    "h,w,bounds",
    [
        # Shard boundaries inside a row, on a row, and on a 32-row tile.
        (256, 384, [0, 5, 384 * 31 + 7, 384 * 64, 384 * 64 + 1, 384 * 200 + 100, 256 * 384]),
        # Shards inside one row tile, an empty shard, and one shard across many tiles.
        (128, 2048, [0, 0, 100, 2048 * 32, 2048 * 33 - 1, 128 * 2048]),
        # Columns that do not fill a 128-column tile.
        (64, 96, [0, 1000, 64 * 96]),
    ],
)
def test_mxfp8_partial_kernels_sharded(h, w, bounds, with_columnwise):
    """Each rank's shard writes the amaxes of every matrix row, zero outside the shard, and
    leaves the padding and the output outside the shard untouched."""
    torch.cuda.manual_seed(1234)
    full = torch.randn(h * w, dtype=torch.bfloat16, device="cuda")
    blocks_x = (w + 127) // 128
    sentinel = 7.0

    def _pad(x, padding):
        return (x + padding - 1) // padding * padding

    row_shape = [_pad(h, 128), _pad(w // 32, 4)]
    col_shape = [_pad(h // 32, 4), _pad(w, 128)]
    scales = torch.randint(110, 135, row_shape, dtype=torch.uint8, device="cuda")
    col_scales = torch.randint(110, 135, col_shape, dtype=torch.uint8, device="cuda")
    for start, end in zip(bounds[:-1], bounds[1:]):
        inp = full[start:end]
        row = torch.full(row_shape, sentinel, dtype=inp.dtype, device="cuda")
        col = torch.full(col_shape, sentinel, dtype=inp.dtype, device="cuda")
        omitted = col.flatten()[:0].view(0, 0)
        tex.mxfp8_scaling_compute_partial_amax(
            inp, row, col if with_columnwise else omitted, h, w, start
        )

        row_ref = torch.full_like(row, sentinel)
        col_ref = torch.full_like(col, sentinel)
        row_ref[:h, : blocks_x * 4] = 0
        col_ref[: h // 32, : blocks_x * 128] = 0
        compute_partial_amax_reference(inp, row_ref, col_ref, h, w, start)
        torch.testing.assert_close(row, row_ref, atol=0, rtol=0)
        if with_columnwise:
            torch.testing.assert_close(col, col_ref, atol=0, rtol=0)
        else:
            assert (col == sentinel).all()

        out_row_full = torch.full((h * w,), 0x5A, dtype=torch.uint8, device="cuda")
        out_col_full = torch.full_like(out_row_full, 0x5A)
        out_row, out_col = out_row_full[start:end], out_col_full[start:end]
        tex.mxfp8_scaling_partial_cast(
            inp,
            out_row,
            out_col if with_columnwise else out_col[:0],
            scales,
            col_scales if with_columnwise else omitted,
            h,
            w,
            start,
        )
        out_row_ref, out_col_ref = torch.empty_like(out_row), torch.empty_like(out_col)
        partial_cast_reference(inp, out_row_ref, out_col_ref, scales, col_scales, h, w, start)
        torch.testing.assert_close(out_row, out_row_ref, atol=0, rtol=0)
        if with_columnwise:
            torch.testing.assert_close(out_col, out_col_ref, atol=0, rtol=0)
        else:
            assert (out_col == 0x5A).all()
        for out_full in (out_row_full, out_col_full):
            assert (out_full[:start] == 0x5A).all() and (out_full[end:] == 0x5A).all()


def test_block_scaling_partial_cast():
    """The adapter casts into a standalone output shard using strided scales."""
    h, w, start_offset, n = 132, 130, 127, 395
    inp = torch.linspace(-3, 3, n, device="cuda", dtype=torch.bfloat16)
    # Exercise the adapter's handling of the strided scale matrices supported by its API.
    scale = torch.arange(1, 5, device="cuda", dtype=torch.float32).reshape(2, 2).T
    output = torch.empty(n, device="cuda", dtype=torch.uint8)
    tex.fp8_block_scaling_partial_cast(
        inp, output, scale, h, w, start_offset, 128, te.DType.kFloat8E5M2
    )
    indices = torch.arange(start_offset, start_offset + n, device="cuda")
    multipliers = scale[(indices // w) // 128, (indices % w) // 128]
    expected = (inp.float() * multipliers).to(torch.float8_e5m2).view(torch.uint8)
    torch.testing.assert_close(output, expected, rtol=0, atol=0)


@pytest.mark.skipif(not te.is_nvfp4_available(), reason="NVFP4 requires supported GPU and toolkit")
@pytest.mark.parametrize("batched", [False, True])
def test_nvfp4_partial_cast_encoded_scales(batched):
    """Both adapters pass expanded encoded scales and the global scale to the common API."""
    h, w, start_offset, n = 32, 64, 32, 1024
    inp = torch.linspace(-5, 5, n, device="cuda", dtype=torch.bfloat16)
    tile_scales = torch.tensor([[1, 2, 4, 1], [2, 4, 1, 2]], device="cuda", dtype=torch.float32)
    scales = tile_scales.repeat_interleave(16, dim=0).to(torch.float8_e4m3fn).view(torch.uint8)
    global_scale = torch.tensor([2.0], device="cuda")
    output = torch.empty(n // 2, device="cuda", dtype=torch.uint8)
    if batched:
        tex.nvfp4_2d_multi_tensor_partial_cast(
            [inp], [output], [scales], [global_scale], [h], [w], [start_offset], 16
        )
    else:
        with pytest.raises(RuntimeError, match="even element offset"):
            tex.nvfp4_2d_partial_cast(inp, output, scales, global_scale, h, w, start_offset + 1, 16)
        tex.nvfp4_2d_partial_cast(inp, output, scales, global_scale, h, w, start_offset, 16)
    indices = torch.arange(start_offset, start_offset + n, device="cuda")
    inverse_scales = tile_scales[(indices // w) // 16, (indices % w) // 16]
    scaled = inp.float() * 2.0 / inverse_scales
    expected = cast_to_fp4x2(scaled.view(1, -1)).flatten()
    torch.testing.assert_close(output, expected, rtol=0, atol=0)


@pytest.mark.skipif(not mxfp8_available, reason=reason_for_no_mxfp8)
@pytest.mark.parametrize("offset,length", [(0, 0), (31, 3), (1, 4094)])
@pytest.mark.parametrize("with_columnwise_scales", [False, True])
def test_rowwise_partial_kernels(offset, length, with_columnwise_scales):
    inp = torch.randn(length, device="cuda", dtype=torch.bfloat16)
    row = torch.zeros((128, 4), device="cuda", dtype=inp.dtype)
    ref = torch.zeros_like(row)
    col = torch.zeros((4, 128), device="cuda", dtype=inp.dtype)
    # The PyTorch extension must normalize empty views with backing storage.
    omitted = col.flatten()[:0].view(0, 0)
    tex.mxfp8_scaling_compute_partial_amax(inp, row, omitted, 64, 64, offset)
    tex.mxfp8_scaling_compute_partial_amax(inp, ref, col, 64, 64, offset)
    torch.testing.assert_close(row, ref, rtol=0, atol=0)
    scales = torch.full((128, 4), 127, dtype=torch.uint8, device="cuda")
    columnwise_scales = (
        torch.full((4, 128), 126, dtype=torch.uint8, device="cuda")
        if with_columnwise_scales
        else scales.flatten()[:0].view(0, 0)
    )
    out = torch.empty(length, dtype=torch.uint8, device="cuda")
    tex.mxfp8_scaling_partial_cast(inp, out, out[:0], scales, columnwise_scales, 64, 64, offset)
    torch.testing.assert_close(out, inp.to(torch.float8_e4m3fn).view(torch.uint8), rtol=0, atol=0)


@pytest.mark.skipif(not mxfp8_available, reason=reason_for_no_mxfp8)
def test_mxfp8_partial_cast_requires_columnwise_scales():
    inp = torch.randn(3, device="cuda", dtype=torch.bfloat16)
    row = torch.empty(3, device="cuda", dtype=torch.uint8)
    col = torch.empty_like(row)
    scales = torch.full((128, 4), 127, device="cuda", dtype=torch.uint8)
    with pytest.raises(RuntimeError, match="Columnwise output requires columnwise scales"):
        tex.mxfp8_scaling_partial_cast(
            inp, row, col, scales, scales.flatten()[:0].view(0, 0), 64, 64, 31
        )


def _nvfp4_transpose_reference(
    rowwise_data: torch.Tensor, rowwise_scale: torch.Tensor, M: int, K: int
):
    """Independent reference for packed NVFP4 2D data and scale transpose."""
    lo = rowwise_data & 0x0F
    hi = (rowwise_data >> 4) & 0x0F
    unpacked = torch.stack([lo, hi], dim=-1).reshape(M, K)
    transposed = unpacked.T.contiguous()
    expected_data = (transposed[:, 0::2] | (transposed[:, 1::2] << 4)).contiguous()

    m_tiles = (M + 15) // 16
    k_tiles = (K + 15) // 16
    k_padded = ((K + 127) // 128) * 128
    m_stride = ((m_tiles + 3) // 4) * 4
    expected_scale = torch.zeros(
        (k_padded, m_stride), dtype=torch.uint8, device=rowwise_scale.device
    )
    tile_scales = rowwise_scale[: m_tiles * 16 : 16, :k_tiles]  # [m_tiles, k_tiles]
    expanded = tile_scales.T.repeat_interleave(16, dim=0)  # [k_tiles * 16, m_tiles]
    expected_scale[: expanded.shape[0], :m_tiles] = expanded
    return expected_data, expected_scale


@pytest.mark.skipif(not te.is_nvfp4_available(), reason="NVFP4 requires supported GPU and toolkit")
def test_nvfp4_2d_multi_tensor_global_amax_and_fused_scale():
    """Verify multi-CTA vectorized global_amax and vec4/scalar fused_scale across boundary cases."""
    torch.manual_seed(2026)

    # Exceed kMaxGlobalAmaxTensors (128) and include >65536-element tensors (multi-CTA path),
    # all-zero tensors, odd lengths, and misaligned float slices.
    backing = torch.rand(64, dtype=torch.float32, device="cuda") * 5.0
    block_amaxes = [
        torch.rand(512, 300, dtype=torch.float32, device="cuda") * 3.0,  # 153,600 (multi-CTA)
        torch.zeros(512, 300, dtype=torch.float32, device="cuda"),  # multi-CTA all-zero
        torch.rand(1024, 256, dtype=torch.float32, device="cuda") * 7.0,  # 262,144 (multi-CTA)
        torch.zeros(16, 16, dtype=torch.float32, device="cuda"),  # single-CTA all-zero
        backing[1:18].view(1, 17),  # 1-float misaligned, odd length
        backing[2:25].view(1, 23),  # 2-float misaligned
        backing[3:10].view(1, 7),  # 3-float misaligned
    ]
    # Place clear outliers in the middle and tail of the multi-CTA buffers.
    block_amaxes[0][255, 299] = 42.5
    block_amaxes[2][1023, 255] = 99.25
    for i in range(130):
        tr = 1 + (i % 7)
        tc = 1 + ((i * 3) % 13)
        block_amaxes.append(torch.rand(tr, tc, dtype=torch.float32, device="cuda") * (i + 1))

    # Pre-poison outputs to ensure stale values are overwritten even for multi-CTA/all-zero cases.
    global_amaxes = [
        torch.full((1,), 9999.0, dtype=torch.float32, device="cuda") for _ in block_amaxes
    ]
    tex.nvfp4_2d_multi_tensor_global_amax(block_amaxes, global_amaxes)
    for idx, (ba, ga) in enumerate(zip(block_amaxes, global_amaxes)):
        expected = ba.amax().reshape(1)
        torch.testing.assert_close(
            ga, expected, rtol=0, atol=0, msg=f"global_amax mismatch at {idx}"
        )

    # Test fused_scale across >64 tensors covering vec16 (stride%16==0, full & partial tile_cols),
    # vec4 (stride%4==0, partial tile_cols, padded rows), and scalar fallback (stride%4!=0).
    # Include enough large tensors in the first batch to exceed the SM-occupancy threshold so
    # vec_mode == 2 (vec16) is exercised alongside the second small batch (vec_mode == 1 fallback).
    scale_cases = [
        (512, 512, 8192, 512),  # large vec16 full
        (512, 502, 8192, 512),  # large vec16 with tile_cols < scale_stride
        (512, 512, 8192, 512),
        (512, 506, 8192, 512),
        (512, 512, 8192, 512),
        (512, 499, 8192, 512),
        (512, 512, 8192, 512),
        (512, 500, 8192, 512),
    ] + [
        (3, 6, 128, 8),  # vec4 with tile_cols=6 < scale_stride=8 and padded rows
        (16, 32, 256, 32),  # vec16 interior (demoted to vec4 in small second batch)
        (16, 22, 256, 32),  # vec16 with tile_cols=22 < scale_stride=32
        (8, 48, 256, 48),  # vec16 multi-group
        (3, 5, 128, 5),  # scalar fallback (scale_stride % 4 != 0)
        (2, 3, 64, 3),  # scalar fallback with rows_padded < 128
        (4, 1, 128, 4),  # vec4 with 1 valid col, 3 zero-padded cols
    ] * 10  # 78 tensors > kMaxScaleTensors (64)
    ba_list, ga_list, ts_list, ta_list = [], [], [], []
    ref_ts_list, ref_ta_list = [], []
    for idx, (tr, tc, rp, stride) in enumerate(scale_cases):
        ba = torch.rand(tr, tc, dtype=torch.float32, device="cuda") * (0.5 + idx)
        if idx % 7 == 0:
            ba.zero_()
        ga = ba.amax().reshape(1)
        ts = torch.full((rp, stride), 0xA5, dtype=torch.uint8, device="cuda")
        ta = torch.full((1,), -1.0, dtype=torch.float32, device="cuda")
        ref_ts = torch.full((rp, stride), 0xA5, dtype=torch.uint8, device="cuda")
        ref_ta = torch.full((1,), -1.0, dtype=torch.float32, device="cuda")
        tex.nvfp4_fused_scale(ba, ga, ref_ts, ref_ta, tr, tc, rp, 16, te.DType.kFloat8E4M3)
        ba_list.append(ba)
        ga_list.append(ga)
        ts_list.append(ts)
        ta_list.append(ta)
        ref_ts_list.append(ref_ts)
        ref_ta_list.append(ref_ta)

    tex.nvfp4_2d_multi_tensor_fused_scale(
        ba_list, ga_list, ts_list, ta_list, 16, te.DType.kFloat8E4M3
    )
    for idx, (ts, ta, rts, rta) in enumerate(zip(ts_list, ta_list, ref_ts_list, ref_ta_list)):
        torch.testing.assert_close(ts, rts, rtol=0, atol=0, msg=f"fused_scale mismatch at {idx}")
        torch.testing.assert_close(ta, rta, rtol=0, atol=0, msg=f"target_amax mismatch at {idx}")


@pytest.mark.skipif(not te.is_nvfp4_available(), reason="NVFP4 requires supported GPU and toolkit")
def test_nvfp4_2d_multi_tensor_transpose():
    """Verify fused 32-bit multi-tensor NVFP4 2D transpose (data, scales, amax, fallback, graph)."""
    torch.manual_seed(2027)

    # Mix large interior/boundary shapes, vec16/vec4 scale strides crossing 128x32 scale CTA
    # boundaries, K_padded > K shapes, and M%8!=0 / K%8!=0 fallback shapes; >64 tensors total to
    # span multiple data and scale transpose launches.
    shapes = [
        (256, 512),
        (512, 256),
        (3072, 1024),
        (2560, 2048),  # 160x128 scale tiles (crosses 128x32 scale CTA boundary, vec16)
        (2112, 1024),  # 132x64 scale tiles (scale_out_stride=132: vec4, not vec16)
        (272, 288),  # multi-256-tile boundary with M%32 != 0, K%32 != 0
        (136, 152),  # M%8==0, K%8==0, not multiple of 16
        (48, 64),  # K_padded (128) > K (64)
        (40, 96),  # non-multiple-of-16 M and K_padded > K
        (16, 16),
        (12, 20),  # fallback path (M%8 != 0, K%8 != 0)
        (36, 28),  # fallback path
        (128, 128),
    ] * 6  # 78 tensors > kMaxScaleTransposeTensors (64)

    row_data, col_data = [], []
    row_scale, col_scale = [], []
    amax_row, amax_col = [], []
    M_list, K_list = [], []
    for idx, (M, K) in enumerate(shapes):
        rd = torch.randint(0, 256, (M, K // 2), dtype=torch.uint8, device="cuda")
        cd = torch.full((K, M // 2), 0x5A, dtype=torch.uint8, device="cuda")
        m_tiles = (M + 15) // 16
        k_tiles = (K + 15) // 16
        m_padded = ((M + 127) // 128) * 128
        k_padded = ((K + 127) // 128) * 128
        k_stride = ((k_tiles + 3) // 4) * 4
        m_stride = ((m_tiles + 3) // 4) * 4
        tile_vals = torch.randint(1, 255, (m_tiles, k_tiles), dtype=torch.uint8, device="cuda")
        rs = torch.zeros((m_padded, k_stride), dtype=torch.uint8, device="cuda")
        rs[: m_tiles * 16, :k_tiles] = tile_vals.repeat_interleave(16, dim=0)
        cs = torch.full((k_padded, m_stride), 0xA5, dtype=torch.uint8, device="cuda")
        row_data.append(rd)
        col_data.append(cd)
        row_scale.append(rs)
        col_scale.append(cs)
        M_list.append(M)
        K_list.append(K)
        if idx % 5 == 0:
            amax_row.append(None)
            amax_col.append(None)
        else:
            amax_row.append(torch.tensor([float(idx) + 0.25], dtype=torch.float32, device="cuda"))
            amax_col.append(torch.full((1,), -99.0, dtype=torch.float32, device="cuda"))

    # 1. Fused multi-tensor call with optional amaxes (including mixed None entries).
    tex.nvfp4_2d_multi_tensor_transpose(
        row_data, col_data, row_scale, col_scale, M_list, K_list, amax_row, amax_col
    )
    for idx, (rd, cd, rs, cs, ar, ac, M, K) in enumerate(
        zip(row_data, col_data, row_scale, col_scale, amax_row, amax_col, M_list, K_list)
    ):
        exp_data, exp_scale = _nvfp4_transpose_reference(rd, rs, M, K)
        m_tiles = (M + 15) // 16
        torch.testing.assert_close(
            cd, exp_data, rtol=0, atol=0, msg=f"data mismatch at {idx} ({M}x{K})"
        )
        torch.testing.assert_close(
            cs[:, :m_tiles],
            exp_scale[:, :m_tiles],
            rtol=0,
            atol=0,
            msg=f"scale mismatch at {idx} ({M}x{K})",
        )
        if ar is not None:
            torch.testing.assert_close(ac, ar, rtol=0, atol=0, msg=f"amax mismatch at {idx}")

    # 2. Backward-compatible 6-argument call without amax lists.
    for cd, cs in zip(col_data, col_scale):
        cd.fill_(0x3C)
        cs.fill_(0xC3)
    tex.nvfp4_2d_multi_tensor_transpose(row_data, col_data, row_scale, col_scale, M_list, K_list)
    for idx, (rd, cd, rs, cs, M, K) in enumerate(
        zip(row_data, col_data, row_scale, col_scale, M_list, K_list)
    ):
        exp_data, exp_scale = _nvfp4_transpose_reference(rd, rs, M, K)
        m_tiles = (M + 15) // 16
        torch.testing.assert_close(cd, exp_data, rtol=0, atol=0)
        torch.testing.assert_close(cs[:, :m_tiles], exp_scale[:, :m_tiles], rtol=0, atol=0)

    # 3. CUDA graph capture and replay with in-place updates.
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        tex.nvfp4_2d_multi_tensor_transpose(
            row_data, col_data, row_scale, col_scale, M_list, K_list, amax_row, amax_col
        )
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        tex.nvfp4_2d_multi_tensor_transpose(
            row_data, col_data, row_scale, col_scale, M_list, K_list, amax_row, amax_col
        )

    for idx, (rd, rs, ar, M, K) in enumerate(zip(row_data, row_scale, amax_row, M_list, K_list)):
        rd.random_(0, 256)
        m_tiles = (M + 15) // 16
        k_tiles = (K + 15) // 16
        tile_vals = torch.randint(1, 255, (m_tiles, k_tiles), dtype=torch.uint8, device="cuda")
        rs[: m_tiles * 16, :k_tiles] = tile_vals.repeat_interleave(16, dim=0)
        if ar is not None:
            ar.fill_(float(idx) + 10.5)
    graph.replay()
    torch.cuda.synchronize()
    for idx, (rd, cd, rs, cs, ar, ac, M, K) in enumerate(
        zip(row_data, col_data, row_scale, col_scale, amax_row, amax_col, M_list, K_list)
    ):
        exp_data, exp_scale = _nvfp4_transpose_reference(rd, rs, M, K)
        m_tiles = (M + 15) // 16
        torch.testing.assert_close(cd, exp_data, rtol=0, atol=0)
        torch.testing.assert_close(cs[:, :m_tiles], exp_scale[:, :m_tiles], rtol=0, atol=0)
        if ar is not None:
            torch.testing.assert_close(ac, ar, rtol=0, atol=0)


@pytest.mark.skipif(not te.is_nvfp4_available(), reason="NVFP4 requires supported GPU and toolkit")
@pytest.mark.parametrize(
    "inp_dtype,cast_dtype,ref_dtype",
    [
        (torch.float32, te.DType.kBFloat16, torch.bfloat16),
        (torch.bfloat16, te.DType.kBFloat16, torch.bfloat16),
    ],
)
def test_nvfp4_2d_multi_tensor_partial_amax_and_cast_large_batch(inp_dtype, cast_dtype, ref_dtype):
    """Verify multi-launch partial_amax (>64) and partial_cast (>48) against per-tensor refs."""
    torch.manual_seed(2028)

    # 16 shard patterns repeated 5x = 80 same-dtype shards (> kMaxAmaxTensors=64 and
    # > kMaxCastTensors=48), placing empty shards at launch boundaries (0, 48, 64) and
    # mixing cut tiles, odd shard lengths, non-multiple-of-16 shapes, and misaligned offsets
    # across both the first and second launches of each kernel.
    shard_specs = [
        (32, 32, 0, 0),  # empty shard (hits indices 0, 48, 64)
        (32, 32, 0, 1024),  # full matrix, vec load + vec4 store
        (48, 32, 10, 700),  # cut tiles at start and end
        (64, 48, 48 * 17 + 6, 48 * 18 - 4),  # first_tile_row=1, cut + interior full tiles
        (32, 48, 48 * 16 + 2, 48 * 15 - 3),  # odd length, first_tile_row=1, cut tiles
        (20, 20, 4, 300),  # non-multiple-of-16 H & W (w%4==0, w%8!=0)
        (25, 18, 2, 220),  # odd H, w%4!=0 (scalar load & store)
        (48, 32, 16, 0),  # empty shard with non-zero even start_offset
        (64, 64, 64 * 32, 64 * 32),  # exact tile-row boundary, first_tile_row=2
        (48, 32, 32 * 16 + 8, 24),  # tiny shard within one cut tile row
        (32, 32, 2, 1020),  # misaligned start_offset=2 (out_base % 4 != 0)
        (36, 24, 24 * 16 + 4, 24 * 18 - 5),  # non-multiple-of-16 H & W, odd length
        (16, 16, 6, 10),  # single tile cut on both ends
        (40, 32, 32 * 33 + 12, 32 * 6 - 10),  # tail shard ending at non-multiple-of-16 H edge
        (32, 36, 36 * 15 + 14, 36 * 16 + 10),  # w%4==0, w%8!=0 crossing tile-row boundary
        (64, 32, 32 * 31 + 14, 32 * 17 + 3),  # odd length at launch-0 tail (indices 47, 63)
    ] * 5  # 80 shards

    inp_list = []
    amax_list, ref_amax_list = [], []
    out_list, ref_out_list = [], []
    scale_list, global_scale_list = [], []
    h_list, w_list, start_list = [], [], []

    for idx, (h, w, start, length) in enumerate(shard_specs):
        inp = torch.randn(length, dtype=inp_dtype, device="cuda") * (0.5 + (idx % 7))
        ref_inp = inp.to(ref_dtype)
        tile_rows = (h + 15) // 16
        tile_cols = (w + 15) // 16
        amax = torch.zeros((tile_rows, tile_cols), dtype=torch.float32, device="cuda")
        ref_amax = torch.zeros((tile_rows, tile_cols), dtype=torch.float32, device="cuda")
        tex.nvfp4_2d_compute_partial_amax(ref_inp, ref_amax, h, w, start, 16)

        rows_padded = ((h + 127) // 128) * 128
        scale_stride = ((tile_cols + 3) // 4) * 4 if idx % 3 != 0 else tile_cols
        tile_scales = torch.randint(
            1, 120, (tile_rows, tile_cols), dtype=torch.uint8, device="cuda"
        )
        if idx % 11 == 0:
            tile_scales[0, 0] = 0
        scales = torch.zeros((rows_padded, scale_stride), dtype=torch.uint8, device="cuda")
        scales[: tile_rows * 16, :tile_cols] = tile_scales.repeat_interleave(16, dim=0)
        global_scale = torch.tensor([1.0 + 0.25 * (idx % 5)], dtype=torch.float32, device="cuda")

        packed_bytes = (length + 1) // 2
        out = torch.full((packed_bytes,), 0x5A, dtype=torch.uint8, device="cuda")
        ref_out = torch.full((packed_bytes,), 0x5A, dtype=torch.uint8, device="cuda")
        tex.nvfp4_2d_partial_cast(ref_inp, ref_out, scales, global_scale, h, w, start, 16)

        inp_list.append(inp)
        amax_list.append(amax)
        ref_amax_list.append(ref_amax)
        out_list.append(out)
        ref_out_list.append(ref_out)
        scale_list.append(scales)
        global_scale_list.append(global_scale)
        h_list.append(h)
        w_list.append(w)
        start_list.append(start)

    tex.nvfp4_2d_multi_tensor_partial_amax(
        inp_list, amax_list, h_list, w_list, start_list, 16, cast_dtype
    )
    for idx, (amax, ref_amax) in enumerate(zip(amax_list, ref_amax_list)):
        torch.testing.assert_close(
            amax,
            ref_amax,
            rtol=0,
            atol=0,
            msg=f"partial_amax mismatch at shard {idx} {shard_specs[idx]}",
        )

    tex.nvfp4_2d_multi_tensor_partial_cast(
        inp_list,
        out_list,
        scale_list,
        global_scale_list,
        h_list,
        w_list,
        start_list,
        16,
        cast_dtype,
    )
    for idx, (out, ref_out) in enumerate(zip(out_list, ref_out_list)):
        torch.testing.assert_close(
            out,
            ref_out,
            rtol=0,
            atol=0,
            msg=f"partial_cast mismatch at shard {idx} {shard_specs[idx]}",
        )
