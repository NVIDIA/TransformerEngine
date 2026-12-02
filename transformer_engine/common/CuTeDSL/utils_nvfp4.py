# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""NVFP4 scaling math, E2M1 conversion, the Philox state of stochastic rounding and TV-layout
helpers for the CuTeDSL kernels."""

from typing import NamedTuple, Optional

import cutlass
from cutlass import cute
from cutlass import BFloat16, Float32, Float8E4M3FN, Int32, Int64, Uint32, Uint64

from transformer_engine.common.CuTeDSL.utils import (
    BFLOAT16_MAX,
    FLOAT32_MAX,
    abs_max_tree_bf16x2,
    make_prmt_u32,
    rcp_rn_f32,
    select_f32,
    swap_halves_b32,
)
from transformer_engine.common.CuTeDSL.utils_fp8 import (
    FP8E4M3_MAX_NORM,
    cvt_f32_to_fp8e4m3_code,
    cvt_fp8e4m3_code_to_f32,
)

# Largest finite E2M1 value.
FP4E2M1_MAX_NORM = 6.0


@cute.jit
def compute_global_encode_sf(global_amax: Float32) -> Float32:
    """like compute_global_encode_scaling_factor_FP4 in core_nvfp4.cuh

    Branch-free: the degenerate-amax fallback is a select rather than an `if`, because the
    row-scaled configuration evaluates this per scaling block and the DSL lowers a dynamic `if`
    to real divergent branches where the CUDA kernel's ternary gets predicated selects.
    """
    global_encode_scale = FP8E4M3_MAX_NORM * FP4E2M1_MAX_NORM / global_amax
    global_encode_scale = cute.arch.fmin(global_encode_scale, FLOAT32_MAX)
    degenerate = (global_amax == 0.0) | (global_encode_scale == 0.0)
    return select_f32(degenerate, Float32(1.0), global_encode_scale)


@cute.jit
def compute_block_decode_sf(block_amax: Float32, global_encode_sf: Float32) -> Float8E4M3FN:
    "like quantization_and_transposition_SF::compute_decoding_scaling_factor in core_nvfp4.cuh"
    block_decode_sf = block_amax * (global_encode_sf * (1.0 / FP4E2M1_MAX_NORM))
    block_decode_sf = cute.arch.fmin(block_decode_sf, FLOAT32_MAX)
    return block_decode_sf.to(Float8E4M3FN)


@cute.jit
def compute_block_encode_sf(
    block_decode_sf: Float8E4M3FN,
    global_encode_sf: Float32,
    sf_type: cutlass.Constexpr[type],
):
    "like compute_nvfp4_scaling_coefficient in quantize_tranpose_nvfp4_tuned_1D.cuh"
    if cutlass.const_expr(sf_type == Float32):
        global_decode_sf = 1.0 / global_encode_sf
        block_encode_sf = 1.0 / (block_decode_sf.to(Float32) * global_decode_sf)
        block_encode_sf = cute.arch.fmin(block_encode_sf, FLOAT32_MAX)
        return block_encode_sf
    if cutlass.const_expr(sf_type == BFloat16):
        block_encode_sf = global_encode_sf / block_decode_sf.to(Float32)
        block_encode_sf = cute.arch.fmin(block_encode_sf, BFLOAT16_MAX)
        return block_encode_sf.to(BFloat16)
    raise ValueError("Unsupported scaling-factor type. Only FP32 and BF16 are supported.")


@cute.jit
def cvt_f32x8_to_fp4x8(
    v0: Float32,
    v1: Float32,
    v2: Float32,
    v3: Float32,
    v4: Float32,
    v5: Float32,
    v6: Float32,
    v7: Float32,
) -> Uint32:
    """Convert eight f32 values to eight E2M1 values packed into four bytes, v0 in the lowest.

    `cvt d, a, b` puts fp4(a) in d[7:4] and fp4(b) in d[3:0], so each pair is fed as (odd, even)
    to keep the earlier element in the low nibble. This is the same instruction, and hence the
    same rounding and saturation, as mul_cvt_bf16_to_fp4_8x_round_to_nearest<float> in ptx.cuh.
    The scaling multiply is left to the caller rather than fused, which is exact because the
    instruction that one fuses is a plain `mul.f32x2`; the bf16 coefficient fuses an fma instead
    and is not interchangeable that way, hence mul_cvt_bf16x8_to_fp4x8 below.
    """
    return cute.arch.inline_ptx(
        "{\n"
        ".reg.b8 f0; .reg.b8 f1; .reg.b8 f2; .reg.b8 f3;\n\t"
        "cvt.rn.satfinite.e2m1x2.f32 f0, {$r1}, {$r0};\n\t"
        "cvt.rn.satfinite.e2m1x2.f32 f1, {$r3}, {$r2};\n\t"
        "cvt.rn.satfinite.e2m1x2.f32 f2, {$r5}, {$r4};\n\t"
        "cvt.rn.satfinite.e2m1x2.f32 f3, {$r7}, {$r6};\n\t"
        "mov.b32 {$w0}, {f0, f1, f2, f3};\n\t"
        "}",
        write_only_types=[Uint32],
        read_only_args=[v0, v1, v2, v3, v4, v5, v6, v7],
    )


@cute.jit
def cvt_f32x8_to_fp4x8_sr(
    v0: Float32,
    v1: Float32,
    v2: Float32,
    v3: Float32,
    v4: Float32,
    v5: Float32,
    v6: Float32,
    v7: Float32,
    rbits03: Uint32,
    rbits47: Uint32,
) -> Uint32:
    """Stochastic-rounding variant of cvt_f32x8_to_fp4x8: the same packing, but through
    `cvt.rs.satfinite.e2m1x4.f32`, which rounds each conversion with random bits. One b16 result
    holds four elements, `{v3, v2, v1, v0}` keeps v0 in the lowest nibble, and each four-element
    group consumes one 32-bit random word, exactly like
    mul_cvt_bf16_to_fp4_8x_stochastic_rounding<float> in ptx.cuh (whose multiplies are plain
    `mul.f32`, which is what the caller's scaling multiply lowers to).
    """
    return cute.arch.inline_ptx(
        "{\n"
        ".reg.b16 b03, b47;\n\t"
        "cvt.rs.satfinite.e2m1x4.f32 b03, {{$r3}, {$r2}, {$r1}, {$r0}}, {$r8};\n\t"
        "cvt.rs.satfinite.e2m1x4.f32 b47, {{$r7}, {$r6}, {$r5}, {$r4}}, {$r9};\n\t"
        "mov.b32 {$w0}, {b03, b47};\n\t"
        "}",
        write_only_types=[Uint32],
        read_only_args=[v0, v1, v2, v3, v4, v5, v6, v7, rbits03, rbits47],
    )


@cute.jit
def mul_cvt_bf16x8_to_fp4x8(
    v01: Uint32,
    v23: Uint32,
    v45: Uint32,
    v67: Uint32,
    coeff: Float32,
) -> Uint32:
    """Scale eight bf16 values by a bf16 coefficient and pack them into eight E2M1 values.

    This is mul_cvt_bf16_to_fp4_8x_round_to_nearest<bf16> from ptx.cuh instruction for
    instruction, which matters for exactly one input: `fma` against a zero addend flushes a -0
    product to +0 where a plain multiply keeps the sign, and E2M1 has a signed zero, so scaling
    any other way would encode a -0 element as 0x8 instead of 0x0. Everything else about it
    agrees with widening to f32 and multiplying, since a bf16 product has at most 16 mantissa
    bits.

    The values arrive as four u32s of bf16 pairs, which is how they already sit in the fragment.
    The coefficient arrives widened to f32 and is rounded back to bf16 here, which is exact, and
    keeps the operands to the f32 and u32 registers the other PTX wrappers here use.
    """
    return cute.arch.inline_ptx(
        "{\n"
        ".reg.f32 zero;\n\t"
        "mov.b32 zero, 0;\n\t"
        ".reg.b16 c;\n\t"
        "cvt.rn.bf16.f32 c, {$r4};\n\t"
        ".reg.b16 h0, h1, h2, h3, h4, h5, h6, h7;\n\t"
        "mov.b32 {h0, h1}, {$r0};\n\t"
        "mov.b32 {h2, h3}, {$r1};\n\t"
        "mov.b32 {h4, h5}, {$r2};\n\t"
        "mov.b32 {h6, h7}, {$r3};\n\t"
        ".reg.f32 v0, v1, v2, v3, v4, v5, v6, v7;\n\t"
        "fma.rn.f32.bf16 v0, h0, c, zero;\n\t"
        "fma.rn.f32.bf16 v1, h1, c, zero;\n\t"
        "fma.rn.f32.bf16 v2, h2, c, zero;\n\t"
        "fma.rn.f32.bf16 v3, h3, c, zero;\n\t"
        "fma.rn.f32.bf16 v4, h4, c, zero;\n\t"
        "fma.rn.f32.bf16 v5, h5, c, zero;\n\t"
        "fma.rn.f32.bf16 v6, h6, c, zero;\n\t"
        "fma.rn.f32.bf16 v7, h7, c, zero;\n\t"
        ".reg.b8 f0, f1, f2, f3;\n\t"
        "cvt.rn.satfinite.e2m1x2.f32 f0, v1, v0;\n\t"
        "cvt.rn.satfinite.e2m1x2.f32 f1, v3, v2;\n\t"
        "cvt.rn.satfinite.e2m1x2.f32 f2, v5, v4;\n\t"
        "cvt.rn.satfinite.e2m1x2.f32 f3, v7, v6;\n\t"
        "mov.b32 {$w0}, {f0, f1, f2, f3};\n\t"
        "}",
        write_only_types=[Uint32],
        read_only_args=[v01, v23, v45, v67, coeff],
    )


@cute.jit
def mul_cvt_bf16x8_to_fp4x8_sr(
    v01: Uint32,
    v23: Uint32,
    v45: Uint32,
    v67: Uint32,
    coeff: Float32,
    rbits03: Uint32,
    rbits47: Uint32,
) -> Uint32:
    """Stochastic-rounding variant of mul_cvt_bf16x8_to_fp4x8: the same bf16-coefficient fma
    scaling, but converted through `cvt.rs.satfinite.e2m1x4.f32` with random bits, mirroring
    mul_cvt_bf16_to_fp4_8x_stochastic_rounding<bf16> in ptx.cuh."""
    return cute.arch.inline_ptx(
        "{\n"
        ".reg.f32 zero;\n\t"
        "mov.b32 zero, 0;\n\t"
        ".reg.b16 c;\n\t"
        "cvt.rn.bf16.f32 c, {$r4};\n\t"
        ".reg.b16 h0, h1, h2, h3, h4, h5, h6, h7;\n\t"
        "mov.b32 {h0, h1}, {$r0};\n\t"
        "mov.b32 {h2, h3}, {$r1};\n\t"
        "mov.b32 {h4, h5}, {$r2};\n\t"
        "mov.b32 {h6, h7}, {$r3};\n\t"
        ".reg.f32 v0, v1, v2, v3, v4, v5, v6, v7;\n\t"
        "fma.rn.f32.bf16 v0, h0, c, zero;\n\t"
        "fma.rn.f32.bf16 v1, h1, c, zero;\n\t"
        "fma.rn.f32.bf16 v2, h2, c, zero;\n\t"
        "fma.rn.f32.bf16 v3, h3, c, zero;\n\t"
        "fma.rn.f32.bf16 v4, h4, c, zero;\n\t"
        "fma.rn.f32.bf16 v5, h5, c, zero;\n\t"
        "fma.rn.f32.bf16 v6, h6, c, zero;\n\t"
        "fma.rn.f32.bf16 v7, h7, c, zero;\n\t"
        ".reg.b16 b03, b47;\n\t"
        "cvt.rs.satfinite.e2m1x4.f32 b03, {v3, v2, v1, v0}, {$r5};\n\t"
        "cvt.rs.satfinite.e2m1x4.f32 b47, {v7, v6, v5, v4}, {$r6};\n\t"
        "mov.b32 {$w0}, {b03, b47};\n\t"
        "}",
        write_only_types=[Uint32],
        read_only_args=[v01, v23, v45, v67, coeff, rbits03, rbits47],
    )


class PhiloxState(NamedTuple):
    """Philox seed and offset of stochastic rounding, as philox_seed_and_offset reads them.

    The seed is *seed_ptr, or seed_val if seed_ptr is null, and the offset is offset_val plus
    *offset_ptr if offset_ptr is not null. A captured CUDA graph passes the pointers, so each
    replay reads the values current when it runs.
    """

    seed_ptr: cute.Pointer
    offset_ptr: cute.Pointer
    seed_val: Int64
    offset_val: Int64


@cute.jit
def philox_seed_and_offset(philox_state: PhiloxState):
    """The Philox seed and offset of stochastic rounding, as (Uint64, Uint64). Each address is
    checked before it is dereferenced."""
    seed = philox_state.seed_val
    if philox_state.seed_ptr.toint() != Int64(0):
        seed = cute.make_tensor(philox_state.seed_ptr, cute.make_layout((1,)))[0]
    offset = philox_state.offset_val
    if philox_state.offset_ptr.toint() != Int64(0):
        offset = offset + cute.make_tensor(philox_state.offset_ptr, cute.make_layout((1,)))[0]
    return Uint64(seed), Uint64(offset)


@cute.jit
def zero_b32() -> Int32:
    """A zero the packed abs-max can start from. As a literal it would be folded into an
    immediate operand, which max.xorsign.abs.bf16x2 does not accept."""
    return cute.arch.inline_ptx("mov.b32 {$w0}, 0;", write_only_types=[Int32])


@cute.jit
def prmt_sel_u32(a: Uint32, b: Uint32, selector: Uint32) -> Uint32:
    """The byte permute of make_prmt_u32 with the selector in a register, for a selector that
    differs between threads."""
    return cute.arch.inline_ptx(
        "prmt.b32 {$w0}, {$r0}, {$r1}, {$r2};",
        write_only_types=[Uint32],
        read_only_args=[a, b, selector],
    )


_prmt_low_bytes_u32 = make_prmt_u32(0x0040)
_prmt_low_halves_u32 = make_prmt_u32(0x5410)


@cute.jit
def transpose_quad_bytes(values, lane: Int32) -> Uint32:
    """Transpose the 4x4 bytes held by each aligned quad of lanes: a lane passes four values (their
    low bytes) and gets back the word whose byte i is values[lane % 4] of the quad's lane i. Two
    butterfly shuffles, so every lane of the warp must call it."""
    assert len(values) == 4
    word = _prmt_low_halves_u32(
        _prmt_low_bytes_u32(values[0], values[1]), _prmt_low_bytes_u32(values[2], values[3])
    )
    # Swap 2x2 blocks with the lane two away (a0 a1 b0 b1, or b2 b3 a2 a3 on its upper half),
    # then bytes inside them with the neighbor (a0 b0 a2 b2, or b1 a1 b3 a3 on an odd lane).
    upper = Uint32(lane) & Uint32(2)
    word = prmt_sel_u32(
        word, cute.arch.shuffle_sync_bfly(word, 2), Uint32(0x5410) - upper * Uint32(0x10CD)
    )
    odd = Uint32(lane) & Uint32(1)
    word = prmt_sel_u32(
        word, cute.arch.shuffle_sync_bfly(word, 1), Uint32(0x6240) - odd * Uint32(0x2B2B)
    )
    return word


# --- Register-resident (g2r) kernels: the numeric core ---
#
# A 16-element block is eight packed bf16 words; word h holds element 2h in its low half and
# 2h+1 in its high half. Block scale -> coefficient -> E2M1 follows TE's formulas
# (compute_decoding_scaling_factor, compute_nvfp4_scaling_coefficient<float>), so the output is
# bit-identical to the CUDA kernels. Parameter names:
#   words:  a block's eight Uint32 register words, as above;
#   floats: eight scaled Float32 elements, element 0 first;
#   coeff2: the block's f32 coefficient twice, packed into one Int64 (pack_f32x2(c, c)), the
#           operand of a paired mul.f32x2;
#   rbits:  under stochastic rounding, the block's Philox draw: four Uint32 random words, one per
#           four elements; None under round-to-nearest.


@cute.jit
def coefficient_of(code: Uint32, S_dec: Float32) -> Float32:
    """compute_nvfp4_scaling_coefficient<float> for scale byte `code`:
    min(1 / (scale * S_dec), FLT_MAX) with S_dec = 1 / S_enc computed once by the caller."""
    return cute.arch.fmin(rcp_rn_f32(cvt_fp8e4m3_code_to_f32(code) * S_dec), Float32(FLOAT32_MAX))


@cute.jit
def scale_bf16x2(v: Uint32, coeff2: Int64):
    """Both bf16 halves of v widened to f32 and multiplied by coeff2, as (lo, hi)."""
    return cute.arch.inline_ptx(
        "{ .reg .b32 lo, hi; .reg .b64 p, r; shl.b32 lo, {$r0}, 16; "
        "and.b32 hi, {$r0}, 0xffff0000; mov.b64 p, {lo, hi}; mul.f32x2 r, p, {$r1}; "
        "mov.b64 {{$w0}, {$w1}}, r; }",
        write_only_types=[Float32, Float32],
        read_only_args=[v, coeff2],
    )


@cute.jit
def scale_bf16x2x2_halves(a: Uint32, b: Uint32, coeff2: Int64, LOW: cutlass.Constexpr[bool]):
    """The low (LOW) or high bf16 halves of the words a and b, widened to f32 and multiplied by
    coeff2, as (a's, b's). With a and b two rows of a packed column pair, that is two rows of one
    column."""
    if cutlass.const_expr(LOW):
        widen = "shl.b32 ea, {$r0}, 16; shl.b32 eb, {$r1}, 16; "
    else:
        widen = "and.b32 ea, {$r0}, 0xffff0000; and.b32 eb, {$r1}, 0xffff0000; "
    return cute.arch.inline_ptx(
        "{ .reg .b32 ea, eb; .reg .b64 p, r; "
        + widen
        + "mov.b64 p, {ea, eb}; mul.f32x2 r, p, {$r2}; mov.b64 {{$w0}, {$w1}}, r; }",
        write_only_types=[Float32, Float32],
        read_only_args=[a, b, coeff2],
    )


@cute.jit
def block_scale_code(words, S_enc_div6: Float32) -> Uint32:
    """E4M3 scale byte of one rowwise block, given as its words, for the encode scale
    S_enc_div6 = S_enc * (1 / 6)."""
    assert len(words) == 8
    m = abs_max_tree_bf16x2(words)
    # Fold the two halves with the same unit: swap them and take one more abs-max.
    folded = abs_max_tree_bf16x2([m, swap_halves_b32(m)]) & Uint32(0x7FFF0000)
    return cvt_f32_to_fp8e4m3_code(folded.bitcast(Float32) * S_enc_div6)


@cute.jit
def pack_half_block(floats, r0: Uint32, r1: Uint32, STOCHASTIC: cutlass.Constexpr[bool]) -> Uint32:
    """Pack floats into one word of E2M1 nibbles, element 0 in the lowest; under stochastic
    rounding r0 and r1 are the random words of elements 0..3 and 4..7."""
    assert len(floats) == 8
    if cutlass.const_expr(STOCHASTIC):
        return cvt_f32x8_to_fp4x8_sr(*floats, r0, r1)
    return cvt_f32x8_to_fp4x8(*floats)


@cute.jit
def pack_row_block(words, coeff2: Int64, rbits, STOCHASTIC: cutlass.Constexpr[bool]):
    """Scale one rowwise block, given as its words, by coeff2 and pack it into two words of E2M1
    nibbles, rounding with rbits under stochastic rounding. Half a block at a time keeps 8 floats
    live, not 16."""
    assert len(words) == 8
    if cutlass.const_expr(STOCHASTIC):
        assert len(rbits) == 4
    halves = []
    for half in cutlass.range_constexpr(2):
        floats = []
        for h in cutlass.range_constexpr(4 * half, 4 * half + 4):
            floats.extend(scale_bf16x2(words[h], coeff2))
        r0 = rbits[2 * half] if cutlass.const_expr(STOCHASTIC) else None
        r1 = rbits[2 * half + 1] if cutlass.const_expr(STOCHASTIC) else None
        halves.append(pack_half_block(floats, r0, r1, STOCHASTIC))
    return halves[0], halves[1]


@cute.jit
def pack_column_block(
    rows,
    coeff2: Int64,
    rbits,
    LOW: cutlass.Constexpr[bool],
    STOCHASTIC: cutlass.Constexpr[bool],
):
    """Columnwise twin of pack_row_block: rows holds the 16 Uint32 rows of a packed column pair
    (row t's even column in the low half of rows[t]), and LOW selects the even column."""
    assert len(rows) == 16
    if cutlass.const_expr(STOCHASTIC):
        assert len(rbits) == 4
    halves = []
    for half in cutlass.range_constexpr(2):
        floats = []
        for h in cutlass.range_constexpr(4 * half, 4 * half + 4):
            floats.extend(scale_bf16x2x2_halves(rows[2 * h], rows[2 * h + 1], coeff2, LOW))
        r0 = rbits[2 * half] if cutlass.const_expr(STOCHASTIC) else None
        r1 = rbits[2 * half + 1] if cutlass.const_expr(STOCHASTIC) else None
        halves.append(pack_half_block(floats, r0, r1, STOCHASTIC))
    return halves[0], halves[1]


# --- TV layouts and loads ---


def row_major(shape) -> cute.Layout:
    """A row-major layout of a (rows, columns) shape."""
    return cute.make_ordered_layout(shape, order=(1, 0))


def thread_tile(tensor: cute.Tensor, tiler, tv_layout: cute.Layout, tile, tidx) -> cute.Tensor:
    """Thread tidx's values of tensor in the tile at tile coordinate tile."""
    return cute.composition(cute.local_tile(tensor, tiler, tile), tv_layout)[tidx, None]


def with_int32_row_stride(tensor: cute.Tensor, divby: int = 1) -> cute.Tensor:
    """A row-major 2D tensor with a 32-bit row stride, known to be a multiple of divby, so its
    offsets take 32-bit math. Every element offset of tensor must fit in an Int32."""
    row_stride = cute.assume(Int32(tensor.layout.stride[0]), divby=divby)
    return cute.make_tensor(tensor.iterator, cute.make_layout(tensor.shape, stride=(row_stride, 1)))


def quad_transposed_tv(thr_shape):
    """The tiler and TV layout of a pass's scale bytes after transpose_quad_bytes, for a pass
    whose threads, row_major(thr_shape) over (block rows, block columns), each hold four rows of
    one block column: lane i of each lane quad holds row i of the quad's rows in the quad's four
    block columns, four bytes that are contiguous in the GEMM-swizzled layout."""
    rows, cols = thr_shape
    return cute.make_layout_tv(
        cute.make_layout(((4, rows), cols // 4), stride=((1, cols), 4)), row_major((1, 4))
    )


@cute.jit
def load_rows(atom: cute.CopyAtom, gX: cute.Tensor, cache_policy: Optional[Int64] = None):
    """Load a thread's (16 columns, rows) input fragment gX; returns each row's words."""
    BLOCK, ROWS = cute.product_each(gX.shape[0])
    rX = cute.make_rmem_tensor((BLOCK, ROWS), BFloat16)
    for i in cutlass.range_constexpr(ROWS):
        cute.copy(atom, gX[(None, i),], rX[None, i], cache_policy=cache_policy)
    words = cute.recast_tensor(rX, Uint32)
    return [[words[k, i] for k in range(BLOCK // 2)] for i in range(ROWS)]
