# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""General NVFP4 quantize-transpose kernel: TMA-staged tiles, the CuTeDSL counterpart of
quantize_transpose_nvfp4_tuned_1D.cuh.

It handles every config. NVFP4QuantizeEntry in quantize_nvfp4_common.py dispatches the calls a
specialized kernel is eligible for to that kernel and falls back to this one otherwise."""

from typing import Optional

import cutlass
from cutlass import cute
from cutlass import (
    BFloat16,
    Float8E4M3FN,
    Float32,
    Int32,
    Int64,
    Uint8,
    Uint16,
    Uint32,
    Uint64,
)
from cuda.bindings.driver import CUstream  # pylint: disable=no-name-in-module

from transformer_engine.common.CuTeDSL.utils import (
    abs_max_x2_bf16,
    cvt_f32x2_to_bf16x2,
    device_compute_capability,
    fabs_f32,
    fma_f32,
    make_prmt_u32,
    pack_u32x2,
    x2_hi_to_f32_bf16,
    x2_lo_to_f32_bf16,
)
from transformer_engine.common.CuTeDSL.utils_nvfp4 import (
    compute_block_decode_sf,
    compute_block_encode_sf,
    compute_global_encode_sf,
    cvt_f32x8_to_fp4x8,
    cvt_f32x8_to_fp4x8_sr,
    mul_cvt_bf16x8_to_fp4x8,
    mul_cvt_bf16x8_to_fp4x8_sr,
    row_major,
    thread_tile,
)
from transformer_engine.common.CuTeDSL.philox_rng import PhiloxRng
from .quantize_nvfp4_common import (
    CUTEDSL_DEBUG_LOGGING,
    NVFP4_BLOCK_SCALING_SIZE,
    noop_flag_is_set,
    NVFP4QuantizeKernelBase,
)


@cute.jit
def zero_b32() -> Int32:
    """A zero the packed abs-max can start from. As a literal it would be folded into an
    immediate operand, which max.xorsign.abs.bf16x2 does not accept."""
    return cute.arch.inline_ptx("mov.b32 {$w0}, 0;", write_only_types=[Int32])


# Interleave low/high bf16 halves of two pair-registers for the colwise pass.
prmt_lo_u32 = make_prmt_u32(0x5410)
prmt_hi_u32 = make_prmt_u32(0x7632)


@cute.jit
def rowwise_tile(
    sX_tile: cute.Tensor,  # (TILE, TILE) bf16 SMEM input tile
    sO_tile: cute.Tensor,  # (TILE, TILE/2) u8 SMEM staged rowwise output
    sS_tile: cute.Tensor,  # (TILE, TILE/16) e4m3 SMEM staged scales of the tile
    cX_tile: Optional[cute.Tensor],  # (TILE, TILE) input coordinates (ROW_SCALED_NVFP4 only)
    mAmaxRow: cute.Tensor,  # per-row amax (ROW_SCALED_NVFP4) or the global amax (unused here)
    S_enc: Float32,  # global rowwise encode scale (ignored when ROW_SCALED_NVFP4)
    rows: Int32,  # input rows
    rng,
    THREADS: cutlass.Constexpr[int],
    USE_FAST_MATH: cutlass.Constexpr[bool],
    USE_STOCHASTIC_ROUNDING: cutlass.Constexpr[bool],
    ROW_SCALED_NVFP4: cutlass.Constexpr[bool],
):
    """Quantize one SMEM tile rowwise: a thread owns one 16-element scaling block per
    iteration, so the block amax never leaves the thread. Mirrors rowwise_scaling in the
    CUDA kernel, including the bank-group stagger of the two 16-byte reads per block."""
    BLOCK = NVFP4_BLOCK_SCALING_SIZE
    TILE = cute.size(sX_tile, mode=[1])
    PACK_SIZE = 8  # elements per vectorized SMEM access
    WAVES = BLOCK // PACK_SIZE  # 2
    # Threads that span the 32 4-byte SMEM banks at 16 bf16 per thread (the rowwise swizzle).
    THREADS_PER_BANK = (32 * 4 * 8) // 4 // BLOCK  # 16
    tidx, _, _ = cute.arch.thread_idx()
    bank_group = (tidx % 32) // THREADS_PER_BANK  # which 16-byte wave this thread starts on

    if cutlass.const_expr(USE_FAST_MATH):
        sf_type = BFloat16
    else:
        sf_type = Float32

    # TV layouts: TILE / 16 threads cover a row's blocks, so THREADS of them cover a band of
    # rows, which the tile repeats every iteration. A thread holds one block: its input, the u32
    # words of its output (8 nibbles each) and its scale.
    THREADS_X = TILE // BLOCK  # 4
    thr_layout = row_major((THREADS // THREADS_X, THREADS_X))
    tiler, tv = cute.make_layout_tv(thr_layout, row_major((1, BLOCK)))
    out_tiler, tv_out = cute.make_layout_tv(thr_layout, row_major((1, WAVES)))
    scale_tiler, tv_scale = cute.make_layout_tv(thr_layout, row_major((1, 1)))
    sO_u32 = cute.recast_tensor(sO_tile, Uint32)

    for it in cutlass.range_constexpr(TILE // tiler[0]):
        # This thread's block, as (element, pack): each pack one 16-byte vectorized SMEM access.
        sX_thread = thread_tile(sX_tile, tiler, tv, (it, 0), tidx)
        sX_packs = cute.zipped_divide(sX_thread, (PACK_SIZE,))
        sO_thread = thread_tile(sO_u32, out_tiler, tv_out, (it, 0), tidx)
        sS_thread = thread_tile(sS_tile, scale_tiler, tv_scale, (it, 0), tidx)

        # Read this thread's scaling block, one staggered 8-element wave at a time, and
        # accumulate the block amax as packed bf16 pairs (max.xorsign.abs.bf16x2).
        rX = cute.make_rmem_tensor((PACK_SIZE, WAVES), BFloat16)
        rX_u32 = cute.recast_tensor(rX, Uint32)  # (PACK_SIZE / 2, WAVES)
        amax_2x = zero_b32()
        for w in cutlass.range_constexpr(WAVES):
            pack = (w + bank_group) % WAVES
            cute.autovec_copy(sX_packs[None, pack], rX[None, w])
            for j in cutlass.range_constexpr(PACK_SIZE // 2):
                amax_2x = abs_max_x2_bf16(amax_2x, Int32(rX_u32[j, w]))
        block_amax = cute.arch.fmax(
            fabs_f32(x2_lo_to_f32_bf16(amax_2x)),
            fabs_f32(x2_hi_to_f32_bf16(amax_2x)),
        )

        # The encode scale: global, or this row's own under row-scaled quantization. An
        # out-of-bounds row (the CUDA kernel gives it encode scale 1.0) produces nothing
        # observable -- its data rows are dropped by the output TMA and its scale rows are
        # not flushed -- so the amax load clamps the index instead of branching.
        if cutlass.const_expr(ROW_SCALED_NVFP4):
            row, _ = thread_tile(cX_tile, tiler, tv, (it, 0), tidx)[0]
            S_enc_block = compute_global_encode_sf(mAmaxRow[cutlass.min(row, rows - 1)])
        else:
            S_enc_block = S_enc

        block_decode_sf = compute_block_decode_sf(block_amax, S_enc_block)
        sS_thread[0] = block_decode_sf
        coeff = compute_block_encode_sf(block_decode_sf, S_enc_block, sf_type)

        # Scale and convert one wave (8 elements, one u32 of nibbles) at a time, storing to
        # the same staggered pack the wave was read from. Each coefficient type gets the
        # multiply the CUDA kernel pairs it with: an fma against a zero addend for the bf16
        # one (which flushes a -0 product to +0, and E2M1 has a signed zero, so the
        # instruction has to match) and a plain f32 multiply for the f32 one.
        for w in cutlass.range_constexpr(WAVES):
            pack = (w + bank_group) % WAVES
            if cutlass.const_expr(USE_FAST_MATH):
                coeff_f32 = coeff.to(Float32)
                if cutlass.const_expr(USE_STOCHASTIC_ROUNDING):
                    rbits03 = rng.get_rbits()
                    rbits47 = rng.get_rbits()
                    out = mul_cvt_bf16x8_to_fp4x8_sr(
                        rX_u32[0, w],
                        rX_u32[1, w],
                        rX_u32[2, w],
                        rX_u32[3, w],
                        coeff_f32,
                        rbits03,
                        rbits47,
                    )
                else:
                    out = mul_cvt_bf16x8_to_fp4x8(
                        rX_u32[0, w], rX_u32[1, w], rX_u32[2, w], rX_u32[3, w], coeff_f32
                    )
            else:
                scaled = []
                for j in cutlass.range_constexpr(PACK_SIZE // 2):
                    pair = Int32(rX_u32[j, w])
                    scaled.append(x2_lo_to_f32_bf16(pair) * coeff)
                    scaled.append(x2_hi_to_f32_bf16(pair) * coeff)
                if cutlass.const_expr(USE_STOCHASTIC_ROUNDING):
                    rbits03 = rng.get_rbits()
                    rbits47 = rng.get_rbits()
                    # pylint: disable-next=no-value-for-parameter
                    out = cvt_f32x8_to_fp4x8_sr(*scaled, rbits03, rbits47)
                else:
                    out = cvt_f32x8_to_fp4x8(*scaled)  # pylint: disable=no-value-for-parameter
            sO_thread[pack] = out


@cute.jit
def apply_RHT(x: list[Float32], sRHT: cute.Tensor) -> list[Float32]:
    """
    Compute sRHT.t() @ x, i.e. (16, 16) @ (16, 1), where x holds the 16 values of one NVFP4 block
    (in registers) and sRHT is the RHT matrix (in SMEM).
    """
    assert len(x) == NVFP4_BLOCK_SCALING_SIZE, "x must hold one NVFP4 block (16 scalars)"
    out = []
    # SM 10.x and newer have a packed fma.rn.f32x2 so we can fma two outputs at once
    if cutlass.const_expr(device_compute_capability()[0] >= 10):
        acc = [(Float32(0.0), Float32(0.0))] * (NVFP4_BLOCK_SCALING_SIZE // 2)
        for k in cutlass.range_constexpr(NVFP4_BLOCK_SCALING_SIZE):
            for i in cutlass.range_constexpr(0, NVFP4_BLOCK_SCALING_SIZE, 2):
                acc[i // 2] = cute.arch.fma_packed_f32x2(
                    (x[k], x[k]), (sRHT[k, i], sRHT[k, i + 1]), acc[i // 2]
                )
        for i in cutlass.range_constexpr(NVFP4_BLOCK_SCALING_SIZE // 2):
            out.extend(acc[i])
    else:
        out = [Float32(0.0)] * NVFP4_BLOCK_SCALING_SIZE
        for k in cutlass.range_constexpr(NVFP4_BLOCK_SCALING_SIZE):
            for i in cutlass.range_constexpr(NVFP4_BLOCK_SCALING_SIZE):
                out[i] = fma_f32(x[k], sRHT[k, i], out[i])
    return out


@cute.jit
def apply_RHTx2(pairs: list[Uint32], sRHT: cute.Tensor) -> list[Uint32]:
    """
    Apply the RHT to two NVFP4 blocks at once. Compute sRHT.t() @ x, i. e. (16, 16) @ (16, 2),
    where x holds the 16 pairs of bf16 values (in registers) and sRHT is the RHT matrix (in SMEM).
    """
    assert (
        len(pairs) == NVFP4_BLOCK_SCALING_SIZE
    ), "pairs must hold two NVFP4 blocks (16 bf16x2 values)"
    out = []
    # SM 10.7 has fma.rn.f32x2.bf16x2.f32x2.f32x2, which takes the bf16x2 pairs as they are
    if cutlass.const_expr(device_compute_capability() == (10, 7)):
        acc = [(Float32(0.0), Float32(0.0))] * NVFP4_BLOCK_SCALING_SIZE
        for k in cutlass.range_constexpr(NVFP4_BLOCK_SCALING_SIZE):
            p = Uint32(pairs[k])
            x2 = (
                Uint16(p & Uint32(0xFFFF)).bitcast(BFloat16),
                Uint16(p >> Uint32(16)).bitcast(BFloat16),
            )
            for i in cutlass.range_constexpr(NVFP4_BLOCK_SCALING_SIZE):
                acc[i] = cute.arch.fma_packed_f32x2_bf16x2_f32x2_f32x2(
                    x2, (sRHT[k, i], sRHT[k, i]), acc[i]
                )
        out = [
            Uint32(cvt_f32x2_to_bf16x2(acc[i][0], acc[i][1]))
            for i in range(NVFP4_BLOCK_SCALING_SIZE)
        ]
    else:
        col0 = apply_RHT([x2_lo_to_f32_bf16(Int32(p)) for p in pairs], sRHT)
        col1 = apply_RHT([x2_hi_to_f32_bf16(Int32(p)) for p in pairs], sRHT)
        out = [
            Uint32(cvt_f32x2_to_bf16x2(col0[i], col1[i])) for i in range(NVFP4_BLOCK_SCALING_SIZE)
        ]
    return out


@cute.jit
def colwise_tile(
    sX_tile: cute.Tensor,  # (TILE, TILE) bf16 SMEM input tile
    sO_tile: cute.Tensor,  # (TILE, TILE/2) u8 SMEM staged transposed output
    sS_tile: cute.Tensor,  # (TILE, TILE/16) e4m3 SMEM staged scales of the transposed tile
    S_enc: Float32,  # different from the rowwise one with RHT, ignored with ROW_SCALED_NVFP4
    rng,
    THREADS: cutlass.Constexpr[int],
    USE_FAST_MATH: cutlass.Constexpr[bool],
    USE_STOCHASTIC_ROUNDING: cutlass.Constexpr[bool],
    mAmaxCol_tile: Optional[
        cute.Tensor
    ] = None,  # per-row amaxes for the output (ROW_SCALED_NVFP4 only)
    sRHT: Optional[cute.Tensor] = None,  # (16, 16) f32 SMEM RHT matrix (APPLY_RHT only)
    ROW_SCALED_NVFP4: cutlass.Constexpr[bool] = False,
    APPLY_RHT: cutlass.Constexpr[bool] = False,
):
    """Quantize one SMEM tile columnwise into the transposed staged output: a thread owns
    two adjacent columns of one 16-row scaling block, read as bf16 pairs, with the block row
    staggered by warp so consecutive lanes hit different SMEM rows (conflict-free 4-byte
    reads). Mirrors colwise_scaling in the CUDA kernel.

    With ROW_SCALED_NVFP4, each row of the transposed output (a column of the input) has its
    own encode scale, from that column's amax. With APPLY_RHT, each column's 16-element block
    is transformed by the RHT matrix before its amax is taken and it is quantized."""
    TILE = cute.size(sX_tile, mode=[0])
    tidx, _, _ = cute.arch.thread_idx()
    lane = tidx % 32
    warp = tidx // 32

    if cutlass.const_expr(USE_FAST_MATH):
        sf_type = BFloat16
    else:
        sf_type = Float32

    # TV layouts: thread l owns column pair l % pairs_per_row of row block l // pairs_per_row.
    # The input is read as (row, column pair) words, 16 rows per thread; the output and scales
    # are written transposed, as (column, row block), two columns per thread, the output one
    # u64 per 16-element block.
    pairs_per_row = TILE // 2
    blocks = TILE // NVFP4_BLOCK_SCALING_SIZE
    assert pairs_per_row * blocks == THREADS
    _, tv_in = cute.make_layout_tv(
        row_major((blocks, pairs_per_row)),
        cute.make_layout((NVFP4_BLOCK_SCALING_SIZE, 1)),
    )
    _, tv_out = cute.make_layout_tv(
        cute.make_layout((pairs_per_row, blocks), stride=(1, pairs_per_row)),
        cute.make_layout((2, 1)),
    )
    # The block row is staggered by warp, so consecutive lanes read different SMEM rows.
    # TODO(kainingz): also start each thread at a different value (V0 or V8 of the output, and
    # likewise for the scales) to remove the remaining bank conflicts, if the extra
    # instructions pay off.
    tidx_remap = lane + pairs_per_row * ((lane // 2 + warp) % blocks)
    sX_thread = cute.composition(cute.recast_tensor(sX_tile, Uint32), tv_in)[tidx_remap, None]
    sO_thread = cute.composition(cute.recast_tensor(sO_tile, Int64), tv_out)[tidx_remap, None]
    sS_thread = cute.composition(sS_tile, tv_out)[tidx_remap, None]

    # Read the two columns' 16-row block as pairs, then accumulate both block amaxes at once
    # in the packed halves.
    pairs = [sX_thread[i] for i in range(NVFP4_BLOCK_SCALING_SIZE)]
    if cutlass.const_expr(APPLY_RHT):
        pairs = apply_RHTx2(pairs, sRHT)
    amax_2x = zero_b32()
    for i in cutlass.range_constexpr(NVFP4_BLOCK_SCALING_SIZE):
        amax_2x = abs_max_x2_bf16(amax_2x, Int32(pairs[i]))
    block_amax = [
        fabs_f32(x2_lo_to_f32_bf16(amax_2x)),
        fabs_f32(x2_hi_to_f32_bf16(amax_2x)),
    ]

    # The encode scale of each of the two columns: global, or the column's own.
    if cutlass.const_expr(ROW_SCALED_NVFP4):
        # Broadcast the tile's column amaxes over the row blocks since they share the same encode scale
        mAmax_tile = cute.make_tensor(
            mAmaxCol_tile.iterator, cute.make_layout((TILE, blocks), stride=(1, 0))
        )
        # Index using the remapped thread index
        tAmax = cute.composition(mAmax_tile, tv_out)[
            tidx_remap, None
        ]  # (2, 1), same as block scale
        S_enc_cols = [compute_global_encode_sf(tAmax[w]) for w in range(2)]
    else:
        S_enc_cols = [S_enc, S_enc]

    for w in cutlass.range_constexpr(2):
        block_decode_sf = compute_block_decode_sf(block_amax[w], S_enc_cols[w])
        sS_thread[w] = block_decode_sf
        coeff = compute_block_encode_sf(block_decode_sf, S_enc_cols[w], sf_type)

        outs = []
        if cutlass.const_expr(USE_FAST_MATH):
            coeff_f32 = coeff.to(Float32)
            # Repack this column's elements into adjacent bf16 pairs for the fma-based
            # conversion: bytes of (row 2j, row 2j+1) picked by a byte permute.
            prmt = prmt_lo_u32 if w == 0 else prmt_hi_u32
            packed = [
                prmt(pairs[2 * j], pairs[2 * j + 1]) for j in range(NVFP4_BLOCK_SCALING_SIZE // 2)
            ]
            for e in cutlass.range_constexpr(NVFP4_BLOCK_SCALING_SIZE // 8):
                if cutlass.const_expr(USE_STOCHASTIC_ROUNDING):
                    rbits03 = rng.get_rbits()
                    rbits47 = rng.get_rbits()
                    outs.append(
                        mul_cvt_bf16x8_to_fp4x8_sr(
                            packed[4 * e],
                            packed[4 * e + 1],
                            packed[4 * e + 2],
                            packed[4 * e + 3],
                            coeff_f32,
                            rbits03,
                            rbits47,
                        )
                    )
                else:
                    outs.append(
                        mul_cvt_bf16x8_to_fp4x8(
                            packed[4 * e],
                            packed[4 * e + 1],
                            packed[4 * e + 2],
                            packed[4 * e + 3],
                            coeff_f32,
                        )
                    )
        else:
            widen = x2_lo_to_f32_bf16 if w == 0 else x2_hi_to_f32_bf16
            scaled = [widen(Int32(pairs[i])) * coeff for i in range(NVFP4_BLOCK_SCALING_SIZE)]
            for e in cutlass.range_constexpr(NVFP4_BLOCK_SCALING_SIZE // 8):
                if cutlass.const_expr(USE_STOCHASTIC_ROUNDING):
                    rbits03 = rng.get_rbits()
                    rbits47 = rng.get_rbits()
                    outs.append(
                        cvt_f32x8_to_fp4x8_sr(
                            *scaled[8 * e : 8 * e + 8], rbits03, rbits47
                        )  # pylint: disable=no-value-for-parameter
                    )
                else:
                    outs.append(
                        cvt_f32x8_to_fp4x8(*scaled[8 * e : 8 * e + 8])
                    )  # pylint: disable=no-value-for-parameter

        sO_thread[w] = pack_u32x2(outs[0], outs[1])


class NVFP4QuantizeGeneralG2SKernel(NVFP4QuantizeKernelBase):
    """Tuned kernel to cast to NVFP4 and transpose.

    Each thread block processes a CHUNK_DIM_Y x CHUNK_DIM_X _chunk_ of the input tensor as a grid
    of TILE_DIM x TILE_DIM _tiles_, walked sequentially with PREFETCH_STAGES tiles in flight
    beyond the current one: TMA loads a tile to SMEM, the CTA quantizes it into staged SMEM
    output buffers, and TMA stores those while the next tile loads.

    The thread arrangements are the CUDA kernel's. Rowwise, a thread owns one whole scaling
    block (16 row-adjacent elements) per iteration, making the block amax an intra-thread
    reduction, with the 16-byte shared memory reads staggered by bank group. Columnwise, a
    thread owns two adjacent columns of one 16-row scaling block, reading pairs, with the block
    row staggered by warp so consecutive lanes read different SMEM rows.
    """

    CHUNK_DIM_Y = 128
    CHUNK_DIM_X = 128
    TILE_DIM = 64
    THREADS = 128
    PREFETCH_STAGES = 1

    # Derived tiling constants (names follow the CUDA kernel).
    NUM_BUFFERS = PREFETCH_STAGES + 1  # 2
    STAGES_Y = CHUNK_DIM_Y // TILE_DIM  # 2
    STAGES_X = CHUNK_DIM_X // TILE_DIM  # 2
    STAGES = STAGES_Y * STAGES_X  # 4
    SCALES_PER_TILE = TILE_DIM // NVFP4_BLOCK_SCALING_SIZE  # 4
    SCALES_PER_CHUNK_X = CHUNK_DIM_X // NVFP4_BLOCK_SCALING_SIZE  # 8
    SCALES_PER_CHUNK_Y = CHUNK_DIM_Y // NVFP4_BLOCK_SCALING_SIZE  # 8
    assert NUM_BUFFERS <= STAGES  # otherwise, prefetch loop would read OOB

    @staticmethod
    def supports(cfg) -> bool:
        return True

    def __init__(self, cfg):
        self.cfg = cfg

    # Host-side kernel launch
    @cute.jit
    def __call__(
        self,
        mX: cute.Tensor,  # (M, N) bf16 input
        mO_row: cute.Tensor,  # (M, N) fp4 rowwise output
        mS_row: cute.Tensor,  # (roundup(M, 128), roundup(ceil(N / 16), 4)) e4m3 scales
        mO_col: Optional[cute.Tensor],  # (N, M) fp4 transposed output
        mS_col: Optional[cute.Tensor],  # (roundup(N, 128), roundup(ceil(M / 16), 4)) e4m3 scales
        mAmaxRow: cute.Tensor,  # (M,) f32 per-row amax if ROW_SCALED_NVFP4, else (1,) global amax
        mAmaxCol: Optional[cute.Tensor],  # (1,) f32 global amax of the transposed output
        mNoop: cute.Pointer,  # f32 cast-noop flag; may be null, checked on device
        mRngState: Optional[cute.Tensor],  # (2,) i64 Philox {seed, offset}
        stream: CUstream,
    ):
        """AOT-compiled host entrypoint. `quantize_transpose_nvfp4_cutedsl.cuh` passes these
        arguments in this exact order via tvm-ffi, and the config fixes which of the optional
        ones are present (see `compile_cutedsl_function_from_cfg`).

        M, N are the input's *flattened* 2D dims, both multiples of NVFP4_SHAPE_ALIGNMENT; a
        rank > 2 input already arrives flattened.
        All tensors are row-major (with rightmost stride 1).
        FP4 extents are logical element counts, not the halved extents of the uint8 buffer TE
        actually allocates.
        """
        if cutlass.const_expr(CUTEDSL_DEBUG_LOGGING):
            cute.printf(
                f"[CuTeDSL] NVFP4QuantizeGeneralG2SKernel.__call__() with config: {self.cfg}\n"
            )

        M, N = mX.shape

        ## TMA descriptors
        # The FP4 outputs are moved as bytes: two elements to a byte, so the byte view of the
        # (M, N) rowwise output is (M, N/2) and a 64x64-element tile is a 64x32-byte box. The
        # 32-divisibility of both dims is what keeps every row stride a multiple of 16B as TMA
        # requires: 2*N bytes for the bf16 input, N/2 and M/2 for the fp4 outputs.
        mO_row_bytes = cute.recast_tensor(mO_row, Uint8)

        tile_in_layout = cute.make_ordered_layout((self.TILE_DIM, self.TILE_DIM), order=(1, 0))
        tile_out_layout = cute.make_ordered_layout(
            (self.TILE_DIM, self.TILE_DIM // 2), order=(1, 0)
        )

        op_load = cute.nvgpu.cpasync.CopyBulkTensorTileG2SOp()
        op_store = cute.nvgpu.cpasync.CopyBulkTensorTileS2GOp()

        tma_atom_in, tma_view_in = cute.nvgpu.cpasync.make_tiled_tma_atom(
            op_load, mX, tile_in_layout, (self.TILE_DIM, self.TILE_DIM), num_multicast=1
        )
        tma_atom_row, tma_view_row = cute.nvgpu.cpasync.make_tiled_tma_atom(
            op_store,
            mO_row_bytes,
            tile_out_layout,
            (self.TILE_DIM, self.TILE_DIM // 2),
            num_multicast=1,
        )
        if cutlass.const_expr(self.cfg.RETURN_TRANSPOSE):
            mO_col_bytes = cute.recast_tensor(mO_col, Uint8)
            tma_atom_col, tma_view_col = cute.nvgpu.cpasync.make_tiled_tma_atom(
                op_store,
                mO_col_bytes,
                tile_out_layout,
                (self.TILE_DIM, self.TILE_DIM // 2),
                num_multicast=1,
            )
        else:
            tma_atom_col = None
            tma_view_col = None

        ## Grid: one CTA per chunk; X indexes columns and Y rows, as in the CUDA kernel's
        ## ctaid_X / ctaid_Y.
        grid = [
            cute.ceil_div(N, self.CHUNK_DIM_X),
            cute.ceil_div(M, self.CHUNK_DIM_Y),
            1,
        ]

        self.kernel(
            mX,
            mS_row,
            mS_col,
            mAmaxRow,
            mAmaxCol,
            mNoop,
            mRngState,
            tma_atom_in,
            tma_view_in,
            tma_atom_row,
            tma_view_row,
            tma_atom_col,
            tma_view_col,
        ).launch(grid=grid, block=[self.THREADS, 1, 1], stream=stream)

    @cute.kernel
    def kernel(
        self,
        mX: cute.Tensor,
        mS_row: cute.Tensor,
        mS_col: Optional[cute.Tensor],
        mAmaxRow: cute.Tensor,
        mAmaxCol: Optional[cute.Tensor],
        mNoop: cute.Pointer,
        mRngState: Optional[cute.Tensor],
        tma_atom_in: cute.CopyAtom,
        tma_view_in: cute.Tensor,
        tma_atom_row: cute.CopyAtom,
        tma_view_row: cute.Tensor,
        tma_atom_col: Optional[cute.CopyAtom],
        tma_view_col: Optional[cute.Tensor],
    ):
        """Device entry for the NVFP4 tuned-1D quantize-transpose kernel."""
        if not noop_flag_is_set(mNoop):
            self.kernel_main(
                mX,
                mS_row,
                mS_col,
                mAmaxRow,
                mAmaxCol,
                mRngState,
                tma_atom_in,
                tma_view_in,
                tma_atom_row,
                tma_view_row,
                tma_atom_col,
                tma_view_col,
            )

    @cute.jit
    def kernel_main(
        self,
        mX: cute.Tensor,
        mS_row: cute.Tensor,
        mS_col: Optional[cute.Tensor],
        mAmaxRow: cute.Tensor,
        mAmaxCol: Optional[cute.Tensor],
        mRngState: Optional[cute.Tensor],
        tma_atom_in: cute.CopyAtom,
        tma_view_in: cute.Tensor,
        tma_atom_row: cute.CopyAtom,
        tma_view_row: cute.Tensor,
        tma_atom_col: Optional[cute.CopyAtom],
        tma_view_col: Optional[cute.Tensor],
    ):
        """Quantize this CTA's chunk, skipped by `kernel` when the noop flag is set."""
        # -- Trace time --
        cfg = self.cfg
        TILE = self.TILE_DIM

        # Shared memory layout
        if cutlass.const_expr(cfg.RETURN_TRANSPOSE):

            @cute.struct
            class SharedStorage:  # pylint: disable=missing-class-docstring
                mbar_storage: cute.struct.MemRange[cute.Int64, self.NUM_BUFFERS]
                sX: cute.struct.Align[
                    cute.struct.MemRange[BFloat16, TILE * TILE * self.NUM_BUFFERS], 128
                ]
                sO_row: cute.struct.Align[
                    cute.struct.MemRange[Uint8, TILE * (TILE // 2) * self.NUM_BUFFERS], 128
                ]
                sO_col: cute.struct.Align[
                    cute.struct.MemRange[Uint8, TILE * (TILE // 2) * self.NUM_BUFFERS], 128
                ]
                sS_row: cute.struct.Align[
                    cute.struct.MemRange[Float8E4M3FN, self.CHUNK_DIM_Y * self.SCALES_PER_CHUNK_X],
                    16,
                ]
                sS_col: cute.struct.Align[
                    cute.struct.MemRange[Float8E4M3FN, self.CHUNK_DIM_X * self.SCALES_PER_CHUNK_Y],
                    16,
                ]

        else:

            @cute.struct
            class SharedStorage:  # pylint: disable=missing-class-docstring
                mbar_storage: cute.struct.MemRange[cute.Int64, self.NUM_BUFFERS]
                sX: cute.struct.Align[
                    cute.struct.MemRange[BFloat16, TILE * TILE * self.NUM_BUFFERS], 128
                ]
                sO_row: cute.struct.Align[
                    cute.struct.MemRange[Uint8, TILE * (TILE // 2) * self.NUM_BUFFERS], 128
                ]
                sS_row: cute.struct.Align[
                    cute.struct.MemRange[Float8E4M3FN, self.CHUNK_DIM_Y * self.SCALES_PER_CHUNK_X],
                    16,
                ]

        # "Allocate" shared memory
        smem = cutlass.memory.SmemAllocator()
        storage = smem.allocate(SharedStorage)

        # Create views into the shared memory
        def buffered_tile(inner_cols):
            return cute.make_layout(
                ((TILE, inner_cols), self.NUM_BUFFERS),
                stride=((inner_cols, 1), TILE * inner_cols),
            )

        sX = storage.sX.get_tensor(buffered_tile(TILE))
        sO_row = storage.sO_row.get_tensor(buffered_tile(TILE // 2))
        sS_row = storage.sS_row.get_tensor(
            cute.make_layout(
                (self.CHUNK_DIM_Y, self.SCALES_PER_CHUNK_X), stride=(self.SCALES_PER_CHUNK_X, 1)
            )
        )
        if cutlass.const_expr(cfg.RETURN_TRANSPOSE):
            sO_col = storage.sO_col.get_tensor(buffered_tile(TILE // 2))
            sS_col = storage.sS_col.get_tensor(
                cute.make_layout(
                    (self.CHUNK_DIM_X, self.SCALES_PER_CHUNK_Y),
                    stride=(self.SCALES_PER_CHUNK_Y, 1),
                )
            )
        else:
            sO_col = None
            sS_col = None

        # Bind GMEM and SMEM tensor views for TMA
        gX_tiled = cute.zipped_divide(tma_view_in, (TILE, TILE))
        tXsX, tXgX = cute.nvgpu.cpasync.tma_partition(
            tma_atom_in, 0, cute.make_layout(1), sX, gX_tiled
        )
        gO_row_tiled = cute.zipped_divide(tma_view_row, (TILE, TILE // 2))
        tOsO_row, tOgO_row = cute.nvgpu.cpasync.tma_partition(
            tma_atom_row, 0, cute.make_layout(1), sO_row, gO_row_tiled
        )
        if cutlass.const_expr(cfg.RETURN_TRANSPOSE):
            gO_col_tiled = cute.zipped_divide(tma_view_col, (TILE, TILE // 2))
            tOsO_col, tOgO_col = cute.nvgpu.cpasync.tma_partition(
                tma_atom_col, 0, cute.make_layout(1), sO_col, gO_col_tiled
            )

        # -- Runtime --
        rows, cols = mX.shape
        tidx, _, _ = cute.arch.thread_idx()
        bidx, bidy, _ = cute.arch.block_idx()  # (chunk_x, chunk_y)
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        # The input coordinates of this CTA's chunk, for the row-scaled amax lookup.
        cX_chunk = None
        if cutlass.const_expr(cfg.ROW_SCALED_NVFP4):
            cX_chunk = cute.local_tile(
                cute.make_identity_tensor(mX.shape),
                (self.CHUNK_DIM_Y, self.CHUNK_DIM_X),
                (bidy, bidx),
            )

        # Prefetch TMA descriptor of the input
        if warp_idx == 0:
            cute.nvgpu.cpasync.prefetch_descriptor(tma_atom_in)

        # Initialize mbarriers for TMA G2S input tensor copy
        mbar = storage.mbar_storage.data_ptr()
        if warp_idx == 0:
            with cute.arch.elect_one():
                for b in cutlass.range_constexpr(self.NUM_BUFFERS):
                    cute.arch.mbarrier_init(mbar + b, 1)
                # release mbarrier_init from elected thread to all threads in cluster (here: CTA)
                cute.arch.mbarrier_init_fence()
        cute.arch.sync_threads()  # acquire mbarrier_init by CTA (cluster)

        # Prefetch NUM_BUFFERS=PREFETCH_STAGES tiles + the first tile to process
        tx_count = TILE * TILE * 2  # each load is a TILE x TILE x bf16 (2 bytes) tile
        if warp_idx == 0:
            for s in cutlass.range_constexpr(self.NUM_BUFFERS):
                tile_coord = (
                    bidy * self.STAGES_Y + s // self.STAGES_X,
                    bidx * self.STAGES_X + s % self.STAGES_X,
                )
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive_and_expect_tx(mbar + s, tx_count)
                cute.copy(
                    tma_atom_in,
                    tXgX[(None, tile_coord)],
                    tXsX[(None, s)],
                    tma_bar_ptr=mbar + s,
                )

        # Compute global encode scales from supplied amax
        if cutlass.const_expr(not cfg.ROW_SCALED_NVFP4):
            S_enc_rowwise = compute_global_encode_sf(mAmaxRow[0])
        else:
            # Per-row encode scales are drawn inside the rowwise pass instead.
            S_enc_rowwise = Float32(1.0)
        if cutlass.const_expr(cfg.RETURN_TRANSPOSE):
            S_enc_colwise = compute_global_encode_sf(mAmaxCol[0])
        else:
            S_enc_colwise = Float32(1.0)

        # Construct RNG state for SR
        rng = None
        if cutlass.const_expr(cfg.USE_STOCHASTIC_ROUNDING):
            grid_dim_x, _, _ = cute.arch.grid_dim()
            # Contrary to CUDA C++ version, calculate in Int64 for correctness
            rng_sequence = (
                Int64(tidx)
                + Int64(bidx) * self.THREADS
                + Int64(bidy) * Int64(grid_dim_x) * self.THREADS
            )
            rng = PhiloxRng(
                seed=Uint64(mRngState[0]),
                subsequence=Uint64(rng_sequence),
                offset=Uint64(mRngState[1]),
            )

        # Main loop over tiles/stages in chunk
        for stage in cutlass.range_constexpr(self.STAGES):
            stage_y = stage // self.STAGES_X
            stage_x = stage % self.STAGES_X
            parity = (stage // self.NUM_BUFFERS) % 2
            buf = stage % self.NUM_BUFFERS

            # Wait for TMA G2S tile load to complete
            cute.arch.mbarrier_wait(mbar + buf, parity)

            # This stage's input tile, its staged outputs, and its tiles of the chunk's scales.
            sX_tile = sX[(None, None), buf]
            scale_tiler = (TILE, self.SCALES_PER_TILE)
            cX_tile = None
            if cutlass.const_expr(cfg.ROW_SCALED_NVFP4):
                cX_tile = cute.local_tile(cX_chunk, (TILE, TILE), (stage_y, stage_x))
            rowwise_tile(
                sX_tile,
                sO_row[(None, None), buf],
                cute.local_tile(sS_row, scale_tiler, (stage_y, stage_x)),
                cX_tile,
                mAmaxRow,
                S_enc_rowwise,
                rows,
                rng,
                THREADS=self.THREADS,
                USE_FAST_MATH=cfg.USE_FAST_MATH,
                USE_STOCHASTIC_ROUNDING=cfg.USE_STOCHASTIC_ROUNDING,
                ROW_SCALED_NVFP4=cfg.ROW_SCALED_NVFP4,
            )
            if cutlass.const_expr(cfg.RETURN_TRANSPOSE):
                colwise_tile(
                    sX_tile,
                    sO_col[(None, None), buf],
                    cute.local_tile(sS_col, scale_tiler, (stage_x, stage_y)),
                    S_enc_colwise,
                    rng,
                    THREADS=self.THREADS,
                    USE_FAST_MATH=cfg.USE_FAST_MATH,
                    USE_STOCHASTIC_ROUNDING=cfg.USE_STOCHASTIC_ROUNDING,
                )

            # Make the SMEM output writes visible to the TMA async proxy. The dedicated
            # fence.proxy.async.shared::cta, not the far costlier generic membar
            # cute.arch.fence_proxy would emit.
            cute.arch.fence_view_async_shared()
            # Before the barrier: wait for every prior TMA store to have finished reading its
            # staged output buffer. The barrier then broadcasts that to all threads, making the
            # next stage's writes into that buffer safe, and orders this stage's SMEM output
            # writes before the TMA store below. One barrier serves all three purposes; this is
            # the only syncthreads in the loop.
            if warp_idx == 0:
                cute.arch.cp_async_bulk_wait_group(0, read=True)
            cute.arch.sync_threads()

            if warp_idx == 0:
                # Store this tile's outputs. The transposed tile of chunk-relative tile (y, x)
                # lands at tile (x, y) of the transposed tensor.
                cute.copy(
                    tma_atom_row,
                    tOsO_row[(None, buf)],
                    tOgO_row[
                        (
                            None,
                            (bidy * self.STAGES_Y + stage_y, bidx * self.STAGES_X + stage_x),
                        )
                    ],
                )
                if cutlass.const_expr(cfg.RETURN_TRANSPOSE):
                    cute.copy(
                        tma_atom_col,
                        tOsO_col[(None, buf)],
                        tOgO_col[
                            (
                                None,
                                (bidx * self.STAGES_X + stage_x, bidy * self.STAGES_Y + stage_y),
                            )
                        ],
                    )
                cute.arch.cp_async_bulk_commit_group()

                # Refill the buffer this stage just consumed: every thread's reads of it
                # finished before the syncthreads above.
                if cutlass.const_expr(stage + self.NUM_BUFFERS < self.STAGES):
                    next_stage = stage + self.NUM_BUFFERS
                    tile_coord = (
                        bidy * self.STAGES_Y + next_stage // self.STAGES_X,
                        bidx * self.STAGES_X + next_stage % self.STAGES_X,
                    )
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive_and_expect_tx(mbar + buf, tx_count)
                    cute.copy(
                        tma_atom_in,
                        tXgX[(None, tile_coord)],
                        tXsX[(None, buf)],
                        tma_bar_ptr=mbar + buf,
                    )

        ## Epilogue: flush the chunk's staged scales with predicated stores. The last stage's
        ## syncthreads ordered every thread's scale writes before this point. This is the one
        ## place anything is predicated: the data tensors are covered by TMA's out-of-bounds
        ## handling, the scale tensors are not.
        row_scales_tiler = (self.CHUNK_DIM_Y, self.SCALES_PER_CHUNK_X)
        self.flush_scales(
            sS_row,
            mS_row,
            cute.local_tile(
                cute.make_identity_tensor(mS_row.shape), row_scales_tiler, (bidy, bidx)
            ),
            (rows, cols // NVFP4_BLOCK_SCALING_SIZE),
        )
        if cutlass.const_expr(cfg.RETURN_TRANSPOSE):
            col_scales_tiler = (self.CHUNK_DIM_X, self.SCALES_PER_CHUNK_Y)
            self.flush_scales(
                sS_col,
                mS_col,
                cute.local_tile(
                    cute.make_identity_tensor(mS_col.shape), col_scales_tiler, (bidx, bidy)
                ),
                (cols, rows // NVFP4_BLOCK_SCALING_SIZE),
            )

        # Wait for in-flight TMA stores before the kernel returns.
        cute.arch.cp_async_bulk_wait_group(0, read=False)

    @cute.jit
    def flush_scales(
        self,
        sS: cute.Tensor,  # (CHUNK, SCALES_PER_CHUNK) e4m3 SMEM staged scales for the whole chunk
        mS: cute.Tensor,  # padded gmem scale tensor
        cS: cute.Tensor,  # this chunk's tile of mS's coordinates
        valid: tuple,  # (rows, columns) of the scale tensor that hold scales; the rest is padding
    ):
        """Write one chunk's staged scale bytes out, one row per thread, predicated against the
        input's real extents: the padding region of the scale tensors is left untouched and
        rows/columns past the input's edge are skipped, like the CUDA kernel's Vec-based scale
        store. An interior chunk takes the vectorized path -- one 8-byte SMEM read and a
        vectorized gmem store (the padded scale stride only guarantees 4-byte alignment) --
        since the elementwise fallback's divergent byte stores are what an unoptimized epilogue
        spends most of the kernel's stalls on."""
        tidx, _, _ = cute.arch.thread_idx()
        frg = cute.make_rmem_tensor(cute.size(sS, mode=[1]), Float8E4M3FN)
        cute.autovec_copy(sS[tidx, None], frg)
        cS_row = cS[tidx, None]
        # This thread's row of the chunk, addressed from its first coordinate.
        gS_row = cute.make_tensor(
            cute.domain_offset(cS_row[0], mS).iterator, cute.make_layout(cute.size(frg))
        )
        row, _ = cS_row[0]
        if row < valid[0]:
            if cute.elem_less(cS_row[cute.size(frg) - 1], valid):  # the whole row holds scales
                # TODO(kainingz): store all 8 bytes at once where the padded scale stride allows
                # it (CuTe needs that divisibility proven), and vectorize the partial chunk
                # below, whose length is a runtime value.
                cute.autovec_copy(frg, gS_row)
            else:
                for c in cutlass.range_constexpr(cute.size(frg)):
                    if cute.elem_less(cS_row[c], valid):
                        gS_row[c] = frg[c]
