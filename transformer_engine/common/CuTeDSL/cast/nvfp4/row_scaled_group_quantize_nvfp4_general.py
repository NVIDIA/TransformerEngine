# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Row-scaled grouped NVFP4 quantize-transpose kernel: the CuTeDSL counterpart of
group_row_scaled_cast_nvfp4_graph_safe_kernel in group_quantize_transpose_nvfp4.cuh.

The members of the group are stacked along the rows of one (capacity_rows, cols) input and
share its column count (VARYING_FIRST_DIM); the device-side offsets and first dims route each
128x128 chunk to its member, so the kernel is CUDA-graph safe. Every member is row-scaled NVFP4.
"""

from typing import Optional

import cutlass
from cutlass import cute
from cutlass import BFloat16, Boolean, Float8E4M3FN, Float32, Int32, Int64, Uint8, Uint64
from cuda.bindings.driver import CUstream  # pylint: disable=no-name-in-module

from transformer_engine.common.CuTeDSL.philox_rng import PhiloxRng
from .quantize_nvfp4_common import (
    CUTEDSL_DEBUG_LOGGING,
    NVFP4_BLOCK_SCALING_SIZE,
    noop_flag_is_set,
)
from .quantize_nvfp4_g2s_general import colwise_tile, rowwise_tile
from .row_scaled_group_quantize_nvfp4_common import NVFP4RowScaledGroupQuantizeConfig

# The GEMM-swizzled scale layout tiles a scale tensor into 128 rows x 4 columns blocks of 512
# bytes, each stored as (32, 4, 4) with the row's 32-residue outermost. See
# gemm_swizzled_scale_idx in swizzle.cuh.
SWIZZLE_BLOCK_ROWS = 128
SWIZZLE_BLOCK_COLS = 4
SWIZZLE_BLOCK_BYTES = SWIZZLE_BLOCK_ROWS * SWIZZLE_BLOCK_COLS


@cute.jit
def find_tensor_from_offsets(mOffsets: cute.Tensor, num_tensors: Int32, offset: Int64) -> Int32:
    """The member whose element range holds `offset`, like find_tensor_from_offsets in
    grouped_layout.cuh: a binary search over the members' starting offsets."""
    low = Int32(1)
    hi = num_tensors
    while low < hi:
        mid = low + (hi - low) // 2
        if Int64(mOffsets[mid]) <= offset:
            low = mid + 1
        else:
            hi = mid
    return low - 1


@cute.jit
def scale_tensor(
    base: Int64,  # address of the member's first scale
    rows: Int64,
    cols: Int64,  # scales per row, padding included
    WITH_GEMM_SWIZZLED_SCALES: cutlass.Constexpr[bool],
) -> cute.Tensor:
    """One member's (rows, cols) E4M3 scale tensor: row-major, or GEMM-swizzled."""
    if cutlass.const_expr(WITH_GEMM_SWIZZLED_SCALES):
        col_blocks = cute.ceil_div(cols, SWIZZLE_BLOCK_COLS)
        layout = cute.make_layout(
            ((32, 4, cute.ceil_div(rows, SWIZZLE_BLOCK_ROWS)), (SWIZZLE_BLOCK_COLS, col_blocks)),
            stride=((16, 4, col_blocks * SWIZZLE_BLOCK_BYTES), (1, SWIZZLE_BLOCK_BYTES)),
        )
    else:
        layout = cute.make_layout((rows, cols), stride=(cols, 1))
    return cute.make_tensor(
        cute.make_ptr(Float8E4M3FN, base, cute.AddressSpace.gmem, assumed_align=4), layout
    )


class NVFP4RowScaledGroupQuantizeKernel:
    """Row-scaled grouped NVFP4 quantize-transpose.

    Each CTA quantizes one 128x128 chunk, which lies within one member (every member's row count
    is a multiple of 128), as a 2x2 grid of 64x64 tiles walked with one tile of TMA prefetch,
    exactly as the single-tensor NVFP4QuantizeGeneralG2SKernel does, and with the same
    rowwise_tile / colwise_tile thread arrangements. What differs is where the results go:

    - The rowwise output and its per-row amaxes are contiguous across the members, so the
      rowwise data is TMA-stored into the stacked tensor as in the single-tensor kernel.
    - Each member's transpose (cols, M_t) has its own row stride, so the transposed tiles are
      stored from SMEM with 16-byte vector stores rather than through one TMA descriptor.
    - Every scale tensor is the member's own, at the member's base and with its own stride, in
      the row-major or the GEMM-swizzled layout.

    The transposed output is row-scaled too: each of its rows (a column of the member) is
    scaled by that column's amax, optionally after a 16x16 RHT of the column blocks.
    """

    NUM_TILES_Y = 2
    NUM_TILES_X = 2
    TILE_DIM = 64
    CHUNK_DIM_Y = NUM_TILES_Y * TILE_DIM
    CHUNK_DIM_X = NUM_TILES_X * TILE_DIM

    SCALES_PER_TILE = TILE_DIM // NVFP4_BLOCK_SCALING_SIZE  # 4
    SCALES_PER_CHUNK_X = CHUNK_DIM_X // NVFP4_BLOCK_SCALING_SIZE  # 8
    SCALES_PER_CHUNK_Y = CHUNK_DIM_Y // NVFP4_BLOCK_SCALING_SIZE  # 8

    THREADS = 128

    NUM_BUFFERS = 2  # one tile of prefetch beyond the current one
    STAGES = NUM_TILES_Y * NUM_TILES_X  # 4

    # Bytes of one transposed-tile row each thread stores at once.
    COL_STORE_BYTES = 16

    def __init__(self, cfg: NVFP4RowScaledGroupQuantizeConfig):
        self.cfg = cfg

    @cute.jit
    def __call__(
        self,
        mX: cute.Tensor,  # (capacity_rows, cols) bf16 stacked input
        mO_row: Optional[cute.Tensor],  # (capacity_rows, cols) fp4 stacked rowwise output
        mS_row: Optional[cute.Tensor],  # (capacity_rows, stride) e4m3 rowwise scale buffer
        mAmaxRow: Optional[cute.Tensor],  # (capacity_rows,) f32 per-row amax
        mO_col: Optional[cute.Tensor],  # flat u8 buffer of the members' fp4 transposes
        mS_col: Optional[cute.Tensor],  # flat e4m3 buffer of the members' transposed scales
        mAmaxCol: Optional[cute.Tensor],  # (num_tensors * cols,) f32 per-column amax
        mOffsets: cute.Tensor,  # (num_tensors + 1,) i64 element offset of each member
        mFirstDims: cute.Tensor,  # (num_tensors,) i64 rows of each member
        num_tensors: Int32,
        mNoop: cute.Pointer,  # f32 cast-noop flag; may be null, checked on device
        mRngState: Optional[cute.Tensor],  # (2,) i64 Philox {seed, offset}
        mRHT: Optional[cute.Tensor],  # (16, 16) bf16 columnwise RHT matrix
        stream: CUstream,
    ):
        """AOT-compiled host entrypoint. `row_scaled_group_quantize_nvfp4_cutedsl.cuh` passes these
        arguments in this exact order via tvm-ffi, and the config fixes which of the optional
        ones are present (see `compile_cutedsl_function_from_cfg`).

        The members' transposes are packed one after the other: member t, starting at row
        row_start and with M_t rows, has its (cols, M_t) transpose at byte cols / 2 * row_start
        and its (cols, M_t / 16) scales at cols / 16 * row_start of the transposed buffers.
        Likewise its rowwise scales start at row_start * stride. The amax of member t's
        column c is mAmaxCol[t * cols + c].
        """
        if cutlass.const_expr(CUTEDSL_DEBUG_LOGGING):
            cute.printf(
                f"[CuTeDSL] NVFP4RowScaledGroupQuantizeKernel.__call__() with config: {self.cfg}\n"
            )

        M, N = mX.shape
        TILE = self.TILE_DIM

        op_load = cute.nvgpu.cpasync.CopyBulkTensorTileG2SOp()
        tma_atom_in, tma_view_in = cute.nvgpu.cpasync.make_tiled_tma_atom(
            op_load,
            mX,
            cute.make_ordered_layout((TILE, TILE), order=(1, 0)),
            (TILE, TILE),
            num_multicast=1,
        )
        tma_atom_row = tma_view_row = None
        if cutlass.const_expr(self.cfg.RETURN_ROWWISE):
            # Two fp4 elements to a byte: a 64x64-element tile is a 64x32-byte box.
            tma_atom_row, tma_view_row = cute.nvgpu.cpasync.make_tiled_tma_atom(
                cute.nvgpu.cpasync.CopyBulkTensorTileS2GOp(),
                cute.recast_tensor(mO_row, Uint8),
                cute.make_ordered_layout((TILE, TILE // 2), order=(1, 0)),
                (TILE, TILE // 2),
                num_multicast=1,
            )

        # One CTA per chunk of the capacity; the ones past the members' rows exit at once.
        grid = [N // self.CHUNK_DIM_X, M // self.CHUNK_DIM_Y, 1]
        self.kernel(
            mX,
            mS_row,
            mAmaxRow,
            mO_col,
            mS_col,
            mAmaxCol,
            mOffsets,
            mFirstDims,
            num_tensors,
            mNoop,
            mRngState,
            mRHT,
            tma_atom_in,
            tma_view_in,
            tma_atom_row,
            tma_view_row,
        ).launch(grid=grid, block=[self.THREADS, 1, 1], stream=stream)

    @cute.kernel
    def kernel(
        self,
        mX: cute.Tensor,
        mS_row: Optional[cute.Tensor],
        mAmaxRow: Optional[cute.Tensor],
        mO_col: Optional[cute.Tensor],
        mS_col: Optional[cute.Tensor],
        mAmaxCol: Optional[cute.Tensor],
        mOffsets: cute.Tensor,
        mFirstDims: cute.Tensor,
        num_tensors: Int32,
        mNoop: cute.Pointer,
        mRngState: Optional[cute.Tensor],
        mRHT: Optional[cute.Tensor],
        tma_atom_in: cute.CopyAtom,
        tma_view_in: cute.Tensor,
        tma_atom_row: Optional[cute.CopyAtom],
        tma_view_row: Optional[cute.Tensor],
    ):
        """Device entry: skip the CTA when the noop flag is set or its chunk lies past the
        members' rows, else quantize the chunk."""
        _, bidy, _ = cute.arch.block_idx()
        _, cols = mX.shape
        skip = noop_flag_is_set(mNoop)
        chunk_offset = Int64(bidy) * self.CHUNK_DIM_Y * Int64(cols)
        if chunk_offset >= Int64(mOffsets[num_tensors]):
            skip = Boolean(True)
        if not skip:
            self.kernel_main(
                mX,
                mS_row,
                mAmaxRow,
                mO_col,
                mS_col,
                mAmaxCol,
                mOffsets,
                mFirstDims,
                num_tensors,
                mRngState,
                mRHT,
                tma_atom_in,
                tma_view_in,
                tma_atom_row,
                tma_view_row,
            )

    @cute.jit
    def kernel_main(
        self,
        mX: cute.Tensor,
        mS_row: Optional[cute.Tensor],
        mAmaxRow: Optional[cute.Tensor],
        mO_col: Optional[cute.Tensor],
        mS_col: Optional[cute.Tensor],
        mAmaxCol: Optional[cute.Tensor],
        mOffsets: cute.Tensor,
        mFirstDims: cute.Tensor,
        num_tensors: Int32,
        mRngState: Optional[cute.Tensor],
        mRHT: Optional[cute.Tensor],
        tma_atom_in: cute.CopyAtom,
        tma_view_in: cute.Tensor,
        tma_atom_row: Optional[cute.CopyAtom],
        tma_view_row: Optional[cute.Tensor],
    ):
        """Quantize this CTA's chunk."""
        # -- Trace time --
        cfg = self.cfg
        TILE = self.TILE_DIM
        BLOCK = NVFP4_BLOCK_SCALING_SIZE

        # Shared memory: NUM_BUFFERS-deep rings of input tiles and staged output tiles, and the
        # chunk's staged scales.
        smem = cutlass.memory.SmemAllocator()
        mbar = smem.allocate_array(Int64, self.NUM_BUFFERS, byte_alignment=8)

        def buffered_tile(inner_cols):
            return cute.make_layout(
                ((TILE, inner_cols), self.NUM_BUFFERS),
                stride=((inner_cols, 1), TILE * inner_cols),
            )

        def chunk_scales():
            return cute.make_layout(
                (self.CHUNK_DIM_Y, self.SCALES_PER_CHUNK_X), stride=(self.SCALES_PER_CHUNK_X, 1)
            )

        sX = smem.allocate_tensor(BFloat16, buffered_tile(TILE), byte_alignment=128)
        sO_row = sS_row = sO_col = sS_col = sRHT = None
        if cutlass.const_expr(cfg.RETURN_ROWWISE):
            sO_row = smem.allocate_tensor(Uint8, buffered_tile(TILE // 2), byte_alignment=128)
            sS_row = smem.allocate_tensor(Float8E4M3FN, chunk_scales(), byte_alignment=16)
        if cutlass.const_expr(cfg.RETURN_TRANSPOSE):
            sO_col = smem.allocate_tensor(Uint8, buffered_tile(TILE // 2), byte_alignment=128)
            sS_col = smem.allocate_tensor(Float8E4M3FN, chunk_scales(), byte_alignment=16)
        if cutlass.const_expr(cfg.APPLY_COLWISE_RHT):
            sRHT = smem.allocate_tensor(
                Float32, cute.make_layout((BLOCK, BLOCK), stride=(BLOCK, 1)), byte_alignment=16
            )

        # Bind GMEM and SMEM tensor views for TMA
        tXsX, tXgX = cute.nvgpu.cpasync.tma_partition(
            tma_atom_in,
            0,
            cute.make_layout(1),
            sX,
            cute.zipped_divide(tma_view_in, (TILE, TILE)),
        )
        if cutlass.const_expr(cfg.RETURN_ROWWISE):
            tOsO_row, tOgO_row = cute.nvgpu.cpasync.tma_partition(
                tma_atom_row,
                0,
                cute.make_layout(1),
                sO_row,
                cute.zipped_divide(tma_view_row, (TILE, TILE // 2)),
            )

        # -- Runtime --
        rows, cols = mX.shape
        tidx, _, _ = cute.arch.thread_idx()
        bidx, bidy, _ = cute.arch.block_idx()  # (chunk_x, chunk_y)
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())

        # The member this chunk belongs to, and where the chunk lies within it.
        chunk_row = Int64(bidy) * self.CHUNK_DIM_Y
        tensor_id = find_tensor_from_offsets(mOffsets, num_tensors, chunk_row * Int64(cols))
        row_start = Int64(mOffsets[tensor_id]) // Int64(cols)
        member_rows = Int64(mFirstDims[tensor_id])
        local_chunk_row = chunk_row - row_start

        if warp_idx == 0:
            cute.nvgpu.cpasync.prefetch_descriptor(tma_atom_in)

        if cutlass.const_expr(cfg.APPLY_COLWISE_RHT):
            for i in cutlass.range_constexpr(BLOCK * BLOCK // self.THREADS):
                idx = tidx + i * self.THREADS
                sRHT[idx // BLOCK, idx % BLOCK] = mRHT[idx // BLOCK, idx % BLOCK].to(Float32)

        # Initialize the mbarriers of the TMA input loads. The barrier below also publishes the
        # RHT matrix.
        if warp_idx == 0:
            with cute.arch.elect_one():
                for b in cutlass.range_constexpr(self.NUM_BUFFERS):
                    cute.arch.mbarrier_init(mbar + b, 1)
                cute.arch.mbarrier_init_fence()
        cute.arch.sync_threads()

        # Load the first NUM_BUFFERS tiles.
        tx_count = TILE * TILE * 2  # each load is a TILE x TILE x bf16 (2 bytes) tile
        if warp_idx == 0:
            for s in cutlass.range_constexpr(self.NUM_BUFFERS):
                tile_coord = (
                    bidy * self.NUM_TILES_Y + s // self.NUM_TILES_X,
                    bidx * self.NUM_TILES_X + s % self.NUM_TILES_X,
                )
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive_and_expect_tx(mbar + s, tx_count)
                cute.copy(
                    tma_atom_in, tXgX[(None, tile_coord)], tXsX[(None, s)], tma_bar_ptr=mbar + s
                )

        # Stochastic rounding: the same per-thread Philox subsequence as the CUDA kernel.
        rng = None
        if cutlass.const_expr(cfg.USE_STOCHASTIC_ROUNDING):
            grid_dim_x, _, _ = cute.arch.grid_dim()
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

        # Per-row encode scales come from the stacked per-row amaxes, addressed by the chunk's
        # input coordinates.
        cX_chunk = None
        if cutlass.const_expr(cfg.RETURN_ROWWISE):
            cX_chunk = cute.local_tile(
                cute.make_identity_tensor(mX.shape),
                (self.CHUNK_DIM_Y, self.CHUNK_DIM_X),
                (bidy, bidx),
            )
        # The member's transpose, as bytes, and the amaxes of the chunk's columns.
        gO_col = None
        mAmaxCol_chunk = None
        if cutlass.const_expr(cfg.RETURN_TRANSPOSE):
            member_row_bytes = cute.assume(member_rows // 2, divby=self.CHUNK_DIM_Y // 2)
            gO_col = cute.make_tensor(
                cute.make_ptr(
                    Uint8,
                    mO_col.iterator.toint() + row_start * (Int64(cols) // 2),
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                ),
                cute.make_layout((Int64(cols), member_row_bytes), stride=(member_row_bytes, 1)),
            )
            mAmaxCol_chunk = cute.make_tensor(
                mAmaxCol.iterator
                + (Int64(tensor_id) * Int64(cols) + Int64(bidx) * self.CHUNK_DIM_X),
                cute.make_layout(self.CHUNK_DIM_X),
            )

        # Main loop over the chunk's tiles
        for stage in cutlass.range_constexpr(self.STAGES):
            stage_y = stage // self.NUM_TILES_X
            stage_x = stage % self.NUM_TILES_X
            parity = (stage // self.NUM_BUFFERS) % 2
            buf = stage % self.NUM_BUFFERS

            cute.arch.mbarrier_wait(mbar + buf, parity)

            sX_tile = sX[(None, None), buf]
            scale_tiler = (TILE, self.SCALES_PER_TILE)
            if cutlass.const_expr(cfg.RETURN_ROWWISE):
                rowwise_tile(
                    sX_tile,
                    sO_row[(None, None), buf],
                    cute.local_tile(sS_row, scale_tiler, (stage_y, stage_x)),
                    cute.local_tile(cX_chunk, (TILE, TILE), (stage_y, stage_x)),
                    mAmaxRow,
                    Float32(1.0),
                    rows,
                    rng,
                    THREADS=self.THREADS,
                    USE_FAST_MATH=cfg.USE_FAST_MATH,
                    USE_STOCHASTIC_ROUNDING=cfg.USE_STOCHASTIC_ROUNDING,
                    ROW_SCALED_NVFP4=True,
                )
            if cutlass.const_expr(cfg.RETURN_TRANSPOSE):
                colwise_tile(
                    sX_tile,
                    sO_col[(None, None), buf],
                    cute.local_tile(sS_col, scale_tiler, (stage_x, stage_y)),
                    Float32(1.0),
                    rng,
                    THREADS=self.THREADS,
                    USE_FAST_MATH=cfg.USE_FAST_MATH,
                    USE_STOCHASTIC_ROUNDING=cfg.USE_STOCHASTIC_ROUNDING,
                    mAmaxCol_tile=cute.local_tile(mAmaxCol_chunk, (TILE,), (stage_x,)),
                    sRHT=sRHT,
                    ROW_SCALED_NVFP4=True,
                    APPLY_RHT=cfg.APPLY_COLWISE_RHT,
                )

            if cutlass.const_expr(cfg.RETURN_ROWWISE):
                # Make the SMEM output writes visible to the TMA async proxy, and wait for the
                # previous TMA store to have read its staged buffer before the barrier lets the
                # next stage overwrite it.
                cute.arch.fence_view_async_shared()
                if warp_idx == 0:
                    cute.arch.cp_async_bulk_wait_group(0, read=True)
            # Orders this stage's SMEM output writes before they are stored, and every read of
            # the input buffer before it is refilled.
            cute.arch.sync_threads()

            if cutlass.const_expr(cfg.RETURN_TRANSPOSE):
                # Store the transposed tile, one 16-byte half row per thread. The tile of
                # chunk-relative tile (y, x) covers columns x and, within the member's
                # transpose, rows y of the chunk. The next write of this staged buffer follows
                # the next stage's barrier, which every thread reaches after its store here.
                tile_row = tidx // 2
                half = tidx % 2
                col_store = (1, self.COL_STORE_BYTES)
                stores_per_tile_row = TILE // 2 // self.COL_STORE_BYTES
                cute.autovec_copy(
                    cute.local_tile(sO_col[(None, None), buf], col_store, (tile_row, half)),
                    cute.local_tile(
                        gO_col,
                        col_store,
                        (
                            Int64(bidx) * self.CHUNK_DIM_X + stage_x * TILE + tile_row,
                            (local_chunk_row // TILE + stage_y) * stores_per_tile_row + half,
                        ),
                    ),
                )

            if warp_idx == 0:
                if cutlass.const_expr(cfg.RETURN_ROWWISE):
                    cute.copy(
                        tma_atom_row,
                        tOsO_row[(None, buf)],
                        tOgO_row[
                            (
                                None,
                                (
                                    bidy * self.NUM_TILES_Y + stage_y,
                                    bidx * self.NUM_TILES_X + stage_x,
                                ),
                            )
                        ],
                    )
                    cute.arch.cp_async_bulk_commit_group()

                # Refill the buffer this stage just consumed.
                if cutlass.const_expr(stage + self.NUM_BUFFERS < self.STAGES):
                    next_stage = stage + self.NUM_BUFFERS
                    tile_coord = (
                        bidy * self.NUM_TILES_Y + next_stage // self.NUM_TILES_X,
                        bidx * self.NUM_TILES_X + next_stage % self.NUM_TILES_X,
                    )
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive_and_expect_tx(mbar + buf, tx_count)
                    cute.copy(
                        tma_atom_in,
                        tXgX[(None, tile_coord)],
                        tXsX[(None, buf)],
                        tma_bar_ptr=mbar + buf,
                    )

        ## Epilogue: write the chunk's staged scales to the member's scale tensors, one chunk
        ## row per thread. The last stage's barrier ordered every scale write before this point.
        ## The chunk lies within the member, so no store needs a bounds check.
        if cutlass.const_expr(cfg.RETURN_ROWWISE):
            stride = Int64(mS_row.shape[1])
            self.flush_scales(
                sS_row,
                scale_tensor(
                    mS_row.iterator.toint() + row_start * stride,
                    member_rows,
                    stride,
                    cfg.WITH_GEMM_SWIZZLED_SCALES,
                ),
                (local_chunk_row, Int64(bidx) * self.SCALES_PER_CHUNK_X),
            )
        if cutlass.const_expr(cfg.RETURN_TRANSPOSE):
            self.flush_scales(
                sS_col,
                scale_tensor(
                    mS_col.iterator.toint() + row_start * (Int64(cols) // BLOCK),
                    Int64(cols),
                    cute.assume(member_rows // BLOCK, divby=self.SCALES_PER_CHUNK_Y),
                    cfg.WITH_GEMM_SWIZZLED_SCALES,
                ),
                (Int64(bidx) * self.CHUNK_DIM_X, local_chunk_row // BLOCK),
            )

        # Wait for in-flight TMA stores before the kernel returns.
        if cutlass.const_expr(cfg.RETURN_ROWWISE):
            cute.arch.cp_async_bulk_wait_group(0, read=False)

    @cute.jit
    def flush_scales(
        self,
        sS: cute.Tensor,  # (CHUNK, SCALES_PER_CHUNK) e4m3 SMEM staged scales for the whole chunk
        gS: cute.Tensor,  # the member's scale tensor
        chunk_origin: tuple,  # the chunk's first (row, column) of gS
    ):
        """Store one chunk row of staged scales per thread: 8 contiguous bytes in the row-major
        layout, or two runs of 4 in the GEMM-swizzled one, where a row's scale columns change
        their 4-column block every 4."""
        tidx, _, _ = cute.arch.thread_idx()
        SCALES = cute.size(sS, mode=[1])
        frg = cute.make_rmem_tensor(SCALES, Float8E4M3FN)
        cute.autovec_copy(sS[tidx, None], frg)
        row0, col0 = chunk_origin
        origin = cute.domain_offset((row0 + tidx, col0), gS).iterator
        if cutlass.const_expr(self.cfg.WITH_GEMM_SWIZZLED_SCALES):
            # col0 is a multiple of SWIZZLE_BLOCK_COLS, so the row starts a 4-column block.
            layout = cute.make_layout(
                (SWIZZLE_BLOCK_COLS, SCALES // SWIZZLE_BLOCK_COLS),
                stride=(1, SWIZZLE_BLOCK_BYTES),
            )
        else:
            layout = cute.make_layout(SCALES)
        cute.autovec_copy(frg, cute.make_tensor(origin, layout))
