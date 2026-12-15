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
from cutlass import (
    BFloat16,
    Boolean,
    Float4E2M1FN,
    Float8E4M3FN,
    Float32,
    Int32,
    Int64,
    Uint32,
    Uint64,
)
from cuda.bindings.driver import CUstream  # pylint: disable=no-name-in-module

from transformer_engine.common.CuTeDSL.philox_rng import PhiloxRng
from transformer_engine.common.CuTeDSL.utils_fp4 import row_major, thread_tile
from .quantize_nvfp4_common import (
    CUTEDSL_DEBUG_LOGGING,
    NVFP4_BLOCK_SCALING_SIZE,
    NVFP4_SCALE_PAD_COLS,
    noop_flag_is_set,
)
from .quantize_nvfp4_g2s_general import colwise_tile, rowwise_tile
from .group_quantize_nvfp4_row_scaled_common import NVFP4RowScaledGroupQuantizeConfig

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
    _NUM_WARPS = THREADS // 32

    NUM_BUFFERS = 2  # one tile of prefetch beyond the current one
    STAGES = NUM_TILES_Y * NUM_TILES_X  # 4

    def __init__(self, cfg: NVFP4RowScaledGroupQuantizeConfig):
        self.cfg = cfg

    @cute.jit
    def __call__(
        self,
        mX: cute.Tensor,  # (capacity_rows, cols) bf16 stacked input
        mO_row: Optional[cute.Tensor],  # (capacity_rows, cols) fp4 stacked rowwise output
        mS_row: Optional[cute.Tensor],  # (capacity_rows, stride) e4m3 rowwise scale buffer
        mAmaxRow: Optional[cute.Tensor],  # (capacity_rows,) f32 per-row amax
        mO_col: Optional[cute.Tensor],  # flat fp4 buffer of the members' transposes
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
        """AOT-compiled host entrypoint. `group_quantize_nvfp4_row_scaled_cutedsl.cuh` passes these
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
            tma_atom_row, tma_view_row = cute.nvgpu.cpasync.make_tiled_tma_atom(
                cute.nvgpu.cpasync.CopyBulkTensorTileS2GOp(),
                mO_row,
                cute.make_ordered_layout((TILE, TILE), order=(1, 0)),
                (TILE, TILE),
                num_multicast=1,
            )

        # M and N are always multiple of 128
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
        # Full and empty mbarriers of the input pipeline.
        mbar = smem.allocate_array(Int64, 2 * self.NUM_BUFFERS, byte_alignment=8)

        def buffered_tile(inner_cols):
            return cute.make_layout(
                ((TILE, inner_cols), self.NUM_BUFFERS),
                stride=((inner_cols, 1), TILE * inner_cols),
            )

        def chunk_scales(rows, scales_per_row):
            return cute.make_layout((rows, scales_per_row), stride=(scales_per_row, 1))

        sX = smem.allocate_tensor(BFloat16, buffered_tile(TILE), byte_alignment=128)
        sO_row_tiles = sS_row_chunk = sO_col_tiles = sS_col_chunk = sRHT = None
        if cutlass.const_expr(cfg.RETURN_ROWWISE):
            sO_row_tiles = smem.allocate_tensor(
                Float4E2M1FN, buffered_tile(TILE), byte_alignment=128
            )
            sS_row_chunk = smem.allocate_tensor(
                Float8E4M3FN,
                chunk_scales(self.CHUNK_DIM_Y, self.SCALES_PER_CHUNK_X),
                byte_alignment=16,
            )
        if cutlass.const_expr(cfg.RETURN_COLWISE_TRANSPOSE):
            sO_col_tiles = smem.allocate_tensor(
                Float4E2M1FN, buffered_tile(TILE), byte_alignment=128
            )
            # The transposed chunk: a row per input column, its blocks along the input's rows.
            sS_col_chunk = smem.allocate_tensor(
                Float8E4M3FN,
                chunk_scales(self.CHUNK_DIM_X, self.SCALES_PER_CHUNK_Y),
                byte_alignment=16,
            )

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
                sO_row_tiles,
                cute.zipped_divide(tma_view_row, (TILE, TILE)),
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
        chunk_row_in_member = cute.assume(chunk_row - row_start, divby=self.CHUNK_DIM_Y)

        if warp_idx == 0:
            cute.nvgpu.cpasync.prefetch_descriptor(tma_atom_in)

        if cutlass.const_expr(cfg.APPLY_COLWISE_RHT):
            for i in cutlass.range_constexpr(BLOCK * BLOCK // self.THREADS):
                idx = tidx + i * self.THREADS
                sRHT[idx // BLOCK, idx % BLOCK] = mRHT[idx // BLOCK, idx % BLOCK].to(Float32)

        # Only warp 0 is the producer (issues TMA)
        producer_group = cutlass.pipeline.CooperativeGroup(cutlass.pipeline.Agent.Thread, 1)
        # Every warp is the consumer (reads the data loaded by TMA)
        consumer_group = cutlass.pipeline.CooperativeGroup(
            cutlass.pipeline.Agent.Thread, self._NUM_WARPS
        )

        pipeline = cutlass.pipeline.PipelineTmaAsync.create(
            barrier_storage=mbar,
            num_stages=self.NUM_BUFFERS,
            producer_group=producer_group,
            consumer_group=consumer_group,
            tx_count=TILE * TILE * 2,  # each load is a TILE x TILE x bf16 (2 bytes) tile
        )

        producer_state = cutlass.pipeline.make_pipeline_state(
            cutlass.pipeline.PipelineUserType.Producer, self.NUM_BUFFERS
        )
        consumer_state = cutlass.pipeline.make_pipeline_state(
            cutlass.pipeline.PipelineUserType.Consumer, self.NUM_BUFFERS
        )

        # Fill the pipeline.
        if warp_idx == 0:
            for s in cutlass.range_constexpr(self.NUM_BUFFERS):
                producer_state = self.load_tile(
                    pipeline, producer_state, tma_atom_in, tXgX, tXsX, bidx, bidy, s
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

        # The member's transpose and the amaxes of the chunk's columns.
        gO_col = None
        mAmaxCol_chunk = None
        if cutlass.const_expr(cfg.RETURN_COLWISE_TRANSPOSE):
            member_rows_aligned = cute.assume(member_rows, divby=self.CHUNK_DIM_Y)
            gO_col = cute.make_tensor(
                # Advance to the member's offset of the colwise output
                mO_col.iterator + cute.assume(row_start, divby=self.CHUNK_DIM_Y) * Int64(cols),
                # And apply the transposed layout (cols, rows) for this member
                cute.make_layout(
                    (Int64(cols), member_rows_aligned), stride=(member_rows_aligned, 1)
                ),
            )
            mAmaxCol_chunk = cute.make_tensor(
                # Advance to the member's offset of the colwise row-scaled amax
                mAmaxCol.iterator
                + (Int64(tensor_id) * Int64(cols) + Int64(bidx) * self.CHUNK_DIM_X),
                cute.make_layout(self.CHUNK_DIM_X),
            )

        # Main loop over the chunk's tiles
        for stage in cutlass.range_constexpr(self.STAGES):
            stage_y = stage // self.NUM_TILES_X
            stage_x = stage % self.NUM_TILES_X
            # Wait for this tile's load; its input buffer also indexes the staged outputs.
            pipeline.consumer_wait(consumer_state)
            buf = consumer_state.index

            sX_tile = sX[(None, None), buf]
            scale_tiler = (TILE, self.SCALES_PER_TILE)
            if cutlass.const_expr(cfg.RETURN_ROWWISE):
                sO_row_tile = sO_row_tiles[(None, None), buf]
                sS_row_tile = cute.local_tile(sS_row_chunk, scale_tiler, (stage_y, stage_x))
                cX_tile = cute.local_tile(cX_chunk, (TILE, TILE), (stage_y, stage_x)),
                rowwise_tile(
                    sX_tile,
                    sO_row_tile,
                    sS_row_tile,
                    cX_tile,
                    mAmaxRow,
                    Float32(1.0),
                    rows,
                    rng,
                    THREADS=self.THREADS,
                    USE_FAST_MATH=cfg.USE_FAST_MATH,
                    USE_STOCHASTIC_ROUNDING=cfg.USE_STOCHASTIC_ROUNDING,
                    ROW_SCALED_NVFP4=True,
                )
            if cutlass.const_expr(cfg.RETURN_COLWISE_TRANSPOSE):
                sO_col_tile = sO_col_tiles[(None, None), buf]
                sS_col_tile = cute.local_tile(sS_col_chunk, scale_tiler, (stage_x, stage_y))
                colwise_tile(
                    sX_tile,
                    sO_col_tile,
                    sS_col_tile,
                    Float32(1.0),
                    rng,
                    THREADS=self.THREADS,
                    USE_FAST_MATH=cfg.USE_FAST_MATH,
                    USE_STOCHASTIC_ROUNDING=cfg.USE_STOCHASTIC_ROUNDING,
                    mAmaxCol_tile=cute.local_tile(mAmaxCol_chunk, (TILE,), (stage_x,)),
                    sRHT=sRHT,
                    ROW_SCALED_NVFP4=True,
                )

            # This warp is done reading the input buffer. Released before the syncthreads
            # below, so the refill's producer_acquire never waits.
            pipeline.consumer_release(consumer_state)
            consumer_state.advance()

            if cutlass.const_expr(cfg.RETURN_ROWWISE):
                # Make the SMEM output writes visible to the TMA async proxy, and wait for the
                # previous TMA store to have read its staged buffer before the barrier lets the
                # next stage overwrite it.
                cute.arch.fence_view_async_shared()
                if warp_idx == 0:
                    cute.arch.cp_async_bulk_wait_group(0, read=True)
            # Orders this stage's SMEM output writes before they are stored.
            cute.arch.sync_threads()

            # Rowwise output is flushed using TMA stores
            if cutlass.const_expr(cfg.RETURN_ROWWISE):
                if warp_idx == 0:
                    tile_coord = (
                        bidy * self.NUM_TILES_Y + stage_y,
                        bidx * self.NUM_TILES_X + stage_x,
                    )
                    cute.copy(
                        tma_atom_row,
                        tOsO_row[(None, buf)],
                        tOgO_row[(None, tile_coord)],
                    )
                    cute.arch.cp_async_bulk_commit_group()

            # Colwise output is flushed using SIMT stores
            if cutlass.const_expr(cfg.RETURN_COLWISE_TRANSPOSE):
                # Write a transposed (TILE, TILE) FP4 tile to GMEM, each thread one contiguous
                # run of a row (32 fp4, 16 bytes); safe since all dims are multiples of 128.
                ELEMS_PER_THREAD = TILE * TILE // self.THREADS
                assert TILE % ELEMS_PER_THREAD == 0
                col_store_tiler, col_store_tv = cute.make_layout_tv(
                    row_major((TILE, TILE // ELEMS_PER_THREAD)),
                    row_major((1, ELEMS_PER_THREAD)),
                )
                # The tile's place in the member's transpose: (input columns, member rows).
                col_tile_coord = (
                    Int64(bidx) * self.NUM_TILES_X + stage_x,
                    chunk_row_in_member // TILE + stage_y,
                )
                sO_col_tile = sO_col_tiles[(None, None), buf]
                sO_thread = cute.composition(sO_col_tile, col_store_tv)[
                    tidx, None
                ]
                gO_thread = thread_tile(gO_col, col_store_tiler, col_store_tv, col_tile_coord, tidx)
                # Copied as 32-bit words: autovec_copy of fp4 stops at 64-bit stores.
                cute.autovec_copy(
                    cute.recast_tensor(sO_thread, Uint32), cute.recast_tensor(gO_thread, Uint32)
                )

            if warp_idx == 0:
                # Refill the input buffer this stage just released.
                if cutlass.const_expr(stage + self.NUM_BUFFERS < self.STAGES):
                    producer_state = self.load_tile(
                        pipeline,
                        producer_state,
                        tma_atom_in,
                        tXgX,
                        tXsX,
                        bidx,
                        bidy,
                        stage + self.NUM_BUFFERS,
                    )

        ## Epilogue: write the chunk's staged scales to the member's scale tensors, one chunk
        ## row per thread. The last stage's barrier ordered every scale write before this point.
        ## The chunk lies within the member, so no store needs a bounds check.
        if cutlass.const_expr(cfg.RETURN_ROWWISE):
            # Members have the same columns.
            stride = cute.assume(Int64(mS_row.shape[1]), divby=NVFP4_SCALE_PAD_COLS)
            gS_row_member = scale_tensor(
                mS_row.iterator.toint() + row_start * stride,
                member_rows,
                stride,
                cfg.WITH_GEMM_SWIZZLED_SCALES,
            )
            gS_row_chunk = cute.local_tile(
                gS_row_member, sS_row_chunk.shape, (chunk_row_in_member // self.CHUNK_DIM_Y, bidx)
            )
            self.flush_scales(sS_row_chunk, gS_row_chunk)

        if cutlass.const_expr(cfg.RETURN_COLWISE_TRANSPOSE):
            gS_col_member = scale_tensor(
                mS_col.iterator.toint() + row_start * (Int64(cols) // BLOCK),
                Int64(cols),
                cute.assume(member_rows // BLOCK, divby=self.SCALES_PER_CHUNK_Y),
                cfg.WITH_GEMM_SWIZZLED_SCALES,
            )
            gS_col_chunk = cute.local_tile(
                gS_col_member, sS_col_chunk.shape, (bidx, chunk_row_in_member // self.CHUNK_DIM_Y)
            )
            self.flush_scales(sS_col_chunk, gS_col_chunk)

        # Wait for in-flight TMA stores before the kernel returns.
        if cutlass.const_expr(cfg.RETURN_ROWWISE):
            cute.arch.cp_async_bulk_wait_group(0, read=False)

    @cute.jit
    def load_tile(
        self,
        pipeline: cutlass.pipeline.PipelineTmaAsync,
        producer_state: cutlass.pipeline.PipelineState,
        tma_atom_in: cute.CopyAtom,
        tXgX: cute.Tensor,  # TMA-partitioned GMEM input tiles
        tXsX: cute.Tensor,  # TMA-partitioned SMEM input buffers
        bidx: Int32,
        bidy: Int32,
        stage: cutlass.Constexpr[int],  # chunk-relative tile index
    ):
        """Load one tile of this CTA's chunk into the next free input buffer (warp 0 only).
        Returns the advanced producer state, which the caller rebinds so the DSL carries it out of
        the warp-0 branch."""
        pipeline.producer_acquire(producer_state)
        tile_coord = (
            bidy * self.NUM_TILES_Y + stage // self.NUM_TILES_X,
            bidx * self.NUM_TILES_X + stage % self.NUM_TILES_X,
        )
        cute.copy(
            tma_atom_in,
            tXgX[(None, tile_coord)],
            tXsX[(None, producer_state.index)],
            tma_bar_ptr=pipeline.producer_get_barrier(producer_state),
        )
        pipeline.producer_commit(producer_state)
        producer_state.advance()
        return producer_state

    @cute.jit
    def flush_scales(
        self,
        sS: cute.Tensor,  # (CHUNK, SCALES_PER_CHUNK) = (128, 8) staged scales
        gS: cute.Tensor,  # the chunk's tile of the member's scale tensor, same shape
    ):
        """Copy the staged scales to their GMEM tile, one chunk row per thread. gS's layout places
        the row: 8 contiguous bytes in the row-major layout, two runs of 4 in the swizzled one."""
        tidx, _, _ = cute.arch.thread_idx()
        sS_thread = sS[tidx, None]
        gS_thread = gS[tidx, None]
        if cutlass.const_expr(self.cfg.WITH_GEMM_SWIZZLED_SCALES):
            cute.autovec_copy(sS_thread, gS_thread)
        else:
            # One 8-byte store where the row is 8-byte aligned, else two 4-byte stores (the scale
            # stride is only guaranteed divisible by 4), as the CUDA kernel's Vec store checks.
            if gS_thread.iterator.toint() % 8 == 0:
                gS_thread_8B = cute.make_tensor(
                    cute.make_ptr(
                        Float8E4M3FN,
                        gS_thread.iterator.toint(),
                        cute.AddressSpace.gmem,
                        assumed_align=8,
                    ),
                    gS_thread.layout,
                )
                cute.autovec_copy(sS_thread, gS_thread_8B)
            else:
                cute.autovec_copy(sS_thread, gS_thread)
