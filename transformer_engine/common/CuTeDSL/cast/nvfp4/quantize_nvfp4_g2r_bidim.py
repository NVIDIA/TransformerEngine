# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Register-resident rowwise + columnwise NVFP4 quantization: every row is read twice, once per
direction, with the second read served by L2, and only the transposed output is staged in shared
memory."""

from typing import Optional

import cutlass
from cutlass import cute
from cutlass import BFloat16, Boolean, Float32, Int32, Int64, Uint8, Uint32, Uint64
from cuda.bindings.driver import CUstream  # pylint: disable=no-name-in-module

from transformer_engine.common.CuTeDSL.utils import (
    abs_max_tree_bf16x2,
    device_compute_capability,
    device_sm_count,
    gemm_swizzled_scale_layout,
    max_num_bits_per_copy_ld_global,
    pack_f32x2,
    pack_u32x2,
    rcp_rn_f32,
)
from transformer_engine.common.CuTeDSL.utils_fp8 import (
    cvt_f32_to_fp8e4m3_code,
)
from transformer_engine.common.CuTeDSL.utils_nvfp4 import (
    block_scale_code,
    coefficient_of,
    compute_global_encode_sf,
    load_rows,
    pack_column_block,
    pack_row_block,
    quad_transposed_tv,
    row_major,
    thread_tile,
    transpose_quad_bytes,
)
from transformer_engine.common.CuTeDSL.philox_rng import (
    BLOCK_PHILOX_FOLD_SUPPORTED,
    block_philox_draws,
    columnwise_sub_hi,
    columnwise_sub_lo,
    make_block_philox,
    make_block_philox_fold,
    rowwise_sub_lo,
)
from .quantize_nvfp4_common import (
    CUTEDSL_DEBUG_LOGGING,
    NVFP4_BLOCK_SCALING_SIZE,
    noop_flag_is_set,
    philox_seed_and_offset,
    NVFP4QuantizeConfig,
    NVFP4QuantizeKernelBase,
)


def _thread_tiles(tensor: cute.Tensor, tiler, tv_layout: cute.Layout, tidx, tile_col):
    """This thread's values in every tile of column tile_col of tensor, as (value, tile row)."""
    tiles = cute.composition(cute.zipped_divide(tensor, tiler), (tv_layout, None))
    return tiles[(tidx, None), (None, tile_col)]


def _fragment(tensor: cute.Tensor, coord, value_layout: cute.Layout) -> cute.Tensor:
    """A thread's values of tensor, from the coordinate of its first value; value_layout is
    where its values lie relative to the first, the .layout of a thread_tile."""
    return cute.make_tensor(cute.domain_offset(coord, tensor).iterator, value_layout)


def _clamp(coord, shape, extent):
    """coord, moved back so that an extent-sized box from it lies inside shape."""
    (row, col), (M, K), (rows, cols) = coord, shape, extent
    return (cutlass.min(row, M - rows), cute.assume(cutlass.min(col, K - cols), divby=cols))


def _rows_in(tensor: cute.Tensor, row_order: Optional[cute.Layout]) -> cute.Tensor:
    """tensor with its rows taken in row_order, or in their order if row_order is None."""
    return tensor if row_order is None else cute.composition(tensor, (row_order, None))


def _aligned_rows(tensor: cute.Tensor, align: int) -> cute.Tensor:
    """A row-major 2D tensor whose rows are known to start align-byte aligned."""
    row_stride = cute.assume(tensor.layout.stride[0], divby=align * 8 // tensor.element_type.width)
    return cute.make_tensor(tensor.iterator, cute.make_layout(tensor.shape, stride=(row_stride, 1)))


class NVFP4QuantizeBidimensionalG2RKernel(NVFP4QuantizeKernelBase):
    """Rowwise + columnwise NVFP4 quantization from registers.

    A CTA owns _TILE_K columns and NUM_TILES tiles of _TILE_M rows, and keeps the whole
    transposed FP4 result for its columns in shared memory. Each pass maps threads to data with
    the TV layout of its thread and value layouts:
      rowwise: four rows of one 16-element block per thread, contiguous in a strip tile and
        raked through the warp's rows otherwise, or with GEMM-swizzled scales rows
        (2, 2) : (1, 32) of a tile, whose scales a lane quad stores row by row;
      colwise: four adjacent columns of one 16-row block per thread, re-reading from L2 the rows
        the rowwise pass just loaded, into the transposed staging buffer;
      drain: four lanes per four columns, lane l writing tile l of each column's transposed run;
        GEMM-swizzled transposed scales leave as whole 512-byte tiles.
    """

    # One thread per non-negative E4M3 scale byte: each fills that byte's coefficient-table entries.
    _THREADS = 128
    # Core knobs: each pass's thread layout (how threads are arranged over the pass's tile) and
    # value layout (the values one thread holds), both row-major (rows, columns) shapes.
    # make_layout_tv derives the tiler and the TV layout from them.
    # Rowwise, when K % 512 == 0: a (16, 512) tile. The four CTAs of a 512-column strip each take
    # a 16-row band of the strip's _TILE_M rows, so a warp writes 256 contiguous payload bytes and
    # whole 32-byte scale sectors. Otherwise each CTA takes its own (64, 128) tile.
    _ROWWISE_STRIP_THR = (4, 32)
    _ROWWISE_THR = (16, 8)
    _ROWWISE_VAL = (4, 16)
    # Colwise: a (64, 128) tile, which is the CTA's tile.
    _COLWISE_THR = (4, 32)
    _COLWISE_VAL = (16, 4)
    # Drain, over the transposed output in 16-element blocks: a (128 columns, 16 blocks) tile, in
    # which lane l of each column quad writes tile l.
    _DRAIN_THR = (32, 4)
    _DRAIN_VAL = (4, 4)
    # Derived: the CTA's tile, and the tiles the drain covers, the most NUM_TILES can be.
    _TILE_M = _COLWISE_THR[0] * _COLWISE_VAL[0]
    _TILE_K = _COLWISE_THR[1] * _COLWISE_VAL[1]
    _MAX_TILES = _DRAIN_THR[1]
    # Minimum resident CTAs per SM (launch bounds): the occupancy each reaches anyway.
    _MIN_CTAS_PER_SM_RNE = 7
    _MIN_CTAS_PER_SM_SR = 5
    _MAX_GRID_Y = 65535

    _BLOCKS_PER_TILE = _TILE_M // NVFP4_BLOCK_SCALING_SIZE
    # Transposed staging buffer, indexed (column, block): column c sits in slot
    # (c % 4) * 32 + c // 4, slots _STAGING_WORDS words apart. A slot stride of 2 (mod 32) words
    # puts the sixteen lanes of an 8-byte shared access on sixteen disjoint bank pairs for both
    # the colwise store and the drain's gather, and an even stride keeps every slot 8-byte
    # aligned. The scale bytes use the same slots, _STAGING_SCALE_BYTES apart.
    _STAGING_WORDS = 34
    _STAGING_SCALE_BYTES = _BLOCKS_PER_TILE * _MAX_TILES + 4
    assert _STAGING_WORDS >= 2 * _BLOCKS_PER_TILE * _MAX_TILES
    assert _STAGING_WORDS % 32 == 2
    assert _STAGING_SCALE_BYTES % 4 == 0

    @staticmethod
    def supports(cfg: NVFP4QuantizeConfig) -> bool:
        return (
            cfg.RETURN_TRANSPOSE
            and not cfg.ROW_SCALED_NVFP4
            and not cfg.USE_FAST_MATH
            and (not cfg.USE_STOCHASTIC_ROUNDING or BLOCK_PHILOX_FOLD_SUPPORTED)
        )

    @staticmethod
    @cute.jit
    def eligible_to_dispatch(
        cfg: cutlass.Constexpr[NVFP4QuantizeConfig],
        mX: cute.Tensor,
        mO_row: cute.Tensor,
        mS_row: cute.Tensor,
        mO_col: Optional[cute.Tensor],
        mS_col: Optional[cute.Tensor],
    ) -> Boolean:
        M = mX.shape[0]
        # Rows fit grid.y at one tile per CTA, and the 32-byte loads, 8-byte rowwise stores,
        # 32-byte transposed stores and 4-byte transposed scale stores are aligned (rows and
        # columns are multiples of 32, so only the bases matter).
        return (
            cute.ceil_div(M, NVFP4QuantizeBidimensionalG2RKernel._TILE_M)
            <= NVFP4QuantizeBidimensionalG2RKernel._MAX_GRID_Y
            and mX.iterator.toint() % 32 == 0
            and mO_row.iterator.toint() % 8 == 0
            and mO_col.iterator.toint() % 32 == 0
            and mS_col.iterator.toint() % 4 == 0
        )

    def __init__(self, cfg: NVFP4QuantizeConfig):
        self.cfg = cfg

    @cute.jit
    def __call__(
        self,
        mX: cute.Tensor,
        mO_row: cute.Tensor,
        mS_row: cute.Tensor,
        mO_col: Optional[cute.Tensor],
        mS_col: Optional[cute.Tensor],
        mAmaxRow: cute.Tensor,
        mAmaxCol: Optional[cute.Tensor],
        mNoop: cute.Pointer,
        mRngSeed: Optional[cute.Pointer],
        mRngOffset: Optional[cute.Pointer],
        rng_seed_val: Optional[Int64],
        rng_offset_val: Optional[Int64],
        stream: CUstream,
    ):
        if cutlass.const_expr(CUTEDSL_DEBUG_LOGGING):
            cute.printf(
                "[CuTeDSL] NVFP4QuantizeBidimensionalG2RKernel.__call__() with config:"
                f" {self.cfg}\n"
            )
        # eligible_to_dispatch checked these alignments.
        mX = cute.make_tensor(mX.iterator.align(32), mX.layout)
        mO_col = cute.make_tensor(mO_col.iterator.align(32), mO_col.layout)
        M, K = mX.shape
        args = (
            mX,
            mO_row,
            mS_row,
            mO_col,
            mS_col,
            mAmaxRow,
            mAmaxCol,
            mNoop,
            mRngSeed,
            mRngOffset,
            rng_seed_val,
            rng_offset_val,
        )
        # A strip tile needs every column of its CTAs to exist.
        strip_tiler, _ = cute.make_layout_tv(
            row_major(self._ROWWISE_STRIP_THR), row_major(self._ROWWISE_VAL)
        )
        if K % strip_tiler[1] == 0:
            self._launch(args, M, K, stream, self._ROWWISE_STRIP_THR)
        else:
            self._launch(args, M, K, stream, self._ROWWISE_THR)

    @staticmethod
    @cute.jit
    def _num_tiles(
        M: Int32, K: Int32, resident: Int64, STOCHASTIC: cutlass.Constexpr[bool]
    ) -> Int32:
        """Tiles per CTA: the most whose grid still covers half a wave of resident CTAs. Taller
        CTAs amortize the per-CTA prologue and drain; a grid under half a wave under-fills the
        device. SR on SM 10.0/10.3 makes one exception, below."""
        cls = NVFP4QuantizeBidimensionalG2RKernel
        grid_x = cute.ceil_div(K, cls._TILE_K)
        num_tiles = Int32(1)
        for n in cutlass.range_constexpr(1, cls._MAX_TILES.bit_length()):
            tiles = 1 << n
            grid = Int64(grid_x) * cute.ceil_div(Int64(M), tiles * cls._TILE_M)
            if 2 * grid >= resident:
                num_tiles = Int32(tiles)
        # SR, which is issue-bound, loses to the thin last wave of a tallest-CTA grid just over one
        # wave on these GPUs, so it halves the tiles there; on others the same band measured mixed.
        if cutlass.const_expr(STOCHASTIC and device_compute_capability() in ((10, 0), (10, 3))):
            if resident < grid and 4 * grid < 5 * resident:
                num_tiles = Int32(cls._MAX_TILES // 2)
        return num_tiles

    @cute.jit
    def _launch(self, args, M: Int32, K: Int32, stream: CUstream, ROWWISE_THR: cutlass.Constexpr):
        min_ctas = (
            self._MIN_CTAS_PER_SM_SR
            if self.cfg.USE_STOCHASTIC_ROUNDING
            else self._MIN_CTAS_PER_SM_RNE
        )
        num_tiles = self._num_tiles(
            M, K, Int64(min_ctas * device_sm_count()), self.cfg.USE_STOCHASTIC_ROUNDING
        )
        self.kernel(*args, num_tiles, ROWWISE_THR).launch(
            grid=[cute.ceil_div(K, self._TILE_K), cute.ceil_div(M, num_tiles * self._TILE_M), 1],
            block=[self._THREADS, 1, 1],
            stream=stream,
            min_blocks_per_mp=min_ctas,
            # Leave the shared-memory carveout to the driver. Derived from min_blocks_per_mp, it
            # ignores the driver's per-CTA reservation and caps residency below min_ctas.
            preferred_smem_carveout=-1,
        )

    @cute.kernel
    def kernel(
        self,
        mX: cute.Tensor,
        mO_row: cute.Tensor,
        mS_row: cute.Tensor,
        mO_col: cute.Tensor,
        mS_col: cute.Tensor,
        mAmaxRow: cute.Tensor,
        mAmaxCol: cute.Tensor,
        mNoop: cute.Pointer,
        mRngSeed: Optional[cute.Pointer],
        mRngOffset: Optional[cute.Pointer],
        rng_seed_val: Optional[Int64],
        rng_offset_val: Optional[Int64],
        NUM_TILES: Int32,
        ROWWISE_THR: cutlass.Constexpr,
    ):
        """Device entry for the rowwise + columnwise register kernel."""
        STOCHASTIC = self.cfg.USE_STOCHASTIC_ROUNDING
        SWIZZLED = self.cfg.WITH_GEMM_SWIZZLED_SCALES
        THREADS = self._THREADS
        BLOCK = NVFP4_BLOCK_SCALING_SIZE
        BLOCKS_PER_TILE = self._BLOCKS_PER_TILE
        tidx, _, _ = cute.arch.thread_idx()
        bidx, bidy, _ = cute.arch.block_idx()
        M, K = mX.shape
        tile0 = bidy * NUM_TILES  # this CTA's first tile of _TILE_M rows

        # TV layouts. A pass's block layout maps the same threads onto the 16-element blocks of
        # its tile, each holding one payload word and one scale byte.
        thr_row = row_major(ROWWISE_THR)
        val_row = row_major(self._ROWWISE_VAL)
        tiler_row, tv_row = cute.make_layout_tv(thr_row, val_row)
        blk_tiler_row, tv_row_blk = cute.make_layout_tv(
            thr_row, row_major((self._ROWWISE_VAL[0], self._ROWWISE_VAL[1] // BLOCK))
        )
        row_extent = self._ROWWISE_VAL  # the rows and columns a thread's values span
        warp_rows = cute.arch.WARP_SIZE // ROWWISE_THR[1]  # thread rows per warp
        # GEMM-swizzled scales take their own row order (row_order, below).
        if cutlass.const_expr(warp_rows > 1 and not SWIZZLED):
            # Rake each thread's rows through its warp's band of the tile, so that each load
            # instruction of a warp reads adjacent rows rather than rows four apart: the rowwise
            # pass then waits less on its loads.
            warp_band = warp_rows * self._ROWWISE_VAL[0]
            # Tile row (value row, thread row in the warp, warp) -> row; make_layout_tv's TV
            # layout is unchanged.
            rows = cute.make_layout(
                (self._ROWWISE_VAL[0], warp_rows, tiler_row[0] // warp_band),
                stride=(warp_rows, 1, warp_band),
            )
            tiler_row = (rows, tiler_row[1])
            blk_tiler_row = (rows, blk_tiler_row[1])
            row_extent = (cute.cosize(rows[0]), self._ROWWISE_VAL[1])
        # The rowwise scales leave a byte at a time through the block layout, or GEMM-swizzled
        # four bytes of a row at a time through its quad transpose.
        scale_tiler_row, tv_row_scale = blk_tiler_row, tv_row_blk
        if cutlass.const_expr(SWIZZLED):
            scale_tiler_row, tv_row_scale = quad_transposed_tv(ROWWISE_THR)
        thr_col = row_major(self._COLWISE_THR)
        tiler_col, tv_col = cute.make_layout_tv(thr_col, row_major(self._COLWISE_VAL))
        blk_tiler_col, tv_col_blk = cute.make_layout_tv(
            thr_col, row_major((self._COLWISE_VAL[0] // BLOCK, self._COLWISE_VAL[1]))
        )
        thr_drain = row_major(self._DRAIN_THR)
        tiler_drain, tv_drain = cute.make_layout_tv(thr_drain, row_major(self._DRAIN_VAL))
        # The CTAs sharing a rowwise tile; CTA bidx takes band bidx % ctas_per_row_tile of it.
        ctas_per_row_tile = tiler_row[1] // self._TILE_K
        row_band = bidx % ctas_per_row_tile
        # The knobs agree: every pass runs on all the CTA's threads, the rowwise bands of the CTAs
        # sharing a rowwise tile stack to _TILE_M rows, and the drain spans the CTA's columns and
        # the blocks of _MAX_TILES tiles.
        assert all(cute.size(thr) == THREADS for thr in (thr_row, thr_col, thr_drain))
        assert cute.size(tiler_row[0]) * ctas_per_row_tile == self._TILE_M
        assert tiler_drain == (self._TILE_K, BLOCKS_PER_TILE * self._MAX_TILES)

        # The rows of a rowwise tile in the order its TV layout takes them. With GEMM-swizzled
        # scales, row 4p + 2j + i of a 64-row tile is row 2p + 32j + i, so a thread's four rows
        # are (2, 2) : (1, 32): two adjacent 16-byte lines of both 32-row groups of the swizzled
        # layout, and a lane quad's 16 scale bytes fill half a 32-byte sector. M and K are then
        # multiples of 128, so every tile is whole.
        row_order = None
        if cutlass.const_expr(SWIZZLED):
            assert self._TILE_M == 64
            row_order = cute.make_layout((2, 2, 16, M // 64), stride=(1, 32, 2, 64))

        # This thread's coordinates in every tile of the CTA's tile column, indexed by tile row,
        # and where its values of each tensor lie relative to the first one. A tile's fragments
        # are addressed from its coordinates, so the tile loop carries 32-bit coordinates rather
        # than a 64-bit pointer per tensor.
        cX = cute.make_identity_tensor(mX.shape)
        cX_row_thread = _thread_tiles(
            _rows_in(cX, row_order), tiler_row, tv_row, tidx, bidx // ctas_per_row_tile
        )
        cX_col_thread = _thread_tiles(cX, tiler_col, tv_col, tidx, bidx)
        mO_row_blk = cute.recast_tensor(mO_row, Int64)
        mS_row_blk = cute.recast_tensor(mS_row, Uint8)
        x_row_layout = thread_tile(_rows_in(mX, row_order), tiler_row, tv_row, (0, 0), 0).layout
        o_row_layout = thread_tile(
            _rows_in(mO_row_blk, row_order), blk_tiler_row, tv_row_blk, (0, 0), 0
        ).layout
        s_row_layout = thread_tile(mS_row_blk, scale_tiler_row, tv_row_scale, (0, 0), 0).layout
        x_col_layout = thread_tile(mX, tiler_col, tv_col, (0, 0), 0).layout
        # A lane's swizzled scales are not its own blocks' (quad transpose), so they have their
        # own coordinates.
        cS_row_thread = None
        if cutlass.const_expr(SWIZZLED):
            cS_row_thread = _thread_tiles(
                _rows_in(cute.make_identity_tensor((M, K // BLOCK)), row_order),
                scale_tiler_row,
                tv_row_scale,
                tidx,
                bidx // ctas_per_row_tile,
            )

        smem = cutlass.memory.SmemAllocator()
        # [0, 128) rowwise coefficients by scale byte, [128, 256) columnwise.
        table = smem.allocate_tensor(Float32, cute.make_layout(2 * THREADS), byte_alignment=16)
        quad = self._COLWISE_VAL[1]  # a colwise thread's columns
        slots = self._TILE_K // quad
        slot_words = self._STAGING_WORDS // 2
        staging_shape = ((quad, slots), (BLOCKS_PER_TILE, self._MAX_TILES))
        sO_col = smem.allocate_tensor(
            Int64,
            cute.make_layout(
                staging_shape, stride=((slots * slot_words, slot_words), (1, BLOCKS_PER_TILE))
            ),
            byte_alignment=16,
        )
        sS_col = smem.allocate_tensor(
            Uint8,
            cute.make_layout(
                staging_shape,
                stride=(
                    (slots * self._STAGING_SCALE_BYTES, self._STAGING_SCALE_BYTES),
                    (1, BLOCKS_PER_TILE),
                ),
            ),
            byte_alignment=16,
        )
        # The colwise pass writes the staging buffers as (block, column) tiles.
        sO_col_thread = _thread_tiles(
            cute.make_tensor(sO_col.iterator, cute.select(sO_col.layout, mode=[1, 0])),
            blk_tiler_col,
            tv_col_blk,
            tidx,
            0,
        )
        sS_col_thread = _thread_tiles(
            cute.make_tensor(sS_col.iterator, cute.select(sS_col.layout, mode=[1, 0])),
            blk_tiler_col,
            tv_col_blk,
            tidx,
            0,
        )

        # Launch-wide scalars are read here but consumed further down: each heads a dependency
        # chain off a global load, so reading them first overlaps those loads with the input's.
        skip = noop_flag_is_set(mNoop)
        amax_row = mAmaxRow[0]
        amax_col = mAmaxCol[0]
        rng_seed = Uint64(0)
        rng_offset = Uint64(0)
        if cutlass.const_expr(STOCHASTIC):
            rng_seed, rng_offset = philox_seed_and_offset(
                mRngSeed, mRngOffset, rng_seed_val, rng_offset_val
            )

        # The first real load is inside the tile loop, so it cannot be hoisted above the
        # encode-scale chain; a prefetch can, and warms the first tile meanwhile.
        first = cX_row_thread[0, tile0 * ctas_per_row_tile + row_band]
        if cute.elem_less(first, mX.shape):
            gX_first = _fragment(mX, first, x_row_layout)
            for i in cutlass.range_constexpr(self._ROWWISE_VAL[0]):
                cute.arch.prefetch(gX_first[(None, i),].iterator.llvm_ptr, cache_level="L2")

        if not skip:  # CTA-uniform, and no barrier has been reached yet
            S_enc_row = compute_global_encode_sf(amax_row)
            # The usual caller passes the same global amax in both directions; recognizing that
            # from the raw bits skips a second divide chain in the CTA prologue.
            S_enc_col = S_enc_row
            if amax_col.bitcast(Uint32) != amax_row.bitcast(Uint32):
                S_enc_col = compute_global_encode_sf(amax_col)
            S_enc_row_div6 = S_enc_row * Float32(1.0 / 6.0)
            S_enc_col_div6 = S_enc_col * Float32(1.0 / 6.0)
            # Each tile folds Philox rounds 0..2 for both halves from this state, against a low
            # word that is constant for the thread: the rowwise half keys on its block column, the
            # columnwise half on the base of its four columns, with the column's offset in the quad
            # folded into the high word. Holding the folds across the tile loop can spill.
            state = None
            held_fold_row = None
            held_fold_col = None
            if cutlass.const_expr(STOCHASTIC):
                state = make_block_philox(rng_seed, rng_offset)
                # GEMM-swizzled scales hold the folds instead: there, per-tile folds can spill more.
                if cutlass.const_expr(SWIZZLED):
                    _, first_col = first
                    held_fold_row = make_block_philox_fold(
                        state, rowwise_sub_lo(Uint32(first_col // BLOCK))
                    )
                    _, first_quad_col = cX_col_thread[0, tile0]
                    held_fold_col = make_block_philox_fold(
                        state, columnwise_sub_lo(Uint32(first_quad_col))
                    )

            # Equal encode scales share one set of divides.
            S_dec_row = rcp_rn_f32(S_enc_row)
            row_coeff = coefficient_of(Uint32(tidx), S_dec_row)
            col_coeff = row_coeff
            if S_enc_col.bitcast(Uint32) != S_enc_row.bitcast(Uint32):
                col_coeff = coefficient_of(Uint32(tidx), rcp_rn_f32(S_enc_col))
            table[tidx] = row_coeff
            table[THREADS + tidx] = col_coeff
            cute.arch.sync_threads()

            for t in cutlass.range(NUM_TILES, unroll=1):
                tile = tile0 + t
                if tile * self._TILE_M < M:
                    row_tile = tile * ctas_per_row_tile + row_band
                    cX_row = cX_row_thread[None, row_tile]
                    row, col = cX_row[0]
                    fold_row = held_fold_row
                    if cutlass.const_expr(STOCHASTIC and not SWIZZLED):
                        fold_row = make_block_philox_fold(
                            state, rowwise_sub_lo(Uint32(col // BLOCK))
                        )
                    # A thread past the last row or column loads data that exists instead, so
                    # the loads need no predicate; its results are not stored.
                    self._rowwise_pass(
                        _fragment(mX, _clamp((row, col), (M, K), row_extent), x_row_layout),
                        cX_row,
                        cute.elem_less((row, col), (M, K)),  # a thread's rows are all in or out
                        _fragment(mO_row_blk, (row, col // BLOCK), o_row_layout),
                        _fragment(
                            mS_row_blk,
                            cS_row_thread[0, row_tile] if SWIZZLED else (row, col // BLOCK),
                            s_row_layout,
                        ),
                        _fragment(mX, cX_row_thread[0, row_tile + ctas_per_row_tile], x_row_layout),
                        t + 1 < NUM_TILES and (tile + 2) * self._TILE_M <= M,
                        table,
                        S_enc_row_div6,
                        fold_row,
                        STOCHASTIC,
                    )
                    cX_col = cX_col_thread[None, tile]
                    fold_col = held_fold_col
                    if cutlass.const_expr(STOCHASTIC and not SWIZZLED):
                        _, quad_col = cX_col[0]
                        fold_col = make_block_philox_fold(
                            state, columnwise_sub_lo(Uint32(quad_col))
                        )
                    self._colwise_pass(
                        _fragment(mX, _clamp(cX_col[0], (M, K), self._COLWISE_VAL), x_col_layout),
                        cX_col,
                        sO_col_thread[None, t],
                        sS_col_thread[None, t],
                        table,
                        S_enc_col_div6,
                        fold_col,
                        STOCHASTIC,
                    )

            cute.arch.sync_threads()

            # Drain from this CTA's first transposed column and tile; tiles start 32-byte aligned.
            mO_col_blk = cute.recast_tensor(mO_col, Int64)
            mS_col_blk = cute.recast_tensor(mS_col, Uint8)
            origin = (
                bidx * self._TILE_K,
                cute.assume(tile0 * BLOCKS_PER_TILE, divby=BLOCKS_PER_TILE),
            )
            num_blocks = M // BLOCK  # blocks in a transposed row
            # Transposed rows are 32-byte aligned when M % 64 == 0, and 16-byte aligned otherwise.
            gO_col_32 = cute.domain_offset(origin, _aligned_rows(mO_col_blk, 32))
            gO_col_16 = cute.domain_offset(origin, _aligned_rows(mO_col_blk, 16))
            gS_col = cute.domain_offset(origin, mS_col_blk)
            cO_col = cute.domain_offset(origin, cute.make_identity_tensor(mO_col_blk.shape))
            self._drain(
                thread_tile(sO_col, tiler_drain, tv_drain, (0, 0), tidx),
                thread_tile(sS_col, tiler_drain, tv_drain, (0, 0), tidx),
                thread_tile(gO_col_32, tiler_drain, tv_drain, (0, 0), tidx),
                thread_tile(gO_col_16, tiler_drain, tv_drain, (0, 0), tidx),
                thread_tile(gS_col, tiler_drain, tv_drain, (0, 0), tidx),
                thread_tile(cO_col, tiler_drain, tv_drain, (0, 0), tidx),
                K,
                # This CTA's blocks of a transposed row end at its last tile or the matrix's end.
                cutlass.min((tile0 + NUM_TILES) * BLOCKS_PER_TILE, num_blocks),
                num_blocks % BLOCKS_PER_TILE == 0,
            )
            if cutlass.const_expr(SWIZZLED):
                self._drain_swizzled_scales(
                    sS_col,
                    mS_col_blk,
                    tile0,
                    cutlass.min((tile0 + NUM_TILES) * BLOCKS_PER_TILE, num_blocks),
                )

    @cute.jit
    def _rowwise_pass(
        self,
        gX: cute.Tensor,
        cX: cute.Tensor,
        in_bounds: Boolean,
        gO: cute.Tensor,
        gS: cute.Tensor,
        gX_next: cute.Tensor,
        prefetch_next: Boolean,
        table: cute.Tensor,
        S_enc_div6: Float32,
        fold,
        STOCHASTIC: cutlass.Constexpr,
    ):
        """Quantize this thread's rowwise blocks of one tile: gX holds its (16 columns, 4 rows)
        of input and cX their coordinates, gO the four rows' payload words, gS their scale bytes
        (with GEMM-swizzled scales, the four scales its lane stores after the quad transpose),
        and gX_next its input in the next tile."""
        SWIZZLED = self.cfg.WITH_GEMM_SWIZZLED_SCALES
        BLOCK = NVFP4_BLOCK_SCALING_SIZE
        ROWS = self._ROWWISE_VAL[0]

        load_atom = cute.make_copy_atom(
            cute.nvgpu.CopyG2ROp(),
            BFloat16,
            num_bits_per_copy=min(BLOCK * BFloat16.width, max_num_bits_per_copy_ld_global()),
        )
        v = load_rows(load_atom, gX)

        # Warm L2 for the next tile under SR only: RNE streams near its DRAM ceiling and a
        # lookahead competes with demand loads, while SR has the slack for it to land.
        if cutlass.const_expr(STOCHASTIC):
            if prefetch_next and in_bounds:
                for i in cutlass.range_constexpr(ROWS):
                    cute.arch.prefetch(gX_next[(None, i),].iterator.llvm_ptr, cache_level="L2")

        # The Philox chain depends only on the row, never on the data, so it goes before the
        # amax trees that stall on the loads.
        rnd = [None] * ROWS
        if cutlass.const_expr(STOCHASTIC):
            rows = [Uint32(cX[(0, i),][0]) for i in range(ROWS)]
            for g in cutlass.range_constexpr(0, ROWS, 2):
                draws = block_philox_draws([rows[g], rows[g + 1]], fold)
                rnd[g] = draws[0]
                rnd[g + 1] = draws[1]
        codes = [block_scale_code(v[i], S_enc_div6) for i in range(ROWS)]
        if cutlass.const_expr(SWIZZLED):
            # Stored before the blocks pack, so that the word is not held across them.
            tidx, _, _ = cute.arch.thread_idx()
            rS_quad = cute.make_rmem_tensor(ROWS, Uint8)
            cute.recast_tensor(rS_quad, Uint32)[0] = transpose_quad_bytes(codes, tidx)
            if in_bounds:
                quad_atom = cute.make_copy_atom(cute.nvgpu.CopyR2GOp(), Uint8, num_bits_per_copy=32)
                cute.copy(quad_atom, rS_quad, gS)
        coeffs = [table[Int32(codes[i])] for i in range(ROWS)]
        coeff2 = [pack_f32x2(c, c) for c in coeffs]
        rO = cute.make_rmem_tensor(ROWS, Int64)
        rS = cute.make_rmem_tensor(ROWS, Uint8)
        for i in cutlass.range_constexpr(ROWS):
            w0, w1 = pack_row_block(v[i], coeff2[i], rnd[i], STOCHASTIC)
            rO[i] = pack_u32x2(w0, w1)
            rS[i] = Uint8(codes[i])
        if in_bounds:
            payload_atom = cute.make_copy_atom(cute.nvgpu.CopyR2GOp(), Int64, num_bits_per_copy=64)
            scale_atom = cute.make_copy_atom(cute.nvgpu.CopyR2GOp(), Uint8, num_bits_per_copy=8)
            cute.copy(payload_atom, rO, gO)
            if cutlass.const_expr(not SWIZZLED):
                cute.copy(scale_atom, rS, gS)

    @cute.jit
    def _colwise_pass(
        self,
        gX: cute.Tensor,
        cX: cute.Tensor,
        sO: cute.Tensor,
        sS: cute.Tensor,
        table: cute.Tensor,
        S_enc_div6: Float32,
        fold,
        STOCHASTIC: cutlass.Constexpr,
    ):
        """Quantize this thread's columnwise blocks of one tile: gX holds its (4 columns, 16 rows)
        of input and cX their coordinates, sO and sS the four columns' staging slots. A block
        past the matrix's end is staged but never drained."""
        THREADS = self._THREADS
        BLOCK = NVFP4_BLOCK_SCALING_SIZE
        COLS = self._COLWISE_VAL[1]

        # The rows the rowwise pass just read are still in L2, so this column-major pass is a
        # cache re-read rather than a second DRAM stream.
        load_atom = cute.make_copy_atom(
            cute.nvgpu.CopyG2ROp(), BFloat16, num_bits_per_copy=COLS * BFloat16.width
        )
        rX = cute.make_rmem_tensor((COLS, BLOCK), BFloat16)
        for r in cutlass.range_constexpr(BLOCK):
            cute.copy(load_atom, gX[(None, r),], rX[None, r])
        words = cute.recast_tensor(rX, Uint32)
        raw = [[words[p, r] for r in range(BLOCK)] for p in range(COLS // 2)]  # column pair p

        # High word = (row block, column inside the quad); the quad base is in the folded low
        # word, so the four columns differ only in two bits.
        rnd = [None] * COLS
        if cutlass.const_expr(STOCHASTIC):
            row, _ = cX[0]
            row_block = Uint32(row) >> Uint32(4)
            for g in cutlass.range_constexpr(0, COLS, 2):
                draws = block_philox_draws(
                    [
                        columnwise_sub_hi(row_block, Uint32(g)),
                        columnwise_sub_hi(row_block, Uint32(g + 1)),
                    ],
                    fold,
                )
                rnd[g] = draws[0]
                rnd[g + 1] = draws[1]
        # Both 16-row amax trees and all four coefficient lookups resolve before any column
        # packs, so the four shared loads are in flight together.
        codes = [None] * COLS
        for p in cutlass.range_constexpr(COLS // 2):  # one packed word holds a pair of columns
            pair_amax = abs_max_tree_bf16x2(raw[p]) & Uint32(0x7FFF7FFF)
            codes[2 * p] = cvt_f32_to_fp8e4m3_code(
                (pair_amax << Uint32(16)).bitcast(Float32) * S_enc_div6
            )
            codes[2 * p + 1] = cvt_f32_to_fp8e4m3_code(
                (pair_amax & Uint32(0xFFFF0000)).bitcast(Float32) * S_enc_div6
            )
        coeffs = [table[THREADS + Int32(codes[k])] for k in range(COLS)]
        coeff2 = [pack_f32x2(c, c) for c in coeffs]
        for p in cutlass.range_constexpr(COLS // 2):
            for q in cutlass.range_constexpr(2):
                k = 2 * p + q
                w0, w1 = pack_column_block(raw[p], coeff2[k], rnd[k], q == 0, STOCHASTIC)
                sO[k] = pack_u32x2(w0, w1)
                sS[k] = Uint8(codes[k])

    @cute.jit
    def _drain(
        self,
        sO_thread: cute.Tensor,
        sS_thread: cute.Tensor,
        gO_thread_32: cute.Tensor,
        gO_thread_16: cute.Tensor,
        gS_thread: cute.Tensor,
        cO_thread: cute.Tensor,
        K: Int32,
        end_block: Int32,
        wide: Boolean,
    ):
        """Write this thread's tile of four transposed columns: sO_thread and sS_thread hold the
        staged (4 blocks, 4 columns) of payload and scales, gO_thread_* (32- and 16-byte aligned
        views) and gS_thread their destinations, cO_thread their (column, block) coordinates.
        end_block bounds the CTA's blocks; wide says whole tiles are 32-byte aligned. GEMM-swizzled
        scales leave separately (_drain_swizzled_scales)."""
        SCALES = not self.cfg.WITH_GEMM_SWIZZLED_SCALES
        COLUMNS, BLOCKS = self._DRAIN_VAL
        sector_atom = cute.make_copy_atom(cute.nvgpu.CopyR2GOp(), Int64, num_bits_per_copy=256)
        pair_atom = cute.make_copy_atom(cute.nvgpu.CopyR2GOp(), Int64, num_bits_per_copy=128)
        scale_atom = cute.make_copy_atom(cute.nvgpu.CopyR2GOp(), Uint8, num_bits_per_copy=32)
        scale_pair_atom = cute.make_copy_atom(cute.nvgpu.CopyR2GOp(), Uint8, num_bits_per_copy=16)
        pair = (BLOCKS // 2,)
        for q in cutlass.range_constexpr(COLUMNS):
            col, blk = cO_thread[(0, q),]
            if col < K and blk < end_block:
                rO = cute.make_rmem_tensor(BLOCKS, Int64)
                rS = cute.make_rmem_tensor(BLOCKS, Uint8)
                cute.autovec_copy(sO_thread[(None, q),], rO)
                if cutlass.const_expr(SCALES):
                    cute.autovec_copy(sS_thread[(None, q),], rS)
                if blk + BLOCKS <= end_block:
                    if wide:
                        cute.copy(sector_atom, rO, gO_thread_32[(None, q),])
                    else:
                        cute.copy(pair_atom, rO, gO_thread_16[(None, q),])
                    if cutlass.const_expr(SCALES):
                        cute.copy(scale_atom, rS, gS_thread[(None, q),])
                else:  # the last tile of an M % 64 == 32 matrix holds two blocks
                    cute.copy(
                        pair_atom,
                        cute.local_tile(rO, pair, (0,)),
                        cute.local_tile(gO_thread_16[(None, q),], pair, (0,)),
                    )
                    if cutlass.const_expr(SCALES):
                        cute.copy(
                            scale_pair_atom,
                            cute.local_tile(rS, pair, (0,)),
                            cute.local_tile(gS_thread[(None, q),], pair, (0,)),
                        )

    @cute.jit
    def _drain_swizzled_scales(
        self, sS: cute.Tensor, mS_col: cute.Tensor, tile0: Int32, end_block: Int32
    ):
        """Write this CTA's staged transposed scales, sS, to the GEMM-swizzled mS_col: the
        (128 columns, 4 blocks) of a tile are one 512-byte tile of the layout, of which thread t
        writes bytes [4t, 4t + 4). end_block bounds the CTA's blocks."""
        BLOCKS_PER_TILE = self._BLOCKS_PER_TILE
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        tiler = (self._TILE_K, BLOCKS_PER_TILE)
        tv = cute.composition(
            cute.right_inverse(gemm_swizzled_scale_layout(*tiler)),
            row_major((self._THREADS, BLOCKS_PER_TILE)),
        )
        assert cute.size(tv) == self._TILE_K * BLOCKS_PER_TILE
        atom = cute.make_copy_atom(cute.nvgpu.CopyR2GOp(), Uint8, num_bits_per_copy=32)
        for t in cutlass.range_constexpr(self._MAX_TILES):
            if (tile0 + t) * BLOCKS_PER_TILE < end_block:
                rS = cute.make_rmem_tensor(BLOCKS_PER_TILE, Uint8)
                cute.autovec_copy(thread_tile(sS, tiler, tv, (0, t), tidx), rS)
                cute.copy(atom, rS, thread_tile(mS_col, tiler, tv, (bidx, tile0 + t), tidx))
