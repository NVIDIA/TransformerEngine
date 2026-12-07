# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Register-resident rowwise-only NVFP4 quantization: each 16-element block streams from one
32-byte load straight to its 8 output bytes, with no shared-memory staging of the data."""

from typing import Optional

import cutlass
from cutlass import cute
from cutlass import BFloat16, Boolean, Float32, Int32, Int64, Uint8, Uint32, Uint64
from cuda.bindings.driver import CUstream  # pylint: disable=no-name-in-module

from transformer_engine.common.CuTeDSL.utils import (
    create_l2_policy,
    device_sm_count,
    max_num_bits_per_copy_ld_global,
    pack_f32x2,
    pack_u32x2,
    rcp_rn_f32,
)
from transformer_engine.common.CuTeDSL.utils_nvfp4 import (
    block_scale_code,
    coefficient_of,
    compute_global_encode_sf,
    load_rows,
    pack_row_block,
    quad_transposed_tv,
    row_major,
    thread_tile,
    transpose_quad_bytes,
    with_int32_row_stride,
)
from transformer_engine.common.CuTeDSL.philox_rng import (
    BLOCK_PHILOX_FOLD_SUPPORTED,
    block_philox_draws,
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


class NVFP4QuantizeRowwiseG2RKernel(NVFP4QuantizeKernelBase):
    """Rowwise-only NVFP4 quantization from registers.

    A CTA owns NUM_TILES tiles stacked down one column strip. The TV layout of a tile gives each
    thread one 16-element block in each of the tile's rows, so a thread holds one 32-byte load
    per row in flight while the next tile is prefetched into L2. The per-block coefficient
    depends only on the block's scale byte, so its IEEE divide is evaluated once per CTA into a
    shared-memory table indexed by that byte. Stochastic rounding draws Philox once per block
    (philox_rng.make_block_philox_fold). With GEMM-swizzled scales a lane quad transposes its
    4x4 scale bytes, so that each lane stores one row's four scales as one word.
    """

    # One thread per non-negative E4M3 scale byte: each fills that byte's coefficient-table entry.
    _THREADS = 128
    # Core knobs: the thread layout (how threads are arranged over a tile) and the value layout
    # (the values one thread holds), both row-major (rows, columns) shapes. make_layout_tv derives
    # a (4, 2048) tile from them: one 16-element block of each of four rows per thread.
    _THR = (1, 128)
    _VAL = (4, 16)
    assert _THR[0] * _THR[1] == _THREADS
    # Tiles per CTA. Round-to-nearest is memory-bound, and one tile (four loads in flight per
    # thread) is where more CTAs stop buying latency hiding. Stochastic rounding is bound by the
    # Philox chain, so taller CTAs amortize the per-CTA prologue; it doubles _NUM_TILES_SR while
    # the grid still fills the GPU.
    _NUM_TILES_RNE = 1
    _NUM_TILES_SR = 2
    # Minimum resident CTAs per SM (launch bounds): the occupancy each reaches anyway. Under SR,
    # 64 registers instead of 72 buys a quarter more warps to hide Philox with.
    _MIN_CTAS_PER_SM_RNE = 10
    _MIN_CTAS_PER_SM_SR = 8
    _MAX_GRID_Y = 65535

    @classmethod
    def _tv_layout(cls):
        """The tile and its TV layout, from the core knobs."""
        return cute.make_layout_tv(row_major(cls._THR), row_major(cls._VAL))

    @staticmethod
    def supports(cfg: NVFP4QuantizeConfig) -> bool:
        return (
            not cfg.RETURN_TRANSPOSE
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
        cls = NVFP4QuantizeRowwiseG2RKernel
        M, K = mX.shape
        tiler, _ = cls._tv_layout()
        # Rows fit grid.y at one tile per CTA, and the 32-byte loads and 8-byte stores are
        # aligned (rows and columns are multiples of 32, so only the bases matter).
        eligible = (
            cute.ceil_div(M, tiler[0]) <= cls._MAX_GRID_Y
            and mX.iterator.toint() % 32 == 0
            and mO_row.iterator.toint() % 8 == 0
        )
        if cutlass.const_expr(cfg.USE_STOCHASTIC_ROUNDING):
            # SR with compact scales addresses rows with 32-bit strides (see kernel), so every
            # element offset must fit in an Int32; larger SR inputs go to the g2s kernel.
            eligible = eligible and Int64(M) * K < 2**31
        return eligible

    def __init__(self, cfg: NVFP4QuantizeConfig):
        self.cfg = cfg

    @cute.jit
    def __call__(
        self,
        mX: cute.Tensor,
        mO_row: cute.Tensor,
        mS_row: cute.Tensor,
        mO_col: Optional[cute.Tensor],  # Unused, kept for API compatibility
        mS_col: Optional[cute.Tensor],  # Unused, kept for API compatibility
        mAmaxRow: cute.Tensor,
        mAmaxCol: Optional[cute.Tensor],  # Unused, kept for API compatibility
        mNoop: cute.Pointer,
        mRngSeed: Optional[cute.Pointer],
        mRngOffset: Optional[cute.Pointer],
        rng_seed_val: Optional[Int64],
        rng_offset_val: Optional[Int64],
        stream: CUstream,
    ):
        if cutlass.const_expr(CUTEDSL_DEBUG_LOGGING):
            cute.printf(
                f"[CuTeDSL] NVFP4QuantizeRowwiseG2RKernel.__call__() with config: {self.cfg}\n"
            )
        # eligible_to_dispatch checked this alignment.
        mX = cute.make_tensor(mX.iterator.align(32), mX.layout)
        M, K = mX.shape
        tiler, _ = self._tv_layout()
        grid_x = cute.ceil_div(K, tiler[1])
        args = (
            mX,
            mO_row,
            mS_row,
            mAmaxRow,
            mNoop,
            mRngSeed,
            mRngOffset,
            rng_seed_val,
            rng_offset_val,
        )
        if cutlass.const_expr(self.cfg.USE_STOCHASTIC_ROUNDING):
            # Under SR the Philox chain, not DRAM, sets the pace, so the per-CTA prologue (amax
            # load, divides, coefficient table, barrier) is a real fraction of each CTA. Doubling
            # the tiles halves it, worth taking whenever the taller grid still fills the device.
            resident = self._MIN_CTAS_PER_SM_SR * device_sm_count()
            if Int64(grid_x) * cute.ceil_div(M, 2 * self._NUM_TILES_SR * tiler[0]) >= resident:
                self._launch(args, grid_x, M, stream, 2 * self._NUM_TILES_SR)
            else:
                self._launch(args, grid_x, M, stream, self._NUM_TILES_SR)
        else:
            self._launch(args, grid_x, M, stream, self._NUM_TILES_RNE)

    @cute.jit
    def _launch(
        self, args, grid_x: Int32, M: Int32, stream: CUstream, NUM_TILES: cutlass.Constexpr
    ):
        tiler, _ = self._tv_layout()
        min_ctas = (
            self._MIN_CTAS_PER_SM_SR
            if self.cfg.USE_STOCHASTIC_ROUNDING
            else self._MIN_CTAS_PER_SM_RNE
        )
        self.kernel(*args, NUM_TILES).launch(
            grid=[grid_x, cute.ceil_div(M, NUM_TILES * tiler[0]), 1],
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
        mAmaxRow: cute.Tensor,
        mNoop: cute.Pointer,
        mRngSeed: Optional[cute.Pointer],
        mRngOffset: Optional[cute.Pointer],
        rng_seed_val: Optional[Int64],
        rng_offset_val: Optional[Int64],
        NUM_TILES: cutlass.Constexpr,
    ):
        """Device entry for the rowwise-only register kernel."""
        STOCHASTIC = self.cfg.USE_STOCHASTIC_ROUNDING
        SWIZZLED = self.cfg.WITH_GEMM_SWIZZLED_SCALES
        BLOCK = NVFP4_BLOCK_SCALING_SIZE
        ROWS = self._VAL[0]  # a thread's rows in a tile, one 32-byte load each
        tidx, _, _ = cute.arch.thread_idx()
        bidx, bidy, _ = cute.arch.block_idx()
        if cutlass.const_expr(STOCHASTIC and not SWIZZLED):
            # SR is issue-bound, and 32-bit row strides address rows in fewer instructions than
            # CuTe's 64-bit layout math; they need the size limit in eligible_to_dispatch. Rows
            # start on a whole block.
            # GEMM-swizzled scales skip the views, which can spill next to the quad transpose.
            mX = with_int32_row_stride(mX, BLOCK)
            mO_row = with_int32_row_stride(mO_row, BLOCK)
            mS_row = with_int32_row_stride(mS_row)
        K = mX.shape[1]

        # TV layouts. The block layout maps the same threads onto the tile's 16-element blocks,
        # each one payload word and one scale byte.
        tiler, tv = self._tv_layout()
        blk_tiler, tv_blk = cute.make_layout_tv(
            row_major(self._THR), row_major((self._VAL[0], self._VAL[1] // BLOCK))
        )
        # GEMM-swizzled scales leave four bytes of a row at a time, through the block layout's
        # quad transpose.
        if cutlass.const_expr(SWIZZLED):
            quad_tiler, tv_quad = quad_transposed_tv(self._THR)
            quad_atom = cute.make_copy_atom(cute.nvgpu.CopyR2GOp(), Uint8, num_bits_per_copy=32)
        mO_blk = cute.recast_tensor(mO_row, Int64)
        mS_blk = cute.recast_tensor(mS_row, Uint8)
        cX = cute.make_identity_tensor(mX.shape)

        # This CTA's tiles, in tile column bidx. Every row of them is inside the matrix: a CTA's
        # rows divide 32, and M % 32 == 0.
        tiles = [(bidy * NUM_TILES + t, bidx) for t in range(NUM_TILES)]

        # A thread past the last column loads thread 0's blocks instead, so the loads need no
        # predicate; its results are not stored.
        _, col = thread_tile(cX, tiler, tv, tiles[0], tidx)[0]
        in_bounds = col < K
        x_tidx = tidx
        if not in_bounds:
            x_tidx = Int32(0)

        smem = cutlass.memory.SmemAllocator()
        # Rowwise RNE consumes every coefficient as a packed pair, so it stores that form once;
        # SR keeps the narrower float.
        table = smem.allocate_tensor(
            Float32 if STOCHASTIC else Int64, cute.make_layout(self._THREADS), byte_alignment=16
        )

        # Launch-wide scalars are read here but consumed further down: each heads a dependency
        # chain off a global load, so reading them first overlaps those loads with the input's.
        skip = noop_flag_is_set(mNoop)
        amax_row = mAmaxRow[0]
        rng_seed = Uint64(0)
        rng_offset = Uint64(0)
        if cutlass.const_expr(STOCHASTIC):
            rng_seed, rng_offset = philox_seed_and_offset(
                mRngSeed, mRngOffset, rng_seed_val, rng_offset_val
            )

        # TODO(tdophung): load through the read-only path too once
        # https://github.com/NVIDIA/cutlass/issues/3726 is fixed.
        # ld.global.nc.L2::evict_first.v8.b32 can be faster here, but a CuTe copy cannot set both
        # hints today: invariant=True drops the cache policy. A copy atom with both hints, or that
        # PTX through cute.arch.inline_ptx, restores it.
        load_atom = cute.make_copy_atom(
            cute.nvgpu.CopyG2ROp(),
            BFloat16,
            num_bits_per_copy=min(BLOCK * BFloat16.width, max_num_bits_per_copy_ld_global()),
        )
        evict_first = create_l2_policy(False)  # the input is read once
        payload_atom = cute.make_copy_atom(cute.nvgpu.CopyR2GOp(), Int64, num_bits_per_copy=64)
        scale_atom = cute.make_copy_atom(cute.nvgpu.CopyR2GOp(), Uint8, num_bits_per_copy=8)

        v = load_rows(load_atom, thread_tile(mX, tiler, tv, tiles[0], x_tidx), evict_first)

        if not skip:  # CTA-uniform, and no barrier has been reached yet
            # Resolve the RNG first: its offset-dependent multiply has the longer wait, and the
            # already-issued loads continue toward readiness behind it. The block column is a
            # thread constant, so placing it in the subsequence's low word folds rounds 0..2.
            fold = None
            if cutlass.const_expr(STOCHASTIC):
                fold = make_block_philox_fold(
                    make_block_philox(rng_seed, rng_offset), rowwise_sub_lo(Uint32(col // BLOCK))
                )

            S_enc = compute_global_encode_sf(amax_row)
            S_enc_div6 = S_enc * Float32(1.0 / 6.0)
            # One table entry per thread; its barrier is deferred into the first tile, past that
            # tile's amax trees, which depend only on the input already in flight.
            coeff = coefficient_of(Uint32(tidx), rcp_rn_f32(S_enc))
            if cutlass.const_expr(STOCHASTIC):
                table[tidx] = coeff
            else:
                table[tidx] = pack_f32x2(coeff, coeff)

            for t in cutlass.range_constexpr(NUM_TILES):
                if cutlass.const_expr(t > 0):
                    v = load_rows(
                        load_atom, thread_tile(mX, tiler, tv, tiles[t], x_tidx), evict_first
                    )
                # Register-free L2 warm-up for the next tile.
                if cutlass.const_expr(t + 1 < NUM_TILES):
                    if in_bounds:
                        gX_next = thread_tile(mX, tiler, tv, tiles[t + 1], tidx)
                        for i in cutlass.range_constexpr(ROWS):
                            cute.arch.prefetch(
                                gX_next[(None, i),].iterator.llvm_ptr, cache_level="L2"
                            )
                cX_tile = thread_tile(cX, tiler, tv, tiles[t], tidx)
                rows = [Uint32(cX_tile[(0, i),][0]) for i in range(ROWS)]
                # The tile's first random pair needs none of the loaded data, so draw it before
                # the amax trees that stall on the loads.
                rnd0 = None
                if cutlass.const_expr(STOCHASTIC):
                    rnd0 = block_philox_draws(rows[0:2], fold)
                # Every block's amax tree and scale byte resolve before any of them packs.
                codes = [block_scale_code(v[i], S_enc_div6) for i in range(ROWS)]
                if cutlass.const_expr(t == 0):
                    cute.arch.sync_threads()  # the coefficient table is read only from here on
                if cutlass.const_expr(SWIZZLED):
                    # Stored before the blocks pack, so that the word is not held across them.
                    rS_quad = cute.make_rmem_tensor(ROWS, Uint8)
                    cute.recast_tensor(rS_quad, Uint32)[0] = transpose_quad_bytes(codes, tidx)
                    if in_bounds:
                        gS_quad = thread_tile(mS_blk, quad_tiler, tv_quad, tiles[t], tidx)
                        cute.copy(quad_atom, rS_quad, gS_quad)

                rO = cute.make_rmem_tensor(ROWS, Int64)
                rS = cute.make_rmem_tensor(ROWS, Uint8)
                for g in cutlass.range_constexpr(0, ROWS, 2):
                    rnd = [None, None]
                    if cutlass.const_expr(STOCHASTIC):
                        if cutlass.const_expr(g == 0):
                            rnd = rnd0
                        else:
                            rnd = block_philox_draws(rows[g : g + 2], fold)
                    for i in cutlass.range_constexpr(g, g + 2):
                        if cutlass.const_expr(STOCHASTIC):
                            coeff = table[Int32(codes[i])]
                            coeff2 = pack_f32x2(coeff, coeff)
                        else:
                            coeff2 = table[Int32(codes[i])]
                        w0, w1 = pack_row_block(v[i], coeff2, rnd[i - g], STOCHASTIC)
                        rO[i] = pack_u32x2(w0, w1)
                        rS[i] = Uint8(codes[i])
                if in_bounds:
                    gO = thread_tile(mO_blk, blk_tiler, tv_blk, tiles[t], tidx)
                    gS = thread_tile(mS_blk, blk_tiler, tv_blk, tiles[t], tidx)
                    cute.copy(payload_atom, rO, gO)
                    if cutlass.const_expr(not SWIZZLED):
                        cute.copy(scale_atom, rS, gS)
