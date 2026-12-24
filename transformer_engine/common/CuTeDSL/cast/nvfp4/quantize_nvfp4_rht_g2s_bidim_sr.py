# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""NVFP4 quantization fused with the 16-point random Hadamard transform (RHT) under stochastic
rounding (SR), with the columnwise RHT as tcgen05 UMMAs into tensor memory: the SR calls that
return both directions with GEMM-swizzled scales and have more tiles than the resident CTAs of
quantize_nvfp4_rht_g2s_general. Same outputs as that module's kernel, which handles every other
call (NVFP4QuantizeRHTEntry selects per call).

The CTA is warp specialized: one or several consumer warp groups, each with its own producer warp
and pipeline.
"""

import cutlass
from cutlass import cute, pipeline
from cutlass import BFloat16, Boolean, Float32, Int32, Int64, Uint8, Uint32, Uint64
from cutlass.cute.nvgpu import cpasync, tcgen05
from cutlass.utils import blackwell_helpers

from transformer_engine.common.CuTeDSL.utils import (
    arrive_and_wait_unaligned,
    device_sm_count,
    tcgen05_fence_after_thread_sync,
    tcgen05_fence_before_thread_sync,
    tmem_load_reduces,
)
from transformer_engine.common.CuTeDSL.philox_rng import (
    block_philox_draws,
    columnwise_sub_hi,
    columnwise_sub_lo,
    make_block_philox,
    make_block_philox_fold,
    rowwise_sub_lo,
)
from transformer_engine.common.CuTeDSL.utils_nvfp4 import row_major
from .quantize_nvfp4_common import NVFP4QuantizeConfig
from .quantize_nvfp4_rht_g2s_general import (
    BLOCK,
    NVFP4QuantizeRHTGeneralG2SKernel,
    aligned_row_words,
    gemm_swizzled_scale_words,
    transposed,
)
from .quantize_nvfp4_rht_g2s_bidim import (
    NVFP4QuantizeRHTBidimensionalG2SKernel,
    load_block,
    quantize_block_f32,
)


class NVFP4QuantizeRHTBidimensionalSRG2SKernel(NVFP4QuantizeRHTBidimensionalG2SKernel):
    """Fused rowwise NVFP4 quantization and RHT + columnwise NVFP4 quantization under stochastic
    rounding with GEMM-swizzled scales, both directions.

    The CTA runs WARP_GROUPS consumer warp groups. Each has a producer warp, two stages and
    barriers of its own, and walks its own tiles; they share R, the coefficient tables and one
    tensor-memory allocation. A consumer thread quantizes four blocks of each direction per tile:
    the 64 elements of one tile row in one half of the tile's columns, and the 64 RHT sums of one
    tile column. When the producer warp fetches a tile it also stores the Philox rounds that the
    tile's rowwise blocks share (make_block_philox_fold of each block column), with WIDEN_ROWS
    those of its columnwise blocks too, for the consumer warps to read.

    With one warp group per CTA, WARP_GROUPS_PER_SM CTAs share an SM and claim tiles as the
    bidimensional kernel does. With WARP_GROUPS_PER_SM warp groups, a CTA is alone on its SM and its
    warp groups take the tiles in a fixed order, for calls with at least FIXED_WALK_MIN_TILES tiles
    per warp group. With WIDEN_ROWS (several warp groups, on targets with tcgen05.ld.red) an
    identity UMMA also widens the stage's rows to FP32 in a second accumulator in the warp group's
    tensor memory, which the rowwise pass reads with tcgen05.ld.red; the consumer warps then hand
    the stage and that accumulator back to the producer warp before their columnwise pass, so the
    next tile's widening and fetch run under it.
    """

    # Core knobs: WARP_GROUPS_PER_SM, WARP_GROUP_STAGES and the warp groups per CTA. The rest is
    # derived.
    # Per warp group: one thread per tensor-memory lane of the tile's RHT.
    CONSUMER_THREADS = NVFP4QuantizeRHTGeneralG2SKernel.TILE_N  # 128
    PRODUCER_CONSUMER_THREADS = CONSUMER_THREADS + 32  # 160, with the warp group's producer warp
    # A warp group quantizes a tile while its next tile lands. A third stage per warp group would
    # not fit WARP_GROUPS_PER_SM warp groups in an SM's shared memory.
    WARP_GROUP_STAGES = 2
    # As many warp groups per SM as an SM's registers hold, and its tensor memory with the widened
    # rows of several warp groups per CTA, and its named barriers with one warp group per CTA.
    WARP_GROUPS_PER_SM = 4
    # Calls with at least this many tiles per warp group take several warp groups per CTA. With
    # fewer, a partial last round of the fixed walk leaves a larger share of the warp groups idle,
    # and CTAs of one warp group, which claim their tiles, balance better.
    FIXED_WALK_MIN_TILES = 4
    # With more than this many tiles per warp group, the producer warp lets the next stage land
    # before it fetches the stage after it, keeping one load in flight on a long walk.
    ONE_LOAD_IN_FLIGHT_MIN_TILES = 64

    @staticmethod
    def supports(cfg: NVFP4QuantizeConfig) -> bool:
        """Compile-time check: whether this kernel handles cfg."""
        return (
            NVFP4QuantizeRHTGeneralG2SKernel.supports(cfg)
            and cfg.RETURN_ROWWISE
            and cfg.RETURN_TRANSPOSE
            and cfg.USE_STOCHASTIC_ROUNDING
            and cfg.WITH_GEMM_SWIZZLED_SCALES
        )

    @cute.jit
    def eligible_to_dispatch(  # pylint: disable=unused-argument
        self,
        cfg: cutlass.Constexpr[NVFP4QuantizeConfig],
        mX: cute.Tensor,
        mO_row: cute.Tensor,
        mS_row: cute.Tensor,
        mO_col: cute.Tensor,
        mS_col: cute.Tensor,
    ) -> Boolean:
        """Runtime check: with one warp group per CTA, more tiles than the general kernel's resident
        CTAs, which then walk them through claims; with several, at least FIXED_WALK_MIN_TILES
        tiles per warp group."""
        M, N = mX.shape
        num_tiles = (M // self.TILE_M) * (N // self.TILE_N)
        if cutlass.const_expr(self.WARP_GROUPS > 1):
            eligible = num_tiles >= self.FIXED_WALK_MIN_TILES * self.WARP_GROUPS * device_sm_count()
        else:
            eligible = num_tiles > self.target_ctas_per_sm(cfg) * device_sm_count()
        return eligible

    def __init__(self, cfg: NVFP4QuantizeConfig, warp_groups: int):
        # Consumer warp groups per CTA: one, so that WARP_GROUPS_PER_SM CTAs share an SM and claim
        # tiles, or WARP_GROUPS_PER_SM.
        assert warp_groups in (1, self.WARP_GROUPS_PER_SM)
        self.WARP_GROUPS = warp_groups
        super().__init__(cfg)
        self.CTAS_PER_SM = self.WARP_GROUPS_PER_SM // self.WARP_GROUPS
        self.THREADS = self.WARP_GROUPS * self.PRODUCER_CONSUMER_THREADS
        # Warps [4 j, 4 j + 4) are warp group j; the producer warps follow, in warp group order.
        self.PRODUCER_WARP = self.WARP_GROUPS * self.CONSUMER_THREADS // 32
        self.WIDEN_ROWS = self.WARP_GROUPS > 1 and tmem_load_reduces()
        # A warp group's tensor memory: the RHT accumulator, then with WIDEN_ROWS the widened rows.
        self.TMEM_COLS = self.TILE_M * (2 if self.WIDEN_ROWS else 1)

    def __str__(self):
        """Kernel symbols carry str(self): name the class and its warp groups per CTA."""
        return f"{type(self).__name__}{self.WARP_GROUPS}WarpGroups"

    def num_stages(self) -> int:
        """Stages of the CTA's ring: every warp group's in turn."""
        return self.WARP_GROUP_STAGES * self.WARP_GROUPS

    def grid_size(self, num_tiles: Int32) -> Int32:
        """CTAs to launch: with several warp groups one per SM, else as the bidimensional kernel."""
        if self.WARP_GROUPS > 1:
            return self.CTAS_PER_SM * device_sm_count()
        return super().grid_size(num_tiles)

    def warp_group_stages(self, ring: cute.Tensor, warp_group: Int32) -> cute.Tensor:
        """Warp group `warp_group`'s stages of `ring`, a tensor of the CTA's stages in its last
        mode."""
        modes = cute.rank(ring) - 1
        tiler = tuple(cute.size(ring, mode=[m]) for m in range(modes)) + (self.WARP_GROUP_STAGES,)
        return cute.local_tile(ring, tiler, (0,) * modes + (warp_group,))

    def widen_umma(self) -> cute.TiledMma:
        """The identity UMMA of the row widening, D = A I per 16-column block: A the stage as
        M = (tile row, column half) by K = 16 columns of the half (K-major), B = I, BF16 operands
        and an FP32 accumulator in tensor memory."""
        op = tcgen05.MmaF16BF16Op(
            BFloat16,
            Float32,
            (2 * self.TILE_M, BLOCK, BLOCK),
            tcgen05.CtaGroup.ONE,
            tcgen05.OperandSource.SMEM,
            tcgen05.OperandMajorMode.K,
            tcgen05.OperandMajorMode.K,
        )
        return cute.make_tiled_mma(op)

    def row_halves(self) -> cute.Layout:
        """A warp group's stages as the widening's A operand, (M = (tile row, column half), K =
        column in the half, stage), into the coordinates of (TILE_M, TILE_N, WARP_GROUP_STAGES)."""
        HALF = self.TILE_N // 2
        return cute.make_layout(
            ((self.TILE_M, 2), HALF, self.WARP_GROUP_STAGES),
            stride=((1, self.TILE_M * HALF), self.TILE_M, self.TILE_M * self.TILE_N),
        )

    @staticmethod
    def rowwise_thr_layout() -> cute.Layout:
        """Rowwise thread layout of a warp group, (tile row, column half) -> thread: thread t is the
        widening's tensor-memory lane t."""
        return cute.make_layout((NVFP4QuantizeRHTGeneralG2SKernel.TILE_M, 2))

    @staticmethod
    def colwise_thr_layout() -> cute.Layout:
        """Columnwise thread layout of a warp group, tile column -> thread: thread t is the RHT's
        tensor-memory lane t."""
        return cute.make_layout(NVFP4QuantizeRHTGeneralG2SKernel.TILE_N)

    @cute.kernel
    def kernel(
        self,
        mX: cute.Tensor,
        mO_row: cute.Tensor,
        mS_row: cute.Tensor,
        mS_col: cute.Tensor,
        mAmaxRow: cute.Tensor,
        mAmaxCol: cute.Tensor,
        mRHT: cute.Tensor,
        mRngState: cute.Tensor,
        tma_atom: cute.CopyAtom,
        tma_view: cute.Tensor,
        store_atom: cute.CopyAtom,
        store_view: cute.Tensor,
        stages_layout: cute.ComposedLayout,
        boxes_layout: cute.ComposedLayout,
        group_div: cute.FastDivmodDivisorV2,
    ):
        """Device entry of the warp-specialized RHT quantize kernel."""
        M, N = mX.shape
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        is_producer = warp_idx >= self.PRODUCER_WARP
        # One warp group's index is a compile-time constant, and so are its barrier IDs: for a
        # barrier ID computed at run time ptxas reserves every named barrier, and an SM then fits
        # one CTA.
        warp_group = 0
        if cutlass.const_expr(self.WARP_GROUPS > 1):
            warp_group = warp_idx // (self.CONSUMER_THREADS // 32)
            if is_producer:
                warp_group = warp_idx - self.PRODUCER_WARP
        # The thread in its warp group.
        t = tidx % self.CONSUMER_THREADS
        tiled_mma = self.rht_umma()
        widen_mma = self.widen_umma()

        # ---- shared memory ----
        # Every warp group's stages in one ring, and the CTA's shared operands, tables and barriers.
        smem = cutlass.memory.SmemAllocator()
        sX_ring, sBox_ring, sR = self.allocate_ring(smem, stages_layout, boxes_layout, tiled_mma)
        sI = None
        if cutlass.const_expr(self.WIDEN_ROWS):
            i_layout = blackwell_helpers.make_smem_layout_b(
                widen_mma, (2 * self.TILE_M, BLOCK, BLOCK), BFloat16, 1
            )
            sI = smem.allocate_tensor(
                BFloat16, i_layout.outer, byte_alignment=1024, swizzle=i_layout.inner
            )
        # A stage's barrier completes when its tile has landed. The pipeline classes, which warp 0
        # initializes, take no barriers per warp group, so these and the UMMA barriers are manual.
        mbar = smem.allocate_tensor(Int64, cute.make_layout(self.STAGES), byte_alignment=8)
        mbar = self.warp_group_stages(mbar, warp_group).iterator
        sTile = smem.allocate_tensor(Int32, cute.make_layout((2, self.STAGES)), byte_alignment=8)
        sTile = self.warp_group_stages(sTile, warp_group)
        clc_mbar = None
        clc_resp = None
        if cutlass.const_expr(self.WARP_GROUPS == 1):
            clc_mbar = smem.allocate_array(Int64, 1, byte_alignment=8)
            clc_resp = smem.allocate_array(Uint32, 4, byte_alignment=16)
        # Complete when a tile's RHT UMMAs, and with WIDEN_ROWS its widening UMMAs, have finished.
        umma_mbar = smem.allocate_array(Int64, self.WARP_GROUPS, byte_alignment=8) + warp_group
        widen_mbar = None
        if cutlass.const_expr(self.WIDEN_ROWS):
            widen_mbar = smem.allocate_array(Int64, self.WARP_GROUPS, byte_alignment=8) + warp_group
        tmem_holder, sTable_row, sTable_col, sRowSc, sColSc = self.allocate_tables(smem)
        sColSc = self.warp_group_stages(sColSc, warp_group)
        # The stored folds of a stage: four words each, per block column of the tile, and with
        # WIDEN_ROWS per group of four tile columns.
        sRowFold = smem.allocate_tensor(
            Uint32,
            cute.make_ordered_layout((self.TILE_N // BLOCK, 4, self.STAGES), order=(1, 0, 2)),
            byte_alignment=16,
        )
        sRowFold = self.warp_group_stages(sRowFold, warp_group)
        sColFold = None
        if cutlass.const_expr(self.WIDEN_ROWS):
            sColFold = smem.allocate_tensor(
                Uint32,
                cute.make_ordered_layout((self.TILE_N // 4, 4, self.STAGES), order=(1, 0, 2)),
                byte_alignment=16,
            )
            sColFold = self.warp_group_stages(sColFold, warp_group)
        sX = self.warp_group_stages(sX_ring, warp_group)
        sBox = self.warp_group_stages(sBox_ring, warp_group)
        sRowSc = self.warp_group_stages(sRowSc, warp_group)

        # Named barrier IDs from JOIN_BARRIER_ID on: each warp group's tile barrier, each warp
        # group's stage barrier, the consumer warps' barrier, then with several warp groups the
        # CTA's barrier.
        join = pipeline.NamedBarrier(
            barrier_id=self.JOIN_BARRIER_ID + warp_group, num_threads=self.PRODUCER_CONSUMER_THREADS
        )
        stage_barrier = pipeline.NamedBarrier(
            barrier_id=self.JOIN_BARRIER_ID + self.WARP_GROUPS + warp_group,
            num_threads=self.PRODUCER_CONSUMER_THREADS,
        )
        # The stage barrier by its role: the stage has landed (the producer warp arrives), or with
        # WIDEN_ROWS the consumer warps are done with it (they arrive).
        stage_ready = None if cutlass.const_expr(self.WIDEN_ROWS) else stage_barrier
        stage_free = stage_barrier if cutlass.const_expr(self.WIDEN_ROWS) else None
        last_barrier_id = self.JOIN_BARRIER_ID + 2 * self.WARP_GROUPS
        compute_sync = pipeline.NamedBarrier(
            barrier_id=last_barrier_id, num_threads=self.WARP_GROUPS * self.CONSUMER_THREADS
        )
        # One warp group's tile barrier joins all the CTA's threads, as the bidimensional kernel's
        # does, which keeps the CTA's barrier IDs below 4, so that WARP_GROUPS_PER_SM CTAs fit an
        # SM's 16 named barriers.
        cta_sync = join
        if cutlass.const_expr(self.WARP_GROUPS > 1):
            last_barrier_id += 1
            cta_sync = pipeline.NamedBarrier(barrier_id=last_barrier_id, num_threads=self.THREADS)
        assert self.CTAS_PER_SM * (last_barrier_id + 1) <= 16
        # With several warp groups the barrier IDs are computed at run time, so ptxas reserves all
        # 16.
        assert self.WARP_GROUPS == 1 or self.CTAS_PER_SM == 1
        tmem = cutlass.memory.TmemAllocator(tmem_holder, barrier_for_retrieve=cta_sync)

        # ---- the tile walk ----
        num_tm = M // self.TILE_M
        num_tiles = num_tm * (N // self.TILE_N)
        resident = self.CTAS_PER_SM * device_sm_count()
        walk = (num_tm, group_div)
        claiming = Boolean(False)
        if cutlass.const_expr(self.WARP_GROUPS > 1):
            # The warp groups take every WARP_GROUPS * resident-th position, the CTA's last warp
            # group its first one, so that a partial last round leaves the first warp groups idle.
            # Every warp group has a first position (eligible_to_dispatch).
            position = bidx + (self.WARP_GROUPS - 1 - warp_group) * resident
            pending = position + self.WARP_GROUPS * resident
            # The fixed walk takes no claims; it ends at num_tiles.
            claims = num_tiles
        else:
            claiming, position, pending = self.walk_start(num_tiles, resident, bidx)
            # The tile claim's barrier and the response of its launch control query.
            claims = (clc_mbar, clc_resp)
        one_load_in_flight = None
        if cutlass.const_expr(self.WIDEN_ROWS):
            one_load_in_flight = (
                num_tiles > self.ONE_LOAD_IN_FLIGHT_MIN_TILES * self.WARP_GROUPS * resident
            )
        tm, tn = self.walk_coords(position, walk)

        tma, box_store = self.tma_copies(tma_atom, tma_view, sX, mbar, store_atom, store_view, sBox)

        if is_producer:
            cpasync.prefetch_descriptor(tma_atom)
            cpasync.prefetch_descriptor(store_atom)
            with cute.arch.elect_one():
                for s in cutlass.range_constexpr(self.WARP_GROUP_STAGES):
                    cute.arch.mbarrier_init(mbar + s, 1)
                cute.arch.mbarrier_init(umma_mbar, 1)
                if cutlass.const_expr(self.WIDEN_ROWS):
                    cute.arch.mbarrier_init(widen_mbar, 1)
                if cutlass.const_expr(self.WARP_GROUPS == 1):
                    cute.arch.mbarrier_init(clc_mbar, 1)
                cute.arch.mbarrier_init_fence()
            self.fetch_x_tile(tma, tm, tn, 0)
            if cutlass.const_expr(self.WARP_GROUPS == 1):
                if claiming:
                    self.issue_claim(clc_mbar, clc_resp)
        # The resident CTAs' tensor memory fits an SM's 512 columns.
        assert self.CTAS_PER_SM * self.WARP_GROUPS * self.TMEM_COLS <= 512
        tmem.allocate(self.TMEM_COLS * self.WARP_GROUPS)
        tmem.relinquish_alloc_permit()

        # ---- per-tensor constants ----
        philox = make_block_philox(Uint64(mRngState[0]), Uint64(mRngState[1]))
        # The round-3 key that every fold carries; no fold's low word changes it.
        _, _, _, _, k3x, k3y = make_block_philox_fold(philox, Uint32(0))
        # What the Philox draws take: the state, the round-3 key, the stages' row and column folds
        # and the coordinates of X.
        cX = cute.make_identity_tensor(mX.shape)
        folds = (philox, (k3x, k3y), sRowFold, sColFold, cX)
        if is_producer:
            self.store_folds(folds, tm, tn, 0)
        S_enc_div6_row = self.coefficient_table(mAmaxRow, sTable_row, tidx, 0)
        S_enc_div6_col = self.coefficient_table(mAmaxCol, sTable_col, tidx, 0)
        self.stage_b_operands(mRHT, sR, sI, tidx)
        # The UMMAs read R and I through the async proxy.
        cute.arch.fence_view_async_shared()
        # Publishes the barriers, the first folds, the tables, R, I and the tensor-memory address.
        tmem.wait_for_alloc()

        # ---- the UMMA operands ----
        # The RHT into the warp group's first 64 columns; the widening of the stages' row halves
        # into the next 64, one (2 TILE_M, 16) part per 16-column block.
        tCrA, tCrB, tCtAcc, tmem_ptr = self.rht_operands(tiled_mma, sX, sR, tmem, warp_group)
        # The RHT's and the widening's UMMAs as issue_umma takes them.
        umma = (tiled_mma, tCrA, tCrB, tCtAcc, umma_mbar)
        widen = None
        if cutlass.const_expr(self.WIDEN_ROWS):
            widen_mma.set(tcgen05.Field.ACCUMULATE, False)
            sXh = cute.composition(sX, self.row_halves())
            tWrA = widen_mma.make_fragment_A(widen_mma.get_slice(0).partition_A(sXh))
            tWrB = widen_mma.make_fragment_B(sI)
            rows_shape = widen_mma.partition_shape_C((2 * self.TILE_M, self.TILE_N // 2))
            tWAcc = cute.make_tensor(
                tCtAcc.iterator + self.TILE_M, widen_mma.make_fragment_C(rows_shape).layout
            )
            widen = (widen_mma, tWrA, tWrB, tWAcc, widen_mbar)

        # ---- the outputs ----
        gO_row = aligned_row_words(mO_row, 16)
        gS_row = gemm_swizzled_scale_words(mS_row)
        gS_col = gemm_swizzled_scale_words(mS_col)
        # Each pass's encode scale over 6 and coefficient table.
        row_consts = (S_enc_div6_row, sTable_row)
        col_consts = (S_enc_div6_col, sTable_col)
        smem_tensors = (sX, sBox, sRowSc, sColSc)
        # What fetch_tile takes: the x tiles' TMA, into the warp group's stages, and the folds.
        fetch = (tma, folds)
        # The warp group's tile barrier and its stage barrier by role.
        barriers = (join, stage_ready, stage_free)

        if is_producer:
            # The first tile's UMMAs go out once it has landed, then the second stage fills.
            cute.arch.mbarrier_wait(mbar, 0)
            if cutlass.const_expr(self.WIDEN_ROWS):
                self.issue_umma(widen, 0)
            self.issue_umma(umma, 0)
            if cutlass.const_expr(not self.WIDEN_ROWS):
                stage_ready.arrive_unaligned()
            claim_phase = Int32(0)
            claiming, pending, claim_phase = self.fetch_next_tile(
                walk, fetch, sTile, claims, claiming, pending, claim_phase, 1
            )
            phase = Int32(0)
            umma_phase = Int32(0)
            more = Boolean(True)
            while more:
                for stage in cutlass.range_constexpr(self.WARP_GROUP_STAGES):
                    if more:
                        tm, tn, more, claiming, pending, claim_phase = self.producer_step(
                            walk, fetch, sTile, claims, umma, widen, box_store, gS_col, sColSc,
                            barriers, one_load_in_flight, tm, tn, phase, umma_phase, stage,
                            claiming, pending, claim_phase,
                        )  # fmt: skip
                        umma_phase = umma_phase ^ 1
                        if cutlass.const_expr(stage == self.WARP_GROUP_STAGES - 1):
                            phase = phase ^ 1
            # The last stores read their stages before the CTA's shared memory goes.
            _, _, _, store = box_store
            store.producer_tail()
        else:
            # A warp group flushes its row scales from two warps: the first two in even warp groups,
            # the last two in odd warp groups, so that the flushes spread over the SM's four warp
            # schedulers. The odd warp groups' flush starts FLUSH_SHIFT threads later, inside the
            # warp group.
            FLUSH_SHIFT = self.CONSUMER_THREADS - self.TILE_M
            assert self.ROW_FLUSH_TID0 + FLUSH_SHIFT + self.TILE_M <= self.CONSUMER_THREADS
            flush_t = t
            if cutlass.const_expr(self.WARP_GROUPS > 1):
                flush_t = t - (warp_group & 1) * FLUSH_SHIFT
            phase = Int32(0)
            umma_phase = Int32(0)
            stage = Int32(0)
            more = Boolean(True)
            while more:
                tm, tn, more = self.consumer_step(
                    gO_row, gS_row, row_consts, col_consts, smem_tensors, folds, umma, widen,
                    mbar, sTile, barriers, tm, tn, phase, umma_phase, stage, t, flush_t,
                )  # fmt: skip
                umma_phase = umma_phase ^ 1
                stage = stage + 1
                if stage == self.WARP_GROUP_STAGES:
                    stage = Int32(0)
                    phase = phase ^ 1
            # Every warp group's tensor-memory accesses ended before its last tile's barrier.
            compute_sync.arrive_and_wait()
            tcgen05_fence_after_thread_sync()
            tmem.free(tmem_ptr)

    @cute.jit
    def fetch_next_tile(
        self,
        walk,
        fetch,
        sTile: cute.Tensor,
        claims,
        claiming: Boolean,
        pending: Int32,
        claim_phase: Int32,
        stage: cutlass.Constexpr[int],
    ):
        """The producer warp: fetch the warp group's next tile into `stage` and record its
        coordinates in sTile, row tile -1 past the warp group's last tile. With one warp group per
        CTA that is the bidimensional kernel's next tile. With several, the warp groups take every
        WARP_GROUPS * resident-th position of the walk, the next one `pending`; the fixed walk takes
        no claims, and `claims` is its number of tiles."""
        if cutlass.const_expr(self.WARP_GROUPS == 1):
            claiming, pending, claim_phase = NVFP4QuantizeRHTBidimensionalG2SKernel.fetch_next_tile(
                self, walk, fetch, sTile, claims, claiming, pending, claim_phase, stage
            )
        else:
            tm = Int32(-1)
            tn = Int32(0)
            if pending < claims:
                tm, tn = self.walk_coords(pending, walk)
                self.fetch_tile(fetch, tm, tn, stage)
            pending = pending + self.WARP_GROUPS * self.CTAS_PER_SM * device_sm_count()
            self.record_tile(sTile, tm, tn, stage)
        return claiming, pending, claim_phase

    @cute.jit
    def fetch_tile(self, fetch, tm: Int32, tn: Int32, stage: cutlass.Constexpr[int]):
        """The producer warp fetches x tile (tm, tn) into `stage` and stores its folds there."""
        tma, folds = fetch
        self.fetch_x_tile(tma, tm, tn, stage)
        self.store_folds(folds, tm, tn, stage)

    @cute.jit
    def store_folds(self, folds, tm: Int32, tn: Int32, stage: cutlass.Constexpr[int]):
        """The producer warp: store the folds of tile (tm, tn)'s blocks into `stage`, lane l that of
        block column l, and with WIDEN_ROWS that of the columns [4 l, 4 l + 4)."""
        philox, _, sRowFold, sColFold, cX = folds
        lane = cute.arch.lane_idx()
        tile = cute.local_tile(cX, (self.TILE_M, self.TILE_N), (tm, tn))
        if lane < self.TILE_N // BLOCK:
            _, col = tile[0, BLOCK * lane]
            fold = make_block_philox_fold(philox, rowwise_sub_lo(Uint32(col // BLOCK)))
            self.store_fold(fold, sRowFold[lane, None, stage])
        if cutlass.const_expr(self.WIDEN_ROWS):
            _, col = tile[0, 4 * lane]
            fold = make_block_philox_fold(philox, columnwise_sub_lo(Uint32(col)))
            self.store_fold(fold, sColFold[lane, None, stage])

    @staticmethod
    @cute.jit
    def store_fold(fold, dst: cute.Tensor):
        """Store the four words of `fold` that depend on its low word to dst."""
        words = cute.make_rmem_tensor(4, Uint32)
        for i in cutlass.range_constexpr(4):
            words[i] = fold[i]
        cute.autovec_copy(words, dst)

    @staticmethod
    @cute.jit
    def load_fold(src: cute.Tensor, key3):
        """The fold that store_fold stored to src, with the round-3 key."""
        words = cute.make_rmem_tensor(4, Uint32)
        cute.autovec_copy(src, words)
        return (words[0], words[1], words[2], words[3], key3[0], key3[1])

    @cute.jit
    def producer_step(
        self,
        walk,
        fetch,
        sTile: cute.Tensor,
        claims,
        umma,
        widen,
        box_store,
        gS_col: cute.Tensor,
        sColSc,
        barriers,
        one_load_in_flight: Boolean,
        tm: Int32,
        tn: Int32,
        phase: Int32,
        umma_phase: Int32,
        stage: cutlass.Constexpr[int],
        claiming: Boolean,
        pending: Int32,
        claim_phase: Int32,
    ):
        """The producer warp's part of the tile in `stage`: issue the next tile's UMMAs, fetch a
        tile into the stage once the consumer warps are done with it, and store the tile's box and
        scale atom. With WIDEN_ROWS the consumer warps hand back the stage before their columnwise
        pass, which the next tile's widening and the fetch then run under. Returns the next tile's
        coordinates, whether it exists, and the walk state."""
        (_, _, _, mbar), _ = fetch
        _, _, _, _, umma_mbar = umma
        join, stage_ready, stage_free = barriers
        next_stage = (stage + 1) % self.WARP_GROUP_STAGES
        next_phase = phase ^ (1 if next_stage == 0 else 0)
        next_tm = sTile[0, next_stage]
        next_tn = sTile[1, next_stage]
        if cutlass.const_expr(self.WIDEN_ROWS):
            # The tile's RHT has read the stage, and the consumer warps have read the stage, the
            # widened rows and the stage's folds.
            cute.arch.mbarrier_wait(umma_mbar, umma_phase)
            tcgen05_fence_after_thread_sync()
            arrive_and_wait_unaligned(stage_free)
            if next_tm >= 0:
                if one_load_in_flight:
                    cute.arch.mbarrier_wait(mbar + next_stage, next_phase)
                    self.issue_umma(widen, next_stage)
                claiming, pending, claim_phase = self.fetch_next_tile(
                    walk, fetch, sTile, claims, claiming, pending, claim_phase, stage
                )
                if not one_load_in_flight:
                    cute.arch.mbarrier_wait(mbar + next_stage, next_phase)
                    self.issue_umma(widen, next_stage)
        arrive_and_wait_unaligned(join)
        if next_tm >= 0:
            if cutlass.const_expr(not self.WIDEN_ROWS):
                cute.arch.mbarrier_wait(mbar + next_stage, next_phase)
            self.issue_umma(umma, next_stage)
            if cutlass.const_expr(not self.WIDEN_ROWS):
                stage_ready.arrive_unaligned()
                claiming, pending, claim_phase = self.fetch_next_tile(
                    walk, fetch, sTile, claims, claiming, pending, claim_phase, stage
                )
        self.store_box(box_store, gS_col, sColSc, tm, tn, stage)
        # The stage that the consumer warps write after the next join is free.
        _, _, _, store = box_store
        store.producer_acquire()
        return next_tm, next_tn, next_tm >= 0, claiming, pending, claim_phase

    @cute.jit
    def consumer_step(
        self,
        gO_row: cute.Tensor,
        gS_row: cute.Tensor,
        row_consts,
        col_consts,
        smem_tensors,
        folds,
        umma,
        widen,
        mbar: cute.Pointer,
        sTile: cute.Tensor,
        barriers,
        tm: Int32,
        tn: Int32,
        phase: Int32,
        umma_phase: Int32,
        stage: Int32,
        t: Int32,
        flush_t: Int32,
    ):
        """The consumer warps' part of the tile in `stage`: the rowwise pass, from the widened rows
        when the widening is exact, else from the stage; then the columnwise pass from tensor
        memory; after the tile's barrier, the row scale flush, in which the thread takes part as
        thread flush_t. With WIDEN_ROWS the warps hand the stage, the widened rows and the stage's
        folds back to the producer warp before the columnwise pass. Returns the next tile's
        coordinates and whether it exists."""
        join, stage_ready, stage_free = barriers
        sX, sBox, sRowSc, sColSc = smem_tensors
        _, key3, sRowFold, sColFold, cX = folds
        _, _, _, tCtAcc, umma_mbar = umma

        row, col, x, out, codes = self.row_fragments(sX[None, None, stage], cX, tm, tn, t)
        if cutlass.const_expr(self.WIDEN_ROWS):
            _, _, _, tWAcc, widen_mbar = widen
            cute.arch.mbarrier_wait(widen_mbar, umma_phase)
            tcgen05_fence_after_thread_sync()
            exact = self.rows_exact(tWAcc, t)
            # After the check, whose load holds many registers.
            draws = self.row_draws(sRowFold[None, None, stage], key3, row, col)
            if exact:
                self.quantize_widened_rows(tWAcc, row_consts, draws, out, codes, t)
            else:
                cute.arch.mbarrier_wait(mbar + stage, phase)
                self.quantize_row_blocks(x, row_consts, draws, out, codes)
                # The stage is read before the producer warp refills it.
                cute.arch.fence_view_async_shared()
            cute.arch.fence_view_async_tmem_load()
        else:
            draws = self.row_draws(sRowFold[None, None, stage], key3, row, col)
            arrive_and_wait_unaligned(stage_ready)
            self.quantize_row_blocks(x, row_consts, draws, out, codes)
        self.store_row_blocks(gO_row, sRowSc[None, None, stage], out, codes, tm, tn, t)

        sColFold_tile = sColFold[None, None, stage] if cutlass.const_expr(self.WIDEN_ROWS) else None
        row, col, fold = self.colwise_fold(folds, sColFold_tile, tm, tn, t)
        if cutlass.const_expr(self.WIDEN_ROWS):
            # Hand the stage, the widened rows and the stage's folds back to the producer warp.
            tcgen05_fence_before_thread_sync()
            stage_free.arrive_unaligned()
        draws = self.colwise_draws(fold, row, col)
        cute.arch.mbarrier_wait(umma_mbar, umma_phase)
        tcgen05_fence_after_thread_sync()
        self.colwise_pass_warp_group(
            col_consts, tCtAcc, draws, sBox[None, None, stage], sColSc[None, None, stage], t
        )
        # The accumulators are read, and the box and scale atom are written for the async proxy,
        # before the producer warp passes the barrier.
        cute.arch.fence_view_async_tmem_load()
        tcgen05_fence_before_thread_sync()
        cute.arch.fence_view_async_shared()
        arrive_and_wait_unaligned(join)
        next_stage = (stage + 1) % self.WARP_GROUP_STAGES
        next_tm = sTile[0, next_stage]
        next_tn = sTile[1, next_stage]
        self.flush_row_scales(gS_row, sRowSc[None, None, stage], tm, tn, flush_t)
        return next_tm, next_tn, next_tm >= 0

    @cute.jit
    def rows_exact(self, rows: cute.Tensor, t: Int32) -> Boolean:
        """Whether the widening copied the rows of this warp's tensor-memory lanes exactly: its
        sums drop the sign of a zero and turn a NaN or an infinity into NaN by the identity's
        zeros, so every magnitude in the warp's lanes must be finite and nonzero."""
        op = tcgen05.LdRed32x32bOp(
            tcgen05.Repetition.x64, redOp=tcgen05.TmemLoadRedOp.MINABS, nan=True
        )
        flat = cute.flatten(rows)
        lanes = cute.group_modes(flat, 1, cute.rank(flat))
        t2r = tcgen05.make_tmem_copy(cute.make_copy_atom(op, Float32), lanes)
        thr_t2r = t2r.get_slice(t)
        values = cute.make_rmem_tensor(
            thr_t2r.partition_D(cute.make_identity_tensor(lanes.shape)).shape, Float32
        )
        least = cute.make_rmem_tensor(1, Float32)
        cute.copy(t2r, thr_t2r.partition_S(lanes), [values, least])
        cute.arch.fence_view_async_tmem_load()
        return cute.arch.vote_all_sync(least[0] > Float32(0.0))

    @cute.jit
    def row_fragments(self, sX_tile: cute.Tensor, cX: cute.Tensor, tm: Int32, tn: Int32, t: Int32):
        """The thread's rowwise blocks, at the place of thread (r, h) of the rowwise thread layout:
        the four blocks of tile row r in column half h. Returns their row in X, their first
        column in the tile, their elements in sX_tile, the stage's x tile, and registers for their
        output words and scale bytes."""
        HALF = self.TILE_N // 2
        thr = self.rowwise_thr_layout()
        assert cute.size(thr) == self.CONSUMER_THREADS
        tiler, tv_x = cute.make_layout_tv(thr, row_major((1, HALF)))
        row, _ = cute.composition(cute.local_tile(cX, tiler, (tm, tn)), tv_x)[t, 0]
        _, col = cute.composition(cute.make_identity_tensor(tiler), tv_x)[t, 0]
        out = cute.make_rmem_tensor(HALF // 8, Uint32)
        codes = cute.make_rmem_tensor(HALF // BLOCK, Uint8)
        x = cute.composition(sX_tile, tv_x)[t, None]
        return row, col, x, out, codes

    @cute.jit
    def row_draws(self, sRowFold_tile: cute.Tensor, key3, row: Int32, col: Int32):
        """The Philox draws of the thread's rowwise blocks, row `row` from tile column `col` on,
        from the folds of their block columns in sRowFold_tile, the stage's row folds."""
        return [
            block_philox_draws(
                [Uint32(row)], self.load_fold(sRowFold_tile[col // BLOCK + b, None], key3)
            )[0]
            for b in range(self.TILE_N // 2 // BLOCK)
        ]

    @cute.jit
    def quantize_widened_rows(self, tWAcc: cute.Tensor, row_consts, draws, out, codes, t: Int32):
        """Quantize the thread's rowwise blocks from the widened rows, tWAcc, into `out` and
        `codes`."""
        S_enc_div6, table = row_consts
        for b in cutlass.range_constexpr(cute.size(codes)):
            values, amax = load_block(tWAcc[None, 0, b], t)
            out[2 * b], out[2 * b + 1], codes[b] = quantize_block_f32(
                values, amax, S_enc_div6, table, draws[b]
            )

    @cute.jit
    def quantize_row_blocks(self, x: cute.Tensor, row_consts, draws, out, codes):
        """Quantize the thread's rowwise blocks from the stage, x their elements there, into
        `out` and `codes`, two blocks at a time."""
        S_enc_div6, table = row_consts
        for p in cutlass.range_constexpr(cute.size(codes) // 2):
            values = cute.make_rmem_tensor(2 * BLOCK, BFloat16)
            cute.autovec_copy(cute.local_tile(x, (2 * BLOCK,), (p,)), values)
            pair, pair_codes = self.quantize_blocks(
                values, S_enc_div6, table, draws[2 * p : 2 * p + 2]
            )
            for i in cutlass.range_constexpr(4):
                out[4 * p + i] = pair[i]
            for i in cutlass.range_constexpr(2):
                codes[2 * p + i] = pair_codes[i]

    @cute.jit
    def store_row_blocks(
        self,
        gO_row: cute.Tensor,
        sRowSc_tile: cute.Tensor,
        out: cute.Tensor,
        codes: cute.Tensor,
        tm: Int32,
        tn: Int32,
        t: Int32,
    ):
        """Store the thread's rowwise output words to the rowwise output and its scale bytes to
        sRowSc_tile, the stage's staged row scales."""
        HALF = self.TILE_N // 2
        thr = self.rowwise_thr_layout()
        _, tv_words = cute.make_layout_tv(thr, row_major((1, HALF // 8)))
        _, tv_scales = cute.make_layout_tv(thr, row_major((1, HALF // BLOCK)))
        # The output is 16-byte aligned (the eligibility rule), so its 32 bytes leave in two
        # 16-byte stores.
        gO_tile = cute.local_tile(gO_row, (self.TILE_M, self.TILE_N // 8), (tm, tn))
        dst = cute.composition(gO_tile, tv_words)[t, None]
        for q in cutlass.range_constexpr(2):
            self.store_global(cute.local_tile(out, (4,), (q,)), cute.local_tile(dst, (4,), (q,)))
        cute.autovec_copy(codes, cute.composition(sRowSc_tile, tv_scales)[t, None])

    @cute.jit
    def colwise_fold(self, folds, sColFold_tile, tm: Int32, tn: Int32, t: Int32):
        """The thread's columnwise blocks, at the place of thread c of the columnwise thread
        layout: the four blocks of tile column c. Returns the row and the column in X of the
        first, and the fold that their draws share: one per group of four columns, with
        WIDEN_ROWS from sColFold_tile, the stage's column folds."""
        philox, key3, _, _, cX = folds
        thr = self.colwise_thr_layout()
        assert cute.size(thr) == self.CONSUMER_THREADS
        tiler, tv_r = cute.make_layout_tv(thr, row_major((1, self.TILE_M)))
        row, col = cute.composition(cute.local_tile(transposed(cX), tiler, (tn, tm)), tv_r)[t, 0]
        if cutlass.const_expr(self.WIDEN_ROWS):
            c, _ = cute.composition(cute.make_identity_tensor(tiler), tv_r)[t, 0]
            fold = self.load_fold(sColFold_tile[c // 4, None], key3)
        else:
            fold = make_block_philox_fold(philox, columnwise_sub_lo(Uint32(col & ~3)))
        return row, col, fold

    @cute.jit
    def colwise_draws(self, fold, row: Int32, col: Int32):
        """The Philox draws of the thread's columnwise blocks, column `col` of X from row `row`
        on, with their fold."""
        row_block = row // BLOCK
        return block_philox_draws(
            [
                columnwise_sub_hi(Uint32(row_block + k), Uint32(col & 3))
                for k in range(self.TILE_M // BLOCK)
            ],
            fold,
        )

    @cute.jit
    def colwise_pass_warp_group(
        self,
        col_consts,
        tCtAcc: cute.Tensor,
        draws,
        sBox_tile: cute.Tensor,
        sColSc_tile: cute.Tensor,
        t: Int32,
    ):
        """Quantize the tile's columns from their RHT in tensor memory, tCtAcc, with the draws of
        the thread's blocks: thread c of the columnwise thread layout takes the four blocks of
        tile column c and writes their data to sBox_tile, the stage's box, and their scale bytes
        to sColSc_tile, the stage's scale atom."""
        S_enc_div6, table = col_consts
        BLOCKS = self.TILE_M // BLOCK
        thr = self.colwise_thr_layout()
        _, tv_box = cute.make_layout_tv(thr, row_major((1, self.TILE_M // 2)))
        _, tv_scales = cute.make_layout_tv(thr, row_major((1, BLOCKS)))
        out = cute.make_rmem_tensor(self.TILE_M // 8, Uint32)
        codes = cute.make_rmem_tensor(BLOCKS, Uint8)
        # With tcgen05.ld.red the blocks load together; without it each block loads just before
        # its quantization, which keeps the maximum's terms out of the other blocks' registers.
        blocks = [None] * BLOCKS
        if cutlass.const_expr(tmem_load_reduces()):
            blocks = [load_block(tCtAcc[None, 0, k], t) for k in range(BLOCKS)]
        for k in cutlass.range_constexpr(BLOCKS):
            if cutlass.const_expr(not tmem_load_reduces()):
                blocks[k] = load_block(tCtAcc[None, 0, k], t)
            values, amax = blocks[k]
            out[2 * k], out[2 * k + 1], codes[k] = quantize_block_f32(
                values, amax, S_enc_div6, table, draws[k]
            )
        cute.autovec_copy(
            cute.recast_tensor(out, Uint8), cute.composition(sBox_tile, tv_box)[t, None]
        )
        cute.autovec_copy(codes, cute.composition(sColSc_tile, tv_scales)[t, None])
