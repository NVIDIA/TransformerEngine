# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""NVFP4 quantization fused with the 16-point random Hadamard transform (RHT), with the columnwise
RHT as tcgen05 UMMAs into tensor memory: the calls that return both directions with GEMM-swizzled
scales and have more tiles than the resident CTAs of quantize_nvfp4_rht_g2s_general (under round
to nearest, more than RN_MIN_TILES_PER_SM per SM). Same outputs as that module's kernel, which
handles every other call (NVFP4QuantizeRHTEntry selects per call). Stochastic rounding takes
quantize_nvfp4_rht_g2s_bidim_sr instead.

The CTA is warp specialized. A producer warp claims tiles through cluster launch control, stages
them by TMA, issues the RHT of each tile's columns as UMMAs and stores the columnwise data by TMA.
Eight consumer warps quantize the tile's rows from shared memory while the UMMAs run, then its
columns from tensor memory.
"""

import cutlass
from cutlass import cute, pipeline
from cutlass import BFloat16, Boolean, Float32, Int32, Int64, Uint8, Uint32
from cutlass.cute.nvgpu import cpasync, tcgen05
from cutlass.cute.nvgpu.tcgen05 import SmemLayoutAtomKind, make_smem_layout_atom
from cutlass.utils import blackwell_helpers
from cuda.bindings.driver import CUstream  # pylint: disable=no-name-in-module

from transformer_engine.common.CuTeDSL.utils import (
    arrive_and_wait_unaligned,
    device_sm_count,
    fabs_f32,
    rcp_rn_f32,
    select_f32,
    tcgen05_fence_after_thread_sync,
    tcgen05_fence_before_thread_sync,
    tmem_load_reduces,
    x2_hi_to_f32_bf16,
    x2_lo_to_f32_bf16,
)
from transformer_engine.common.CuTeDSL.utils_fp8 import cvt_f32_to_fp8e4m3_code
from transformer_engine.common.CuTeDSL.utils_nvfp4 import (
    coefficient_of,
    compute_global_encode_sf,
    pack_half_block,
    row_major,
)
from .quantize_nvfp4_common import (
    CUTEDSL_DEBUG_LOGGING,
    NVFP4_SCALE_PAD_ROWS,
    NVFP4QuantizeConfig,
)
from .quantize_nvfp4_rht_g2s_general import (
    BLOCK,
    NVFP4QuantizeRHTGeneralG2SKernel,
    aligned_row_words,
    gemm_swizzled_scale_words,
    transposed,
)


@cute.jit
def load_block(src: cute.Tensor, lane: Int32):
    """Load one block of tensor-memory lane `lane`, the thread's, src a (lanes, 16) part of an
    accumulator: its 16 values and their largest magnitude (NaN if one of them is NaN)."""
    if cutlass.const_expr(tmem_load_reduces()):
        op = tcgen05.LdRed32x32bOp(
            tcgen05.Repetition.x16, redOp=tcgen05.TmemLoadRedOp.MAXABS, nan=True
        )
    else:
        op = tcgen05.Ld32x32bOp(tcgen05.Repetition.x16)
    t2r = tcgen05.make_tmem_copy(cute.make_copy_atom(op, Float32), src)
    thr_t2r = t2r.get_slice(lane)
    tTR_t = thr_t2r.partition_S(src)
    tTR_r = cute.make_rmem_tensor(
        thr_t2r.partition_D(cute.make_identity_tensor(src.shape)).shape, Float32
    )
    if cutlass.const_expr(tmem_load_reduces()):
        red = cute.make_rmem_tensor(1, Float32)
        cute.copy(t2r, tTR_t, [tTR_r, red])
        return tTR_r, red[0]
    cute.copy(t2r, tTR_t, tTR_r)
    # The largest magnitude as a balanced tree of maxima.
    terms = [fabs_f32(tTR_r[i]) for i in range(BLOCK)]
    for _ in cutlass.range_constexpr(BLOCK.bit_length() - 1):
        terms = [cute.arch.fmax(a, b, nan=True) for a, b in zip(terms[0::2], terms[1::2])]
    return tTR_r, terms[0]


@cute.jit
def quantize_block_f32(
    values: cute.Tensor, amax: Float32, S_enc_div6: Float32, table: cute.Tensor, rbits
):
    """Quantize one block given as 16 FP32 values and their largest magnitude: its two output
    words and its scale byte, with stochastic rounding by rbits unless it is None. The values are
    RHT sums, or a row's BF16 elements widened by an identity UMMA. They round to BF16 first, as
    the RHT's output is BF16; the rounding keeps the order, so the BF16 amax is the rounded FP32
    amax."""
    code = cvt_f32_to_fp8e4m3_code(Float32(BFloat16(amax)) * S_enc_div6)
    coeff = table[Int32(code)]
    rounded = cute.make_rmem_tensor(BLOCK, BFloat16)
    rounded.store(values.load().to(BFloat16))
    # Widen from the BF16 pairs' words: converting the BF16 values back to FP32 compiles to
    # one scalar round per element instead of one packed round per pair.
    pairs = cute.recast_tensor(rounded, Int32)
    scaled = cute.make_rmem_tensor(BLOCK, Float32)
    for i in cutlass.range_constexpr(BLOCK // 2):
        scaled[2 * i] = x2_lo_to_f32_bf16(pairs[i])
        scaled[2 * i + 1] = x2_hi_to_f32_bf16(pairs[i])
    scaled.store(scaled.load() * coeff)
    STOCHASTIC = rbits is not None
    words = []
    for half in cutlass.range_constexpr(2):
        r0 = rbits[2 * half] if cutlass.const_expr(STOCHASTIC) else None
        r1 = rbits[2 * half + 1] if cutlass.const_expr(STOCHASTIC) else None
        words.append(pack_half_block([scaled[8 * half + i] for i in range(8)], r0, r1, STOCHASTIC))
    return words[0], words[1], Uint8(code)


class NVFP4QuantizeRHTBidimensionalG2SKernel(NVFP4QuantizeRHTGeneralG2SKernel):
    """Fused rowwise NVFP4 quantization and RHT + columnwise NVFP4 quantization, both directions.

    Tiles, the walk's tile order (tile_coords), the rowwise pass and the row scale flush are the
    general kernel's. The tile's columnwise RHT is D = A R per 16-row group, A the transpose of the
    group (TILE_N tile columns by 16 rows, read in place from the x stage as an M-major operand) and
    B = R^T, one UMMA per group into its 16 FP32 tensor-memory columns: tensor-memory lane c,
    column 16 g + k holds RHT(X^T) at tile column c, tile row 16 g + k. Consumer thread (c, h) of
    the columnwise thread layout quantizes the two blocks of rows [32h, 32h + 32) of tile column c
    into the stage's columnwise data box, which the producer warp stores by TMA, and its scale bytes
    into the stage's 128x4 scale atom, which the producer warp stores in one bulk copy.

    The producer warp and the consumer warps meet once per tile on a named barrier, after which the
    tile's stage, accumulators and box are free: the producer warp then issues the next tile's
    UMMAs, fetches a tile into the stage and stores the box.
    """

    # Core knobs: the general kernel's tile and threads, and RN_MIN_TILES_PER_SM. The rest is
    # derived.
    CONSUMER_THREADS = NVFP4QuantizeRHTGeneralG2SKernel.THREADS  # 256, the rowwise pass's threads
    PRODUCER_WARP = CONSUMER_THREADS // 32  # 8
    THREADS = CONSUMER_THREADS + 32  # 288
    TMEM_COLS = NVFP4QuantizeRHTGeneralG2SKernel.TILE_M  # 64, an accumulator column per tile row
    # The first named barrier ID after the CTA barrier's: the per-tile barrier of all threads.
    JOIN_BARRIER_ID = 1
    # The walk takes the row tiles of a 128-row scale atom in turn for each column tile.
    GROUP_TILES = NVFP4_SCALE_PAD_ROWS // NVFP4QuantizeRHTGeneralG2SKernel.TILE_M  # 2
    # Round-to-nearest calls take the kernel with more than this many tiles per SM: just past the
    # general kernel's resident CTAs, the general kernel is faster.
    RN_MIN_TILES_PER_SM = 4
    assert GROUP_TILES * NVFP4QuantizeRHTGeneralG2SKernel.TILE_M == NVFP4_SCALE_PAD_ROWS

    @staticmethod
    def supports(cfg: NVFP4QuantizeConfig) -> bool:
        """Compile-time check: whether this kernel handles cfg. The SR kernel takes
        stochastic rounding with GEMM-swizzled scales."""
        return (
            NVFP4QuantizeRHTGeneralG2SKernel.supports(cfg)
            and cfg.RETURN_ROWWISE
            and cfg.RETURN_TRANSPOSE
            and cfg.WITH_GEMM_SWIZZLED_SCALES
            and not cfg.USE_STOCHASTIC_ROUNDING
        )

    @staticmethod
    @cute.jit
    def eligible_to_dispatch(  # pylint: disable=unused-argument
        cfg: cutlass.Constexpr[NVFP4QuantizeConfig],
        mX: cute.Tensor,
        mO_row: cute.Tensor,
        mS_row: cute.Tensor,
        mO_col: cute.Tensor,
        mS_col: cute.Tensor,
    ) -> Boolean:
        """Runtime check: more than RN_MIN_TILES_PER_SM tiles per SM."""
        cls = NVFP4QuantizeRHTBidimensionalG2SKernel
        M, N = mX.shape
        num_tiles = (M // cls.TILE_M) * (N // cls.TILE_N)
        return num_tiles > cls.RN_MIN_TILES_PER_SM * device_sm_count()

    def __init__(self, cfg: NVFP4QuantizeConfig):
        super().__init__(cfg)
        # No consumer warp fetches, so the row scale flush starts at thread 0. The columnwise
        # scales leave with the box (store_box), not by a flush.
        self.ROW_FLUSH_TID0 = 0
        self.COL_FLUSH_TID0 = None

    def num_stages(self) -> int:
        """Stages of the ring, each with an x tile, its columnwise data box, its staged scales, its
        barrier and its tile's coordinates: as many as fit beside the CTA's other shared memory in
        an SM's share for CTAS_PER_SM CTAs, at least two and at most three."""
        stage_bytes = self.TILE_M * self.TILE_N * 2 + self.TILE_N * self.TILE_M // 2 + 8 + 8
        stage_bytes += self.TILE_M * self.ROW_SCALE_PITCH
        stage_bytes += self.TILE_N * self.TILE_M // BLOCK
        # Alignment padding (at most 1 KB before each of the ring, the boxes and R), the tile
        # claim's barrier and response, the tables, R, the UMMA barrier and the TMEM address.
        other_bytes = 3 * 1024 + 32 + 2 * self.TABLE * 4 + BLOCK * BLOCK * 2 + 8 + 4
        return self.stages_that_fit(stage_bytes, other_bytes)

    def colwise_box_layouts(self):
        """One stage's columnwise data box and all stages': the tile's TILE_N output rows of
        TILE_M / 2 bytes in the 32-byte swizzle, as TMA stores them."""
        atom = make_smem_layout_atom(SmemLayoutAtomKind.K_SW32, Uint8)
        box = cute.tile_to_shape(atom, (self.TILE_N, self.TILE_M // 2), order=(0, 1))
        boxes = cute.tile_to_shape(
            atom, (self.TILE_N, self.TILE_M // 2, self.STAGES), order=(0, 1, 2)
        )
        return box, boxes

    def col_scale_atoms(self, stages: int):
        """Staged swizzled columnwise scale bytes, (TILE_N, TILE_M / 16, stages): one 128x4 atom
        of the GEMM-swizzled layout per stage, tile column c in atom row c."""
        ATOM_BYTES = self.TILE_N * self.TILE_M // BLOCK
        return cute.make_layout(
            ((32, self.TILE_N // 32), self.TILE_M // BLOCK, stages),
            stride=((16, 4), 1, ATOM_BYTES),
        )

    @staticmethod
    def colwise_thr_layout() -> cute.Layout:
        """Columnwise thread layout, (tile column, 32-row half) -> thread: warp w reads the
        tensor-memory lanes of tile columns [32 (w % 4), 32 (w % 4) + 32), the lanes a warp may
        access, for half w / 4."""
        return cute.make_layout((128, 2), stride=(1, 128))

    def rht_umma(self) -> cute.TiledMma:
        """The UMMA of the RHT, D = A R per 16-row group: A the group's transpose (M = TILE_N tile
        columns, M-major), B = R^T (N = 16 outputs by K = 16 rows, K-major), BF16 operands and an
        FP32 accumulator in tensor memory."""
        op = tcgen05.MmaF16BF16Op(
            BFloat16,
            Float32,
            (self.TILE_N, BLOCK, BLOCK),
            tcgen05.CtaGroup.ONE,
            tcgen05.OperandSource.SMEM,
            tcgen05.OperandMajorMode.MN,
            tcgen05.OperandMajorMode.K,
        )
        return cute.make_tiled_mma(op)

    @cute.jit
    def __call__(
        self,
        mX: cute.Tensor,
        mO_row: cute.Tensor,
        mS_row: cute.Tensor,
        mO_col: cute.Tensor,
        mS_col: cute.Tensor,
        mAmaxRow: cute.Tensor,
        mAmaxCol: cute.Tensor,
        mRHT: cute.Tensor,
        mRngState,
        stream: CUstream,
    ):
        """Host entrypoint, with the general kernel's arguments."""
        if cutlass.const_expr(CUTEDSL_DEBUG_LOGGING):
            cute.printf(f"[CuTeDSL] {type(self).__name__}.__call__() with config: {self.cfg}\n")
        M, N = mX.shape
        stage_layout, stages_layout, _ = self.smem_layouts()
        tma_atom, tma_view = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(), mX, stage_layout, (self.TILE_M, self.TILE_N)
        )
        box_layout, boxes_layout = self.colwise_box_layouts()
        store_atom, store_view = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileS2GOp(),
            cute.recast_tensor(mO_col, Uint8),
            box_layout,
            (self.TILE_N, self.TILE_M // 2),
        )
        num_tiles = (M // self.TILE_M) * (N // self.TILE_N)
        group_div = cute.fast_divmod_create_divisor_v2(self.GROUP_TILES * (N // self.TILE_N))
        self.kernel(
            mX,
            mO_row,
            mS_row,
            mS_col,
            mAmaxRow,
            mAmaxCol,
            mRHT,
            mRngState,
            tma_atom,
            tma_view,
            store_atom,
            store_view,
            stages_layout,
            boxes_layout,
            group_div,
        ).launch(
            grid=[self.grid_size(num_tiles), 1, 1],
            block=[self.THREADS, 1, 1],
            stream=stream,
            min_blocks_per_mp=self.CTAS_PER_SM,
            preferred_smem_carveout=-1,
        )

    def grid_size(self, num_tiles: Int32) -> Int32:
        """CTAs to launch: the first resident CTAs take a second tile each without a claim, so
        the grid covers the tiles past the first two waves only."""
        resident = self.CTAS_PER_SM * device_sm_count()
        return cutlass.max(cutlass.min(num_tiles, resident), num_tiles - resident)

    @cute.kernel
    def kernel(  # pylint: disable=unused-argument
        self,
        mX: cute.Tensor,
        mO_row: cute.Tensor,
        mS_row: cute.Tensor,
        mS_col: cute.Tensor,
        mAmaxRow: cute.Tensor,
        mAmaxCol: cute.Tensor,
        mRHT: cute.Tensor,
        mRngState,
        tma_atom: cute.CopyAtom,
        tma_view: cute.Tensor,
        store_atom: cute.CopyAtom,
        store_view: cute.Tensor,
        stages_layout: cute.ComposedLayout,
        boxes_layout: cute.ComposedLayout,
        group_div: cute.FastDivmodDivisorV2,
    ):
        """Device entry of the bidimensional RHT quantize kernel."""
        M, N = mX.shape
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        tiled_mma = self.rht_umma()

        # ---- shared memory ----
        smem = cutlass.memory.SmemAllocator()
        sX, sBox, sR = self.allocate_ring(smem, stages_layout, boxes_layout, tiled_mma)
        # Each stage's barrier completes when its tile has landed. The join frees the stage, so
        # PipelineTmaAsync's empty barriers would go unused.
        mbar = smem.allocate_array(Int64, self.STAGES, byte_alignment=8)
        sTile = smem.allocate_tensor(Int32, cute.make_layout((2, self.STAGES)), byte_alignment=8)
        clc_mbar = smem.allocate_array(Int64, 1, byte_alignment=8)
        clc_resp = smem.allocate_array(Uint32, 4, byte_alignment=16)
        # Completes when a tile's UMMAs have finished. The join frees the accumulators, so
        # PipelineUmmaAsync's empty barrier would go unused.
        umma_mbar = smem.allocate_array(Int64, 1, byte_alignment=8)
        tmem_holder, sTable_row, sTable_col, sRowSc, sColSc = self.allocate_tables(smem)

        join = pipeline.NamedBarrier(barrier_id=self.JOIN_BARRIER_ID, num_threads=self.THREADS)
        tmem = cutlass.memory.TmemAllocator(tmem_holder, barrier_for_retrieve=join)
        # The resident CTAs' named barriers and tensor memory fit an SM's 16 barriers and 512
        # columns.
        assert self.CTAS_PER_SM * (self.JOIN_BARRIER_ID + 1) <= 16
        assert self.CTAS_PER_SM * self.TMEM_COLS <= 512

        # ---- the tile walk ----
        num_tm = M // self.TILE_M
        num_tiles = num_tm * (N // self.TILE_N)
        resident = self.CTAS_PER_SM * device_sm_count()
        walk = (num_tm, group_div)
        claiming, position, pending = self.walk_start(num_tiles, resident, bidx)
        tm, tn = self.walk_coords(position, walk)

        tma, box_store = self.tma_copies(tma_atom, tma_view, sX, mbar, store_atom, store_view, sBox)
        # The tile claim's barrier and the response of its launch control query.
        claims = (clc_mbar, clc_resp)

        if warp_idx == self.PRODUCER_WARP:
            cpasync.prefetch_descriptor(tma_atom)
            cpasync.prefetch_descriptor(store_atom)
            with cute.arch.elect_one():
                for s in cutlass.range_constexpr(self.STAGES):
                    cute.arch.mbarrier_init(mbar + s, 1)
                cute.arch.mbarrier_init(clc_mbar, 1)
                cute.arch.mbarrier_init(umma_mbar, 1)
                cute.arch.mbarrier_init_fence()
            self.fetch_x_tile(tma, tm, tn, 0)
            if claiming:
                self.issue_claim(clc_mbar, clc_resp)
        tmem.allocate(self.TMEM_COLS)
        tmem.relinquish_alloc_permit()

        # ---- per-tensor constants ----
        S_enc_div6_row = self.coefficient_table(mAmaxRow, sTable_row, tidx, 0)
        S_enc_div6_col = self.coefficient_table(mAmaxCol, sTable_col, tidx, self.TABLE)
        self.stage_b_operands(mRHT, sR, None, tidx)
        # The UMMA reads R through the async proxy.
        cute.arch.fence_view_async_shared()
        # Publishes the barriers, the tables, R and the tensor-memory address.
        tmem.wait_for_alloc()

        # ---- the UMMA operands ----
        tCrA, tCrB, tCtAcc, tmem_ptr = self.rht_operands(tiled_mma, sX, sR, tmem, 0)
        # An UMMA as issue_umma takes it: the tiled MMA, its A fragments (one per stage) and B
        # fragment, its accumulator in tensor memory, and the barrier its completion arrives on.
        umma = (tiled_mma, tCrA, tCrB, tCtAcc, umma_mbar)

        # ---- the outputs ----
        gO_row = aligned_row_words(mO_row, 16)
        gS_row = gemm_swizzled_scale_words(mS_row)
        gS_col = gemm_swizzled_scale_words(mS_col)
        # The general kernel's constants and outputs, for its rowwise pass and row scale flush:
        # round to nearest takes no warp-MMA R, Philox state or coordinates, and the columnwise
        # data leave by TMA.
        consts = (S_enc_div6_row, S_enc_div6_col, sTable_row, sTable_col, None, None, None)
        outs = (gO_row, gS_row, None, gS_col)
        # The columnwise pass's encode scale over 6 and coefficient table.
        col_consts = (S_enc_div6_col, sTable_col)
        smem_tensors = (sX, sBox, sRowSc, sColSc)

        if warp_idx == self.PRODUCER_WARP:
            # The first tile's UMMAs go out once it has landed, then the other stages fill.
            cute.arch.mbarrier_wait(mbar, 0)
            self.issue_umma(umma, 0)
            claim_phase = Int32(0)
            for s in cutlass.range_constexpr(1, self.STAGES):
                claiming, pending, claim_phase = self.fetch_next_tile(
                    walk, tma, sTile, claims, claiming, pending, claim_phase, s
                )
            phase = Int32(0)
            more = Boolean(True)
            while more:
                for stage in cutlass.range_constexpr(self.STAGES):
                    if more:
                        tm, tn, more, claiming, pending, claim_phase = self.producer_step(
                            walk, tma, sTile, claims, umma, box_store, gS_col, sColSc, join,
                            tm, tn, phase, stage, claiming, pending, claim_phase,
                        )  # fmt: skip
                        if cutlass.const_expr(stage == self.STAGES - 1):
                            phase = phase ^ 1
            # The last stores read their stages before the CTA's shared memory goes.
            _, _, _, store = box_store
            store.producer_tail()
        else:
            # The consumer warps index the stage at run time, so that their addresses in the
            # stages are not all live at once.
            phase = Int32(0)
            umma_phase = Int32(0)
            stage = Int32(0)
            more = Boolean(True)
            while more:
                tm, tn, more = self.consumer_step(
                    outs, consts, col_consts, smem_tensors, umma, mbar, sTile, join,
                    tm, tn, phase, umma_phase, stage, tidx,
                )  # fmt: skip
                umma_phase = umma_phase ^ 1
                stage = stage + 1
                if stage == self.STAGES:
                    stage = Int32(0)
                    phase = phase ^ 1
            # Every tensor-memory access ended before the last tile's barrier.
            tcgen05_fence_after_thread_sync()
            tmem.free(tmem_ptr)

    @cute.jit
    def allocate_ring(self, smem, stages_layout, boxes_layout, tiled_mma: cute.TiledMma):
        """Allocate the x stages and their columnwise data boxes, and R as the RHT UMMA's B
        operand."""
        sX = smem.allocate_tensor(
            BFloat16, stages_layout.outer, byte_alignment=1024, swizzle=stages_layout.inner
        )
        sBox = smem.allocate_tensor(
            Uint8, boxes_layout.outer, byte_alignment=1024, swizzle=boxes_layout.inner
        )
        r_layout = blackwell_helpers.make_smem_layout_b(
            tiled_mma, (self.TILE_N, BLOCK, BLOCK), BFloat16, 1
        )
        sR = smem.allocate_tensor(
            BFloat16, r_layout.outer, byte_alignment=1024, swizzle=r_layout.inner
        )
        return sX, sBox, sR

    @cute.jit
    def allocate_tables(self, smem):
        """Allocate the tensor-memory address, the coefficient tables and the stages' staged row
        and column scales."""
        tmem_holder = smem.allocate_array(Int32, 1, byte_alignment=4)
        sTable_row = smem.allocate_tensor(Float32, cute.make_layout(self.TABLE), byte_alignment=16)
        sTable_col = smem.allocate_tensor(Float32, cute.make_layout(self.TABLE), byte_alignment=16)
        sRowSc = smem.allocate_tensor(Uint8, self.row_scale_staging(self.STAGES), byte_alignment=16)
        sColSc = smem.allocate_tensor(Uint8, self.col_scale_atoms(self.STAGES), byte_alignment=128)
        return tmem_holder, sTable_row, sTable_col, sRowSc, sColSc

    @cute.jit
    def walk_start(self, num_tiles: Int32, resident: Int32, bidx: Int32):
        """Whether CTA bidx claims tiles, its first walk position, and its second one if it takes
        that without a claim (else -1). Walk position t is tile walk_coords(t). CTA b takes
        position b, and the first resident CTAs also position b + resident; the other CTAs take
        position b + resident. Claims through launch control map the same way, so every position
        is taken once."""
        claiming = num_tiles > 2 * resident
        position = bidx
        pending = Int32(-1)
        if bidx < resident:
            if bidx + resident < num_tiles:
                pending = bidx + resident
        else:
            position = bidx + resident
        return claiming, position, pending

    @cute.jit
    def tma_copies(
        self,
        tma_atom: cute.CopyAtom,
        tma_view: cute.Tensor,
        sX: cute.Tensor,
        mbar: cute.Pointer,
        store_atom: cute.CopyAtom,
        store_view: cute.Tensor,
        sBox: cute.Tensor,
    ):
        """The x tiles' TMA, as fetch_x_tile takes it: its atom, X's tiles, the stages of sX it
        writes and their barriers. The columnwise data boxes' TMA store, as store_box takes it:
        its atom, the stages of sBox it reads, the output's tiles and the stores' pipeline."""
        gX = cute.zipped_divide(tma_view, (self.TILE_M, self.TILE_N))
        tXsX, tXgX = cpasync.tma_partition(
            tma_atom, 0, cute.make_layout(1), cute.group_modes(sX, 0, 2), gX
        )
        gBox = cute.zipped_divide(store_view, (self.TILE_N, self.TILE_M // 2))
        tBsBox, tBgBox = cpasync.tma_partition(
            store_atom, 0, cute.make_layout(1), cute.group_modes(sBox, 0, 2), gBox
        )
        # The consumer warps write a stage's box again one tile before the stage comes round, so
        # the stores pipeline over one stage fewer than sBox has.
        store = pipeline.PipelineTmaStore.create(
            num_stages=cute.size(tBsBox, mode=[1]) - 1,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
        )
        return (tma_atom, tXgX, tXsX, mbar), (store_atom, tBsBox, tBgBox, store)

    @cute.jit
    def rht_operands(
        self, tiled_mma: cute.TiledMma, sX: cute.Tensor, sR: cute.Tensor, tmem, warp_group
    ):
        """The RHT UMMA's operands: A the stages' transposes, one (TILE_N, 16) operand per group
        and stage; B R; the accumulator, (TILE_N, TILE_M) in tensor memory from consumer warp
        group `warp_group`'s first column (TMEM_COLS per consumer warp group of the SR kernel; this
        kernel passes 0), one (TILE_N, 16) part per group. Also returns the tensor-memory
        allocation's address."""
        tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
        thr_mma = tiled_mma.get_slice(0)
        sXt = cute.make_tensor(sX.iterator, cute.select(sX.layout, mode=[1, 0, 2]))
        tCrA = tiled_mma.make_fragment_A(thr_mma.partition_A(sXt))
        tCrB = tiled_mma.make_fragment_B(sR)
        acc_shape = tiled_mma.partition_shape_C((self.TILE_N, self.TILE_M))
        tmem_ptr = tmem.retrieve_ptr(Float32)
        acc_ptr = tmem_ptr + warp_group * self.TMEM_COLS
        tCtAcc = cute.make_tensor(acc_ptr, tiled_mma.make_fragment_C(acc_shape).layout)
        return tCrA, tCrB, tCtAcc, tmem_ptr

    @cute.jit
    def coefficient_table(self, mAmax: cute.Tensor, sTable: cute.Tensor, tidx: Int32, first: int):
        """The encode scale over 6 of the amax in mAmax; threads [first, first + TABLE) tabulate
        its coefficient per scale byte into sTable. The coefficient depends only on the scale byte,
        so each direction tabulates it once. The NaN scale byte keeps a NaN coefficient, as the
        CUDA kernel's clamp does."""
        S_enc = compute_global_encode_sf(mAmax[0])
        S_enc_div6 = S_enc * Float32(1.0 / 6.0)
        if first <= tidx < first + self.TABLE:
            sTable[tidx - first] = coefficient_of(Uint32(tidx - first), rcp_rn_f32(S_enc), True)
        return S_enc_div6

    @cute.jit
    def stage_b_operands(self, mRHT: cute.Tensor, sR: cute.Tensor, sI, tidx: Int32):
        """The first CONSUMER_THREADS threads store R, and with sI the identity, as UMMA B operands
        (N = 16 by K = 16): B[n, k] = R[k, n], I[n, k] = (n == k)."""
        VALUES = BLOCK * BLOCK // self.CONSUMER_THREADS
        thr = cute.make_layout((BLOCK, BLOCK // VALUES))
        assert cute.size(thr) == self.CONSUMER_THREADS
        tiler, tv = cute.make_layout_tv(thr, cute.make_layout((1, VALUES)))
        if tidx < self.CONSUMER_THREADS:
            cute.autovec_copy(
                cute.composition(transposed(mRHT), tv)[tidx, None],
                cute.composition(sR[None, 0, 0, 0], tv)[tidx, None],
            )
            if cutlass.const_expr(sI is not None):
                coords = cute.composition(cute.make_identity_tensor(tiler), tv)[tidx, None]
                identity = cute.make_rmem_tensor(VALUES, BFloat16)
                for v in cutlass.range_constexpr(VALUES):
                    n, k = coords[v]
                    identity[v] = BFloat16(select_f32(n == k, Float32(1.0), Float32(0.0)))
                cute.autovec_copy(identity, cute.composition(sI[None, 0, 0, 0], tv)[tidx, None])

    @cute.jit
    def fetch_x_tile(self, tma, tm: Int32, tn: Int32, stage: cutlass.Constexpr[int]):
        """The producer warp fetches x tile (tm, tn) into `stage`, whose barrier completes when the
        tile's bytes have landed."""
        tma_atom, tXgX, tXsX, mbar = tma
        with cute.arch.elect_one():
            cute.arch.mbarrier_arrive_and_expect_tx(mbar + stage, self.TILE_M * self.TILE_N * 2)
        cute.copy(tma_atom, tXgX[(None, (tm, tn))], tXsX[(None, stage)], tma_bar_ptr=mbar + stage)

    @cute.jit
    def fetch_tile(self, fetch, tm: Int32, tn: Int32, stage: cutlass.Constexpr[int]):
        """The producer warp fetches tile (tm, tn) into `stage`: its x tile, `fetch` the x tiles'
        TMA."""
        self.fetch_x_tile(fetch, tm, tn, stage)

    @cute.jit
    def record_tile(self, sTile: cute.Tensor, tm: Int32, tn: Int32, stage: cutlass.Constexpr[int]):
        """The producer warp records tile (tm, tn)'s coordinates in `stage` of sTile, where every
        warp reads them."""
        with cute.arch.elect_one():
            sTile[0, stage] = tm
            sTile[1, stage] = tn
        # The warp's other lanes read the coordinates back.
        cute.arch.sync_warp()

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
        """The producer warp: fetch the CTA's next tile into `stage` (fetch_tile, which takes
        `fetch`) and record its coordinates in sTile, row tile -1 once the CTA has no more tiles.
        The next tile is the CTA's second one if it has not been fetched, else that of the claim in
        flight, after which the warp claims the next. A claim fails once every CTA has launched (or
        for another reason), and then the CTA claims no more."""
        clc_mbar, clc_resp = claims
        resident = self.CTAS_PER_SM * device_sm_count()
        t = Int32(-1)
        if pending >= 0:
            t = pending
            pending = Int32(-1)
        elif claiming:
            cute.arch.mbarrier_wait(clc_mbar, claim_phase)
            claim_phase = claim_phase ^ 1
            ctaid, _, _, claimed = cute.arch.clc_response(clc_resp)
            # The response is read before the next query writes it through the async proxy.
            cute.arch.fence_proxy("async.shared", space="cta")
            claiming = claimed != 0
            if claiming:
                t = ctaid + resident
                if ctaid < resident:
                    t = ctaid
                    pending = ctaid + resident
                self.issue_claim(clc_mbar, clc_resp)
        tm = Int32(-1)
        tn = Int32(0)
        if t >= 0:
            tm, tn = self.walk_coords(t, walk)
            self.fetch_tile(fetch, tm, tn, stage)
        self.record_tile(sTile, tm, tn, stage)
        return claiming, pending, claim_phase

    @cute.jit
    def issue_umma(self, umma, stage: cutlass.Constexpr[int]):
        """The producer warp: the UMMAs of `umma` on the tile in `stage`, one per 16-element K block
        of its A operand, each from a zero accumulator into its own 16 tensor-memory columns, then
        their barrier. For the RHT the K blocks are the tile's 16-row groups."""
        tiled_mma, tCrA, tCrB, tCtAcc, umma_mbar = umma
        tcgen05_fence_after_thread_sync()
        for g in cutlass.range_constexpr(cute.size(tCrA, mode=[2])):
            cute.gemm(
                tiled_mma,
                tCtAcc[None, 0, g],
                tCrA[None, 0, g, stage],
                tCrB[None, 0, 0, 0],
                tCtAcc[None, 0, g],
            )
        with cute.arch.elect_one():
            tcgen05.commit(umma_mbar)

    @cute.jit
    def producer_step(
        self,
        walk,
        tma,
        sTile: cute.Tensor,
        claims,
        umma,
        box_store,
        gS_col: cute.Tensor,
        sColSc,
        join: pipeline.NamedBarrier,
        tm: Int32,
        tn: Int32,
        phase: Int32,
        stage: cutlass.Constexpr[int],
        claiming: Boolean,
        pending: Int32,
        claim_phase: Int32,
    ):
        """The producer warp's part of the tile in `stage`: once the next tile has landed and the
        consumer warps are done with this one, issue the next tile's UMMAs, fetch a tile into the
        stage and store the tile's box and scale atom. Returns the next tile's coordinates,
        whether it exists, and the claim state."""
        _, _, _, mbar = tma
        next_stage = (stage + 1) % self.STAGES
        next_tm = sTile[0, next_stage]
        next_tn = sTile[1, next_stage]
        if next_tm >= 0:
            cute.arch.mbarrier_wait(mbar + next_stage, phase ^ (1 if next_stage == 0 else 0))
        arrive_and_wait_unaligned(join)
        if next_tm >= 0:
            self.issue_umma(umma, next_stage)
        claiming, pending, claim_phase = self.fetch_next_tile(
            walk, tma, sTile, claims, claiming, pending, claim_phase, stage
        )
        self.store_box(box_store, gS_col, sColSc, tm, tn, stage)
        # The stage that the consumer warps write after the next join is free.
        _, _, _, store = box_store
        store.producer_acquire()
        return next_tm, next_tn, next_tm >= 0, claiming, pending, claim_phase

    @cute.jit
    def store_box(self, box_store, gS_col: cute.Tensor, sColSc, tm: Int32, tn: Int32, stage):
        """The producer warp: store the columnwise data box of tile (tm, tn) in `stage` by TMA, and
        its scale atom, as one bulk group."""
        store_atom, tBsBox, tBgBox, store = box_store
        with cute.arch.elect_one():
            cute.copy(store_atom, tBsBox[(None, stage)], tBgBox[(None, (tn, tm))])
            # The tile's columnwise scales are exactly one atom, in the same layout in both
            # places, which one bulk copy takes in memory order.
            dst = cute.local_tile(gS_col, (self.TILE_N, 1), (tn, tm))
            src = cute.recast_tensor(sColSc[None, None, stage], Uint32)
            in_order = cute.right_inverse(dst.layout)
            src, dst = (cute.group_modes(cute.composition(t, in_order), 0, 2) for t in (src, dst))
            bulk = cute.make_copy_atom(
                cpasync.CopyBulkS2GOp(), Uint32, num_bits_per_copy=cute.size(dst) * 32
            )
            cute.copy(bulk, src, dst)
        store.producer_commit()

    @cute.jit
    def consumer_step(
        self,
        outs,
        consts,
        col_consts,
        smem_tensors,
        umma,
        mbar: cute.Pointer,
        sTile: cute.Tensor,
        join: pipeline.NamedBarrier,
        tm: Int32,
        tn: Int32,
        phase: Int32,
        umma_phase: Int32,
        stage: Int32,
        tidx: Int32,
    ):
        """The consumer warps' part of the tile in `stage`: the rowwise pass under the tile's UMMAs,
        then the columnwise pass from tensor memory; after the tile's barrier, the row scale
        flush. Returns the next tile's coordinates and whether it exists."""
        _, gS_row, _, _ = outs
        sX, sBox, sRowSc, sColSc = smem_tensors
        _, _, _, tCtAcc, umma_mbar = umma
        sRowSc_tile = sRowSc[None, None, stage]
        cute.arch.mbarrier_wait(mbar + stage, phase)
        self.rowwise_pass(outs, consts, sX[None, None, stage], sRowSc_tile, tm, tn, tidx)
        cute.arch.mbarrier_wait(umma_mbar, umma_phase)
        tcgen05_fence_after_thread_sync()
        self.colwise_pass_tmem(
            col_consts, tCtAcc, sBox[None, None, stage], sColSc[None, None, stage], tidx
        )
        # The accumulators are read, and the box and scale atom are written for the async proxy,
        # before the producer warp passes the barrier.
        cute.arch.fence_view_async_tmem_load()
        tcgen05_fence_before_thread_sync()
        cute.arch.fence_view_async_shared()
        arrive_and_wait_unaligned(join)
        next_stage = (stage + 1) % self.STAGES
        next_tm = sTile[0, next_stage]
        next_tn = sTile[1, next_stage]
        self.flush_row_scales(gS_row, sRowSc_tile, tm, tn, tidx)
        return next_tm, next_tn, next_tm >= 0

    @cute.jit
    def colwise_pass_tmem(
        self,
        col_consts,
        tCtAcc: cute.Tensor,
        sBox_tile: cute.Tensor,
        sColSc_tile: cute.Tensor,
        tidx: Int32,
    ):
        """Quantize the tile's columns from their RHT in tensor memory: thread (c, h) of the
        columnwise thread layout takes the blocks of rows [32h, 32h + 32) of tile column c, writes
        their data to sBox_tile, the stage's box, and their scale bytes to sColSc_tile, the stage's
        scale atom."""
        S_enc_div6, table = col_consts
        thr = self.colwise_thr_layout()
        assert cute.size(thr) == self.CONSUMER_THREADS
        _, tv_box = cute.make_layout_tv(thr, row_major((1, 2 * BLOCK // 2)))
        tiler, tv_scales = cute.make_layout_tv(thr, row_major((1, 2)))
        # The thread's first 16-row group: the atom column of its first scale byte.
        _, group = cute.composition(cute.make_identity_tensor(tiler), tv_scales)[tidx, 0]
        out = cute.make_rmem_tensor(4, Uint32)
        codes = cute.make_rmem_tensor(2, Uint8)
        # Both blocks load before either is quantized.
        blocks = [load_block(tCtAcc[None, 0, group + b], tidx % self.TILE_N) for b in range(2)]
        for b in cutlass.range_constexpr(2):
            values, amax = blocks[b]
            out[2 * b], out[2 * b + 1], codes[b] = quantize_block_f32(
                values, amax, S_enc_div6, table, None
            )
        cute.autovec_copy(
            cute.recast_tensor(out, Uint8), cute.composition(sBox_tile, tv_box)[tidx, None]
        )
        cute.autovec_copy(codes, cute.composition(sColSc_tile, tv_scales)[tidx, None])
