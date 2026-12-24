# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""NVFP4 quantization fused with the 16-point random Hadamard transform (RHT): the rowwise
direction quantizes X, the columnwise direction quantizes RHT(X^T). This is the job of the CUDA
kernel row_col_rht_gemm_device (hadamard_transform/row_cast_col_hadamard_transform_cast_fusion.cu)
with the same scales and round-to-nearest bytes.

The grid has a CTA for every 64x128 tile of X, which TMA stages in shared memory. The resident
CTAs take the tiles of CTAs that have not launched yet through cluster launch control, so the
SMs that run faster take more tiles. Every warp quantizes eight tile rows and owns 16 tile
columns of the columnwise direction, whose RHT is a warp MMA (m16n8k16, twice per 16x16 block)
from a zero accumulator, rounded to BF16 as the CUDA kernel does.

Calls that return both directions with GEMM-swizzled scales and enough tiles (eligible_to_dispatch
of each kernel) take quantize_nvfp4_rht_g2s_bidim instead, or under stochastic rounding
quantize_nvfp4_rht_g2s_bidim_sr.
"""

from typing import Optional

import cutlass
from cutlass import cute
from cutlass import BFloat16, Boolean, Float4E2M1FN, Float8E4M3FN, Float32, Int32, Int64
from cutlass import Uint8, Uint32, Uint64
from cutlass.cute.nvgpu import cpasync, warp
from cutlass.cute.nvgpu.tcgen05 import SmemLayoutAtomKind, make_smem_layout_atom
from cuda.bindings.driver import CUstream  # pylint: disable=no-name-in-module

from transformer_engine.common.CuTeDSL.utils import device_sm_count, pack_f32x2, rcp_rn_f32
from transformer_engine.common.CuTeDSL.utils_nvfp4 import (
    block_scale_code,
    coefficient_of,
    compute_global_encode_sf,
    pack_row_block,
    row_major,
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
    NVFP4_SCALE_PAD_COLS,
    NVFP4_SCALE_PAD_ROWS,
    NVFP4QuantizeConfig,
)

BLOCK = NVFP4_BLOCK_SCALING_SIZE


class NVFP4QuantizeRHTGeneralG2SKernel:
    """Fused rowwise NVFP4 quantization and RHT + columnwise NVFP4 quantization.

    Rows and columns are multiples of TILE_M and TILE_N, so every tile is full. Each pass maps
    threads to the tile with the TV layouts of its thread layout:
      rowwise: two blocks (32 contiguous elements) of one tile row per thread, read from the x
        tile, which TMA stages in its 128-byte swizzle;
      RHT: warp w multiplies the transpose of each 16x16 block of tile columns [16w, 16w + 16)
        by the RHT matrix, its A operand loaded from the x tile by ldmatrix and its BF16 result
        stored by stmatrix to the RHT buffer, the tile's RHT(X^T) in the same swizzle;
      columnwise: two blocks (32 contiguous elements) of one RHT buffer row per thread.
    Scales are staged in shared memory and flushed once per tile; swizzled column scales leave
    as whole 128x4 atoms.
    """

    TILE_M = 64  # rows (tokens) per tile: two 16-element columnwise blocks per thread
    TILE_N = 128  # columns (hidden) per tile: one 128-row atom of swizzled column scales
    THREADS = 256
    WARPS = THREADS // 32  # warp w owns tile columns [16w, 16w + 16) of the RHT
    TABLE = 128  # coefficient-table entries: the non-negative E4M3 scale bytes
    # Row tiles of a group of the tile walk: a row of the columnwise output, the transpose of X,
    # leaves in runs of GROUP_TILES * TILE_M / 2 bytes.
    GROUP_TILES = 8
    # Staged rowwise scales: a tile row's scale bytes and a padding word. The odd word pitch puts
    # the swizzled flush's reads of one word of every row on distinct banks.
    ROW_SCALE_PITCH = TILE_N // BLOCK + 4
    # Staged swizzled columnwise scales: the four scale bytes of tile column c in word
    # c % 32 + COL_SCALE_BAND * (c // 32). The flush reads columns 32 apart together, and a band
    # stride of 8 words (mod 32) puts them on distinct banks.
    COL_SCALE_BAND = 40
    assert (ROW_SCALE_PITCH // 4) % 2 == 1 and COL_SCALE_BAND % 32 == 8

    @staticmethod
    def supports(cfg: NVFP4QuantizeConfig) -> bool:
        """Compile-time check: whether this kernel handles cfg."""
        return (
            cfg.WITH_RHT
            and not cfg.ROW_SCALED_NVFP4
            and not cfg.USE_FAST_MATH
            and (cfg.RETURN_ROWWISE or cfg.RETURN_TRANSPOSE)
            and (not cfg.USE_STOCHASTIC_ROUNDING or BLOCK_PHILOX_FOLD_SUPPORTED)
        )

    @staticmethod
    def target_ctas_per_sm(cfg: NVFP4QuantizeConfig) -> int:
        """Resident CTAs per SM the kernel is built for (its launch bounds): the occupancy each
        config's registers allow anyway. Both directions or stochastic rounding fit three, the
        RHT alone four and the rowwise round-to-nearest stream five."""
        if cfg.USE_STOCHASTIC_ROUNDING or (cfg.RETURN_TRANSPOSE and cfg.RETURN_ROWWISE):
            return 3
        if cfg.RETURN_TRANSPOSE:
            return 4
        return 5

    def __init__(self, cfg: NVFP4QuantizeConfig):
        self.cfg = cfg
        self.CTAS_PER_SM = self.target_ctas_per_sm(cfg)
        self.STAGES = self.num_stages()
        # The first thread of each scale flush, which has TILE_M and TILE_N threads. Round to
        # nearest flushes on the CTA's last warps, away from warp 0, which fetches the tiles.
        # Stochastic rounding runs at its register cap, where that costs more than it saves, so
        # it flushes from thread 0.
        if cfg.USE_STOCHASTIC_ROUNDING:
            self.ROW_FLUSH_TID0 = 0
            self.COL_FLUSH_TID0 = 0
        else:
            self.COL_FLUSH_TID0 = self.THREADS - self.TILE_N
            self.ROW_FLUSH_TID0 = self.COL_FLUSH_TID0 - self.TILE_M
            assert self.ROW_FLUSH_TID0 >= 32

    def num_stages(self) -> int:
        """Stages of the x ring, each with its barrier, its tile's coordinates and its tile's
        scale staging: as many as fit beside the CTA's other shared memory in an SM's share for
        CTAS_PER_SM CTAs, at least two and at most three."""
        cfg = self.cfg
        stage_bytes = self.TILE_M * self.TILE_N * 2 + 8 + 8
        # Alignment padding (at most 128 B) and the tile claim's barrier and response.
        other_bytes = 128 + 32
        if cfg.RETURN_TRANSPOSE:
            other_bytes += self.TILE_N * self.TILE_M * 2 + self.TABLE * 4
            if cfg.WITH_GEMM_SWIZZLED_SCALES:
                stage_bytes += self.TILE_N // 32 * self.COL_SCALE_BAND * 4
        if cfg.RETURN_ROWWISE:
            other_bytes += self.TABLE * 4
            stage_bytes += self.TILE_M * self.ROW_SCALE_PITCH
        return self.stages_that_fit(stage_bytes, other_bytes)

    def stages_that_fit(self, stage_bytes: int, other_bytes: int) -> int:
        """Stages of stage_bytes each that fit beside other_bytes of the CTA's other shared memory
        in an SM's share for CTAS_PER_SM CTAs, at least two and at most three."""
        # The capacity is what one CTA may allocate: the SM's shared memory less the 1 KB that
        # the driver reserves for every resident CTA.
        reserved = 1024
        sm_bytes = cutlass.memory.SmemAllocator.capacity_in_bytes() + reserved
        cta_bytes = sm_bytes // self.CTAS_PER_SM - reserved
        # Three stages hide the load latency. A deeper ring only adds cost: each stage unrolls
        # another copy of the tile step into the walk, which can outgrow the instruction cache.
        return max(2, min(3, (cta_bytes - other_bytes) // stage_bytes))

    def smem_layouts(self):
        """One x stage and all stages as TMA writes them, 128-byte swizzled 64x64 boxes, and the
        RHT buffer, (TILE_N, TILE_M) in the same swizzle."""
        atom = make_smem_layout_atom(SmemLayoutAtomKind.K_SW128, BFloat16)
        stage = cute.tile_to_shape(atom, (self.TILE_M, self.TILE_N), order=(0, 1))
        stages = cute.tile_to_shape(atom, (self.TILE_M, self.TILE_N, self.STAGES), order=(0, 1, 2))
        rht = cute.tile_to_shape(atom, (self.TILE_N, self.TILE_M), order=(0, 1))
        return stage, stages, rht

    def row_scale_staging(self, stages: int):
        """Staged rowwise scale bytes, (TILE_M, TILE_N / 16, stages), rows ROW_SCALE_PITCH apart."""
        PITCH = self.ROW_SCALE_PITCH
        return cute.make_layout(
            (self.TILE_M, self.TILE_N // BLOCK, stages), stride=(PITCH, 1, self.TILE_M * PITCH)
        )

    def col_scale_staging(self, stages: int):
        """Staged swizzled columnwise scale bytes, (TILE_N, TILE_M / 16, stages), with column c
        in word c % 32 + COL_SCALE_BAND * (c // 32)."""
        BANDS = self.TILE_N // 32
        BAND_BYTES = 4 * self.COL_SCALE_BAND
        return cute.make_layout(
            ((32, BANDS), self.TILE_M // BLOCK, stages),
            stride=((4, BAND_BYTES), 1, BANDS * BAND_BYTES),
        )

    @staticmethod
    def rowwise_thr_layout() -> cute.Layout:
        """Rowwise thread layout, (tile row, 32-column group) -> thread: lane bits 0, 2 and 3 and
        the warp pick the row, lane bits 1 and 4 the group, so the eight lanes of a shared-memory
        wavefront read four rows (conflict free under the swizzle) while each row's 32 output
        bytes still leave in one wavefront."""
        return cute.make_layout(((2, 4, 8), (2, 2)), stride=((1, 4, 32), (2, 16)))

    @staticmethod
    def colwise_thr_layout() -> cute.Layout:
        """Columnwise thread layout, (tile column, 32-row half) -> thread: a lane pair per column,
        warp w on the columns of its RHT."""
        return cute.make_layout(((16, 8), 2), stride=((2, 32), 1))

    @staticmethod
    def rht_mma() -> cute.TiledMma:
        """The warp MMA of the RHT, D = A R per 16x16 block: m16n8k16 with BF16 inputs and FP32
        accumulation, twice along N."""
        return cute.make_tiled_mma(
            warp.MmaF16BF16Op(BFloat16, Float32, (16, 8, 16)), permutation_mnk=(16, 16, 16)
        )

    @cute.jit
    def __call__(
        self,
        mX: cute.Tensor,  # (M, N) bf16 input
        mO_row: Optional[cute.Tensor],  # (M, N) fp4 rowwise output
        mS_row: Optional[cute.Tensor],  # (roundup(M, 128), N / 16) e4m3 scales
        mO_col: Optional[cute.Tensor],  # (N, M) fp4 output of RHT(X^T)
        mS_col: Optional[cute.Tensor],  # (N, M / 16) e4m3 scales
        mAmaxRow: Optional[cute.Tensor],  # (1,) f32 amax of X
        mAmaxCol: Optional[cute.Tensor],  # (1,) f32 amax of RHT(X^T)
        mRHT: cute.Tensor,  # (16, 16) bf16 RHT matrix
        mRngState: Optional[cute.Tensor],  # (2,) i64 Philox {seed, offset}
        stream: CUstream,
    ):
        """Host entrypoint. hadamard_transform_cast_fusion_cutedsl.cuh passes these arguments in
        this order via tvm-ffi; the config fixes which of the optional ones are present."""
        if cutlass.const_expr(CUTEDSL_DEBUG_LOGGING):
            cute.printf(
                f"[CuTeDSL] NVFP4QuantizeRHTGeneralG2SKernel.__call__() with config: {self.cfg}\n"
            )
        M, N = mX.shape
        stage_layout, stages_layout, rht_layout = self.smem_layouts()
        tma_atom, tma_view = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(), mX, stage_layout, (self.TILE_M, self.TILE_N)
        )
        num_tiles = (M // self.TILE_M) * (N // self.TILE_N)
        # Divides a walk position by the tiles of a group of row tiles (see kernel).
        group_div = cute.fast_divmod_create_divisor_v2(self.GROUP_TILES * (N // self.TILE_N))
        self.kernel(
            mX,
            mO_row,
            mS_row,
            mO_col,
            mS_col,
            mAmaxRow,
            mAmaxCol,
            mRHT,
            mRngState,
            tma_atom,
            tma_view,
            stages_layout,
            rht_layout,
            group_div,
        ).launch(
            grid=[num_tiles, 1, 1],
            block=[self.THREADS, 1, 1],
            stream=stream,
            min_blocks_per_mp=self.CTAS_PER_SM,
            # Leave the shared-memory carveout to the driver, as the other NVFP4 kernels do: the
            # one derived from min_blocks_per_mp does not count the driver's per-CTA reservation.
            preferred_smem_carveout=-1,
        )

    @cute.kernel
    def kernel(
        self,
        mX: cute.Tensor,
        mO_row: Optional[cute.Tensor],
        mS_row: Optional[cute.Tensor],
        mO_col: Optional[cute.Tensor],
        mS_col: Optional[cute.Tensor],
        mAmaxRow: Optional[cute.Tensor],
        mAmaxCol: Optional[cute.Tensor],
        mRHT: cute.Tensor,
        mRngState: Optional[cute.Tensor],
        tma_atom: cute.CopyAtom,
        tma_view: cute.Tensor,
        stages_layout: cute.ComposedLayout,
        rht_layout: cute.ComposedLayout,
        group_div: cute.FastDivmodDivisorV2,
    ):
        """Device entry of the fused RHT quantize kernel."""
        cfg = self.cfg
        ROWWISE = cfg.RETURN_ROWWISE
        COLWISE = cfg.RETURN_TRANSPOSE
        M, N = mX.shape
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane = cute.arch.lane_idx()

        # ---- shared memory ----
        smem = cutlass.memory.SmemAllocator()
        # The x ring, (TILE_M, TILE_N, STAGES), and the RHT buffer, which follows it unpadded.
        sX = smem.allocate_tensor(
            BFloat16, stages_layout.outer, byte_alignment=1024, swizzle=stages_layout.inner
        )
        sR = None
        if cutlass.const_expr(COLWISE):
            sR = smem.allocate_tensor(
                BFloat16, rht_layout.outer, byte_alignment=1024, swizzle=rht_layout.inner
            )
        mbar = smem.allocate_array(Int64, self.STAGES, byte_alignment=8)
        # Row and column tile of each stage's tile; row tile -1 once the CTA has no more tiles.
        sTile = smem.allocate_tensor(Int32, cute.make_layout((2, self.STAGES)), byte_alignment=8)
        # The tile claim's barrier and the 16-byte response of its cluster launch control query.
        clc_mbar = smem.allocate_array(Int64, 1, byte_alignment=8)
        clc_resp = smem.allocate_array(Uint32, 4, byte_alignment=16)
        sTable_col = None
        sColSc = None
        if cutlass.const_expr(COLWISE):
            sTable_col = smem.allocate_tensor(
                Float32, cute.make_layout(self.TABLE), byte_alignment=16
            )
            if cutlass.const_expr(cfg.WITH_GEMM_SWIZZLED_SCALES):
                sColSc = smem.allocate_tensor(
                    Uint8, self.col_scale_staging(self.STAGES), byte_alignment=16
                )
        sTable_row = None
        sRowSc = None
        if cutlass.const_expr(ROWWISE):
            sTable_row = smem.allocate_tensor(
                Float32, cute.make_layout(self.TABLE), byte_alignment=16
            )
            sRowSc = smem.allocate_tensor(
                Uint8, self.row_scale_staging(self.STAGES), byte_alignment=16
            )

        # ---- the tile walk ----
        # Walk position t: group gi = t / group_div of GROUP_TILES row tiles, offset ti in it (see
        # tile_coords). The last group holds the remaining row tiles, so every position is a tile
        # of X. A CTA takes its own position, then claims the positions of CTAs that have not
        # launched yet. Launch control has handed them out in launch order (PTX does not promise
        # an order), which keeps the tiles in flight close together in the walk. With no more
        # tiles than resident CTAs there is nothing to claim.
        num_tm = M // self.TILE_M
        num_tiles = num_tm * (N // self.TILE_N)
        claiming = num_tiles > self.CTAS_PER_SM * device_sm_count()
        walk = (num_tm, group_div)
        tm, tn = self.walk_coords(bidx, walk)

        gX = cute.zipped_divide(tma_view, (self.TILE_M, self.TILE_N))
        tXsX, tXgX = cpasync.tma_partition(
            tma_atom, 0, cute.make_layout(1), cute.group_modes(sX, 0, 2), gX
        )

        if warp_idx == 0:
            cpasync.prefetch_descriptor(tma_atom)
            with cute.arch.elect_one():
                # Every thread arrives on a stage's barrier once per tile, so it is also the CTA
                # barrier that publishes the staged scales to the flush. PipelineTmaAsync keeps
                # the TMA's barrier and the consumers' apart.
                for s in cutlass.range_constexpr(self.STAGES):
                    cute.arch.mbarrier_init(mbar + s, self.THREADS)
                cute.arch.mbarrier_init(clc_mbar, 1)
                cute.arch.mbarrier_init_fence()
        cute.arch.sync_threads()

        # The first fetch and the first claim go out before the per-tensor constants below.
        # Warp 0 keeps one claim in flight for as long as claims succeed.
        self.issue_tile(tma_atom, tXgX, tXsX, mbar, tm, tn, 0, warp_idx)
        if warp_idx == 0 and claiming:
            self.issue_claim(clc_mbar, clc_resp)

        # ---- per-tensor constants ----
        # The coefficient depends only on the scale byte, so each direction tabulates it once.
        # The NaN scale byte keeps a NaN coefficient, as the CUDA kernel's clamp does.
        tab_idx = tidx % self.TABLE
        S_enc_div6_row = Float32(0.0)
        if cutlass.const_expr(ROWWISE):
            S_enc = compute_global_encode_sf(mAmaxRow[0])
            S_enc_div6_row = S_enc * Float32(1.0 / 6.0)
            if not COLWISE or tidx < self.TABLE:
                sTable_row[tab_idx] = coefficient_of(Uint32(tab_idx), rcp_rn_f32(S_enc), True)
        S_enc_div6_col = Float32(0.0)
        rB = None
        if cutlass.const_expr(COLWISE):
            S_enc = compute_global_encode_sf(mAmaxCol[0])
            S_enc_div6_col = S_enc * Float32(1.0 / 6.0)
            if not ROWWISE or tidx >= self.TABLE:
                sTable_col[tab_idx] = coefficient_of(Uint32(tab_idx), rcp_rn_f32(S_enc), True)
            # The RHT matrix as the MMA's B operand of D = A R, (N, K) = R^T.
            thr_mma = self.rht_mma().get_slice(lane)
            tCgB = thr_mma.partition_B(transposed(mRHT))
            rB = thr_mma.make_fragment_B(tCgB)
            cute.autovec_copy(tCgB, rB)
        philox = None
        if cutlass.const_expr(cfg.USE_STOCHASTIC_ROUNDING):
            philox = make_block_philox(Uint64(mRngState[0]), Uint64(mRngState[1]))

        # ---- the outputs ----
        # Data rows as 32-bit words of eight fp4 values, 16-byte aligned since the columns are a
        # multiple of 128 and the rows of 64. Scale rows as words of four bytes, and compact
        # columnwise scales as bytes.
        gO_row = None
        gS_row = None
        if cutlass.const_expr(ROWWISE):
            gO_row = aligned_row_words(mO_row, 16)
            if cutlass.const_expr(cfg.WITH_GEMM_SWIZZLED_SCALES):
                gS_row = gemm_swizzled_scale_words(mS_row)
            else:
                gS_row = aligned_row_words(mS_row, 8)
        gO_col = None
        gS_col = None
        if cutlass.const_expr(COLWISE):
            gO_col = aligned_row_words(mO_col, 16)
            if cutlass.const_expr(cfg.WITH_GEMM_SWIZZLED_SCALES):
                gS_col = gemm_swizzled_scale_words(mS_col)
            else:
                gS_col = cute.recast_tensor(mS_col, Uint8)

        # Coordinates of X, which key the stochastic rounding's draws.
        cX = cute.make_identity_tensor(mX.shape)
        consts = (S_enc_div6_row, S_enc_div6_col, sTable_row, sTable_col, rB, philox, cX)
        smem_tensors = (sX, sR, sRowSc, sColSc)
        outs = (gO_row, gS_row, gO_col, gS_col)
        tma = (tma_atom, tXgX, tXsX, mbar)
        claims = (sTile, clc_mbar, clc_resp)

        # The first stage's barrier also publishes the tables.
        cute.arch.mbarrier_arrive(mbar)
        cute.arch.mbarrier_wait(mbar, 0)

        # The other stages fill once the first tile has landed, which then has the bandwidth alone.
        claim_phase = Int32(0)
        for s in cutlass.range_constexpr(1, self.STAGES - 1):
            if warp_idx == 0:
                claiming, claim_phase = self.fetch_claimed_tile(
                    walk, tma, claims, claiming, claim_phase, s, warp_idx
                )

        # The walk is unrolled over the stages, so every stage offset is a constant.
        phase = Int32(0)
        more = Boolean(True)
        while more:
            tm, tn, more, claiming, claim_phase = self.process_tile(
                outs, consts, smem_tensors, walk, tma, claims, tm, tn, phase, 0,
                claiming, claim_phase, tidx, warp_idx, lane,
            )  # fmt: skip
            for stage in cutlass.range_constexpr(1, self.STAGES):
                if more:
                    tm, tn, more, claiming, claim_phase = self.process_tile(
                        outs, consts, smem_tensors, walk, tma, claims, tm, tn, phase, stage,
                        claiming, claim_phase, tidx, warp_idx, lane,
                    )  # fmt: skip
                    if cutlass.const_expr(stage == self.STAGES - 1):
                        phase = phase ^ 1

    @cute.jit
    def tile_coords(self, gi: Int32, ti: Int32, num_tm: Int32):
        """Row and column tile of walk offset ti in group gi: the group's row tiles in turn for
        each column tile. Past the walk's end the result is unused."""
        GROUP = self.GROUP_TILES
        tn = ti // GROUP
        tm = gi * GROUP + ti - tn * GROUP
        rows = num_tm - gi * GROUP
        if rows < GROUP:
            rows = cutlass.max(rows, 1)
            tn = ti // rows
            tm = gi * GROUP + ti - tn * rows
        return tm, tn

    @cute.jit
    def walk_coords(self, t: Int32, walk):
        """Row and column tile of walk position t."""
        num_tm, group_div = walk
        gi, ti = divmod(t, group_div)
        return self.tile_coords(gi, ti, num_tm)

    @cute.jit
    def issue_claim(self, clc_mbar: cute.Pointer, clc_resp: cute.Pointer):
        """Ask launch control to cancel a CTA that has not launched yet, so that this CTA takes
        its tile; the response lands in clc_resp and completes clc_mbar. One warp issues and
        reads each claim, so PipelineClcFetchAsync's empty barrier would go unused."""
        with cute.arch.elect_one():
            cute.arch.mbarrier_arrive_and_expect_tx(clc_mbar, 16)
            cute.arch.issue_clc_query(clc_mbar, clc_resp, multicast=False)

    @cute.jit
    def fetch_claimed_tile(
        self,
        walk,
        tma,
        claims,
        claiming: Boolean,
        claim_phase: Int32,
        stage: cutlass.Constexpr[int],
        warp_idx: Int32,
    ):
        """Warp 0: take the tile of the claim in flight, fetch it into `stage`, record its
        coordinates there and claim the next one. A claim fails once every CTA has launched (or
        for another reason): then the CTA has no more tiles and claims no more."""
        tma_atom, tXgX, tXsX, mbar = tma
        sTile, clc_mbar, clc_resp = claims
        t = Int32(-1)
        if claiming:
            cute.arch.mbarrier_wait(clc_mbar, claim_phase)
            claim_phase = claim_phase ^ 1
            ctaid, _, _, claimed = cute.arch.clc_response(clc_resp)
            # The response is read before the next query writes it through the async proxy.
            cute.arch.fence_proxy("async.shared", space="cta")
            claiming = claimed != 0
            if claiming:
                t = ctaid
                self.issue_claim(clc_mbar, clc_resp)
        tm = Int32(-1)
        tn = Int32(0)
        if t >= 0:
            tm, tn = self.walk_coords(t, walk)
            self.issue_tile(tma_atom, tXgX, tXsX, mbar, tm, tn, stage, warp_idx)
        with cute.arch.elect_one():
            sTile[0, stage] = tm
            sTile[1, stage] = tn
        return claiming, claim_phase

    @cute.jit
    def issue_tile(
        self,
        tma_atom: cute.CopyAtom,
        tXgX: cute.Tensor,
        tXsX: cute.Tensor,
        mbar: cute.Pointer,
        tm: Int32,
        tn: Int32,
        stage: cutlass.Constexpr[int],
        warp_idx: Int32,
    ):
        """Warp 0 fetches x tile (tm, tn) into `stage` and declares its bytes on the stage's
        barrier."""
        if warp_idx == 0:
            with cute.arch.elect_one():
                cute.arch.mbarrier_expect_tx(mbar + stage, self.TILE_M * self.TILE_N * 2)
            cute.copy(
                tma_atom, tXgX[(None, (tm, tn))], tXsX[(None, stage)], tma_bar_ptr=mbar + stage
            )

    @cute.jit
    def process_tile(
        self,
        outs,
        consts,
        smem_tensors,
        walk,
        tma,
        claims,
        tm: Int32,
        tn: Int32,
        phase: Int32,
        stage: cutlass.Constexpr[int],
        claiming: Boolean,
        claim_phase: Int32,
        tidx: Int32,
        warp_idx: Int32,
        lane: Int32,
    ):
        """Quantize the tile staged in `stage` after fetching the CTA's tile STAGES - 1 steps
        ahead into the stage before it; return the next tile's coordinates, whether it exists,
        and the claim state."""
        cfg = self.cfg
        mbar = tma[3]
        _, gS_row, _, gS_col = outs
        sX, _, sRowSc, sColSc = smem_tensors
        sTile = claims[0]

        # The previous tile's barrier released the stage before this one, so the tile
        # STAGES - 1 steps ahead is fetched into it at once and lands under the work of the
        # tiles before it.
        if warp_idx == 0:
            claiming, claim_phase = self.fetch_claimed_tile(
                walk, tma, claims, claiming, claim_phase, (stage + self.STAGES - 1) % self.STAGES,
                warp_idx,
            )  # fmt: skip

        if cutlass.const_expr(cfg.RETURN_TRANSPOSE):
            self.colwise_pass(outs, consts, smem_tensors, tm, tn, stage, tidx, warp_idx, lane)
        else:
            self.rowwise_pass(
                outs, consts, sX[None, None, stage], sRowSc[None, None, stage], tm, tn, tidx
            )

        # Every thread arrives after its last shared-memory access of the tile; the barrier
        # completes once the next stage has landed too. The first stage's barrier is a phase
        # ahead of the others, for the tables.
        next_stage = (stage + 1) % self.STAGES
        cute.arch.mbarrier_arrive(mbar + next_stage)
        cute.arch.mbarrier_wait(mbar + next_stage, phase ^ (1 if next_stage == 0 else 0))
        next_tm = sTile[0, next_stage]
        next_tn = sTile[1, next_stage]

        if cutlass.const_expr(cfg.RETURN_ROWWISE):
            self.flush_row_scales(gS_row, sRowSc[None, None, stage], tm, tn, tidx)
        if cutlass.const_expr(cfg.RETURN_TRANSPOSE and cfg.WITH_GEMM_SWIZZLED_SCALES):
            self.flush_col_scales(gS_col, sColSc[None, None, stage], tm, tn, tidx)
        return next_tm, next_tn, next_tm >= 0, claiming, claim_phase

    @staticmethod
    def store_global(values: cute.Tensor, dst: cute.Tensor):
        """Store the words of values to dst, a view of as many output words, as one vector store."""
        atom = cute.make_copy_atom(
            cute.nvgpu.CopyR2GOp(), Uint32, num_bits_per_copy=32 * cute.size(values)
        )
        cute.copy(atom, values, dst)

    # ---- the two directions ----

    @cute.jit
    def quantize_blocks(self, values: cute.Tensor, S_enc_div6: Float32, table: cute.Tensor, rbits):
        """Quantize the two 16-element blocks of values (32 bf16): their four output words and
        their two scale bytes."""
        words = cute.recast_tensor(values, Uint32)
        out = cute.make_rmem_tensor(4, Uint32)
        codes = cute.make_rmem_tensor(2, Uint8)
        for b in cutlass.range_constexpr(2):
            block = [words[8 * b + i] for i in range(8)]
            code = block_scale_code(block, S_enc_div6, True)
            coeff = table[Int32(code)]
            out[2 * b], out[2 * b + 1] = pack_row_block(
                block, pack_f32x2(coeff, coeff), rbits[b], self.cfg.USE_STOCHASTIC_ROUNDING
            )
            codes[b] = Uint8(code)
        return out, codes

    @cute.jit
    def rowwise_pass(
        self,
        outs,
        consts,
        sX_tile: cute.Tensor,
        sRowSc_tile: cute.Tensor,
        tm: Int32,
        tn: Int32,
        tidx,
    ):
        """Quantize the tile's rows from sX_tile, the stage's x tile: a thread takes two blocks
        (32 contiguous elements) of one row, at the place of the rowwise thread layout, and stores
        their output to the rowwise output and their scale bytes to sRowSc_tile, the stage's
        staged row scales."""
        S_enc_div6, _, table, _, _, philox, cX = consts
        gO_row = outs[0]
        thr = self.rowwise_thr_layout()
        tiler, tv_x = cute.make_layout_tv(thr, row_major((1, 2 * BLOCK)))
        _, tv_words = cute.make_layout_tv(thr, row_major((1, 4)))
        _, tv_scales = cute.make_layout_tv(thr, row_major((1, 2)))

        rX = cute.make_rmem_tensor(2 * BLOCK, BFloat16)
        cute.autovec_copy(cute.composition(sX_tile, tv_x)[tidx, None], rX)
        rbits = [None, None]
        if cutlass.const_expr(self.cfg.USE_STOCHASTIC_ROUNDING):
            row, col = cute.composition(cute.local_tile(cX, tiler, (tm, tn)), tv_x)[tidx, 0]
            for b in cutlass.range_constexpr(2):
                fold = make_block_philox_fold(philox, rowwise_sub_lo(Uint32(col // BLOCK + b)))
                rbits[b] = block_philox_draws([Uint32(row)], fold)[0]
        out, codes = self.quantize_blocks(rX, S_enc_div6, table, rbits)
        gO_tile = cute.local_tile(gO_row, (self.TILE_M, self.TILE_N // 8), (tm, tn))
        self.store_global(out, cute.composition(gO_tile, tv_words)[tidx, None])
        cute.autovec_copy(codes, cute.composition(sRowSc_tile, tv_scales)[tidx, None])

    @cute.jit
    def colwise_pass(
        self,
        outs,
        consts,
        smem_tensors,
        tm: Int32,
        tn: Int32,
        stage: cutlass.Constexpr[int],
        tidx: Int32,
        warp_idx: Int32,
        lane: Int32,
    ):
        """RHT and quantize the tile's columns. Warp w computes D = A R for each 16-row group of
        its columns, A the transpose of the group's 16x16 block, into the RHT buffer, then a lane
        pair quantizes one buffer row, at the place of the columnwise thread layout. With both
        directions the rowwise pass runs after the second group's RHT."""
        cfg = self.cfg
        _, _, gO_col, gS_col = outs
        _, S_enc_div6, _, table, rB, philox, cX = consts
        sX, sR, sRowSc, sColSc = smem_tensors
        tiled_mma = self.rht_mma()
        thr_mma = tiled_mma.get_slice(lane)
        ldsm = cute.make_tiled_copy_A(
            cute.make_copy_atom(warp.LdMatrix8x8x16bOp(transpose=True, num_matrices=4), BFloat16),
            tiled_mma,
        ).get_slice(lane)
        stsm = cute.make_tiled_copy_C(
            cute.make_copy_atom(warp.StMatrix8x8x16bOp(transpose=False, num_matrices=4), BFloat16),
            tiled_mma,
        ).get_slice(lane)

        # The A operands of the warp's 16 tile columns, one per 16-row group. Under round to nearest
        # the warp loads two groups ahead of their MMAs, which keeps the later groups' operands
        # out of the registers of the rowwise pass; stochastic rounding runs at its register cap,
        # so it loads each group just before its MMAs.
        GROUPS = self.TILE_M // 16
        GROUPS_PER_LOAD = 1 if cfg.USE_STOCHASTIC_ROUNDING else 2
        # TODO(tdophung): one swizzled address per thread, to which the stage and the group add
        # constants, makes this loop a little faster. Slicing the stage and the group off the
        # swizzled view, as here, recomputes the address of each group per tile. Partitioning
        # the whole stage ring once and indexing the group and the stage last gives the single
        # address back under round to nearest, but on SM 10.7 it slows stochastic rounding,
        # which runs at its register cap.
        sX_tile = sX[None, None, stage]
        tXsA = []
        tCrA = []
        for g in cutlass.range_constexpr(GROUPS):
            sA = transposed(cute.local_tile(sX_tile, (16, 16), (g, warp_idx)))
            tXsA.append(ldsm.partition_S(sA))
            tCrA.append(thr_mma.make_fragment_A(thr_mma.partition_A(sA)))
        for g in cutlass.range_constexpr(GROUPS):
            if cutlass.const_expr(g % GROUPS_PER_LOAD == 0):
                for h in cutlass.range_constexpr(g, g + GROUPS_PER_LOAD):
                    cute.copy(ldsm, tXsA[h], ldsm.retile(tCrA[h]))
            sD = cute.local_tile(sR, (16, 16), (warp_idx, g))
            tCrD = thr_mma.make_fragment_C(thr_mma.partition_C(sD))
            tCrD.fill(0.0)
            cute.gemm(tiled_mma, tCrD, tCrA[g], rB, tCrD)
            rD = cute.make_fragment_like(tCrD, BFloat16)
            rD.store(tCrD.load().to(BFloat16))
            cute.copy(stsm, stsm.retile(rD), stsm.partition_D(sD))
            if cutlass.const_expr(g == 1 and cfg.RETURN_ROWWISE):
                self.rowwise_pass(outs, consts, sX_tile, sRowSc[None, None, stage], tm, tn, tidx)
        cute.arch.sync_warp()

        thr = self.colwise_thr_layout()
        tiler, tv_r = cute.make_layout_tv(thr, row_major((1, 2 * BLOCK)))
        _, tv_words = cute.make_layout_tv(thr, row_major((1, 4)))
        _, tv_scales = cute.make_layout_tv(thr, row_major((1, 2)))
        rR = cute.make_rmem_tensor(2 * BLOCK, BFloat16)
        cute.autovec_copy(cute.composition(sR, tv_r)[tidx, None], rR)
        rbits = [None, None]
        if cutlass.const_expr(cfg.USE_STOCHASTIC_ROUNDING):
            # Columnwise block (row block, column): one fold per group of four columns.
            # An identity tensor's values are X's (row, column), in its transposed view too.
            row, col = cute.composition(cute.local_tile(transposed(cX), tiler, (tn, tm)), tv_r)[
                tidx, 0
            ]
            fold = make_block_philox_fold(philox, columnwise_sub_lo(Uint32(col & ~3)))
            row_block = row // BLOCK
            rbits = block_philox_draws(
                [
                    columnwise_sub_hi(Uint32(row_block), Uint32(col & 3)),
                    columnwise_sub_hi(Uint32(row_block + 1), Uint32(col & 3)),
                ],
                fold,
            )
        out, codes = self.quantize_blocks(rR, S_enc_div6, table, rbits)
        gO_tile = cute.local_tile(gO_col, (self.TILE_N, self.TILE_M // 8), (tn, tm))
        self.store_global(out, cute.composition(gO_tile, tv_words)[tidx, None])
        if cutlass.const_expr(cfg.WITH_GEMM_SWIZZLED_SCALES):
            scales = sColSc[None, None, stage]
        else:
            scales = cute.local_tile(gS_col, (self.TILE_N, self.TILE_M // BLOCK), (tn, tm))
        cute.autovec_copy(codes, cute.composition(scales, tv_scales)[tidx, None])

    # ---- scale flushes ----

    @cute.jit
    def flush_row_scales(self, gS_row: cute.Tensor, staged: cute.Tensor, tm, tn, tidx: Int32):
        """Store the tile's staged rowwise scales to gS_row, the scale tensor's words, from
        threads ROW_FLUSH_TID0 on: a row's words per thread, or with GEMM-swizzled scales one word
        of rows r and r + 32 per thread, which the swizzled layout puts next to each other."""
        WORDS = self.TILE_N // BLOCK // 4
        if cutlass.const_expr(self.cfg.WITH_GEMM_SWIZZLED_SCALES):
            # Thread (r, word) -> rows r and r + 32 of the word.
            tv = cute.make_layout(((32, WORDS), 2), stride=((1, self.TILE_M), 32))
        else:
            _, tv = cute.make_layout_tv(cute.make_layout((self.TILE_M, 1)), row_major((1, WORDS)))
        assert cute.size(tv, mode=[0]) == self.TILE_M
        t = tidx - self.ROW_FLUSH_TID0
        if 0 <= t < self.TILE_M:
            words = cute.make_rmem_tensor(2, Uint32)
            src = cute.composition(cute.recast_tensor(staged, Uint32), tv)[t, None]
            cute.autovec_copy(src, words)
            tile = cute.local_tile(gS_row, (self.TILE_M, WORDS), (tm, tn))
            self.store_global(words, cute.composition(tile, tv)[t, None])

    @cute.jit
    def flush_col_scales(self, gS_col: cute.Tensor, staged: cute.Tensor, tm, tn, tidx: Int32):
        """Store the tile's staged columnwise scales, TILE_N output rows of one word and exactly
        one 128x4 atom of the GEMM-swizzled layout, to gS_col, the scale tensor's words: thread
        COL_FLUSH_TID0 + p stores atom word p, which holds tile column (p % 4) * 32 + p / 4."""
        tv = cute.make_layout(((4, self.TILE_N // 4), 1), stride=((32, 1), 0))
        p = tidx - self.COL_FLUSH_TID0
        if 0 <= p < self.TILE_N:
            tile = cute.local_tile(gS_col, (self.TILE_N, 1), (tn, tm))
            src = cute.composition(cute.recast_tensor(staged, Uint32), tv)[p, None]
            cute.autovec_copy(src, cute.composition(tile, tv)[p, None])


def transposed(tensor: cute.Tensor) -> cute.Tensor:
    """The transpose of a 2D tensor: a view of the same elements."""
    return cute.make_tensor(tensor.iterator, cute.select(tensor.layout, mode=[1, 0]))


def aligned_row_words(tensor: cute.Tensor, align: int) -> cute.Tensor:
    """The 32-bit words of a row-major 2D tensor whose rows start align-byte aligned."""
    words = cute.recast_tensor(tensor, Uint32)
    row_stride = cute.assume(words.layout.stride[0], divby=align // 4)
    return cute.make_tensor(words.iterator, cute.make_layout(words.shape, stride=(row_stride, 1)))


def gemm_swizzled_scale_words(scales: cute.Tensor) -> cute.Tensor:
    """The (rows, columns / 4) words of an e4m3 scale tensor in cuBLAS's GEMM-swizzled layout:
    128x4 atoms stored whole and row-major over the atoms, row r of an atom in word
    (r % 32) * 4 + r / 32. Rows and columns are padded to multiples of 128 and 4."""
    rows, cols = scales.shape
    return cute.make_tensor(
        cute.recast_ptr(scales.iterator, dtype=Uint32),
        cute.make_layout(((32, 4, rows // 128), cols // 4), stride=((4, 1, cols * 32), 128)),
    )


class NVFP4QuantizeRHTEntry:
    """Select the RHT cast fusion kernel from the configuration and the runtime shapes."""

    def __init__(self, cfg: NVFP4QuantizeConfig):
        # pylint: disable-next=import-outside-toplevel
        from .quantize_nvfp4_rht_g2s_bidim import NVFP4QuantizeRHTBidimensionalG2SKernel as RN
        from .quantize_nvfp4_rht_g2s_bidim_sr import NVFP4QuantizeRHTBidimensionalSRG2SKernel as SR

        self.cfg = cfg
        # The general kernel handles every config; the specialized ones, in dispatch priority order,
        # take the calls they are eligible for.
        self.general_kernel = NVFP4QuantizeRHTGeneralG2SKernel(cfg)
        self.specialized_kernels = [
            kernel_cls(cfg, *args)
            for kernel_cls, args in (
                (SR, (SR.WARP_GROUPS_PER_SM,)),
                (SR, (1,)),
                (RN, ()),
            )
            if kernel_cls.supports(cfg)
        ]

    @cute.jit
    def __call__(
        self,
        mX: cute.Tensor,
        mO_row: Optional[cute.Tensor],
        mS_row: Optional[cute.Tensor],
        mO_col: Optional[cute.Tensor],
        mS_col: Optional[cute.Tensor],
        mAmaxRow: Optional[cute.Tensor],
        mAmaxCol: Optional[cute.Tensor],
        mRHT: cute.Tensor,
        mRngState: Optional[cute.Tensor],
        stream: CUstream,
    ):
        """Host entrypoint: the arguments of NVFP4QuantizeRHTGeneralG2SKernel.__call__."""
        args = (mX, mO_row, mS_row, mO_col, mS_col, mAmaxRow, mAmaxCol, mRHT, mRngState, stream)
        dispatched_to_specialized = False
        for kernel in self.specialized_kernels:
            if not dispatched_to_specialized:
                if kernel.eligible_to_dispatch(self.cfg, mX, mO_row, mS_row, mO_col, mS_col):
                    dispatched_to_specialized = True
                    kernel(*args)
        if not dispatched_to_specialized:
            self.general_kernel(*args)


def _compile(cfg: NVFP4QuantizeConfig):
    """cute.compile the RHT cast fusion entry for cfg against fake tensors, which fix the tvm-ffi
    ABI of NVFP4QuantizeRHTGeneralG2SKernel.__call__."""

    def gmem(dtype, shape, align):
        return cute.runtime.make_fake_compact_tensor(
            dtype,
            shape,
            stride_order=tuple(reversed(range(len(shape)))),
            memspace=cutlass.AddressSpace.gmem,
            assumed_align=align,
        )

    K = NVFP4QuantizeRHTGeneralG2SKernel
    rows = cute.sym_int32(divisibility=K.TILE_M)
    cols = cute.sym_int32(divisibility=K.TILE_N)
    # Scale extents are TE's padded ones (NVFP4Quantizer::get_scale_shape): rows rounded up to
    # 128, scale columns to 4. The rowwise scale columns, cols / 16, are a multiple of 8.
    row_scales = (
        cute.sym_int32(divisibility=NVFP4_SCALE_PAD_ROWS),
        cute.sym_int32(divisibility=K.TILE_N // NVFP4_BLOCK_SCALING_SIZE),
    )
    col_scales = (
        cute.sym_int32(divisibility=NVFP4_SCALE_PAD_ROWS),
        cute.sym_int32(divisibility=NVFP4_SCALE_PAD_COLS),
    )
    row = cfg.RETURN_ROWWISE
    col = cfg.RETURN_TRANSPOSE
    return cute.compile(
        NVFP4QuantizeRHTEntry(cfg),
        gmem(BFloat16, (rows, cols), 16),  # mX
        gmem(Float4E2M1FN, (rows, cols), 16) if row else None,  # mO_row
        gmem(Float8E4M3FN, row_scales, 16) if row else None,  # mS_row
        gmem(Float4E2M1FN, (cols, rows), 16) if col else None,  # mO_col
        gmem(Float8E4M3FN, col_scales, 16) if col else None,  # mS_col
        gmem(Float32, (1,), 4) if row else None,  # mAmaxRow
        gmem(Float32, (1,), 4) if col else None,  # mAmaxCol
        gmem(BFloat16, (16, 16), 16),  # mRHT
        gmem(Int64, (2,), 8) if cfg.USE_STOCHASTIC_ROUNDING else None,  # mRngState
        cute.runtime.make_fake_stream(),
        options="--enable-tvm-ffi",
    )


def compile_rht_function_from_cfg(cfg: NVFP4QuantizeConfig):
    """The compiled RHT cast fusion for cfg."""
    if not NVFP4QuantizeRHTGeneralG2SKernel.supports(cfg):
        raise NotImplementedError(f"the NVFP4 RHT cast fusion does not implement {cfg}")
    return _compile(cfg)
