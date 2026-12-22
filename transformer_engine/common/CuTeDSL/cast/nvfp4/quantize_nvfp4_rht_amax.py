# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""The amaxes of NVFP4 quantization with the 16-point random Hadamard transform (RHT): the amax
of X and the amax of RHT(X^T), bit for bit as nvte_hadamard_transform_amax computes them with the
CUDA kernels ZeroAmaxKernel and HadamardAmaxTmaKernel (hadamard_transform/hadamard_transform.cu).

A persistent grid walks 64x128 tiles of X staged in shared memory by TMA. The RHT of each 16x16
block is one warp mma.sync from a zero accumulator per 8 output columns, rounded to BF16, like the
CUDA kernel's wmma. Both maxima drop NaN, as the CUDA kernel's max.xorsign.abs does.

No separate launch zeroes the amaxes: each CTA takes its maxima into a zeroed workspace, and the
last CTA to finish moves them to the amaxes and zeroes the workspace again.
"""

from typing import Optional

import cutlass
from cutlass import cute, pipeline
from cutlass import BFloat16, Float32, Int32, Int64, Uint16, Uint32
from cutlass.cute.nvgpu import cpasync, warp
from cutlass.cute.nvgpu.tcgen05 import SmemLayoutAtomKind, make_smem_layout_atom
from cuda.bindings.driver import CUstream  # pylint: disable=no-name-in-module

from transformer_engine.common.CuTeDSL.utils import (
    abs_max_tree_bf16x2,
    device_sm_count,
    swap_halves_b32,
)
from .quantize_nvfp4_common import CUTEDSL_DEBUG_LOGGING, NVFP4QuantizeConfig


class NVFP4RHTAmaxKernel:
    """Amax of X and amax of RHT(X^T) for a BF16 X whose rows and columns are multiples of 16.

    Tile parts past the end of X are zero-filled by TMA, which leaves both maxima unchanged.
    """

    TILE_M = 64  # rows per tile: four 16-row RHT blocks
    TILE_N = 128  # columns per tile
    THREADS = 256
    WARPS = THREADS // 32  # warp w reads tile columns [16w, 16w + 16)
    # Resident CTAs per SM the kernel is built for: the launch bounds cap the registers so that
    # this many fit, the ring fits in this many CTAs' share of shared memory, and the persistent
    # grid holds exactly this many.
    CTAS_PER_SM = 2
    # Stages of the x ring, the tiles in flight per CTA: the kernel computes little on each tile,
    # so the stages are what keeps bytes in flight. With this many the read stream keeps up, and
    # more stream X more slowly on SM 10.3 and 10.7.
    STAGES = 4
    # Workspace words: the count of CTAs that have finished, then the amax bits of X and of
    # RHT(X^T), then one unused word. The caller zeroes them once; every launch leaves them zeroed.
    WORKSPACE_WORDS = 4

    @staticmethod
    def supports(cfg: NVFP4QuantizeConfig) -> bool:
        """Compile-time check: whether this kernel handles cfg."""
        return cfg.RHT_AMAX and (cfg.RETURN_ROWWISE or cfg.RETURN_TRANSPOSE)

    def __init__(self, cfg: NVFP4QuantizeConfig):
        self.ROWWISE = cfg.RETURN_ROWWISE
        self.COLUMNWISE = cfg.RETURN_TRANSPOSE

    def smem_layouts(self):
        """One x stage and all stages as TMA writes them: 128-byte swizzled 64x64 boxes."""
        atom = make_smem_layout_atom(SmemLayoutAtomKind.K_SW128, BFloat16)
        stage = cute.tile_to_shape(atom, (self.TILE_M, self.TILE_N), order=(0, 1))
        stages = cute.tile_to_shape(atom, (self.TILE_M, self.TILE_N, self.STAGES), order=(0, 1, 2))
        return stage, stages

    @cute.jit
    def __call__(
        self,
        mX: cute.Tensor,  # (M, N) bf16 input
        mAmaxRow: Optional[cute.Tensor],  # (1,) f32 amax of X
        mAmaxCol: Optional[cute.Tensor],  # (1,) f32 amax of RHT(X^T)
        mWorkspace: cute.Tensor,  # (WORKSPACE_WORDS,) i32, zeroed
        random_sign_mask_t: Int32,  # bit k flips the sign of row k of the RHT matrix
        stream: CUstream,
    ):
        """Host entrypoint. hadamard_transform_amax_cutedsl.cuh passes these arguments in this
        order via tvm-ffi; the config fixes which of the amaxes are present."""
        if cutlass.const_expr(CUTEDSL_DEBUG_LOGGING):
            cute.printf(
                "[CuTeDSL] NVFP4RHTAmaxKernel.__call__() with "
                f"rowwise={self.ROWWISE}, columnwise={self.COLUMNWISE}\n"
            )
        M, N = mX.shape
        stage_layout, stages_layout = self.smem_layouts()
        tma_atom, tma_view = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(), mX, stage_layout, (self.TILE_M, self.TILE_N)
        )
        num_tiles = cute.ceil_div(M, self.TILE_M) * cute.ceil_div(N, self.TILE_N)
        grid = cutlass.min(num_tiles, self.CTAS_PER_SM * device_sm_count())
        self.kernel(
            mX,
            mAmaxRow,
            mAmaxCol,
            mWorkspace,
            random_sign_mask_t,
            tma_atom,
            tma_view,
            stages_layout,
        ).launch(
            grid=[grid, 1, 1],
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
        mAmaxRow: Optional[cute.Tensor],
        mAmaxCol: Optional[cute.Tensor],
        mWorkspace: cute.Tensor,
        random_sign_mask_t: Int32,
        tma_atom: cute.CopyAtom,
        tma_view: cute.Tensor,
        stages_layout: cute.ComposedLayout,
    ):
        """Device entry of the RHT amax kernel."""
        M, N = mX.shape
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        grid, _, _ = cute.arch.grid_dim()
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane = cute.arch.lane_idx()

        smem = cutlass.memory.SmemAllocator()
        sX = smem.allocate_tensor(
            BFloat16, stages_layout.outer, byte_alignment=1024, swizzle=stages_layout.inner
        )
        if warp_idx == 0:
            cpasync.prefetch_descriptor(tma_atom)
        # A stage is full once its tile has landed and empty once every warp has read it.
        load = pipeline.PipelineTmaAsync.create(
            barrier_storage=smem.allocate_array(Int64, 2 * self.STAGES, byte_alignment=8),
            num_stages=self.STAGES,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, self.WARPS),
            tx_count=self.TILE_M * self.TILE_N * 2,
        )
        fetched = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.STAGES)
        landed = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.STAGES)
        sMax = smem.allocate_tensor(Int32, cute.make_layout(2 * self.WARPS), byte_alignment=16)

        # This CTA takes walk positions bidx, bidx + grid, ...; the grid is at most num_tiles.
        num_tn = cute.ceil_div(N, self.TILE_N)
        num_tiles = cute.ceil_div(M, self.TILE_M) * num_tn
        count = (num_tiles - 1 - bidx) // grid + 1

        gX = cute.zipped_divide(tma_view, (self.TILE_M, self.TILE_N))
        tXsX, tXgX = cpasync.tma_partition(
            tma_atom, 0, cute.make_layout(1), cute.group_modes(sX, 0, 2), gX
        )
        tma = (tma_atom, tXgX, tXsX, load)
        walk = (bidx, grid, num_tiles, num_tn)

        if warp_idx == 0:
            for s in cutlass.range_constexpr(self.STAGES):
                if s < count:
                    self.fetch_tile(tma, walk, Int32(s), fetched)
                    fetched.advance()

        # The RHT matrix as the MMA's B operand of D = A R, (N, K) = R^T, with
        # R[k][n] = 0.25 (-1)^(popc(k & n) + bit k of the sign mask), as the CUDA kernel's
        # get_hadamard_matrix_fragment.
        rB = None
        if cutlass.const_expr(self.COLUMNWISE):
            tiled_mma = rht_mma()
            cB = tiled_mma.get_slice(lane).partition_B(cute.make_identity_tensor((16, 16)))
            rB = tiled_mma.make_fragment_B(tiled_mma.partition_shape_B((16, 16)))
            for v in cutlass.range_constexpr(cute.size(rB)):
                n, k = cB[v]
                parity = k & n
                parity = parity ^ (parity >> 2)
                parity = (parity ^ (parity >> 1) ^ (random_sign_mask_t >> k)) & 1
                sign = Uint16(Uint32(parity) << Uint32(15))
                rB[v] = (sign | Uint16(0x3E80)).bitcast(BFloat16)

        # Packed bf16x2 maxima, which start at zero and so never become NaN.
        acc_row = Uint32(0)
        acc_col = Uint32(0)
        for i in cutlass.range(count, unroll=1):
            load.consumer_wait(landed)
            acc_row, acc_col = self.reduce_tile(
                sX[None, None, landed.index], rB, acc_row, acc_col, warp_idx, lane
            )
            # Lane 0 releases the stage for the warp once every lane has read it.
            cute.arch.sync_warp()
            load.consumer_release(landed)
            landed.advance()
            if warp_idx == 0:
                if i + self.STAGES < count:
                    self.fetch_tile(tma, walk, i + self.STAGES, fetched)
                    fetched.advance()

        self.store_amaxes(
            mAmaxRow, mAmaxCol, mWorkspace, sMax, acc_row, acc_col, tidx, warp_idx, lane, grid
        )

    @cute.jit
    def fetch_tile(self, tma, walk, j: Int32, fetched: pipeline.PipelineState):
        """Warp 0 fetches this CTA's j-th tile into the stage of `fetched` once every warp has
        read the stage's previous tile.

        Walk position t is tile num_tiles - 1 - t in row-major order, so the walk ends on the
        first rows, which the cast that follows reads first."""
        tma_atom, tXgX, tXsX, load = tma
        bidx, grid, num_tiles, num_tn = walk
        tile = num_tiles - 1 - (bidx + j * grid)
        tm = tile // num_tn
        tn = tile - tm * num_tn
        load.producer_acquire(fetched)
        cute.copy(
            tma_atom,
            tXgX[(None, (tm, tn))],
            tXsX[(None, fetched.index)],
            tma_bar_ptr=load.producer_get_barrier(fetched),
        )

    @cute.jit
    def reduce_tile(
        self,
        sX_tile: cute.Tensor,
        rB: Optional[cute.Tensor],
        acc_row: Uint32,
        acc_col: Uint32,
        warp_idx: Int32,
        lane: Int32,
    ):
        """Take the warp's four 16x16 blocks of the staged tile, its columns [16w, 16w + 16),
        into the packed maxima. ldmatrix.trans hands each block over as the MMA A operand of its
        transpose, which holds every element of the block and so also gives the amax of X."""
        tiled_mma = rht_mma()
        thr_mma = tiled_mma.get_slice(lane)
        ldsm = cute.make_tiled_copy_A(
            cute.make_copy_atom(warp.LdMatrix8x8x16bOp(transpose=True, num_matrices=4), BFloat16),
            tiled_mma,
        ).get_slice(lane)
        for g in cutlass.range_constexpr(self.TILE_M // 16):
            sA = cute.local_tile(sX_tile, (16, 16), (g, warp_idx))
            sA = cute.make_tensor(sA.iterator, cute.select(sA.layout, mode=[1, 0]))
            tCrA = thr_mma.make_fragment_A(thr_mma.partition_A(sA))
            cute.copy(ldsm, ldsm.partition_S(sA), ldsm.retile(tCrA))
            if cutlass.const_expr(self.ROWWISE):
                words = cute.recast_tensor(tCrA, Uint32)
                block = abs_max_tree_bf16x2([words[v] for v in range(cute.size(words))])
                acc_row = abs_max_tree_bf16x2([block, acc_row])
            if cutlass.const_expr(self.COLUMNWISE):
                tCrD = tiled_mma.make_fragment_C(tiled_mma.partition_shape_C((16, 16)))
                tCrD.fill(0.0)
                cute.gemm(tiled_mma, tCrD, tCrA, rB, tCrD)
                rD = cute.make_fragment_like(tCrD, BFloat16)
                rD.store(tCrD.load().to(BFloat16))
                words = cute.recast_tensor(rD, Uint32)
                block = abs_max_tree_bf16x2([words[v] for v in range(cute.size(words))])
                acc_col = abs_max_tree_bf16x2([block, acc_col])
        return acc_row, acc_col

    @cute.jit
    def store_amaxes(
        self,
        mAmaxRow: Optional[cute.Tensor],
        mAmaxCol: Optional[cute.Tensor],
        mWorkspace: cute.Tensor,
        sMax: cute.Tensor,
        acc_row: Uint32,
        acc_col: Uint32,
        tidx: Int32,
        warp_idx: Int32,
        lane: Int32,
        grid: Int32,
    ):
        """Reduce the threads' maxima to the CTA's, take them into the workspace, and let the
        last CTA to finish store the amaxes and zero the workspace.

        The maxima are non-negative floats, which order as their bits do. The count of finished
        CTAs is an acquire-release atomic, so the last CTA sees every other CTA's maxima."""
        present = [d for d, on in enumerate((self.ROWWISE, self.COLUMNWISE)) if on]
        for d in present:
            acc = (acc_row, acc_col)[d]
            # Fold the two halves and keep the magnitude, which is the float's bits.
            folded = abs_max_tree_bf16x2([acc, swap_halves_b32(acc)]) & Uint32(0x7FFF0000)
            warp_max = cute.arch.warp_redux_sync(Int32(folded), "max")
            if lane == 0:
                sMax[d * self.WARPS + warp_idx] = warp_max
        cute.arch.sync_threads()
        if tidx == 0:
            ws = mWorkspace.iterator
            for d in present:
                cta_max = sMax[d * self.WARPS]
                for w in cutlass.range_constexpr(1, self.WARPS):
                    cta_max = cutlass.max(cta_max, sMax[d * self.WARPS + w])
                cute.arch.red(
                    ws + 1 + d, cta_max, op="max", dtype=Int32, sem="relaxed", scope="gpu"
                )
            finished = cute.arch.atomic_add(ws, Int32(1), sem="acq_rel", scope="gpu")
            if finished == grid - 1:
                if cutlass.const_expr(self.ROWWISE):
                    mAmaxRow[0] = cute.arch.atomic_exch(
                        ws + 1, Int32(0), sem="relaxed", scope="gpu"
                    ).bitcast(Float32)
                if cutlass.const_expr(self.COLUMNWISE):
                    mAmaxCol[0] = cute.arch.atomic_exch(
                        ws + 2, Int32(0), sem="relaxed", scope="gpu"
                    ).bitcast(Float32)
                mWorkspace[0] = Int32(0)


def rht_mma() -> cute.TiledMma:
    """The warp MMA of the RHT, D = A R per 16x16 block: m16n8k16 with BF16 inputs and FP32
    accumulation, twice along N."""
    return cute.make_tiled_mma(
        warp.MmaF16BF16Op(BFloat16, Float32, (16, 8, 16)), permutation_mnk=(16, 16, 16)
    )


def compile_rht_amax_function_from_cfg(cfg: NVFP4QuantizeConfig):
    """The compiled RHT amax kernel for cfg. The fake tensors below fix the tvm-ffi ABI of
    NVFP4RHTAmaxKernel.__call__."""
    if not NVFP4RHTAmaxKernel.supports(cfg):
        raise NotImplementedError(f"the NVFP4 RHT amax kernel does not implement {cfg}")

    def gmem(dtype, shape, align):
        return cute.runtime.make_fake_compact_tensor(
            dtype,
            shape,
            stride_order=tuple(reversed(range(len(shape)))),
            memspace=cutlass.AddressSpace.gmem,
            assumed_align=align,
        )

    # nvte_hadamard_transform_amax takes rows and columns that are multiples of 16.
    rows = cute.sym_int32(divisibility=16)
    cols = cute.sym_int32(divisibility=16)
    return cute.compile(
        NVFP4RHTAmaxKernel(cfg),
        gmem(BFloat16, (rows, cols), 16),  # mX
        gmem(Float32, (1,), 4) if cfg.RETURN_ROWWISE else None,  # mAmaxRow
        gmem(Float32, (1,), 4) if cfg.RETURN_TRANSPOSE else None,  # mAmaxCol
        gmem(Int32, (NVFP4RHTAmaxKernel.WORKSPACE_WORDS,), 16),  # mWorkspace
        Int32(0),  # random_sign_mask_t
        cute.runtime.make_fake_stream(),
        options="--enable-tvm-ffi",
    )
