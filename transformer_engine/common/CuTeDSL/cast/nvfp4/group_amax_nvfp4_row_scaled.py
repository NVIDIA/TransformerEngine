# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Per-row and per-column amax of a group for row-scaled NVFP4, in CuTeDSL: the counterpart of
group_row_amax_graph_safe in group_quantize_transpose_nvfp4.cuh.

The members are stacked along the rows of one (rows, cols) BF16 input and share its
column count (VARYING_FIRST_DIM). The per-row amaxes are stacked like the rows; the per-column
amaxes are kept per member, the transposed output's per-row amaxes. The columns can be taken after
a 16x16 Hadamard transform of each 16-row block, as the RHT-quantized transpose sees them. Each
member's row count is a multiple of 128, and the device-side offsets route each 128x128 chunk to
its member, so the kernels are CUDA-graph safe.
"""

import logging
from typing import Optional

import cutlass
from cutlass import cute
from cutlass import BFloat16, Boolean, Float32, Int32, Int64, Uint32
from cuda.bindings.driver import CUstream  # pylint: disable=no-name-in-module
import tvm_ffi

from transformer_engine.common.CuTeDSL.utils import (
    abs_max_x2_bf16,
    device_compute_capability,
    device_smem_per_cta,
    fabs_f32,
    truncate_f32_bf16,
    x2_hi_to_f32_bf16,
    x2_lo_to_f32_bf16,
)
from transformer_engine.common.CuTeDSL.utils_fp4 import make_RHT_matrix
from .quantize_nvfp4_common import NVFP4_BLOCK_SCALING_SIZE, noop_flag_is_set
from .quantize_nvfp4_g2s_general import apply_RHT, zero_b32
from .group_quantize_nvfp4_row_scaled_general import find_tensor_from_offsets
from .group_quantize_nvfp4_row_scaled_common import GROUP_NVFP4_SHAPE_ALIGNMENT

logger = logging.getLogger("transformer_engine.cutedsl.nvfp4")


@cute.jit
def rowwise_amax_tile(
    sX_tile: cute.Tensor,  # (TILE_Y, TILE_X) bf16 SMEM input tile
    row: Int32,
) -> Float32:
    """Amax of one row of an SMEM tile, read as 16-byte vectors rotated by row."""
    VEC = 4  # Uint32 (bf16 pairs) per 16-byte vector
    sRow = cute.recast_tensor(sX_tile, Uint32)[row, None]
    row_vecs = cute.zipped_divide(sRow, (VEC,))
    num_vecs = cute.size(row_vecs, mode=[1])
    first_vec = (row // 4) % num_vecs
    amax_2x = zero_b32()
    for v in cutlass.range_constexpr(num_vecs):
        rVec = cute.make_rmem_tensor(VEC, Uint32)
        cute.autovec_copy(row_vecs[None, (v + first_vec) % num_vecs], rVec)
        for j in cutlass.range_constexpr(VEC):
            amax_2x = abs_max_x2_bf16(amax_2x, Int32(rVec[j]))
    return cute.arch.fmax(
        fabs_f32(x2_lo_to_f32_bf16(amax_2x)), fabs_f32(x2_hi_to_f32_bf16(amax_2x))
    )


@cute.jit
def colwise_amax_tile(
    sX_tile: cute.Tensor,  # (TILE_Y, TILE_X) bf16 SMEM input tile
    col: Int32,
    sRHT: Optional[cute.Tensor] = None,  # (16, 16) f32 SMEM RHT matrix, None for no RHT
) -> Float32:
    """Amax of one column of an SMEM tile, after the RHT (rounded to bf16) if sRHT is given."""
    tCol = sX_tile[None, col]
    amax = Float32(0.0)
    if cutlass.const_expr(sRHT is not None):
        for blk in cutlass.range_constexpr(cute.size(tCol) // NVFP4_BLOCK_SCALING_SIZE):
            x = [
                tCol[blk * NVFP4_BLOCK_SCALING_SIZE + e].to(Float32)
                for e in range(NVFP4_BLOCK_SCALING_SIZE)
            ]
            for y in apply_RHT(x, sRHT):
                amax = cute.arch.fmax(amax, fabs_f32(truncate_f32_bf16(y)))
    else:
        for e in cutlass.range_constexpr(cute.size(tCol)):
            amax = cute.arch.fmax(amax, fabs_f32(tCol[e].to(Float32)))
    return amax


class NVFP4RowScaledGroupAmaxConfig:
    """Instantiation parameters of the grouped amax kernels, fixed once they are compiled."""

    def __init__(self, rowwise: bool, colwise: bool, apply_col_rht: bool):
        if not (rowwise or colwise):
            raise ValueError("at least one of the row and column amaxes must be computed")
        if apply_col_rht and not colwise:
            raise ValueError("the columnwise RHT needs the column amaxes")
        self.ROWWISE = rowwise
        self.COLWISE = colwise
        self.APPLY_COL_RHT = apply_col_rht

    def __str__(self):
        return (
            f"NVFP4RowScaledGroupAmaxConfig(rowwise={self.ROWWISE}, colwise={self.COLWISE}, "
            f"apply_col_rht={self.APPLY_COL_RHT})"
        )

    __repr__ = __str__


class NVFP4RowScaledGroupAmaxKernel:
    """Zero the amax buffers, then atomically max every 128x128 chunk's amaxes into them.

    A CTA walks its chunk as a 2x2 grid of 64x64 TMA-loaded tiles with one tile of prefetch.
    Thread t owns chunk row t and chunk column t: it reads row t % 64 of the tiles in tile row
    t // 64, and column t % 64 of the tiles in tile column t // 64, so each tile is read by half
    the threads for rows and the other half for columns. A row is read in 16-byte vectors whose
    order is staggered by row, so the threads of a warp hit different SMEM banks.
    """

    NUM_TILES_X = 2
    NUM_TILES_Y = 2
    TILE_DIM_X = 64
    TILE_DIM_Y = 64
    CHUNK_DIM_X = NUM_TILES_X * TILE_DIM_X
    CHUNK_DIM_Y = NUM_TILES_Y * TILE_DIM_Y

    NUM_BUFFERS = 2  # one tile of prefetch beyond the current one
    STAGES = NUM_TILES_X * NUM_TILES_Y

    THREADS = 128
    NUM_WARPS = THREADS // 32
    # Padding SMEM to cap occupancy at 12 CTAs/SM (from 13) draws more DRAM bandwidth on GB200.
    CTAS_PER_SM = 12
    ZERO_THREADS = 256

    def __init__(self, cfg: NVFP4RowScaledGroupAmaxConfig):
        self.cfg = cfg

    def smem_bytes(self) -> int:
        """SMEM amax_main allocates: the mbarriers padded to sX's alignment, sX, and sRHT."""
        nbytes = 128 + self.NUM_BUFFERS * self.TILE_DIM_Y * self.TILE_DIM_X * 2
        if self.cfg.APPLY_COL_RHT:
            nbytes += NVFP4_BLOCK_SCALING_SIZE * NVFP4_BLOCK_SCALING_SIZE * 4
        return nbytes

    @cute.jit
    def __call__(
        self,
        mX: cute.Tensor,  # (rows, cols) bf16 stacked input
        mAmaxRow: Optional[cute.Tensor],  # (rows,) f32 per-row amax
        mAmaxCol: Optional[cute.Tensor],  # (num_tensors * cols,) f32 per member and column
        mOffsets: cute.Tensor,  # (num_tensors + 1,) i64 element offset of each member
        num_tensors: Int32,
        mNoop: cute.Pointer,  # f32 cast-noop flag; may be null, checked on device
        rht_sign_mask: Int32,  # random signs of the RHT matrix's rows, one bit each
        stream: CUstream,
    ):
        """AOT-compiled host entrypoint, called by `group_quantize_nvfp4_row_scaled_cutedsl.cuh`
        with these arguments in this exact order via tvm-ffi."""
        M, N = mX.shape
        TILE_SHAPE = (self.TILE_DIM_Y, self.TILE_DIM_X)
        tma_atom, tma_view = cute.nvgpu.cpasync.make_tiled_tma_atom(
            cute.nvgpu.cpasync.CopyBulkTensorTileG2SOp(),
            mX,
            cute.make_ordered_layout(TILE_SHAPE, order=(1, 0)),
            TILE_SHAPE,
            num_multicast=1,
        )

        # The amaxes are max-reduced into with atomics, so they start from zero.
        zero_count = Int32(0)
        if cutlass.const_expr(self.cfg.ROWWISE):
            zero_count = cutlass.max(zero_count, Int32(cute.size(mAmaxRow)))
        if cutlass.const_expr(self.cfg.COLWISE):
            zero_count = cutlass.max(zero_count, Int32(cute.size(mAmaxCol)))
        self.zero_kernel(mAmaxRow, mAmaxCol, mNoop).launch(
            grid=[cute.ceil_div(zero_count, self.ZERO_THREADS), 1, 1],
            block=[self.ZERO_THREADS, 1, 1],
            stream=stream,
        )

        self.amax_kernel(
            mX, mAmaxRow, mAmaxCol, mOffsets, num_tensors, mNoop, rht_sign_mask, tma_atom, tma_view
        ).launch(
            grid=[N // self.CHUNK_DIM_X, M // self.CHUNK_DIM_Y, 1],
            block=[self.THREADS, 1, 1],
            smem=max(device_smem_per_cta(self.CTAS_PER_SM), self.smem_bytes()),
            stream=stream,
        )

    @cute.kernel
    def zero_kernel(
        self,
        mAmaxRow: Optional[cute.Tensor],
        mAmaxCol: Optional[cute.Tensor],
        mNoop: cute.Pointer,
    ):
        """Zero both amax buffers, one element of each per thread."""
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        i = bidx * self.ZERO_THREADS + tidx
        if not noop_flag_is_set(mNoop):
            if cutlass.const_expr(self.cfg.ROWWISE):
                if i < cute.size(mAmaxRow):
                    mAmaxRow[i] = Float32(0.0)
            if cutlass.const_expr(self.cfg.COLWISE):
                if i < cute.size(mAmaxCol):
                    mAmaxCol[i] = Float32(0.0)

    @cute.kernel
    def amax_kernel(
        self,
        mX: cute.Tensor,
        mAmaxRow: Optional[cute.Tensor],
        mAmaxCol: Optional[cute.Tensor],
        mOffsets: cute.Tensor,
        num_tensors: Int32,
        mNoop: cute.Pointer,
        rht_sign_mask: Int32,
        tma_atom: cute.CopyAtom,
        tma_view: cute.Tensor,
    ):
        """Skip the CTA when the noop flag is set or its chunk lies past the members' rows, else
        reduce the chunk."""
        _, bidy, _ = cute.arch.block_idx()
        _, cols = mX.shape
        skip = noop_flag_is_set(mNoop)
        if Int64(bidy) * self.CHUNK_DIM_Y * Int64(cols) >= Int64(mOffsets[num_tensors]):
            # Out of the valid bytes of this group. Bytes beyond mOffsets[num_tensors] are paddings
            skip = Boolean(True)
        if not skip:
            self.amax_main(
                mX, mAmaxRow, mAmaxCol, mOffsets, num_tensors, rht_sign_mask, tma_atom, tma_view
            )

    @cute.jit
    def amax_main(
        self,
        mX: cute.Tensor,
        mAmaxRow: Optional[cute.Tensor],
        mAmaxCol: Optional[cute.Tensor],
        mOffsets: cute.Tensor,
        num_tensors: Int32,
        rht_sign_mask: Int32,
        tma_atom: cute.CopyAtom,
        tma_view: cute.Tensor,
    ):
        """Reduce this CTA's chunk into the amax buffers."""
        # -- Trace time --
        cfg = self.cfg
        TILE_X = self.TILE_DIM_X
        TILE_Y = self.TILE_DIM_Y
        # Thread t owns chunk row t and chunk column t.
        assert self.THREADS == self.CHUNK_DIM_Y == self.CHUNK_DIM_X

        smem = cutlass.memory.SmemAllocator()
        # Full and empty mbarriers of the input pipeline.
        mbar = smem.allocate_array(Int64, 2 * self.NUM_BUFFERS, byte_alignment=8)
        sX = smem.allocate_tensor(
            BFloat16,
            cute.make_layout(
                ((TILE_Y, TILE_X), self.NUM_BUFFERS), stride=((TILE_X, 1), TILE_Y * TILE_X)
            ),
            byte_alignment=128,
        )
        sRHT = None
        if cutlass.const_expr(cfg.APPLY_COL_RHT):
            sRHT = smem.allocate_tensor(
                Float32,
                cute.make_layout(
                    (NVFP4_BLOCK_SCALING_SIZE, NVFP4_BLOCK_SCALING_SIZE),
                    stride=(NVFP4_BLOCK_SCALING_SIZE, 1),
                ),
                byte_alignment=16,
            )

        tXsX, tXgX = cute.nvgpu.cpasync.tma_partition(
            tma_atom, 0, cute.make_layout(1), sX, cute.zipped_divide(tma_view, (TILE_Y, TILE_X))
        )

        # -- Runtime --
        _, cols = mX.shape
        tidx, _, _ = cute.arch.thread_idx()
        bidx, bidy, _ = cute.arch.block_idx()
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())

        # Thread t's chunk row / column t: the tile holding it, and its index in that tile.
        tile_y, row = tidx // TILE_Y, tidx % TILE_Y
        tile_x, col = tidx // TILE_X, tidx % TILE_X

        if warp_idx == 0:
            cute.nvgpu.cpasync.prefetch_descriptor(tma_atom)

        if cutlass.const_expr(cfg.APPLY_COL_RHT):
            make_RHT_matrix(sRHT, rht_sign_mask, tidx, self.THREADS)

        # Input pipeline: warp 0 loads tiles by TMA into the NUM_BUFFERS input buffers, and every
        # warp consumes them. create() initializes the mbarriers and syncs the CTA, which also
        # publishes the RHT matrix.
        pipeline = cutlass.pipeline.PipelineTmaAsync.create(
            barrier_storage=mbar,
            num_stages=self.NUM_BUFFERS,
            producer_group=cutlass.pipeline.CooperativeGroup(cutlass.pipeline.Agent.Thread, 1),
            consumer_group=cutlass.pipeline.CooperativeGroup(
                cutlass.pipeline.Agent.Thread, self.NUM_WARPS
            ),
            tx_count=TILE_Y * TILE_X * 2,  # each load is a TILE_Y x TILE_X x bf16 (2 bytes) tile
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
                    pipeline, producer_state, tma_atom, tXgX, tXsX, bidx, bidy, s
                )

        # Find the chunk's member while the first tiles load.
        if cutlass.const_expr(cfg.COLWISE):
            chunk_row = Int64(bidy) * self.CHUNK_DIM_Y
            tensor_id = find_tensor_from_offsets(mOffsets, num_tensors, chunk_row * Int64(cols))

        row_amax = Float32(0.0)
        col_amax = Float32(0.0)
        for stage in cutlass.range_constexpr(self.STAGES):
            stage_y = stage // self.NUM_TILES_X
            stage_x = stage % self.NUM_TILES_X
            pipeline.consumer_wait(consumer_state)
            sX_tile = sX[(None, None), consumer_state.index]

            if cutlass.const_expr(cfg.ROWWISE):
                if tile_y == stage_y:
                    row_amax = cute.arch.fmax(row_amax, rowwise_amax_tile(sX_tile, row))

            if cutlass.const_expr(cfg.COLWISE):
                if tile_x == stage_x:
                    col_amax = cute.arch.fmax(col_amax, colwise_amax_tile(sX_tile, col, sRHT))

            # This warp is done reading the input buffer.
            pipeline.consumer_release(consumer_state)
            consumer_state.advance()

            # Refill it once every warp has released it.
            if cutlass.const_expr(stage + self.NUM_BUFFERS < self.STAGES):
                if warp_idx == 0:
                    producer_state = self.load_tile(
                        pipeline,
                        producer_state,
                        tma_atom,
                        tXgX,
                        tXsX,
                        bidx,
                        bidy,
                        stage + self.NUM_BUFFERS,
                    )

        # Max-reduce into the buffers through the floats' bits, which order like the floats
        # since amaxes are not negative.
        if cutlass.const_expr(cfg.ROWWISE):
            row_idx = Int64(bidy) * self.CHUNK_DIM_Y + tidx
            cute.arch.atomic_max(
                cute.recast_ptr((mAmaxRow.iterator + row_idx), dtype=Int32), row_amax.bitcast(Int32)
            )
        if cutlass.const_expr(cfg.COLWISE):
            col_idx = Int64(tensor_id) * Int64(cols) + Int64(bidx) * self.CHUNK_DIM_X + tidx
            cute.arch.atomic_max(
                cute.recast_ptr((mAmaxCol.iterator + col_idx), dtype=Int32), col_amax.bitcast(Int32)
            )

    @cute.jit
    def load_tile(
        self,
        pipeline: cutlass.pipeline.PipelineTmaAsync,
        producer_state: cutlass.pipeline.PipelineState,
        tma_atom: cute.CopyAtom,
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
            tma_atom,
            tXgX[(None, tile_coord)],
            tXsX[(None, producer_state.index)],
            tma_bar_ptr=pipeline.producer_get_barrier(producer_state),
        )
        pipeline.producer_commit(producer_state)
        producer_state.advance()
        return producer_state


def compile_cutedsl_function_from_cfg(cfg: NVFP4RowScaledGroupAmaxConfig):
    """Return the compiled CuTeDSL function for the given config. The fake tensors fix the
    compiled ABI, so they must agree with the kernel's `__call__` and the C++ bridge."""

    def _gmem(dtype, shape, align, stride_order=None):
        """Fake GMEM tensor; `align` is its base alignment in bytes. A 2-D tensor passes
        stride_order=(1, 0) to be row-major (the default order is column-major)."""
        return cute.runtime.make_fake_compact_tensor(
            dtype,
            shape,
            stride_order=stride_order,
            memspace=cute.AddressSpace.gmem,
            assumed_align=align,
        )

    sym_M = cute.sym_int32(divisibility=GROUP_NVFP4_SHAPE_ALIGNMENT)
    sym_N = cute.sym_int32(divisibility=GROUP_NVFP4_SHAPE_ALIGNMENT)
    return cute.compile(
        NVFP4RowScaledGroupAmaxKernel(cfg),
        _gmem(BFloat16, (sym_M, sym_N), align=16, stride_order=(1, 0)),  # mX
        _gmem(Float32, (sym_M,), align=4) if cfg.ROWWISE else None,  # mAmaxRow
        _gmem(Float32, (cute.sym_int32(),), align=4) if cfg.COLWISE else None,  # mAmaxCol
        _gmem(Int64, (cute.sym_int32(),), align=8),  # mOffsets
        Int32(1),  # num_tensors, supplied at runtime
        cute.runtime.nullptr(Float32, mem_space=cute.AddressSpace.gmem, assumed_align=4),  # mNoop
        Int32(0),  # rht_sign_mask, supplied at runtime
        cute.runtime.make_fake_stream(),  # stream
        options="--enable-tvm-ffi",
    )


def get_nvfp4_row_scaled_group_amax_graph_safe_function(
    fn_name: str, rowwise: bool, colwise: bool, apply_col_rht: bool
) -> bool:
    """Compile the grouped amax kernels for this config and register them in the TVM-FFI global
    registry under EXACTLY `fn_name` (the key the C++ dispatcher built). Returns True if they are
    registered under `fn_name`, False if the config is unsupported or compilation failed, in which
    case the caller caches the negative result and falls back to the CUDA C++ kernels.
    """
    if tvm_ffi.get_global_func(fn_name, allow_missing=True) is not None:
        return True

    major, minor = device_compute_capability()
    if major < 10:
        logger.warning(
            "CuTeDSL NVFP4 backend requires compute capability >= 10.0 (Blackwell), "
            "but detected %d.%d; falling back to the CUDA C++ kernel.",
            major,
            minor,
        )
        return False

    try:
        cfg = NVFP4RowScaledGroupAmaxConfig(rowwise, colwise, apply_col_rht)
    except ValueError as e:
        logger.warning(
            "CuTeDSL row-scaled grouped NVFP4 amax does not support this config, "
            "falling back to the CUDA C++ kernel: %s",
            e,
        )
        return False

    logger.debug("Compiling CuTeDSL row-scaled grouped NVFP4 amax kernels for %s", cfg)
    try:
        compiled = compile_cutedsl_function_from_cfg(cfg)
    except Exception as e:  # pylint: disable=broad-exception-caught
        logger.warning(
            "CuTeDSL row-scaled grouped NVFP4 amax compilation failed, falling back to the CUDA "
            "C++ kernel: %s",
            e,
        )
        return False
    # Register the native function rather than the Python wrapper cute.compile returns: the C++
    # side already passes the arguments positionally, so the wrapper is pure launch overhead.
    native = getattr(compiled, "__tvm_ffi_object__", lambda: None)()
    tvm_ffi.register_global_func(fn_name, native if native is not None else compiled, override=True)
    return True
