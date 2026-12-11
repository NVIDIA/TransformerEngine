# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Global amax of a BF16 input, which nvte_compute_amax computes with these kernels for an NVFP4
output when the CuTeDSL backend is enabled."""

from typing import Optional

import cutlass
from cutlass import cute
from cutlass import BFloat16, Float32, Int32, Int64, Uint32
from cuda.bindings.driver import CUstream  # pylint: disable=no-name-in-module

from transformer_engine.common.CuTeDSL.utils import (
    abs_max_tree_bf16x2,
    abs_max_x2_bf16,
    create_l2_policy,
    max_num_bits_per_copy_ld_global,
    swap_halves_b32,
)
from transformer_engine.common.CuTeDSL.utils_nvfp4 import zero_b32
from .quantize_nvfp4_common import (
    CUTEDSL_DEBUG_LOGGING,
    NVFP4_SHAPE_ALIGNMENT,
    noop_flag_is_set,
)


@cute.jit
def atomic_max_float_bits(mAmax: cute.Tensor, amax_bits: Int32):
    """Atomic max of a non-negative float, given by its bits, into the float mAmax[0]. Such
    floats order as their bits do."""
    cute.arch.atomic_max(cute.recast_ptr(mAmax.iterator, dtype=Int32), amax_bits)


class NVFP4GlobalAmaxKernel:
    """Global amax of a BF16 input into the rowwise amax and, if present, the columnwise amax:
    bit for bit the amax_kernel of TE's current scaling.

    One thread zeroes the amaxes. Then each CTA reduces one _CTA_ELEMS tile of the flattened
    input, every thread loading _BYTES_PER_THREAD, and takes the maximum into the amaxes with an
    integer atomic max on the float bits. The magnitudes stay packed bf16 until then, so no float
    instruction can flush a subnormal, and a NaN loses to the zero the CTA's fold starts from, as
    in TE's kernel.
    """

    _THREADS = 256
    _BYTES_PER_THREAD = 256
    _CTA_ELEMS = _THREADS * _BYTES_PER_THREAD * 8 // BFloat16.width

    def __init__(self, columnwise_amax: bool):
        self.COLUMNWISE_AMAX = columnwise_amax

    @cute.jit
    def __call__(
        self,
        mX: cute.Tensor,
        mAmaxRow: cute.Tensor,
        mAmaxCol: Optional[cute.Tensor],
        mNoop: cute.Pointer,
        stream: CUstream,
    ):
        if cutlass.const_expr(CUTEDSL_DEBUG_LOGGING):
            cute.printf(
                "[CuTeDSL] NVFP4GlobalAmaxKernel.__call__() with "
                f"columnwise_amax={self.COLUMNWISE_AMAX}\n"
            )
        M, N = mX.shape
        num_elems = Int64(M) * N
        num_ctas = Int32(cute.ceil_div(num_elems, self._CTA_ELEMS))
        self.zero_kernel(mAmaxRow, mAmaxCol, mNoop).launch(
            grid=[1, 1, 1], block=[1, 1, 1], stream=stream
        )
        # An empty input only gets the zero, as in TE's launch_amax_kernel.
        if num_ctas > 0:
            # The amax kernel reads the input as one flat vector.
            flat = cute.make_layout(num_elems)
            # Rows and columns are multiples of 32, so the base alone decides the 32-byte
            # alignment.
            if mX.iterator.toint() % 32 == 0:
                mX_flat = cute.make_tensor(mX.iterator.align(32), flat)
                self.amax_kernel(mX_flat, mAmaxRow, mAmaxCol, mNoop, 32).launch(
                    grid=[num_ctas, 1, 1], block=[self._THREADS, 1, 1], stream=stream
                )
            else:
                mX_flat = cute.make_tensor(mX.iterator, flat)
                self.amax_kernel(mX_flat, mAmaxRow, mAmaxCol, mNoop, 16).launch(
                    grid=[num_ctas, 1, 1], block=[self._THREADS, 1, 1], stream=stream
                )

    @cute.kernel
    def zero_kernel(
        self,
        mAmaxRow: cute.Tensor,
        mAmaxCol: Optional[cute.Tensor],
        mNoop: cute.Pointer,
    ):
        """Device entry zeroing the amaxes that amax_kernel takes its maximum into."""
        skip = noop_flag_is_set(mNoop)
        if not skip:
            mAmaxRow[0] = Float32(0.0)
            if cutlass.const_expr(self.COLUMNWISE_AMAX):
                mAmaxCol[0] = Float32(0.0)

    @cute.kernel
    def amax_kernel(
        self,
        mX: cute.Tensor,
        mAmaxRow: cute.Tensor,
        mAmaxCol: Optional[cute.Tensor],
        mNoop: cute.Pointer,
        VEC_BYTES: cutlass.Constexpr[int],
    ):
        """Device entry reducing one CTA tile of mX, the input flattened to (M * N,). Each thread
        loads one VEC_BYTES vector of each of the CTA's NUM_TILES tiles."""
        THREADS = self._THREADS
        CTA_ELEMS = self._CTA_ELEMS
        VEC_ELEMS = VEC_BYTES * 8 // BFloat16.width
        TILE_ELEMS = THREADS * VEC_ELEMS
        NUM_TILES = CTA_ELEMS // TILE_ELEMS
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        num_ctas, _, _ = cute.arch.grid_dim()

        smem = cutlass.memory.SmemAllocator()
        warp_amax = smem.allocate_tensor(Int32, cute.make_layout(THREADS // 32), byte_alignment=16)

        # Under the noop flag nothing reads the input, as in TE's kernel. The flag is CTA-uniform.
        skip = noop_flag_is_set(mNoop)
        if not skip:
            # The CTA tiles run from the back of the input to the front, so the front, which the
            # quantize kernel reads first, is the most recently read when the input exceeds L2.
            # The tile index is 64-bit because the input may exceed 2**31 elements.
            cta_idx = Int64(num_ctas - 1 - bidx)
            gX_cta = cute.local_tile(mX, (CTA_ELEMS,), (cta_idx,))
            gX_tiles = cute.local_tile(gX_cta, (TILE_ELEMS,), (None,))
            # Only the last CTA tile can overhang the input. Rows and columns are multiples of 32,
            # so each vector is either all in or all out.
            residue = Int32(cute.min(cute.size(mX) - cta_idx * CTA_ELEMS, Int64(CTA_ELEMS)))
            cX_cta = cute.make_identity_tensor(CTA_ELEMS)
            cX_tiles = cute.local_tile(cX_cta, (TILE_ELEMS,), (None,))

            # Thread t loads the t-th vector of each tile, so each load is coalesced.
            _, tv_layout = cute.make_layout_tv(
                thr_layout=cute.make_layout(THREADS), val_layout=cute.make_layout(VEC_ELEMS)
            )
            load_atom = cute.make_copy_atom(
                cute.nvgpu.CopyG2ROp(),
                BFloat16,
                num_bits_per_copy=min(VEC_BYTES * 8, max_num_bits_per_copy_ld_global()),
            )
            # The quantize kernel reads the input next, so keep it in L2.
            input_policy = create_l2_policy(True)
            rX = cute.make_rmem_tensor((VEC_ELEMS, NUM_TILES), BFloat16)
            # Every CTA tile but the last is full, so its loads need no predicate.
            if residue == CTA_ELEMS:
                for tile_idx in cutlass.range_constexpr(NUM_TILES):
                    gX_thread = cute.composition(gX_tiles[None, tile_idx], tv_layout)[tidx, None]
                    cute.copy(load_atom, gX_thread, rX[None, tile_idx], cache_policy=input_policy)
            else:
                # A vector past the end of the input stays zero, which leaves the maximum as it is.
                rX.fill(0)
                for tile_idx in cutlass.range_constexpr(NUM_TILES):
                    gX_thread = cute.composition(gX_tiles[None, tile_idx], tv_layout)[tidx, None]
                    cX_thread = cute.composition(cX_tiles[None, tile_idx], tv_layout)[tidx, None]
                    if cute.elem_less(cX_thread[0], residue):
                        cute.copy(
                            load_atom, gX_thread, rX[None, tile_idx], cache_policy=input_policy
                        )

            # Packed abs-max over the thread's values, then its warp; both halves stay maxima.
            rX_i32 = cute.recast_tensor(rX, Int32)
            amax = Int32(abs_max_tree_bf16x2([rX_i32[i] for i in range(cute.size(rX_i32))]))
            amax = cute.arch.warp_reduction(amax, abs_max_x2_bf16)
            if tidx % 32 == 0:
                warp_amax[tidx // 32] = amax
        cute.arch.sync_threads()

        if tidx == 0:
            if not skip:
                cta_amax = zero_b32()
                for w in cutlass.range_constexpr(THREADS // 32):
                    cta_amax = abs_max_x2_bf16(cta_amax, warp_amax[w])
                # Fold the halves and keep the magnitude, which is the float's bits.
                cta_amax = abs_max_x2_bf16(cta_amax, Int32(swap_halves_b32(Uint32(cta_amax))))
                cta_amax = cta_amax & Int32(0x7FFF0000)
                atomic_max_float_bits(mAmaxRow, cta_amax)
                if cutlass.const_expr(self.COLUMNWISE_AMAX):
                    atomic_max_float_bits(mAmaxCol, cta_amax)


def compile_global_amax_function(columnwise_amax: bool):
    """Return the compiled CuTeDSL function computing the global amax. Its ABI, fixed by the fake
    tensors below, is (mX, mAmaxRow, mAmaxCol, mNoop, stream), as the C++ call site in
    `compute_amax_nvfp4_cutedsl.cuh` passes them; mAmaxCol is present iff columnwise_amax.
    """

    def _gmem(dtype, shape, stride_order, align):
        """Fake row-major GMEM tensor; `align` is the assumed base alignment in bytes."""
        return cute.runtime.make_fake_compact_tensor(
            dtype,
            shape,
            stride_order=stride_order,
            memspace=cute.AddressSpace.gmem,
            assumed_align=align,
        )

    sym_M = cute.sym_int32(divisibility=NVFP4_SHAPE_ALIGNMENT)
    sym_N = cute.sym_int32(divisibility=NVFP4_SHAPE_ALIGNMENT)
    in_fake = _gmem(BFloat16, (sym_M, sym_N), stride_order=(1, 0), align=16)
    amax_row_fake = _gmem(Float32, (1,), stride_order=(0,), align=4)
    amax_col_fake = _gmem(Float32, (1,), stride_order=(0,), align=4) if columnwise_amax else None
    noop_fake = cute.runtime.nullptr(Float32, mem_space=cute.AddressSpace.gmem, assumed_align=4)

    return cute.compile(
        NVFP4GlobalAmaxKernel(columnwise_amax),
        in_fake,  # mX
        amax_row_fake,  # mAmaxRow
        amax_col_fake,  # mAmaxCol
        noop_fake,  # mNoop
        cute.runtime.make_fake_stream(),  # stream
        options="--enable-tvm-ffi",
    )
