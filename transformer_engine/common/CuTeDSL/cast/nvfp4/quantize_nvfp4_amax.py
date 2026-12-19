# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Global amax of an FP32, FP16 or BF16 input, which nvte_compute_amax computes with these kernels
for an NVFP4 output."""

from typing import Optional

import cutlass
from cutlass import cute
from cutlass import BFloat16, Float16, Float32, Int32, Int64, Uint32
from cuda.bindings.driver import CUstream  # pylint: disable=no-name-in-module

from transformer_engine.common.CuTeDSL.utils import (
    abs_max_tree,
    abs_max_x2_bf16,
    abs_max_x2_f16,
    bf16_pair_magnitude,
    create_l2_policy,
    max_num_bits_per_copy_ld_global,
    swap_halves_b32,
    x2_lo_to_f32_f16,
)
from transformer_engine.common.CuTeDSL.utils_nvfp4 import thread_tile, zero_b32
from .quantize_nvfp4_common import CUTEDSL_DEBUG_LOGGING, noop_flag_is_set


def abs_max_b32(dtype):
    """The abs-max op on two Int32 words of dtype values, element by element: bf16 or f16 pairs, or
    one float. Like the CUDA kernel's maxima it ignores a NaN and keeps subnormals. The signs it
    leaves are unreliable, since max.xorsign.abs leaves the XOR of the operands' signs."""
    if dtype is Float32:

        @cute.jit
        def abs_max_f32(a: Int32, b: Int32) -> Int32:
            return cute.arch.fmax(a.bitcast(Float32), b.bitcast(Float32), abs=True).bitcast(Int32)

        return abs_max_f32
    return abs_max_x2_f16 if dtype is Float16 else abs_max_x2_bf16


@cute.jit
def magnitude_bits(word: Int32, dtype: cutlass.Constexpr) -> Int32:
    """The float bits of the largest magnitude in word, an abs_max_b32 result of dtype values."""
    if cutlass.const_expr(dtype is Float32):
        return word & Int32(0x7FFFFFFF)
    if cutlass.const_expr(dtype is BFloat16):
        # A BF16 magnitude in the upper half is the float's bits.
        return Int32(bf16_pair_magnitude(word) << Uint32(16))
    # The larger FP16 magnitude, widened to FP32, which is exact.
    pair = abs_max_x2_f16(word, Int32(swap_halves_b32(Uint32(word))))
    return x2_lo_to_f32_f16(pair & Int32(0x7FFF)).bitcast(Int32)


class NVFP4GlobalAmaxKernel:
    """Global amax of an FP32, FP16 or BF16 input into the rowwise amax and, if present, the
    columnwise amax: bit for bit the amax_kernel of TE's current scaling.

    One launch: each CTA reduces one CTA_ELEMS tile of the input, every thread loading
    _BYTES_PER_THREAD in aligned _VEC_BYTES vectors, and takes its maximum into a zeroed workspace
    (amax_reduction_workspace) with an integer atomic max on the float bits; the last CTA to finish
    moves the maximum to the amaxes and zeroes the workspace again. The magnitudes stay in the
    input's format until then, and a NaN loses to the zero the CTA's fold starts from, as in TE's
    kernel.
    """

    _THREADS = 256
    _BYTES_PER_THREAD = 256
    _VEC_BYTES = 32
    # Workspace words (a slot of amax_reduction_workspace): the count of CTAs that have finished,
    # then the amax bits, then two unused words.
    WORKSPACE_WORDS = 4

    def __init__(self, dtype, columnwise_amax: bool):
        self.DTYPE = dtype
        self.COLUMNWISE_AMAX = columnwise_amax
        self.CTA_ELEMS = self._THREADS * self._BYTES_PER_THREAD * 8 // dtype.width

    @cute.jit
    def __call__(
        self,
        mX: cute.Tensor,
        mAmaxRow: cute.Tensor,
        mAmaxCol: Optional[cute.Tensor],
        mWorkspace: cute.Tensor,  # (WORKSPACE_WORDS,) i32, zeroed
        mNoop: cute.Pointer,
        stream: CUstream,
    ):
        if cutlass.const_expr(CUTEDSL_DEBUG_LOGGING):
            cute.printf(
                "[CuTeDSL] NVFP4GlobalAmaxKernel.__call__() with "
                f"dtype={self.DTYPE}, columnwise_amax={self.COLUMNWISE_AMAX}\n"
            )
        # The amax kernel loads aligned vectors, so it reads the input through a view that starts
        # at the vector boundary at or before the input, `head` elements early.
        head = Int32(mX.iterator.toint() % self._VEC_BYTES) // (self.DTYPE.width // 8)
        num_elems = head + cute.size(mX)
        mX_from_boundary = cute.make_tensor(
            (mX.iterator - head).align(self._VEC_BYTES), cute.make_layout(num_elems)
        )
        # An empty input still takes one CTA, which writes the zero amax.
        num_ctas = cutlass.max(Int32(cute.ceil_div(num_elems, self.CTA_ELEMS)), Int32(1))
        self.amax_kernel(mX_from_boundary, head, mAmaxRow, mAmaxCol, mWorkspace, mNoop).launch(
            grid=[num_ctas, 1, 1], block=[self._THREADS, 1, 1], stream=stream
        )

    @cute.kernel
    def amax_kernel(
        self,
        mX: cute.Tensor,
        head: Int32,
        mAmaxRow: cute.Tensor,
        mAmaxCol: Optional[cute.Tensor],
        mWorkspace: cute.Tensor,
        mNoop: cute.Pointer,
    ):
        """Device entry reducing one CTA tile of mX, the flattened input with `head` elements
        before it. Each thread loads one _VEC_BYTES vector of each of the CTA's NUM_TILES tiles."""
        THREADS = self._THREADS
        CTA_ELEMS = self.CTA_ELEMS
        VEC_ELEMS = self._VEC_BYTES * 8 // self.DTYPE.width
        abs_max = abs_max_b32(self.DTYPE)
        # Thread t loads the t-th vector of each tile, so each load is coalesced.
        tiler, tv_layout = cute.make_layout_tv(
            thr_layout=cute.make_layout(THREADS), val_layout=cute.make_layout(VEC_ELEMS)
        )
        NUM_TILES = CTA_ELEMS // cute.size(tiler)
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        num_ctas, _, _ = cute.arch.grid_dim()

        smem = cutlass.memory.SmemAllocator()
        warp_amax = smem.allocate_tensor(Int32, cute.make_layout(THREADS // 32), byte_alignment=16)

        # Under the noop flag the CTA reads no input and writes neither the workspace nor the
        # amaxes, as in TE's kernel. The flag is CTA-uniform.
        skip = noop_flag_is_set(mNoop)
        if not skip:
            # The CTA tiles run from the back of the input to the front, so the front, which the
            # quantize kernel reads first, is the most recently read when the input exceeds L2.
            # The tile index is 64-bit because the input may exceed 2**31 elements.
            cta_idx = Int64(num_ctas - 1 - bidx)
            gX_cta = cute.local_tile(mX, (CTA_ELEMS,), (cta_idx,))
            # The tile holds the input from `first` to `residue` in CTA-local coordinates, which
            # keep the compares 32-bit: only the first tile starts after the head, and only the
            # last tile can end early.
            first = Int32(0)
            if cta_idx == 0:
                first = head
            residue = Int32(cute.min(cute.size(mX) - cta_idx * CTA_ELEMS, Int64(CTA_ELEMS)))
            cX_cta = cute.make_identity_tensor(CTA_ELEMS)

            load_atom = cute.make_copy_atom(
                cute.nvgpu.CopyG2ROp(),
                self.DTYPE,
                num_bits_per_copy=min(self._VEC_BYTES * 8, max_num_bits_per_copy_ld_global()),
            )
            # The quantize kernel reads the input next, so keep it in L2.
            input_policy = create_l2_policy(True)
            rX = cute.make_rmem_tensor((VEC_ELEMS, NUM_TILES), self.DTYPE)
            # Every CTA tile but the first and last is full, so its loads need no compare and
            # issue together.
            if first == 0 and residue == CTA_ELEMS:
                for tile_idx in cutlass.range_constexpr(NUM_TILES):
                    gX_thread = thread_tile(gX_cta, tiler, tv_layout, (tile_idx,), tidx)
                    cute.copy(load_atom, gX_thread, rX[None, tile_idx], cache_policy=input_policy)
            else:
                # An element outside the input stays zero, which leaves the maximum as it is. The
                # input covers a vector in part only at its ends, which load element by element.
                rX.fill(0)
                for tile_idx in cutlass.range_constexpr(NUM_TILES):
                    gX_thread = thread_tile(gX_cta, tiler, tv_layout, (tile_idx,), tidx)
                    cX_thread = thread_tile(cX_cta, tiler, tv_layout, (tile_idx,), tidx)
                    if cX_thread[0] >= first and cute.elem_less(cX_thread[VEC_ELEMS - 1], residue):
                        cute.copy(
                            load_atom, gX_thread, rX[None, tile_idx], cache_policy=input_policy
                        )
                    elif cX_thread[VEC_ELEMS - 1] >= first and cute.elem_less(
                        cX_thread[0], residue
                    ):
                        for v in cutlass.range_constexpr(VEC_ELEMS):
                            if cX_thread[v] >= first and cute.elem_less(cX_thread[v], residue):
                                rX[v, tile_idx] = gX_thread[v]

            # Abs-max over the thread's values, then its warp; each element of a word stays a
            # maximum.
            rX_i32 = cute.recast_tensor(rX, Int32)
            amax = abs_max_tree([rX_i32[i] for i in range(cute.size(rX_i32))], abs_max)
            amax = cute.arch.warp_reduction(amax, abs_max)
            if tidx % 32 == 0:
                warp_amax[tidx // 32] = amax
        cute.arch.sync_threads()

        if tidx == 0:
            if not skip:
                cta_amax = zero_b32()
                for w in cutlass.range_constexpr(THREADS // 32):
                    cta_amax = abs_max(cta_amax, warp_amax[w])
                # Non-negative floats order as their bits do. The count of finished CTAs is an
                # acquire-release atomic, so the last CTA sees every other CTA's maximum.
                ws = mWorkspace.iterator
                cute.arch.red(
                    ws + 1,
                    magnitude_bits(cta_amax, self.DTYPE),
                    op="max",
                    dtype=Int32,
                    sem="relaxed",
                    scope="gpu",
                )
                finished = cute.arch.atomic_add(ws, Int32(1), sem="acq_rel", scope="gpu")
                if finished == Int32(num_ctas) - 1:
                    amax = cute.arch.atomic_exch(
                        ws + 1, Int32(0), sem="relaxed", scope="gpu"
                    ).bitcast(Float32)
                    # The row and column amaxes of one input are equal, so one word serves both.
                    mAmaxRow[0] = amax
                    if cutlass.const_expr(self.COLUMNWISE_AMAX):
                        mAmaxCol[0] = amax
                    mWorkspace[0] = Int32(0)


def compile_global_amax_function(dtype, columnwise_amax: bool):
    """Return the compiled CuTeDSL function computing the global amax of an input of dtype. Its
    ABI, fixed by the fake tensors below, is (mX, mAmaxRow, mAmaxCol, mWorkspace, mNoop, stream), as
    the C++ call site in `compute_amax_nvfp4_cutedsl.cuh` passes them: mX is the input flattened to
    one dimension, and mAmaxCol is present iff columnwise_amax.
    """

    def _gmem(dtype, shape, stride_order, align):
        """Fake row-major GMEM tensor; `align` is the assumed base alignment in bytes."""
        return cute.runtime.make_fake_compact_tensor(
            dtype,
            shape,
            stride_order=stride_order,
            memspace=cutlass.AddressSpace.gmem,
            assumed_align=align,
        )

    in_fake = _gmem(dtype, (cute.sym_int64(),), stride_order=(0,), align=dtype.width // 8)
    amax_row_fake = _gmem(Float32, (1,), stride_order=(0,), align=4)
    amax_col_fake = _gmem(Float32, (1,), stride_order=(0,), align=4) if columnwise_amax else None
    workspace_fake = _gmem(
        Int32, (NVFP4GlobalAmaxKernel.WORKSPACE_WORDS,), stride_order=(0,), align=16
    )
    noop_fake = cute.runtime.nullptr(Float32, mem_space=cutlass.AddressSpace.gmem, assumed_align=4)

    return cute.compile(
        NVFP4GlobalAmaxKernel(dtype, columnwise_amax),
        in_fake,  # mX
        amax_row_fake,  # mAmaxRow
        amax_col_fake,  # mAmaxCol
        workspace_fake,  # mWorkspace
        noop_fake,  # mNoop
        cute.runtime.make_fake_stream(),  # stream
        options="--enable-tvm-ffi",
    )
