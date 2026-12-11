# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Shared definitions, kernel dispatch and TVM-FFI registration for CuTeDSL NVFP4."""

import abc
import logging
import os
from typing import Optional

import cutlass
from cutlass import cute
from cutlass import BFloat16, Boolean, Float4E2M1FN, Float8E4M3FN, Float32, Int64, Uint64
from cuda.bindings.driver import CUstream  # pylint: disable=no-name-in-module
import tvm_ffi

from transformer_engine.common.CuTeDSL.utils import (
    device_compute_capability,
    gemm_swizzled_scale_layout,
)

CUTEDSL_DEBUG_LOGGING = os.environ.get("CUTEDSL_DEBUG_LOGGING", "0") == "1"

# Elements sharing one E4M3 block scale.
NVFP4_BLOCK_SCALING_SIZE = 16
# The C++ dispatcher only offers flattened dims that are multiples of 32.
NVFP4_SHAPE_ALIGNMENT = 32
# The scale tensors are allocated padded to (round_up(rows, 128), round_up(cols / 16, 4)), the
# 128x4 tile of the GEMM-swizzled layout (NVFP4Quantizer::get_scale_shape). Declaring that
# divisibility at compile time tells the kernels each scale row starts 4-byte aligned.
NVFP4_SCALE_PAD_ROWS = 128
NVFP4_SCALE_PAD_COLS = 4

logger = logging.getLogger("transformer_engine.cutedsl.nvfp4")


@cute.jit
def noop_flag_is_set(mNoop: cute.Pointer) -> Boolean:
    """Whether the cast_noop flag says this quantization is a no-op and must be skipped.

    mNoop is a pointer rather than a tensor so that one compiled kernel serves both a present and
    an absent flag, hence the address is checked before it is dereferenced, exactly like the CUDA
    C++ kernel's `noop != nullptr && noop[0] == 1.0f`. The two checks cannot be joined with `and`,
    which the DSL lowers to a non-short-circuiting op that would load from the null pointer.
    """
    flag_is_set = Boolean(False)
    if mNoop.toint() != Int64(0):
        flag_is_set = cute.make_tensor(mNoop, cute.make_layout((1,)))[0] == Float32(1.0)
    return flag_is_set


@cute.jit
def philox_seed_and_offset(
    mRngSeed: cute.Pointer, mRngOffset: cute.Pointer, rng_seed_val: Int64, rng_offset_val: Int64
):
    """The Philox seed and offset of stochastic rounding, as (Uint64, Uint64).

    The seed is *mRngSeed, or rng_seed_val if mRngSeed is null, and the offset is rng_offset_val
    plus *mRngOffset if mRngOffset is not null. A captured CUDA graph passes the pointers, so each
    replay reads the values current when it runs. As in noop_flag_is_set, each address is checked
    before it is dereferenced.
    """
    seed = rng_seed_val
    if mRngSeed.toint() != Int64(0):
        seed = cute.make_tensor(mRngSeed, cute.make_layout((1,)))[0]
    offset = rng_offset_val
    if mRngOffset.toint() != Int64(0):
        offset = offset + cute.make_tensor(mRngOffset, cute.make_layout((1,)))[0]
    return Uint64(seed), Uint64(offset)


class NVFP4QuantizeConfig:
    """Instantiation parameters of the CuTeDSL kernel. These are fixed once the kernel is
    compiled and behave as const expressions."""

    def __init__(
        self,
        use_stochastic_rounding: bool,
        use_fast_math: bool,
        row_scaled_nvfp4: bool,
        return_transpose: bool,
        with_gemm_swizzled_scales: bool,
    ):
        self.USE_STOCHASTIC_ROUNDING = use_stochastic_rounding
        self.USE_FAST_MATH = use_fast_math
        if row_scaled_nvfp4 and return_transpose:
            raise ValueError("row-scaled NVFP4 with a transposed output is not implemented")
        if row_scaled_nvfp4 and with_gemm_swizzled_scales:
            raise ValueError("row-scaled NVFP4 with GEMM-swizzled scales is not implemented")
        self.ROW_SCALED_NVFP4 = row_scaled_nvfp4
        self.RETURN_TRANSPOSE = return_transpose
        # The scales are written in the GEMM-swizzled layout (gemm_swizzled_scale_layout). The
        # C++ dispatcher asks for it only when rows and columns are multiples of 128, so the
        # kernels write every byte of the scale tensors and leave no padding to zero.
        self.WITH_GEMM_SWIZZLED_SCALES = with_gemm_swizzled_scales

    def __str__(self):
        return (
            f"NVFP4QuantizeConfig(use_stochastic_rounding={self.USE_STOCHASTIC_ROUNDING}, "
            f"use_fast_math={self.USE_FAST_MATH}, "
            f"row_scaled_nvfp4={self.ROW_SCALED_NVFP4}, "
            f"return_transpose={self.RETURN_TRANSPOSE}, "
            f"with_gemm_swizzled_scales={self.WITH_GEMM_SWIZZLED_SCALES})"
        )

    __repr__ = __str__


class NVFP4QuantizeKernelBase(abc.ABC):
    """Base class for NVFP4 quantize kernels."""

    @staticmethod
    def supports(cfg: NVFP4QuantizeConfig) -> bool:  # pylint: disable=unused-argument
        """Compile time check: whether this specialized kernel handles cfg at all."""
        return False

    @staticmethod
    def eligible_to_dispatch(
        cfg: NVFP4QuantizeConfig,
        mX: cute.Tensor,
        mO_row: cute.Tensor,
        mS_row: cute.Tensor,
        mO_col: Optional[cute.Tensor],
        mS_col: Optional[cute.Tensor],
    ) -> Boolean:
        """Runtime check: whether we can dispatch to the instantiated kernel with this call's
        shapes and alignments."""
        raise NotImplementedError

    @abc.abstractmethod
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
        mRngSeed: cute.Pointer,
        mRngOffset: cute.Pointer,
        rng_seed_val: Int64,
        rng_offset_val: Int64,
        stream: CUstream,
    ):
        """
        Compiled kernel entrypoint (decorate with @cute.jit).
        All NVFP4 quantize kernels must implement this interface because it is the contract of
        the C++ call site in `quantize_transpose_nvfp4_cutedsl.cuh`, which passes the arguments
        in this exact order via tvm-ffi; a kernel must accept them even if it does not use them.
        """


class NVFP4QuantizeEntry(NVFP4QuantizeKernelBase):
    """Select the NVFP4 quantization kernel from the configuration and the runtime shapes."""

    def __init__(self, cfg: NVFP4QuantizeConfig):
        # Kernels import shared definitions from this module. Resolve their
        # implementations only when constructing the compile-time entry object.
        # pylint: disable=import-outside-toplevel
        from .quantize_nvfp4_g2r_bidim import NVFP4QuantizeBidimensionalG2RKernel
        from .quantize_nvfp4_g2r_rowwise import NVFP4QuantizeRowwiseG2RKernel
        from .quantize_nvfp4_g2s_general import NVFP4QuantizeGeneralG2SKernel

        # pylint: enable=import-outside-toplevel

        self.cfg = cfg
        # The general kernel handles every config; the specialized ones, in dispatch priority
        # order, take the calls they are eligible for.
        self.general_kernel = NVFP4QuantizeGeneralG2SKernel(cfg)
        self.specialized_kernels = [
            kernel_cls(cfg)
            for kernel_cls in (NVFP4QuantizeRowwiseG2RKernel, NVFP4QuantizeBidimensionalG2RKernel)
            if kernel_cls.supports(cfg)
        ]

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
        mRngSeed: cute.Pointer,
        mRngOffset: cute.Pointer,
        rng_seed_val: Int64,
        rng_offset_val: Int64,
        stream: CUstream,
    ):
        # Only stochastic rounding reads the Philox state, so no other kernel takes it.
        if cutlass.const_expr(not self.cfg.USE_STOCHASTIC_ROUNDING):
            mRngSeed = mRngOffset = rng_seed_val = rng_offset_val = None
        # The kernels index the scales by (row, scale column) in either layout.
        if cutlass.const_expr(self.cfg.WITH_GEMM_SWIZZLED_SCALES):
            mS_row = cute.make_tensor(mS_row.iterator, gemm_swizzled_scale_layout(*mS_row.shape))
            if cutlass.const_expr(self.cfg.RETURN_TRANSPOSE):
                mS_col = cute.make_tensor(
                    mS_col.iterator, gemm_swizzled_scale_layout(*mS_col.shape)
                )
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
            stream,
        )
        dispatched_to_specialized = False
        for kernel in self.specialized_kernels:
            if not dispatched_to_specialized:
                if kernel.eligible_to_dispatch(self.cfg, mX, mO_row, mS_row, mO_col, mS_col):
                    dispatched_to_specialized = True
                    kernel(*args)
        if not dispatched_to_specialized:
            self.general_kernel(*args)


def compile_cutedsl_function_from_cfg(cfg):
    """
    Return the compiled CuTeDSL function object for the given NVFP4 quantization config.

    The fake tensors below are what fix the compiled ABI, so they must agree with `__call__`'s
    signature.
    """

    kernel_obj = NVFP4QuantizeEntry(cfg)

    def _gmem(dtype, shape, stride_order, align):
        """Fake row-major GMEM tensor; `align` is the assumed base alignment in bytes."""
        return cute.runtime.make_fake_compact_tensor(
            dtype,
            shape,
            stride_order=stride_order,
            memspace=cute.AddressSpace.gmem,
            assumed_align=align,
        )

    # Flattened 2D input dims. Their divisibility is also what keeps every row stride a multiple
    # of 16B as TMA requires: 2*N bytes for the bf16 input, N/2 and M/2 for the fp4 outputs.
    sym_M = cute.sym_int32(divisibility=NVFP4_SHAPE_ALIGNMENT)
    sym_N = cute.sym_int32(divisibility=NVFP4_SHAPE_ALIGNMENT)

    # Scale extents are TE's padded ones (NVFP4Quantizer::get_scale_shape):
    #   mS_row: (roundup(M, 128), roundup(ceil(N / 16), 4))
    #   mS_col: (roundup(N, 128), roundup(ceil(M / 16), 4))
    # Neither is expressible in sym_M / sym_N (SymInt has no `//` or `+`), so the scales get
    # fresh syms carrying only the divisibility the padding guarantees.
    scale_row_shape = (
        cute.sym_int32(divisibility=NVFP4_SCALE_PAD_ROWS),
        cute.sym_int32(divisibility=NVFP4_SCALE_PAD_COLS),
    )
    scale_col_shape = (
        cute.sym_int32(divisibility=NVFP4_SCALE_PAD_ROWS),
        cute.sym_int32(divisibility=NVFP4_SCALE_PAD_COLS),
    )

    # mX / mO_row / mS_row: (M, N) input, (M, N) rowwise fp4 output and its scales. The fp4
    # extents are logical element counts, so the row stride is N while only N/2 bytes are
    # stored. That is the kernel's view of it; the compiled ABI is not, because the DSL rewrites
    # every Float4E2M1FN argument into the packed float4_e2m1fnx2 form DLPack can express, with
    # the contiguous extent and the strides above it halved. What the caller hands over is
    # therefore the packed tensor, which is what tvm_ffi_bridge.h builds for an FP4 TE tensor.
    in_fake = _gmem(BFloat16, (sym_M, sym_N), stride_order=(1, 0), align=16)
    out_row_fake = _gmem(Float4E2M1FN, (sym_M, sym_N), stride_order=(1, 0), align=16)
    scale_row_fake = _gmem(Float8E4M3FN, scale_row_shape, stride_order=(1, 0), align=4)

    # mO_col / mS_col: (N, M) transposed fp4 output and its scales, present iff a transpose is
    # produced.
    out_col_fake = (
        _gmem(Float4E2M1FN, (sym_N, sym_M), stride_order=(1, 0), align=16)
        if cfg.RETURN_TRANSPOSE
        else None
    )
    scale_col_fake = (
        _gmem(Float8E4M3FN, scale_col_shape, stride_order=(1, 0), align=4)
        if cfg.RETURN_TRANSPOSE
        else None
    )

    # mAmaxRow: unpadded per-row amax (M,) when row-scaled, else a single global amax (1,).
    amax_row_fake = (
        _gmem(Float32, (sym_M,), stride_order=(0,), align=4)
        if cfg.ROW_SCALED_NVFP4
        else _gmem(Float32, (1,), stride_order=(0,), align=4)
    )
    # mAmaxCol: (1,) global amax of the transposed output, present iff a transpose is produced.
    amax_col_fake = (
        _gmem(Float32, (1,), stride_order=(0,), align=4) if cfg.RETURN_TRANSPOSE else None
    )

    # mNoop: always-present f32 pointer to the single-element cast-noop flag. A pointer rather
    # than a tensor so the runtime value can be null without changing the compiled ABI -- the
    # kernel does the null-check and the noop[0] == 1.0f test on device. The null address here
    # is only a compile-time placeholder for the pointer the dispatcher passes at launch.
    noop_fake = cute.runtime.nullptr(Float32, mem_space=cute.AddressSpace.gmem, assumed_align=4)

    # mRngSeed / mRngOffset / rng_seed_val / rng_offset_val: the Philox {seed, offset} of stochastic
    # rounding (philox_seed_and_offset), unused otherwise. Like mNoop, the pointers may be null at
    # launch, and the seed and offset are then the values themselves.
    rng_seed_fake = cute.runtime.nullptr(Int64, mem_space=cute.AddressSpace.gmem, assumed_align=8)
    rng_offset_fake = cute.runtime.nullptr(Int64, mem_space=cute.AddressSpace.gmem, assumed_align=8)

    compiled = cute.compile(
        kernel_obj,
        in_fake,  # mX
        out_row_fake,  # mO_row
        scale_row_fake,  # mS_row
        out_col_fake,  # mO_col
        scale_col_fake,  # mS_col
        amax_row_fake,  # mAmaxRow
        amax_col_fake,  # mAmaxCol
        noop_fake,  # mNoop
        rng_seed_fake,  # mRngSeed
        rng_offset_fake,  # mRngOffset
        Int64(0),  # rng_seed_val
        Int64(0),  # rng_offset_val
        cute.runtime.make_fake_stream(),  # stream
        options="--enable-tvm-ffi",
    )
    return compiled


def register_compiled_function(fn_name: str, compiled) -> None:
    """Register a compiled CuTeDSL function in the TVM-FFI global registry under `fn_name`."""
    # Register the native function rather than the Python wrapper cute.compile returns: the C++
    # side already passes the arguments positionally, so the wrapper is pure launch overhead.
    native = getattr(compiled, "__tvm_ffi_object__", lambda: None)()
    tvm_ffi.register_global_func(fn_name, native if native is not None else compiled, override=True)


def get_nvfp4_quantization_function(
    fn_name: str,
    use_stochastic_rounding: bool,
    use_fast_math: bool,
    row_scaled_nvfp4: bool,
    return_transpose: bool,
    with_gemm_swizzled_scales: bool,
) -> bool:
    """Compile the NVFP4 quantize kernel for this config and register it in the TVM-FFI global
    registry under EXACTLY `fn_name` (the key the C++ dispatcher built). Returns True if a kernel
    is registered under `fn_name`, False if the config is unsupported or compilation failed, in
    which case the caller caches the negative result and falls back to the CUDA C++ kernel.
    """

    # Already registered (e.g. by a prior call) -> supported.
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
        cfg = NVFP4QuantizeConfig(
            use_stochastic_rounding=use_stochastic_rounding,
            use_fast_math=use_fast_math,
            row_scaled_nvfp4=row_scaled_nvfp4,
            return_transpose=return_transpose,
            with_gemm_swizzled_scales=with_gemm_swizzled_scales,
        )
    except ValueError as e:
        # The exception message states exactly why the config is unsupported. Surfacing it as a
        # warning lets the C++ dispatcher's CUDA fallback be recognized as expected.
        logger.warning(
            "CuTeDSL NVFP4 backend does not support this config, "
            "falling back to the CUDA C++ kernel: %s",
            e,
        )
        return False

    logger.debug("Compiling CuTeDSL NVFP4 quantization kernel for %s", cfg)
    try:
        compiled = compile_cutedsl_function_from_cfg(cfg)
    except NotImplementedError as e:
        # Raised while tracing a config this kernel does not cover yet, which is expected rather
        # than a failure, so it is logged apart from a genuine compilation error.
        logger.warning(
            "CuTeDSL NVFP4 backend does not implement this config yet, "
            "falling back to the CUDA C++ kernel: %s",
            e,
        )
        return False
    except Exception as e:  # pylint: disable=broad-exception-caught
        logger.warning(
            "CuTeDSL NVFP4 kernel compilation failed, falling back to the CUDA C++ kernel: %s",
            e,
        )
        return False
    register_compiled_function(fn_name, compiled)

    return True


def get_nvfp4_global_amax_function(fn_name: str, columnwise_amax: bool) -> bool:
    """Compile the kernels computing the global amax of a BF16 input, which also write the
    columnwise amax if `columnwise_amax`, and register them under EXACTLY `fn_name`. Returns as
    get_nvfp4_quantization_function does."""

    # Already registered (e.g. by a prior call) -> supported.
    if tvm_ffi.get_global_func(fn_name, allow_missing=True) is not None:
        return True

    major, minor = device_compute_capability()
    if major < 10:
        logger.warning(
            "CuTeDSL NVFP4 backend requires compute capability >= 10.0 (Blackwell), "
            "but detected %d.%d; falling back to the CUDA C++ kernels.",
            major,
            minor,
        )
        return False

    # pylint: disable-next=import-outside-toplevel
    from .quantize_nvfp4_amax import compile_global_amax_function

    logger.debug(
        "Compiling CuTeDSL NVFP4 global amax kernels (columnwise amax: %s)", columnwise_amax
    )
    try:
        compiled = compile_global_amax_function(columnwise_amax=columnwise_amax)
    except Exception as e:  # pylint: disable=broad-exception-caught
        logger.warning(
            "CuTeDSL NVFP4 global amax compilation failed, falling back to the CUDA C++ "
            "kernels: %s",
            e,
        )
        return False
    register_compiled_function(fn_name, compiled)

    return True
