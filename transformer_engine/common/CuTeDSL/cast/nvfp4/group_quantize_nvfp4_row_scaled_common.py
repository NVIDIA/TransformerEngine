# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Row-scaled grouped NVFP4 quantization in CuTeDSL: config, compilation and TVM-FFI registration.

The kernel (group_quantize_nvfp4_row_scaled_general.py) is the counterpart of
group_row_scaled_cast_nvfp4_graph_safe_kernel in group_quantize_transpose_nvfp4.cuh; the C++
bridge (group_quantize_nvfp4_row_scaled_cutedsl.cuh) calls the function registered here.
"""

import logging

from cutlass import cute
from cutlass import BFloat16, Float4E2M1FN, Float8E4M3FN, Float32, Int32, Int64
import tvm_ffi

from transformer_engine.common.CuTeDSL.utils import device_compute_capability
from .quantize_nvfp4_common import NVFP4_SCALE_PAD_COLS

logger = logging.getLogger("transformer_engine.cutedsl.nvfp4")

# Every member's row count, the group's capacity rows and its columns are multiples of the
# 128x128 chunk a CTA quantizes, so a chunk never straddles two members.
GROUP_NVFP4_SHAPE_ALIGNMENT = 128


class NVFP4RowScaledGroupQuantizeConfig:
    """Instantiation parameters of the grouped kernel. These are fixed once the kernel is compiled
    and behave as const expressions. The scales are always E4M3 and every member is row-scaled:
    the rowwise output per row, the transposed output per row of the transpose."""

    def __init__(
        self,
        use_stochastic_rounding: bool,
        use_fast_math: bool,
        return_rowwise: bool,
        return_colwise_transpose: bool,
        with_gemm_swizzled_scales: bool,
        apply_colwise_rht: bool,
    ):
        if not (return_rowwise or return_colwise_transpose):
            raise ValueError("at least one of the rowwise and transposed outputs must be produced")
        if apply_colwise_rht and not return_colwise_transpose:
            raise ValueError("the columnwise RHT needs the transposed output")
        self.USE_STOCHASTIC_ROUNDING = use_stochastic_rounding
        self.USE_FAST_MATH = use_fast_math
        self.RETURN_ROWWISE = return_rowwise
        self.RETURN_COLWISE_TRANSPOSE = return_colwise_transpose
        self.WITH_GEMM_SWIZZLED_SCALES = with_gemm_swizzled_scales
        self.APPLY_COLWISE_RHT = apply_colwise_rht

    def __str__(self):
        return (
            "NVFP4RowScaledGroupQuantizeConfig("
            f"use_stochastic_rounding={self.USE_STOCHASTIC_ROUNDING}, "
            f"use_fast_math={self.USE_FAST_MATH}, "
            f"return_rowwise={self.RETURN_ROWWISE}, "
            f"return_colwise_transpose={self.RETURN_COLWISE_TRANSPOSE}, "
            f"with_gemm_swizzled_scales={self.WITH_GEMM_SWIZZLED_SCALES}, "
            f"apply_colwise_rht={self.APPLY_COLWISE_RHT})"
        )

    __repr__ = __str__


def compile_cutedsl_function_from_cfg(cfg: NVFP4RowScaledGroupQuantizeConfig):
    """Return the compiled CuTeDSL function for the given grouped config.

    The fake tensors below are what fix the compiled ABI, so they must agree with the kernel's
    `__call__` signature and with the C++ bridge.
    """
    # pylint: disable-next=import-outside-toplevel
    from .group_quantize_nvfp4_row_scaled_general import NVFP4RowScaledGroupQuantizeKernel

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

    # The group's logical (capacity_rows, cols) shape.
    sym_M = cute.sym_int32(divisibility=GROUP_NVFP4_SHAPE_ALIGNMENT)
    sym_N = cute.sym_int32(divisibility=GROUP_NVFP4_SHAPE_ALIGNMENT)
    sym_MN = cute.sym_int64(divisibility=GROUP_NVFP4_SHAPE_ALIGNMENT * GROUP_NVFP4_SHAPE_ALIGNMENT)

    in_fake = _gmem(BFloat16, (sym_M, sym_N), align=16, stride_order=(1, 0))

    # mO_row / mS_row / mAmaxRow: rowwise fp4 output (logical element extents, see
    # quantize_nvfp4_common.py), its (capacity_rows, stride) scales and the per-row amax.
    out_row_fake = scale_row_fake = amax_row_fake = None
    if cfg.RETURN_ROWWISE:
        out_row_fake = _gmem(Float4E2M1FN, (sym_M, sym_N), align=16, stride_order=(1, 0))
        scale_row_fake = _gmem(
            Float8E4M3FN,
            (sym_M, cute.sym_int32(divisibility=NVFP4_SCALE_PAD_COLS)),
            align=4,
            stride_order=(1, 0),
        )
        amax_row_fake = _gmem(Float32, (sym_M,), align=4)

    # mO_col / mS_col / mAmaxCol: the members' transposes are packed one after the other, each
    # with its own row stride, so the kernel takes them flat and addresses each member itself.
    # The amax is per (member, column).
    out_col_fake = scale_col_fake = amax_col_fake = None
    if cfg.RETURN_COLWISE_TRANSPOSE:
        out_col_fake = _gmem(Float4E2M1FN, (sym_MN,), align=16)
        scale_col_fake = _gmem(Float8E4M3FN, (cute.sym_int64(),), align=4)
        amax_col_fake = _gmem(Float32, (cute.sym_int32(),), align=4)

    # mOffsets: element offset of each member, plus the total; mFirstDims: its row count.
    offsets_fake = _gmem(Int64, (cute.sym_int32(),), align=8)
    first_dims_fake = _gmem(Int64, (cute.sym_int32(),), align=8)

    # mNoop: f32 cast-noop flag as a pointer, so that one compiled kernel serves both a present
    # and an absent flag (see noop_flag_is_set).
    noop_fake = cute.runtime.nullptr(Float32, mem_space=cute.AddressSpace.gmem, assumed_align=4)

    # mRngState: Philox {seed, offset}; present (and consumed) only for stochastic rounding.
    rng_state_fake = _gmem(Int64, (2,), align=8) if cfg.USE_STOCHASTIC_ROUNDING else None

    # mRHT: the 16x16 bf16 RHT matrix applied to the columns before transposed quantization.
    rht_fake = (
        _gmem(BFloat16, (16, 16), align=16, stride_order=(1, 0)) if cfg.APPLY_COLWISE_RHT else None
    )

    return cute.compile(
        NVFP4RowScaledGroupQuantizeKernel(cfg),
        in_fake,  # mX
        out_row_fake,  # mO_row
        scale_row_fake,  # mS_row
        amax_row_fake,  # mAmaxRow
        out_col_fake,  # mO_col
        scale_col_fake,  # mS_col
        amax_col_fake,  # mAmaxCol
        offsets_fake,  # mOffsets
        first_dims_fake,  # mFirstDims
        Int32(1),  # num_tensors, supplied at runtime
        noop_fake,  # mNoop
        rng_state_fake,  # mRngState
        rht_fake,  # mRHT
        cute.runtime.make_fake_stream(),  # stream
        options="--enable-tvm-ffi",
    )


def get_nvfp4_row_scaled_group_quantize_graph_safe_function(
    fn_name: str,
    use_stochastic_rounding: bool,
    use_fast_math: bool,
    return_rowwise: bool,
    return_colwise_transpose: bool,
    with_gemm_swizzled_scales: bool,
    apply_colwise_rht: bool,
) -> bool:
    """Compile the grouped NVFP4 quantize kernel for this config and register it in the TVM-FFI
    global registry under EXACTLY `fn_name` (the key the C++ dispatcher built). Returns True if a
    kernel is registered under `fn_name`, False if the config is unsupported or compilation failed,
    in which case the caller caches the negative result and falls back to the CUDA C++ kernel.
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
        cfg = NVFP4RowScaledGroupQuantizeConfig(
            use_stochastic_rounding=use_stochastic_rounding,
            use_fast_math=use_fast_math,
            return_rowwise=return_rowwise,
            return_colwise_transpose=return_colwise_transpose,
            with_gemm_swizzled_scales=with_gemm_swizzled_scales,
            apply_colwise_rht=apply_colwise_rht,
        )
    except ValueError as e:
        logger.warning(
            "CuTeDSL row-scaled grouped NVFP4 quantization does not support this config, "
            "falling back to the CUDA C++ kernel: %s",
            e,
        )
        return False

    logger.debug("Compiling CuTeDSL row-scaled grouped NVFP4 quantization kernel for %s", cfg)
    try:
        compiled = compile_cutedsl_function_from_cfg(cfg)
    except Exception as e:  # pylint: disable=broad-exception-caught
        logger.warning(
            "CuTeDSL row-scaled grouped NVFP4 quantization kernel compilation failed, falling back "
            "to the CUDA C++ kernel: %s",
            e,
        )
        return False
    # Register the native function rather than the Python wrapper cute.compile returns: the C++
    # side already passes the arguments positionally, so the wrapper is pure launch overhead.
    native = getattr(compiled, "__tvm_ffi_object__", lambda: None)()
    tvm_ffi.register_global_func(fn_name, native if native is not None else compiled, override=True)
    return True
