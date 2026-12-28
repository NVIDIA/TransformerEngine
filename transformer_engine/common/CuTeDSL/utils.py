# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Low-level CuTeDSL helpers for bitcasts, math intrinsics, and packed FP16/BF16 ops."""

import functools
import logging
from typing import Optional

import cutlass
from cutlass import cute, pipeline
from cutlass import Boolean, Float32, Int64, Int32, Uint16, Uint32
from cutlass._mlir.dialects import arith as mlir_arith
from cutlass._mlir.dialects import nvvm
from cutlass.cutlass_dsl import BaseDSL, dsl_user_op

# This must match `inline std::string to_string(const DType type)`` in transformer_engine/common/common.h exactly
# which is how we encode types to strings in C++
_CUTLASS_DTYPE_FROM_STR = {
    "Float32": cutlass.Float32,
    "Float16": cutlass.Float16,
    "BFloat16": cutlass.BFloat16,
    "Float8E4M3": cutlass.Float8E4M3FN,
    "Float8E5M2": cutlass.Float8E5M2,
    "Float8E8M0": cutlass.Float8E8M0FNU,
    "Float4E2M1": cutlass.Float4E2M1FN,
}
_STR_FROM_CUTLASS_DTYPE = {v: k for k, v in _CUTLASS_DTYPE_FROM_STR.items()}

# Operand scaling modes, mirroring the C NVTEScalingMode enum (transformer_engine.h): BF16 operands
# carry the delayed default, MXFP8 the 1D scaling.
DELAYED_TENSOR_SCALING = 0
MXFP8_1D_SCALING = 1

logger = logging.getLogger("transformer_engine.cutedsl.utils")


@cute.jit
def max_num_bits_per_copy_ld_global() -> int:
    """Widest global load to issue: 256-bit loads (`ld.global.v8.b32`) need PTX ISA 8.8,
    i.e. CUDA 12.9. Older toolchains split each one into two 128-bit loads, as
    cast_rowwise.cuh / cast_bidim.cuh do via util/ptx.cuh's ld_global_nc_b32x8."""
    if cutlass.const_expr(cutlass.target_version(min_version="12.9")):
        return 256
    return 128


def device_compute_capability(device_id: Optional[int] = None) -> tuple:
    """(major, minor) compute capability of a CUDA device (current by default), or (0, 0) if it can't be queried."""
    # pylint: disable=c-extension-no-member
    from cuda.bindings import runtime as cudart  # pylint: disable=no-name-in-module

    def check(result):
        err, *values = result
        if err != cudart.cudaError_t.cudaSuccess:
            raise RuntimeError(f"CUDA runtime error {err}")
        return values[0]

    try:
        if device_id is None:
            device_id = check(cudart.cudaGetDevice())
        attr = cudart.cudaDeviceAttr
        major = check(
            cudart.cudaDeviceGetAttribute(attr.cudaDevAttrComputeCapabilityMajor, device_id)
        )
        minor = check(
            cudart.cudaDeviceGetAttribute(attr.cudaDevAttrComputeCapabilityMinor, device_id)
        )
        return (major, minor)
    except Exception as e:  # pylint: disable=broad-except
        logger.warning("Could not query CUDA device compute capability (%s); assuming (0, 0).", e)
        return (0, 0)


@functools.lru_cache(maxsize=None)
def device_sm_count() -> int:
    """SM count of the current device, which kernels size their grids against. Read when a
    kernel is compiled, so a compiled kernel assumes the SM count of the device it was compiled
    on; the C++ side keys kernels by SM architecture."""
    return cutlass.utils.HardwareInfo().get_device_multiprocessor_count()


def tvm_ffi_function(compiled):
    """The TVM-FFI function of a kernel compiled with ``--enable-tvm-ffi``, for registration."""
    native = getattr(compiled, "__tvm_ffi_object__", lambda: None)()
    return native if native is not None else compiled


def str_to_cutlass_dtype(dtype_str: str):
    """Convert a string dtype to a cutlass dtype, or None if unknown."""
    return _CUTLASS_DTYPE_FROM_STR.get(dtype_str, None)


def cutlass_dtype_to_str(dtype):
    """Convert a cutlass dtype back to its protocol string, or None if unknown."""
    return _STR_FROM_CUTLASS_DTYPE.get(dtype, None)


FP32_MANTISSA_BITS = 23
# Largest finite values, which the scaling math clamps to as the CUDA kernels do with
# TypeExtrema<T>::max. CuTeDSL's numeric types do not expose them.
FLOAT32_MAX = float.fromhex("0x1.fffffep127")
BFLOAT16_MAX = float.fromhex("0x1.fep127")


@cute.jit
def fabs_f32(val: Float32) -> Float32:
    """Compute the absolute value of a float32."""
    return (val.bitcast(Int32) & Int32(0x7FFFFFFF)).bitcast(Float32)


@dsl_user_op
def select_f32(pred: Boolean, if_true: Float32, if_false: Float32, *, loc=None, ip=None) -> Float32:
    """`pred ? if_true : if_false` as one select, never a branch."""
    return Float32(
        mlir_arith.select(
            pred.ir_value(loc=loc, ip=ip),
            if_true.ir_value(loc=loc, ip=ip),
            if_false.ir_value(loc=loc, ip=ip),
            loc=loc,
            ip=ip,
        )
    )


@cute.jit
def fma_f32(a: Float32, b: Float32, c: Float32) -> Float32:
    """Compute the fused multiply-add of three float32 values: a * b + c."""
    return cute.arch.inline_ptx(
        "fma.rn.f32 {$w0}, {$r0}, {$r1}, {$r2};",
        write_only_types=[Float32],
        read_only_args=[a, b, c],
    )


@cute.jit
def rcp_f32_in_range(y: Float32) -> Float32:
    """1 / y rounded to nearest, for 1 <= y < 2^126: the approximate reciprocal refined by one
    Newton step, as rcp.rn.f32 computes it in that range, without its range check."""
    return cute.arch.inline_ptx(
        "{ .reg .f32 r, e; rcp.approx.ftz.f32 r, {$r0}; fma.rn.f32 e, {$r0}, r, 0fBF800000; "
        "neg.f32 e, e; fma.rn.f32 {$w0}, r, e, r; }",
        write_only_types=[Float32],
        read_only_args=[y],
    )


@cute.jit
def min_nan_bf16x2(a: Int32, b: Int32) -> Int32:
    """Lane-wise minimum of two packed BF16 pairs; a lane is NaN if either input lane is."""
    return cute.arch.inline_ptx(
        "min.NaN.bf16x2 {$w0}, {$r0}, {$r1};",
        write_only_types=[Int32],
        read_only_args=[a, b],
    )


@cute.jit
def exp2f_rcp(scale_e8m0) -> Float32:
    """2^(127 - biased_exp) with special-case handling, for an e8m0 scale."""
    biased_exp = Int32(scale_e8m0.bitcast(cutlass.Uint8))
    new_exp = (Int32(254) - biased_exp) << Int32(FP32_MANTISSA_BITS)
    result = new_exp.bitcast(Float32)
    # CuTeDSL unrolls this fixed loop and emits predicate instructions for the
    # scalar conditionals, so this control flow does not hurt performance.
    for cmp_val, repl_bits in [(255, 0x7FFFFFFF), (254, 0x00400000), (0, 0x7F000000)]:
        if biased_exp == Int32(cmp_val):
            result = Int32(repl_bits).bitcast(Float32)
    return result


@cute.jit
def exp2f(scale_e8m0) -> Float32:
    """2^(biased_exp - 127) for an e8m0 scale, matching ptx::exp2f in util/ptx.cuh."""
    biased_exp = Int32(scale_e8m0.bitcast(cutlass.Uint8))
    result = (biased_exp << Int32(FP32_MANTISSA_BITS)).bitcast(Float32)
    # 2^-127 is subnormal, so it cannot be built by shifting into the exponent field.
    for cmp_val, repl_bits in [(255, 0x7FFFFFFF), (0, 0x00400000)]:
        if biased_exp == Int32(cmp_val):
            result = Int32(repl_bits).bitcast(Float32)
    return result


@cute.jit
def exp2_bf16x2_rcp(scale_e8m0) -> Uint32:
    """Pack two BF16 copies of the E8M0 reciprocal computed by exp2f_rcp."""
    # These reciprocal powers of two are exact in BF16. Taking the upper bits
    # also preserves exp2f_rcp's chosen subnormal and NaN encodings.
    bf16_bits = exp2f_rcp(scale_e8m0).bitcast(Uint32) >> Uint32(16)
    return bf16_bits | (bf16_bits << Uint32(16))


@cute.jit
def bf16_pair_magnitude(pair: Int32) -> Uint32:
    """Fold both BF16 halves and clear the sign set by max.xorsign.abs."""
    swapped = cute.arch.inline_ptx(
        "prmt.b32 {$w0}, {$r0}, {$r0}, 0x1032;",
        write_only_types=[Int32],
        read_only_args=[pair],
    )
    return Uint32(abs_max_x2_bf16(pair, swapped)) & Uint32(0x7FFF)


@cute.jit
def bf16_mx_scale_reciprocal(magnitude: Uint32, MAX_EXPONENT: cutlass.Constexpr[int]) -> Uint32:
    """Exact BF16 reciprocal scale bits, including E8M0 zero, Inf and NaN cases."""
    rounded = (magnitude + Uint32(31)) & Uint32(0x7F80)
    if rounded < Uint32(MAX_EXPONENT << 7):  # pylint: disable=consider-using-max-builtin
        rounded = Uint32(MAX_EXPONENT << 7)
    reciprocal = Uint32((254 + MAX_EXPONENT) << 7) - rounded
    if magnitude >= Uint32(0x7F80):
        reciprocal = Uint32(0x0040)
        if magnitude != Uint32(0x7F80):
            reciprocal = Uint32(0x7FFF)
    return reciprocal


@cute.jit
def bf16_mx_scale_reciprocal_pair(pair: Int32, MAX_EXPONENT: cutlass.Constexpr[int]) -> Uint32:
    """Compute two reciprocal scales without borrowing across packed BF16 halves."""
    magnitudes = Uint32(pair) & Uint32(0x7FFF7FFF)
    rounded = (magnitudes + Uint32(0x001F001F)) & Uint32(0xFF80FF80)
    floor = (MAX_EXPONENT << 23) | (MAX_EXPONENT << 7)
    # Packed BF16 max accepts registers, so materialize the constant inside PTX.
    clamped = cute.arch.inline_ptx(
        "{ .reg.b32 floor_pair; "
        f"mov.b32 floor_pair, {floor}; "
        "max.xorsign.abs.bf16x2 {$w0}, {$r0}, floor_pair; }",
        write_only_types=[Int32],
        read_only_args=[rounded.bitcast(Int32)],
    )
    bias = ((254 + MAX_EXPONENT) << 23) | ((254 + MAX_EXPONENT) << 7)
    reciprocal = Uint32(bias) - Uint32(clamped)
    if ((magnitudes + Uint32(0x00800080)) & Uint32(0x80008000)) != Uint32(0):
        lo = bf16_mx_scale_reciprocal(magnitudes & Uint32(0x7FFF), MAX_EXPONENT)
        hi = bf16_mx_scale_reciprocal(magnitudes >> Uint32(16), MAX_EXPONENT)
        reciprocal = lo | (hi << Uint32(16))
    return reciprocal


@cute.jit
def bf16_mx_scale_bytes_pair(reciprocal: Uint32) -> Uint32:
    """Gather the E8M0 bytes of two packed BF16 reciprocals into the low half."""
    bytes_pair = (Uint32(0x01FE01FE) - ((reciprocal >> Uint32(7)) & Uint32(0x00FF00FF))) & Uint32(
        0x00FF00FF
    )
    return (bytes_pair & Uint32(0xFF)) | ((bytes_pair >> Uint32(8)) & Uint32(0xFF00))


@cute.jit
def pack_f32x2(lo: Float32, hi: Float32) -> Int64:
    """Pack two f32 scalars into a single 64-bit register (`floatx2` layout).

    Low 32 bits = `lo`, high 32 bits = `hi`. Uses `mov.b64 %dst, {%lo, %hi};`
    which lowers to a single register move — no actual memory traffic.
    """
    return cute.arch.inline_ptx(
        "mov.b64 {$w0}, {{$r0}, {$r1}};",
        write_only_types=[Int64],
        read_only_args=[lo, hi],
    )


@cute.jit
def unpack_i64_to_i32x2(v: Int64):
    """Split a 64-bit value into (lo, hi) 32-bit halves.

    Inverse of pack_f32x2's register-pair layout. Lowers to register-pair
    aliasing in SASS (no real instructions), so an 8-byte smem load + this
    split costs one LDS.64 total."""
    lo = Int32(v)
    hi = Int32(v >> Int64(32))
    return lo, hi


def _packed16_format(dtype) -> str:
    if dtype is cutlass.BFloat16:
        return "bf16"
    if dtype is cutlass.Float16:
        return "f16"
    raise ValueError(f"Expected BFloat16 or Float16, got {dtype}")


def abs_max_x2(dtype):
    """Return a packed x2 absolute-max operation for a 16-bit float dtype."""
    in_fmt = _packed16_format(dtype)

    @cute.jit
    def impl(a: Int32, b: Int32) -> Int32:
        return cute.arch.inline_ptx(
            f"max.xorsign.abs.{in_fmt}x2 {{$w0}}, {{$r0}}, {{$r1}};",
            write_only_types=[Int32],
            read_only_args=[a, b],
        )

    return impl


def max_x2(dtype):
    """Return a packed x2 max operation for a 16-bit float dtype."""
    in_fmt = _packed16_format(dtype)

    @cute.jit
    def impl(a: Int32, b: Int32) -> Int32:
        return cute.arch.inline_ptx(
            f"max.{in_fmt}x2 {{$w0}}, {{$r0}}, {{$r1}};",
            write_only_types=[Int32],
            read_only_args=[a, b],
        )

    return impl


def max_scalar(dtype):
    """Return a scalar max operation for a 16-bit float dtype."""
    in_fmt = _packed16_format(dtype)

    @cute.jit
    def impl(a: dtype, b: dtype) -> dtype:
        result = cute.arch.inline_ptx(
            f"max.{in_fmt} {{$w0}}, {{$r0}}, {{$r1}};",
            write_only_types=[Uint16],
            read_only_args=[a.bitcast(Uint16), b.bitcast(Uint16)],
        )
        return result.bitcast(dtype)

    return impl


def abs_max_scalar(dtype):
    """Return a scalar absolute-max operation for a 16-bit float dtype."""
    in_fmt = _packed16_format(dtype)

    @cute.jit
    def impl(a: dtype, b: dtype) -> dtype:
        result = cute.arch.inline_ptx(
            f"max.xorsign.abs.{in_fmt} {{$w0}}, {{$r0}}, {{$r1}};",
            write_only_types=[Uint16],
            read_only_args=[a.bitcast(Uint16), b.bitcast(Uint16)],
        )
        return result.bitcast(dtype)

    return impl


abs_max_x2_bf16 = abs_max_x2(cutlass.BFloat16)
abs_max_x2_f16 = abs_max_x2(cutlass.Float16)
max_x2_bf16 = max_x2(cutlass.BFloat16)
max_x2_f16 = max_x2(cutlass.Float16)
max_scalar_bf16 = max_scalar(cutlass.BFloat16)
max_scalar_f16 = max_scalar(cutlass.Float16)
abs_max_scalar_bf16 = abs_max_scalar(cutlass.BFloat16)
abs_max_scalar_f16 = abs_max_scalar(cutlass.Float16)


@cute.jit
def to_f32_bf16(value: cutlass.BFloat16) -> Float32:
    """Widen BF16 to FP32 using its shared bit representation."""
    bits = value.bitcast(Uint16)
    return (Uint32(bits) << Uint32(16)).bitcast(Float32)


@cute.jit
def x2_lo_to_f32_bf16(bits: Int32) -> Float32:
    """Extract and widen the low BF16 lane from a packed 32-bit value."""
    return ((bits & Int32(0xFFFF)) << Int32(16)).bitcast(Float32)


@cute.jit
def x2_hi_to_f32_bf16(bits: Int32) -> Float32:
    """Extract and widen the high BF16 lane from a packed 32-bit value."""
    # Clear the low 16 bits while preserving the high BF16 value. Use shifts because
    # the equivalent 0xFFFF0000 mask does not fit in a positive signed Int32 literal.
    return ((bits >> Int32(16)) << Int32(16)).bitcast(Float32)


@cute.jit
def cvt_f32x2_to_bf16x2(lo: Float32, hi: Float32) -> Int32:
    """Round two FP32 values to BF16 (round-to-nearest-even) and pack them, lo in the low half."""
    return cute.arch.inline_ptx(
        "cvt.rn.bf16x2.f32 {$w0}, {$r0}, {$r1};",
        write_only_types=[Int32],
        read_only_args=[hi, lo],
    )


@cute.jit
def truncate_f32_bf16(val: Float32) -> Float32:
    """Round FP32 to BF16 precision (round-to-nearest-even), keeping FP32 storage."""
    bf16_bits = cute.arch.inline_ptx(
        "cvt.rn.bf16.f32 {$w0}, {$r0};",
        write_only_types=[Uint16],
        read_only_args=[val],
    )
    return to_f32_bf16(bf16_bits.bitcast(cutlass.BFloat16))


@cute.jit
def to_f32_f16(value: cutlass.Float16) -> Float32:
    """Widen FP16 to FP32."""
    return cute.arch.inline_ptx(
        "cvt.f32.f16 {$w0}, {$r0};",
        write_only_types=[Float32],
        read_only_args=[value.bitcast(Uint16)],
    )


@cute.jit
def x2_lo_to_f32_f16(bits: Int32) -> Float32:
    """Extract and widen the low FP16 lane from a packed 32-bit value."""
    return to_f32_f16(Uint16(bits).bitcast(cutlass.Float16))


@cute.jit
def x2_hi_to_f32_f16(bits: Int32) -> Float32:
    """Extract and widen the high FP16 lane from a packed 32-bit value."""
    hi_shifted = bits >> Int32(16)
    return to_f32_f16(Uint16(hi_shifted).bitcast(cutlass.Float16))


@cute.jit
def truncate_f32_f16(val: Float32) -> Float32:
    """Round FP32 to FP16 precision, keeping FP32 storage."""
    f16_bits = cute.arch.inline_ptx(
        "cvt.rn.f16.f32 {$w0}, {$r0};",
        write_only_types=[Uint16],
        read_only_args=[val],
    )
    return to_f32_f16(f16_bits.bitcast(cutlass.Float16))


def is_packed16(dtype) -> bool:
    """True if `dtype` is one of the 16-bit packed input formats."""
    return dtype is cutlass.BFloat16 or dtype is cutlass.Float16


# TODO(kainingz): remove this once https://github.com/NVIDIA/cutlass/pull/3717 is merged and released
@cute.jit
def create_l2_policy(evict_last: cutlass.Constexpr[bool], fraction: Float32 = 1.0) -> Int64:
    """Create the L2 eviction policy used by register-resident casts."""
    priority = "evict_last" if evict_last else "evict_first"
    return cute.arch.inline_ptx(
        f"createpolicy.fractional.L2::{priority}.b64 {{$w0}}, {{$r0}};",
        write_only_types=[Int64],
        read_only_args=[Float32(fraction)],
    )


@cute.jit
def pack_u32x2(lo: Uint32, hi: Uint32) -> Int64:
    """Pack two u32 into one 64-bit register (register-pair move, no real instruction)."""
    return cute.arch.inline_ptx(
        "mov.b64 {$w0}, {{$r0}, {$r1}};",
        write_only_types=[Int64],
        read_only_args=[lo, hi],
    )


def make_prmt_u32(selector: int):
    """A byte-permute op with the 16-bit selector baked in as an immediate.

    prmt.b32 indexes the eight source bytes {a0..a3, b0..b7} and each selector nibble picks the
    byte for one destination position, low nibble first. 0x5410 interleaves the low halves of a
    and b (a0 a1 b0 b1), 0x7632 the high halves.
    """

    @cute.jit
    def prmt_u32(a: Uint32, b: Uint32) -> Uint32:
        return cute.arch.inline_ptx(
            f"prmt.b32 {{$w0}}, {{$r0}}, {{$r1}}, {selector:#x};",
            write_only_types=[Uint32],
            read_only_args=[a, b],
        )

    return prmt_u32


@cute.jit
def swap_halves_b32(v: Uint32) -> Uint32:
    """Exchange the two 16-bit halves of a word."""
    return cute.arch.inline_ptx(
        "prmt.b32 {$w0}, {$r0}, {$r0}, 0x1032;", write_only_types=[Uint32], read_only_args=[v]
    )


@cute.jit
def rcp_rn_f32(x: Float32) -> Float32:
    """Correctly rounded reciprocal, bit for bit the IEEE quotient 1 / x."""
    return cute.arch.inline_ptx(
        "rcp.rn.f32 {$w0}, {$r0};", write_only_types=[Float32], read_only_args=[x]
    )


def abs_max_tree_bf16x2(words):
    """Packed abs-max over a power-of-two count of words (Uint32 registers, each two bf16
    values), as a balanced tree: the magnitudes of both halves are the abs-maxes of the even and
    odd elements (signs are unreliable, max.xorsign.abs leaves the XOR of the operands' signs)."""
    level = list(words)
    assert len(level) & (len(level) - 1) == 0, "expected a power-of-two count of words"
    while len(level) > 1:
        level = [
            Uint32(abs_max_x2_bf16(Int32(level[2 * i]), Int32(level[2 * i + 1])))
            for i in range(len(level) // 2)
        ]
    return level[0]


def tmem_load_reduces() -> bool:
    """Whether the compile target has tcgen05.ld.red, a tensor-memory load that also returns the
    largest magnitude it loaded: the arch-specific (a) and family (f) targets of SM 10.3 and later
    in the SM 10.x family, and of SM 11.0."""
    arch = BaseDSL._get_dsl().get_arch_enum()
    return arch.is_family_of(cutlass.Arch.sm_103f) or arch.is_family_of(cutlass.Arch.sm_110f)


@cute.jit
def tcgen05_fence_before_thread_sync():
    """Order this thread's tcgen05 operations before the thread synchronization that follows."""
    # cute.arch has no tcgen05.fence.
    cute.arch.inline_ptx("tcgen05.fence::before_thread_sync;")


@cute.jit
def tcgen05_fence_after_thread_sync():
    """Order this thread's tcgen05 operations after the thread synchronization before them."""
    # cute.arch has no tcgen05.fence.
    cute.arch.inline_ptx("tcgen05.fence::after_thread_sync;")


# TODO(tdophung): use NamedBarrier.wait_unaligned once it emits barrier.cta.sync without .aligned;
# in nvidia-cutlass-dsl 4.8 it emits the aligned barrier, as arrive_and_wait does.
@dsl_user_op
def arrive_and_wait_unaligned(barrier: pipeline.NamedBarrier, *, loc=None, ip=None):
    """NamedBarrier.arrive_and_wait for threads that reach the barrier from different code, such
    as a producer warp and consumer warps."""
    nvvm.barrier_cta_sync(
        Int32(barrier.barrier_id).ir_value(loc=loc, ip=ip),
        thread_count=Int32(barrier.num_threads).ir_value(loc=loc, ip=ip),
        aligned=False,
        loc=loc,
        ip=ip,
    )
