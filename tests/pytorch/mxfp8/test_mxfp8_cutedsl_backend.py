# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Cross-backend bit-exactness tests for the CuTeDSL MXFP8 quantize kernels, driven from pytorch."""

# Optional CuTeDSL dependencies must be checked before importing Transformer Engine.
# pylint: disable=wrong-import-position

import ctypes
import os
import subprocess
import sys
import textwrap

import pytest
import torch

tvm_ffi = pytest.importorskip("tvm_ffi")
pytest.importorskip("cutlass")

import transformer_engine.pytorch as te
import transformer_engine_torch as tex

from transformer_engine.common import _get_shared_object_file
from transformer_engine.common.CuTeDSL.cast.mxfp8.group_quantize_mxfp8_common import (
    SAME_BOTH_DIMS,
    VARYING_BOTH_DIMS,
    VARYING_FIRST_DIM,
    VARYING_LAST_DIM,
)
from transformer_engine.common.CuTeDSL.utils import device_compute_capability
from transformer_engine.pytorch import MXFP8Quantizer
from mxfp8_utils import swizzle_mxfp8_scale

recipe_available, reason_for_no_recipe = te.is_mxfp8_available(return_reason=True)

CORE_LIB = ctypes.CDLL(str(_get_shared_object_file("core")))
cutedsl_enabled = os.environ.get("NVTE_ENABLE_CUTEDSL_BACKEND", "1") != "0"
if not cutedsl_enabled:
    skip_reason = "NVTE_ENABLE_CUTEDSL_BACKEND=0 disables the CuTeDSL backend"
else:
    skip_reason = reason_for_no_recipe
pytestmark = pytest.mark.skipif(
    not (recipe_available and cutedsl_enabled),
    reason=skip_reason,
)

# We reject irregular shapes in transformer_engine/pytorch/csrc/quantizer.cpp's MXFP8Quantizer::get_scale_shape
# and CuTeDSL's divisibility assumption also strictly requires 32x32 alignment.
MATRIX_SIZES = [
    (128, 128),
    (256, 1024),
    (512, 512),
    (8192, 7168),
    # N is 32- but not 64-divisible, so it does not tile the general kernel's TILE_COLS
    # exactly and the entry keeps the per-thread scale-bounds guard.
    (128, 96),
    # M is 32- but not 64-divisible, so the last CTA's block hangs past M and num_tiles
    # clamps it. Covers the clamp that makes TILE_ROWS (not TILE_ROWS*NUM_TILES) the bound.
    (96, 128),
    # Whole 32x256 tiles but an odd row-tile count: the register-resident kernel's last 64-row
    # dbias chunk has a single tile.
    (96, 2048),
]
# (block_rows, block_cols): (1,32)=rowwise, (32,1)=colwise, (32,32)=both.
ROW, COL, BOTH = (1, 32), (32, 1), (32, 32)
BLOCK_SIZES = [ROW, COL, BOTH]

# Every activation the CuTeDSL backend implements; "desc" is the name it goes by in the
# config key (Activation in common/util/cutedsl_utils.h). Gated variants go to a separate kernel
# and are covered by GATED_ACTIVATIONS below.
IDENTITY = {"name": "Identity", "act": None, "dact": None, "dbias_dact": None, "desc": "none"}
ACTIVATIONS = [
    {
        "name": "GeLU",
        "act": tex.gelu,
        "dact": tex.dgelu,
        "dbias_dact": tex.dbias_dgelu,
        "desc": "gelu",
    },
    {
        "name": "ReLU",
        "act": tex.relu,
        "dact": tex.drelu,
        "dbias_dact": tex.dbias_drelu,
        "desc": "relu",
    },
    {
        "name": "SiLU",
        "act": tex.silu,
        "dact": tex.dsilu,
        "dbias_dact": tex.dbias_dsilu,
        "desc": "silu",
    },
    {
        "name": "QGeLU",
        "act": tex.qgelu,
        "dact": tex.dqgelu,
        "dbias_dact": tex.dbias_dqgelu,
        "desc": "qgelu",
    },
    {
        "name": "SReLU",
        "act": tex.srelu,
        "dact": tex.dsrelu,
        "dbias_dact": tex.dbias_dsrelu,
        "desc": "srelu",
    },
]
METHOD_FUSION_CASES = [
    ("CAST_ONLY", IDENTITY),
    ("CAST_DBIAS", IDENTITY),
] + [
    (method, act) for method in ("CAST_ACT", "CAST_DACT", "CAST_DBIAS_DACT") for act in ACTIVATIONS
]
METHOD_FUSION_IDS = [f"{m}X{f['name']}" for m, f in METHOD_FUSION_CASES]

IN_DTYPES = [torch.float32, torch.bfloat16, torch.float16]
FP8_DTYPES = [te.DType.kFloat8E4M3, te.DType.kFloat8E5M2]
FP8_TO_KEY = {
    te.DType.kFloat8E4M3: "Float8E4M3",
    te.DType.kFloat8E5M2: "Float8E5M2",
}

SWIZZLE_MODES = [False, True]

get_shape_id = lambda s: f"{s[0]}x{s[1]}"
get_block_id = lambda b: f"{b[0]}x{b[1]}"
DTYPE_TO_STR = {
    torch.float32: "Float32",
    torch.bfloat16: "BFloat16",
    torch.float16: "Float16",
}
get_dtype_id = DTYPE_TO_STR.get
FP8_TO_STR = {te.DType.kFloat8E4M3: "e4m3", te.DType.kFloat8E5M2: "e5m2"}
get_fp8_id = FP8_TO_STR.get
get_swizzle_id = lambda s: "swizzled" if s else "non-swizzled"


def set_cutedsl_backend(enabled):
    CORE_LIB.nvte_set_cutedsl_backend(1 if enabled else 0)


def test_enable_cutedsl_backend_after_import():
    """Test if we can manually enable the CuTeDSL backend without enabling CuTeDSL backend in the beginning."""
    script = textwrap.dedent(
        """
        import ctypes

        import transformer_engine.pytorch  # pylint: disable=unused-import
        import tvm_ffi

        from transformer_engine.common import _get_shared_object_file

        entrypoint = "get_mxfp8_quantization_function"
        assert tvm_ffi.get_global_func(entrypoint, allow_missing=True) is None

        core = ctypes.CDLL(str(_get_shared_object_file("core")))
        setter = core.nvte_set_cutedsl_backend
        setter.argtypes = [ctypes.c_int]
        setter.restype = None
        setter(1)

        assert tvm_ffi.get_global_func(entrypoint, allow_missing=True) is not None
        """
    )
    env = os.environ.copy()
    env["NVTE_ENABLE_CUTEDSL_BACKEND"] = "0"
    result = subprocess.run(
        [sys.executable, "-c", script],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.fixture(scope="module", autouse=True)
def _restore_backend_choice_from_env():
    """Restore the flag that decides the CuTeDSL / CUDA backend choice when this pytest module is done."""
    yield
    set_cutedsl_backend(cutedsl_enabled)


def generate_inputs(M, N, in_dtype, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)

    def fill():
        # Mirrors InputsFillCase::uniform in fillCase_special (tests/cpp/test_common.cu) where the uniform range is [-2, 1]
        # and we apply a random sign flip
        v = torch.empty(M, N, dtype=torch.float32, device="cuda").uniform_(-2.0, 1.0, generator=g)
        negate = (
            torch.empty(M, N, dtype=torch.float32, device="cuda").uniform_(-1.0, 1.0, generator=g)
            < 0.0
        )
        return torch.where(negate, -v, v).to(in_dtype)

    return fill(), fill()


def run_quantize(method, act, x, ain, rowwise, columnwise, fp8_dtype, swizzled, use_2d_quant):
    """Quantize via the public dispatch; returns (mxfp8_tensor, dbias_or_None)."""
    q = MXFP8Quantizer(
        fp8_dtype=fp8_dtype,
        rowwise=rowwise,
        columnwise=columnwise,
        with_2d_quantization=use_2d_quant,
    )
    # Emit scales in the GEMM-swizzled layout (MXFP8QuantConfig::swizzled).
    q.optimize_for_gemm = swizzled
    if method == "CAST_ONLY":
        return q(x), None
    if method == "CAST_DBIAS":
        db, out = tex.bgrad_quantize(x, q)
        return out, db
    if method == "CAST_ACT":
        return act["act"](x, q), None
    if method == "CAST_DACT":
        return act["dact"](x, ain, q), None
    if method == "CAST_DBIAS_DACT":
        db, out = act["dbias_dact"](x, ain, q)
        return out, db
    raise ValueError(f"unknown method {method!r}")


def get_cfg_key(method, act, in_dtype, fp8_dtype, rowwise, colwise, swizzled, use_2d_quant):
    """Mirror of MXFP8QuantConfig::to_key (quantize_mxfp8_cutedsl.cuh): the name the CuTeDSL backend registers its compiled kernel under for this config.
    Used to check if the CuTeDSL implementation is registered
    """
    with_dbias = method in ("CAST_DBIAS", "CAST_DBIAS_DACT")
    with_dact = method in ("CAST_DACT", "CAST_DBIAS_DACT")
    with_act = method == "CAST_ACT"
    desc = "none"
    if with_act:
        desc = act["desc"]
    elif with_dact:
        desc = f"d{act['desc']}"
    # with_amax is hardcoded to False for now because currently MXFP8 quantizers never allocate an amax
    flags = (rowwise, colwise, swizzled, False, with_dbias, with_dact, with_act, use_2d_quant)
    major, minor = device_compute_capability()
    key = (
        f"cutedsl_mxfp8_sm{major * 10 + minor}_"
        + DTYPE_TO_STR[in_dtype]
        + "_"
        + FP8_TO_KEY[fp8_dtype]
        + "_"
        + "_".join("1" if f else "0" for f in flags)
        + "_"
        + desc
    )
    # Kernels that read a BF16 activation table carry its layout in the name.
    if (
        in_dtype == torch.bfloat16
        and desc in ("gelu", "silu", "dgelu", "dsilu")
        and int(os.getenv("NVTE_ACTIVATION_TABLE") or 0)
    ):
        exact = desc == "dsilu" and int(os.getenv("NVTE_ACTIVATION_TABLE_EXACT_DSILU") or 0)
        key += "_table_exact" if exact else "_table_default"
    return key


def extract_quantized_output(out, rowwise, columnwise, swizzled):
    """Extract the bytes to compare between backends.

    Linear layout: the scale padding is uninitialized, so only the meaningful region is
    compared. Swizzled layout: the meaningful scales are scattered by the swizzle, so the
    top-left slice is meaningless; both backends zero the padding (see zero_scales_kernel),
    so compare the whole buffer instead -- which also covers the padding-zeroing itself.
    FP8 -0.0 (0x80) is folded into +0.0: both backends round to zero there and may differ only
    in its sign, which training does not depend on.
    """
    parts = {}
    if rowwise:
        d = out._rowwise_data.view(torch.uint8)
        M, N = d.shape
        parts["rowwise data"] = d.masked_fill(d == 0x80, 0)
        s = out._rowwise_scale_inv
        parts["rowwise scales"] = (s if swizzled else s[:M, : (N + 31) // 32]).clone()
    if columnwise:
        d = out._columnwise_data.view(torch.uint8)
        M, N = d.shape
        parts["colwise data"] = d.masked_fill(d == 0x80, 0)
        s = out._columnwise_scale_inv
        parts["colwise scales"] = (s if swizzled else s[: (M + 31) // 32, :N]).clone()
    return parts


def run_test_case(
    method,
    act,
    shape,
    block_size,
    in_dtype,
    fp8_dtype,
    swizzled=False,
    input_offset=0,
    use_2d_quant=False,
    x=None,
):
    """Assert the CuTeDSL and CUDA backends produce bit-identical outputs for the
    same input and config. input_offset (in elements) shifts x's data pointer past the
    start of its allocation, to test misaligned inputs. x, if given, replaces the generated input.
    """
    M, N = shape
    rowwise = block_size[1] != 1
    columnwise = block_size[0] != 1
    generated_x, act_input = generate_inputs(M, N, in_dtype)
    if x is None:
        x = generated_x
    if input_offset:
        buf = torch.empty(input_offset + M * N, dtype=in_dtype, device="cuda")
        x = buf[input_offset:].view(M, N).copy_(x)

    set_cutedsl_backend(False)
    out_cuda, dbias_cuda = run_quantize(
        method, act, x, act_input, rowwise, columnwise, fp8_dtype, swizzled, use_2d_quant
    )
    cuda_output = extract_quantized_output(out_cuda, rowwise, columnwise, swizzled)

    set_cutedsl_backend(True)
    try:
        out_cutedsl, dbias_cutedsl = run_quantize(
            method, act, x, act_input, rowwise, columnwise, fp8_dtype, swizzled, use_2d_quant
        )
        cutedsl_output = extract_quantized_output(out_cutedsl, rowwise, columnwise, swizzled)
    finally:
        set_cutedsl_backend(False)

    # Guard against a silent CUDA fallback: every config in the matrix is one the
    # CuTeDSL backend supports, so its kernel must have been registered under the
    # config key. If not, the backend rejected or missed the config and the
    # comparison above was CUDA vs CUDA.
    key = get_cfg_key(method, act, in_dtype, fp8_dtype, rowwise, columnwise, swizzled, use_2d_quant)
    assert tvm_ffi.get_global_func(key, allow_missing=True) is not None, (
        f"CuTeDSL kernel not registered for {key}; the CuTeDSL backend fell back "
        "to CUDA and this case compared CUDA against itself"
    )

    layout = "swizzled" if swizzled else "linear"
    tag = (
        f"{method}/{act['name']}/{M}x{N}/{DTYPE_TO_STR[in_dtype]}/{FP8_TO_STR[fp8_dtype]}/{layout}"
    )
    if use_2d_quant:
        tag += "/2d"
    for name, cuda_bytes in cuda_output.items():
        assert torch.equal(
            cutedsl_output[name], cuda_bytes
        ), f"{tag}: {name} differ between backends"
    if dbias_cuda is not None:
        # CuTeDSL kernel does dbias reduction in a slightly different order than the CUDA kernel,
        # due to the non-associativity of floating-point addition, this will not be bit-identical.
        torch.testing.assert_close(dbias_cutedsl, dbias_cuda)


# Test cases with only cast kernels (mirrors C++ test's OperatorTest_FusedCastMXFP8_CastOnly).
@pytest.mark.parametrize("shape", MATRIX_SIZES, ids=get_shape_id)
@pytest.mark.parametrize("block_size", BLOCK_SIZES, ids=get_block_id)
@pytest.mark.parametrize("in_dtype", IN_DTYPES, ids=get_dtype_id)
@pytest.mark.parametrize("fp8_dtype", FP8_DTYPES, ids=get_fp8_id)
@pytest.mark.parametrize("swizzled", SWIZZLE_MODES, ids=get_swizzle_id)
def test_cast_only(swizzled, fp8_dtype, in_dtype, block_size, shape):
    run_test_case("CAST_ONLY", IDENTITY, shape, block_size, in_dtype, fp8_dtype, swizzled)


# 2D block scaling (one scale per 32x32 block) is only reachable as a plain cast.
@pytest.mark.parametrize("shape", MATRIX_SIZES, ids=get_shape_id)
@pytest.mark.parametrize("block_size", BLOCK_SIZES, ids=get_block_id)
@pytest.mark.parametrize("in_dtype", IN_DTYPES, ids=get_dtype_id)
@pytest.mark.parametrize("fp8_dtype", FP8_DTYPES, ids=get_fp8_id)
@pytest.mark.parametrize("swizzled", SWIZZLE_MODES, ids=get_swizzle_id)
def test_cast_only_2d(swizzled, fp8_dtype, in_dtype, block_size, shape):
    run_test_case(
        "CAST_ONLY", IDENTITY, shape, block_size, in_dtype, fp8_dtype, swizzled, use_2d_quant=True
    )


def test_cast_only_rowwise_specialized_grid_y_overflow():
    """Fall back when the specialized rowwise launch would exceed CUDA's grid.y limit."""
    # The specialized kernel covers four rows per CTA, so this shape would require
    # grid.y=65536. The general kernel must handle it instead.
    run_test_case(
        "CAST_ONLY",
        IDENTITY,
        (4 * 65536, 128),
        (1, 32),
        torch.float16,
        te.DType.kFloat8E4M3,
    )


def test_cast_only_bidimensional_specialized_grid_y_overflow():
    """Fall back when the specialized bidimensional launch exceeds CUDA's grid.y limit."""
    # The specialized kernel covers 32 rows per CTA, so this shape would require
    # grid.y=65536. Use the minimum valid N to limit the test's memory footprint.
    run_test_case(
        "CAST_ONLY",
        IDENTITY,
        (32 * 65536, 32),
        (32, 32),
        torch.float16,
        te.DType.kFloat8E4M3,
    )


# Test cases with varying matrix shapes and block shapes
# (OperatorTest_FusedCastMXFP8_Sizes).
@pytest.mark.parametrize("shape", MATRIX_SIZES, ids=get_shape_id)
@pytest.mark.parametrize("block_size", BLOCK_SIZES, ids=get_block_id)
@pytest.mark.parametrize("method,act", METHOD_FUSION_CASES, ids=METHOD_FUSION_IDS)
@pytest.mark.parametrize("swizzled", SWIZZLE_MODES, ids=get_swizzle_id)
def test_sizes(swizzled, method, act, block_size, shape):
    run_test_case(method, act, shape, block_size, torch.bfloat16, te.DType.kFloat8E4M3, swizzled)


# Test cases with varying dtypes (OperatorTest_FusedCastMXFP8_Dtypes).
@pytest.mark.parametrize("in_dtype", IN_DTYPES, ids=get_dtype_id)
@pytest.mark.parametrize("fp8_dtype", FP8_DTYPES, ids=get_fp8_id)
@pytest.mark.parametrize("method,act", METHOD_FUSION_CASES, ids=METHOD_FUSION_IDS)
@pytest.mark.parametrize("swizzled", SWIZZLE_MODES, ids=get_swizzle_id)
def test_dtypes(swizzled, method, act, fp8_dtype, in_dtype):
    run_test_case(method, act, (256, 384), (32, 32), in_dtype, fp8_dtype, swizzled)


# Grouped quantization (nvte_group_quantize / nvte_group_quantize_dbias). Every member's first
# dim is a multiple of 128, which both grouped kernels require. VARYING_LAST_DIM and
# VARYING_BOTH_DIMS members also keep their last dims 128-aligned, as both kernels' per-member
# scale layout assumes. The fused activations have no PyTorch binding; the CuTeDSL path for
# them is covered by tests/cpp/operator/test_cast_mxfp8_grouped.cu run with
# NVTE_ENABLE_CUTEDSL_BACKEND=1.
# (name, shape representation in the config key, per-member shapes)
GROUP_CASES = [
    ("same_both", SAME_BOTH_DIMS, [(256, 512)] * 3),
    ("single_member", SAME_BOTH_DIMS, [(384, 384)]),
    # N is 32- but not 128-divisible, so the rowwise and colwise scales carry zeroed padding.
    ("same_both_n96", SAME_BOTH_DIMS, [(128, 96)] * 2),
    ("varying_first", VARYING_FIRST_DIM, [(128, 256), (384, 256), (256, 256)]),
    ("varying_first_n160", VARYING_FIRST_DIM, [(128, 160), (256, 160)]),
    # Partial 32-element blocks (e.g. N=144) are covered by the C++ grouped tests;
    # the PyTorch MXFP8 quantizer requires dimensions divisible by 32.
    ("varying_last", VARYING_LAST_DIM, [(256, 128), (256, 384), (256, 256)]),
    ("varying_both", VARYING_BOTH_DIMS, [(128, 256), (256, 128), (384, 512)]),
    # Multiple chunks in both dimensions, including a final half-width 128-column strip.
    ("varying_both_multichunk", VARYING_BOTH_DIMS, [(128, 128), (256, 384), (384, 640)]),
    ("varying_first_empty", VARYING_FIRST_DIM, [(128, 256), (0, 256), (384, 256)]),
    ("varying_both_empty", VARYING_BOTH_DIMS, [(128, 128), (0, 256), (256, 384)]),
]
SINGLE_TENSOR_GROUP_CASES = [c for c in GROUP_CASES if c[1] in (SAME_BOTH_DIMS, VARYING_FIRST_DIM)]
get_group_case_id = lambda c: c[0]


def group_dims(members):
    """(logical shape, first_dims, last_dims) of the grouped tensor made of `members`."""
    first_dims = [m for m, _ in members]
    last_dims = [n for _, n in members]
    same_first = len(set(first_dims)) == 1
    same_last = len(set(last_dims)) == 1
    if same_last:
        logical_shape = (sum(first_dims), last_dims[0])
    elif same_first:
        logical_shape = (first_dims[0], sum(last_dims))
    else:
        logical_shape = (1, sum(m * n for m, n in members))
    to_tensor = lambda dims: torch.tensor(dims, dtype=torch.int64, device="cuda")
    return (
        logical_shape,
        None if same_first else to_tensor(first_dims),
        None if same_last else to_tensor(last_dims),
    )


def run_group_quantize(
    members, in_dtype, fp8_dtype, rowwise, columnwise, swizzled, dbias, use_2d_quant
):
    """Quantize the concatenated members; returns (grouped output, dbias or None)."""
    logical_shape, first_dims, last_dims = group_dims(members)
    x, _ = generate_inputs(*logical_shape, in_dtype)
    q = MXFP8Quantizer(
        fp8_dtype=fp8_dtype,
        rowwise=rowwise,
        columnwise=columnwise,
        with_2d_quantization=use_2d_quant,
    )
    q.optimize_for_gemm = swizzled
    if dbias:
        return tex.bgrad_group_quantize(x, q, len(members), first_dims, last_dims)
    return tex.group_quantize(x, q, len(members), first_dims, last_dims), None


def extract_group_quantized_output(out, rowwise, columnwise):
    """Extract the bytes to compare between backends.

    Unlike the single-tensor kernels, both grouped backends zero the scale padding, so the
    whole data and scale buffers are compared.
    Note: we mask the data to fold -0.0 (0x80) into +0.0, because the CuTeDSL implementation
    differs from the CUDA implementation in some cases, but both should be correct.
    """
    parts = {}
    if rowwise:
        d = out.rowwise_data.view(torch.uint8)
        parts["rowwise data"] = d.masked_fill(d == 0x80, 0)
        parts["rowwise scales"] = out.scale_inv.view(torch.uint8).clone()
    if columnwise:
        d = out.columnwise_data.view(torch.uint8)
        parts["colwise data"] = d.masked_fill(d == 0x80, 0)
        parts["colwise scales"] = out.columnwise_scale_inv.view(torch.uint8).clone()
    return parts


def get_group_cfg_key(
    shape_rep, in_dtype, fp8_dtype, rowwise, colwise, swizzled, dbias, use_2d_quant=False
):
    """Mirror of MXFP8GroupQuantConfig::to_key (group_quantize_mxfp8_cutedsl.cuh) for the
    configs reachable from PyTorch (no fused activation)."""
    major, minor = device_compute_capability()
    # swizzled, with_dbias, with_dact, with_act, use_2d_quantization
    flags = (swizzled, dbias, False, False, use_2d_quant)
    return (
        f"cutedsl_group_mxfp8_sm{major * 10 + minor}_{DTYPE_TO_STR[in_dtype]}_"
        f"{FP8_TO_KEY[fp8_dtype]}_{int(rowwise)}_{int(colwise)}_{shape_rep}_"
        + "_".join("1" if f else "0" for f in flags)
        + "_none"
    )


def assert_group_cutedsl_registered(*key_args):
    """Guard against a silent CUDA fallback; see run_test_case."""
    key = get_group_cfg_key(*key_args)
    assert tvm_ffi.get_global_func(key, allow_missing=True) is not None, (
        f"CuTeDSL kernel not registered for {key}; the CuTeDSL backend fell back "
        "to CUDA and this case compared CUDA against itself"
    )


def run_group_test_case(
    members,
    shape_rep,
    block_size,
    in_dtype,
    fp8_dtype,
    swizzled=False,
    dbias=False,
    use_2d_quant=False,
):
    """Assert the CuTeDSL and CUDA grouped backends produce bit-identical outputs, including
    dbias, which both accumulate in the same order."""
    rowwise = block_size[1] != 1
    columnwise = block_size[0] != 1
    args = (members, in_dtype, fp8_dtype, rowwise, columnwise, swizzled, dbias, use_2d_quant)

    set_cutedsl_backend(False)
    out_cuda, dbias_cuda = run_group_quantize(*args)
    cuda_output = extract_group_quantized_output(out_cuda, rowwise, columnwise)

    set_cutedsl_backend(True)
    try:
        out_cutedsl, dbias_cutedsl = run_group_quantize(*args)
        cutedsl_output = extract_group_quantized_output(out_cutedsl, rowwise, columnwise)
    finally:
        set_cutedsl_backend(False)

    assert_group_cutedsl_registered(
        shape_rep, in_dtype, fp8_dtype, rowwise, columnwise, swizzled, dbias, use_2d_quant
    )
    tag = f"group/{members}/{DTYPE_TO_STR[in_dtype]}/{FP8_TO_STR[fp8_dtype]}"
    for name, cuda_bytes in cuda_output.items():
        assert torch.equal(
            cutedsl_output[name], cuda_bytes
        ), f"{tag}: {name} differ between backends"
    if dbias:
        assert torch.equal(
            dbias_cutedsl.view(torch.uint8), dbias_cuda.view(torch.uint8)
        ), f"{tag}: dbias differs between backends"


@pytest.mark.parametrize("case", GROUP_CASES, ids=get_group_case_id)
@pytest.mark.parametrize("block_size", BLOCK_SIZES, ids=get_block_id)
@pytest.mark.parametrize("in_dtype", IN_DTYPES, ids=get_dtype_id)
@pytest.mark.parametrize("fp8_dtype", FP8_DTYPES, ids=get_fp8_id)
def test_group_cast_only(fp8_dtype, in_dtype, block_size, case):
    _, shape_rep, members = case
    run_group_test_case(members, shape_rep, block_size, in_dtype, fp8_dtype)


@pytest.mark.parametrize("case", GROUP_CASES, ids=get_group_case_id)
@pytest.mark.parametrize("block_size", BLOCK_SIZES, ids=get_block_id)
@pytest.mark.parametrize("in_dtype", IN_DTYPES, ids=get_dtype_id)
def test_group_swizzled(in_dtype, block_size, case):
    # FP16 / FP32 varying-last / varying-both groups reach the general kernel's swizzled path.
    _, shape_rep, members = case
    run_group_test_case(
        members, shape_rep, block_size, in_dtype, te.DType.kFloat8E4M3, swizzled=True
    )


@pytest.mark.parametrize("case", SINGLE_TENSOR_GROUP_CASES, ids=get_group_case_id)
@pytest.mark.parametrize("block_size", BLOCK_SIZES, ids=get_block_id)
@pytest.mark.parametrize("in_dtype", IN_DTYPES, ids=get_dtype_id)
@pytest.mark.parametrize("swizzled", SWIZZLE_MODES, ids=get_swizzle_id)
def test_group_dbias(swizzled, in_dtype, block_size, case):
    _, shape_rep, members = case
    run_group_test_case(
        members,
        shape_rep,
        block_size,
        in_dtype,
        te.DType.kFloat8E4M3,
        swizzled=swizzled,
        dbias=True,
    )


@pytest.mark.parametrize("cutedsl", [False, True], ids=["cuda", "cutedsl"])
def test_group_noop(cutedsl):
    """A set cast-noop flag leaves a reused grouped output untouched; a clear one does not."""
    members = [(256, 512)] * 3
    logical_shape, _, _ = group_dims(members)
    x1, x2 = generate_inputs(*logical_shape, torch.bfloat16)
    q = MXFP8Quantizer(fp8_dtype=te.DType.kFloat8E4M3, rowwise=True, columnwise=True)
    set_cutedsl_backend(cutedsl)
    try:
        out = tex.group_quantize(x1, q, len(members), None)
        first = extract_group_quantized_output(out, True, True)
        noop = torch.ones(1, dtype=torch.float32, device="cuda")
        tex.group_quantize(x2, q, len(members), None, noop_flag=noop, output=out)
        skipped = extract_group_quantized_output(out, True, True)
        noop.zero_()
        tex.group_quantize(x2, q, len(members), None, noop_flag=noop, output=out)
        quantized = extract_group_quantized_output(out, True, True)
        expected = extract_group_quantized_output(
            tex.group_quantize(x2, q, len(members), None), True, True
        )
    finally:
        set_cutedsl_backend(False)
    if cutedsl:
        assert_group_cutedsl_registered(
            SAME_BOTH_DIMS, torch.bfloat16, te.DType.kFloat8E4M3, True, True, False, False
        )
    for name, first_bytes in first.items():
        assert torch.equal(skipped[name], first_bytes), f"{name} changed under a set noop flag"
        assert torch.equal(quantized[name], expected[name]), f"{name} wrong under a clear flag"


@pytest.mark.parametrize("case", GROUP_CASES, ids=get_group_case_id)
@pytest.mark.parametrize("block_size", BLOCK_SIZES, ids=get_block_id)
@pytest.mark.parametrize("in_dtype", IN_DTYPES, ids=get_dtype_id)
@pytest.mark.parametrize("swizzled", SWIZZLE_MODES, ids=get_swizzle_id)
def test_group_2d_quantization(swizzled, in_dtype, block_size, case):
    """2D block scaling (one scale per 32x32 block) through the general grouped kernel."""
    _, shape_rep, members = case
    run_group_test_case(
        members,
        shape_rep,
        block_size,
        in_dtype,
        te.DType.kFloat8E4M3,
        swizzled=swizzled,
        use_2d_quant=True,
    )


# Cover the specialized kernels' shapes

SPECIALIZED_PATH_CASES = [
    # G2RRowwise2Lane: the four launch tiers (by output size) on the flat packed-scale view.
    ("g2r_rowwise2lane_tier0", (1024, 4096), ROW, torch.bfloat16, False, 0),
    ("g2r_rowwise2lane_tier1", (4064, 4480), ROW, torch.bfloat16, False, 0),
    ("g2r_rowwise2lane_tier2", (8192, 8192), ROW, torch.bfloat16, False, 0),
    ("g2r_rowwise2lane_tier3", (16384, 8192), ROW, torch.bfloat16, False, 0),
    # Swizzled scales use the 2-D grid instead of the flat view.
    ("g2r_rowwise2lane_swizzled", (4096, 4096), ROW, torch.bfloat16, True, 0),
    # Partial row and column tiles, and scale padding.
    ("g2r_rowwise2lane_swizzled_partial", (160, 384), ROW, torch.bfloat16, True, 0),
    # Row tiles past grid.y's limit spill into grid.z.
    ("g2r_rowwise2lane_swizzled_grid_z", (524352, 128), ROW, torch.bfloat16, True, 0),
    # G2RRowwise1Lane: input only 16-byte aligned, or fp16.
    ("g2r_rowwise1lane_misaligned_bf16", (1024, 4096), ROW, torch.bfloat16, False, 8),
    ("g2r_rowwise1lane_fp16", (1024, 4096), ROW, torch.float16, False, 0),
    # G2RBidim: static N == 2048 / 4096, the wide tile with and without the
    # deep cluster, and the narrow tile (N % 512 != 0).
    ("g2r_bidim_n2048", (256, 2048), BOTH, torch.bfloat16, False, 0),
    ("g2r_bidim_n2048_swizzled", (256, 2048), BOTH, torch.bfloat16, True, 0),
    ("g2r_bidim_n4096_swizzled", (256, 4096), BOTH, torch.bfloat16, True, 0),
    ("g2r_bidim_wide", (256, 6144), BOTH, torch.bfloat16, False, 0),
    ("g2r_bidim_wide_cluster", (4096, 16384), BOTH, torch.bfloat16, False, 0),
    ("g2r_bidim_narrow", (160, 2304), BOTH, torch.bfloat16, False, 0),
    ("g2r_bidim_narrow_swizzled", (160, 2304), BOTH, torch.bfloat16, True, 0),
    # M % 128 != 0: swizzled scale padding.
    ("g2r_bidim_wide_swizzled_pad", (4128, 6144), BOTH, torch.bfloat16, True, 0),
    # G2SBidim: fp16, or bf16 with N % 256 != 0.
    ("g2s_bidim_fp16", (256, 1024), BOTH, torch.float16, False, 0),
    ("g2s_bidim_bf16_n384", (256, 384), BOTH, torch.bfloat16, False, 0),
]


@pytest.mark.parametrize(
    "shape,block_size,in_dtype,swizzled,input_offset",
    [case[1:] for case in SPECIALIZED_PATH_CASES],
    ids=[case[0] for case in SPECIALIZED_PATH_CASES],
)
def test_specialized_kernels(shape, block_size, in_dtype, swizzled, input_offset):
    run_test_case(
        "CAST_ONLY",
        IDENTITY,
        shape,
        block_size,
        in_dtype,
        te.DType.kFloat8E4M3,
        swizzled,
        input_offset,
    )


@pytest.mark.parametrize("shape", [(512, 1024), (512, 768)], ids=get_shape_id)
@pytest.mark.parametrize("block_size", [BOTH, COL], ids=get_block_id)
@pytest.mark.parametrize("swizzled", SWIZZLE_MODES, ids=get_swizzle_id)
def test_silu_fast_reciprocal_rows(monkeypatch, swizzled, block_size, shape):
    """SiLU forward without a table on the register-resident kernel: a thread row takes the
    sigmoid's fast reciprocal only if all its values are at least -80, and -100 changes the result
    on that path. Each 16 columns of a row hold one -100, at another position in each of 16
    consecutive rows, so the row check must read every value. N = 1024 runs 512-column tiles,
    N = 768 256-column tiles."""
    monkeypatch.setenv("NVTE_ACTIVATION_TABLE", "0")
    M, N = shape
    x, _ = generate_inputs(M, N, torch.bfloat16)
    rows = torch.arange(M, device="cuda").unsqueeze(1)
    cols = torch.arange(N, device="cuda")
    x = x.masked_fill(cols % 16 == rows % 16, -100.0)
    silu = next(a for a in ACTIVATIONS if a["name"] == "SiLU")
    run_test_case(
        "CAST_ACT", silu, shape, block_size, torch.bfloat16, te.DType.kFloat8E4M3, swizzled, x=x
    )


# Gated activations (gated_mxfp8.cuh). Input is [M, 2N] = [act | gate]; the forward writes
# [M, N] and the backward, given grad [M, N], writes [M, 2N]. "desc" is the name the activation
# goes by in the config key (GatedActivation in common/util/cutedsl_utils.h). The parameters of
# the parameterized ones are chosen so that their clamps and tanh terms are active on the
# [-2, 2] inputs generate_inputs draws.
GATED_ACTIVATIONS = [
    {"name": "GeGLU", "act": tex.geglu, "dact": tex.dgeglu, "desc": "geglu", "kwargs": {}},
    {"name": "QGeGLU", "act": tex.qgeglu, "dact": tex.dqgeglu, "desc": "qgeglu", "kwargs": {}},
    {"name": "ReGLU", "act": tex.reglu, "dact": tex.dreglu, "desc": "reglu", "kwargs": {}},
    {"name": "SReGLU", "act": tex.sreglu, "dact": tex.dsreglu, "desc": "sreglu", "kwargs": {}},
    {"name": "SwiGLU", "act": tex.swiglu, "dact": tex.dswiglu, "desc": "swiglu", "kwargs": {}},
    {"name": "GLU", "act": tex.glu, "dact": tex.dglu, "desc": "glu", "kwargs": {}},
    {
        "name": "ClampedSwiGLU",
        "act": tex.clamped_swiglu,
        "dact": tex.clamped_dswiglu,
        "desc": "clamped_swiglu",
        "kwargs": {"limit": 1.0, "alpha": 1.702, "glu_linear_offset": 0.5},
    },
    {
        "name": "SiTUGLU",
        "act": tex.situglu,
        "dact": tex.dsituglu,
        "desc": "situglu",
        "kwargs": {"beta1": 1.0, "beta2": 2.0},
    },
]
get_gated_id = lambda a: a["name"]
GATED_DIRECTIONS = [False, True]
# A gate half starting mid swizzle tile (N % 128 != 0) with SKIP_SCALE_BOUNDS=True
GATED_MATRIX_SIZES = MATRIX_SIZES + [(256, 192)]
get_direction_id = lambda is_bwd: "bwd" if is_bwd else "fwd"


def run_on_both_backends(run):
    """Return (CUDA result, CuTeDSL result) of run(), with run() responsible for materializing
    whatever it returns before the backend is switched."""
    set_cutedsl_backend(False)
    cuda_result = run()
    set_cutedsl_backend(True)
    try:
        cutedsl_result = run()
    finally:
        set_cutedsl_backend(False)
    return cuda_result, cutedsl_result


def assert_cutedsl_kernel_registered(key):
    """Guard against a silent CUDA fallback, which would make a cross-backend comparison compare
    CUDA against itself."""
    assert tvm_ffi.get_global_func(key, allow_missing=True) is not None, (
        f"CuTeDSL kernel not registered for {key}; the CuTeDSL backend fell back "
        "to CUDA and this case compared CUDA against itself"
    )


def get_gated_cfg_key(act, in_dtype, fp8_dtype, rowwise, colwise, swizzled, is_bwd):
    """Mirror of MXFP8GatedQuantConfig::to_key (gated_mxfp8_cutedsl.cuh)."""
    major, minor = device_compute_capability()
    flags = (rowwise, colwise, swizzled, is_bwd)
    return (
        f"cutedsl_mxfp8_gated_sm{major * 10 + minor}_{DTYPE_TO_STR[in_dtype]}_"
        f"{FP8_TO_KEY[fp8_dtype]}_"
        + "_".join("1" if f else "0" for f in flags)
        + f"_{act['desc']}"
    )


def fold_nan_block_scales(output, fp8_dtype, swizzled):
    """Fold the E8M0 NaN scale (0xFF) of a rowwise block whose FP8 data is all NaN into 0. The
    block dequantizes to NaN under either scale: CUDA's gated kernels write 0, and the CuTeDSL
    kernels write NaN.
    """
    data = output["rowwise data"]
    fp8 = torch.float8_e4m3fn if fp8_dtype == te.DType.kFloat8E4M3 else torch.float8_e5m2
    M, N = data.shape
    nan_blocks = data.view(fp8).float().isnan().view(M, N // 32, 32).all(dim=2)
    scales = output["rowwise scales"]
    if swizzled:
        mask = torch.zeros_like(scales, dtype=torch.bool)
        mask[:M, : N // 32] = nan_blocks
        nan_blocks = swizzle_mxfp8_scale(mask.shape[0], 32 * mask.shape[1], mask, columnwise=False)
    output["rowwise scales"] = scales.masked_fill(nan_blocks & (scales == 0xFF), 0)


def run_gated_test_case(
    act, is_bwd, shape, block_size, in_dtype, fp8_dtype, swizzled=False, all_bf16_act=False
):
    """Assert the CuTeDSL and CUDA backends produce bit-identical gated activation outputs.
    shape is (M, N): the gated input is [M, 2N]. all_bf16_act fills the act half with every BF16
    bit pattern in turn, specials included; a rowwise block whose data is then all NaN has scale 0
    from CUDA and NaN from CuTeDSL (fold_nan_block_scales).
    """
    M, N = shape
    rowwise = block_size[1] != 1
    columnwise = block_size[0] != 1
    x, _ = generate_inputs(M, 2 * N, in_dtype)
    if all_bf16_act:
        bits = torch.arange(M * N, dtype=torch.int32, device="cuda") % 65536 - 32768
        x[:, :N] = bits.to(torch.int16).view(torch.bfloat16).view(M, N)
    grad, _ = generate_inputs(M, N, in_dtype, seed=1)

    def run():
        q = MXFP8Quantizer(fp8_dtype=fp8_dtype, rowwise=rowwise, columnwise=columnwise)
        q.optimize_for_gemm = swizzled
        if is_bwd:
            out = act["dact"](grad, x, q, **act["kwargs"])
        else:
            out = act["act"](x, q, **act["kwargs"])
        return extract_quantized_output(out, rowwise, columnwise, swizzled)

    cuda_output, cutedsl_output = run_on_both_backends(run)
    assert_cutedsl_kernel_registered(
        get_gated_cfg_key(act, in_dtype, fp8_dtype, rowwise, columnwise, swizzled, is_bwd)
    )
    # The NaN act values form runs of 127, so some rowwise blocks hold no finite value.
    if all_bf16_act and rowwise:
        fold_nan_block_scales(cutedsl_output, fp8_dtype, swizzled)

    layout = "swizzled" if swizzled else "linear"
    tag = (
        f"{act['name']}/{get_direction_id(is_bwd)}/{M}x{N}/{DTYPE_TO_STR[in_dtype]}/"
        f"{FP8_TO_STR[fp8_dtype]}/{layout}"
    )
    for name, cuda_bytes in cuda_output.items():
        assert torch.equal(
            cutedsl_output[name], cuda_bytes
        ), f"{tag}: {name} differ between backends"


@pytest.mark.parametrize("shape", GATED_MATRIX_SIZES, ids=get_shape_id)
@pytest.mark.parametrize("block_size", BLOCK_SIZES, ids=get_block_id)
@pytest.mark.parametrize("act", GATED_ACTIVATIONS, ids=get_gated_id)
@pytest.mark.parametrize("is_bwd", GATED_DIRECTIONS, ids=get_direction_id)
@pytest.mark.parametrize("swizzled", SWIZZLE_MODES, ids=get_swizzle_id)
def test_gated_sizes(swizzled, is_bwd, act, block_size, shape):
    run_gated_test_case(
        act, is_bwd, shape, block_size, torch.bfloat16, te.DType.kFloat8E4M3, swizzled
    )


@pytest.mark.parametrize("in_dtype", IN_DTYPES, ids=get_dtype_id)
@pytest.mark.parametrize("fp8_dtype", FP8_DTYPES, ids=get_fp8_id)
@pytest.mark.parametrize("act", GATED_ACTIVATIONS, ids=get_gated_id)
@pytest.mark.parametrize("is_bwd", GATED_DIRECTIONS, ids=get_direction_id)
@pytest.mark.parametrize("swizzled", SWIZZLE_MODES, ids=get_swizzle_id)
def test_gated_dtypes(swizzled, is_bwd, act, fp8_dtype, in_dtype):
    run_gated_test_case(act, is_bwd, (256, 384), BOTH, in_dtype, fp8_dtype, swizzled)


@pytest.mark.parametrize("in_dtype", IN_DTYPES, ids=get_dtype_id)
@pytest.mark.parametrize("block_size", BLOCK_SIZES, ids=get_block_id)
@pytest.mark.parametrize("act", GATED_ACTIVATIONS, ids=get_gated_id)
def test_gated_swizzled_bwd_tails(act, block_size, in_dtype):
    """Backward with GEMM-swizzled scales for every input dtype and output direction, on a row tail
    and a 128-column tail."""
    run_gated_test_case(act, True, (264, 384), block_size, in_dtype, te.DType.kFloat8E4M3, True)


# 264x288 has a row tail and a 32-column tail, and act values below the sigmoid's fast-reciprocal
# bound in the tail columns.
@pytest.mark.parametrize("shape", [(256, 256), (264, 288)], ids=get_shape_id)
@pytest.mark.parametrize("is_bwd", GATED_DIRECTIONS, ids=get_direction_id)
@pytest.mark.parametrize("swizzled", SWIZZLE_MODES, ids=get_swizzle_id)
def test_gated_swiglu_all_bf16_act_values(swizzled, is_bwd, shape):
    """SwiGLU of every BF16 act value, including those (below the sigmoid's fast-reciprocal
    bound, -inf, NaN) whose sigmoid needs the precise reciprocal."""
    swiglu = next(a for a in GATED_ACTIVATIONS if a["name"] == "SwiGLU")
    run_gated_test_case(
        swiglu,
        is_bwd,
        shape,
        BOTH,
        torch.bfloat16,
        te.DType.kFloat8E4M3,
        swizzled,
        all_bf16_act=True,
    )


# Grouped scaled SwiGLU (group_scaled_swiglu_mxfp8.cuh): input [M, 2H] = [act | gate] and a
# per-token prob give the columnwise MXFP8 of (silu(act) * gate) * prob, [M, H]. Cases are
# (name, member rows, buffer rows M, H); members filling only part of the buffer, as with CUDA
# graphs, leave its tail untouched.
SCALED_SWIGLU_CASES = [
    ("single", [256], 256, 256),
    ("varying_first", [128, 384, 256], 768, 256),
    ("varying_first_empty", [128, 0, 384], 512, 256),
    ("varying_first_partial", [256, 128], 640, 1536),
    # GEMM-swizzled scales need H % 128 == 0, so this one runs with compact scales only.
    ("varying_first_h160", [128, 256], 384, 160),
]
SCALED_SWIGLU_ACTIVATIONS = ["swiglu", "clamped_swiglu"]
get_scaled_swiglu_case_id = lambda c: c[0]


def run_scaled_swiglu_test_case(case, activation, in_dtype, fp8_dtype, swizzled):
    """Assert the CuTeDSL and CUDA backends produce bit-identical grouped scaled SwiGLU outputs.
    FP8 -0.0 (0x80) is folded into +0.0, as in extract_quantized_output.
    """
    _, rows, M, H = case
    if swizzled and H % 128 != 0:
        pytest.skip("GEMM-swizzled scales need H % 128 == 0")
    x = 4.0 * generate_inputs(M, 2 * H, torch.float32)[0]  # Reach past the clamp limit
    x = x.to(in_dtype)
    prob = torch.rand(M, dtype=torch.float32, device="cuda").to(in_dtype)
    first_dims = None if len(rows) == 1 else torch.tensor(rows, dtype=torch.int64, device="cuda")
    tokens = sum(rows)
    num_scales = tokens // 32 * ((H + 127) // 128 * 128)

    def run():
        q = MXFP8Quantizer(fp8_dtype=fp8_dtype, rowwise=False, columnwise=True)
        q.optimize_for_gemm = swizzled
        if activation == "clamped_swiglu":
            out = tex.group_scaled_clamped_swiglu(
                x, prob, q, len(rows), 3.0, 1.702, 1.0, first_dims=first_dims
            )
        else:
            out = tex.group_scaled_swiglu(x, prob, q, len(rows), first_dims=first_dims)
        data = out.columnwise_data.view(torch.uint8).view(-1)[: tokens * H]
        return {
            "colwise data": data.masked_fill(data == 0x80, 0),
            "colwise scales": out.columnwise_scale_inv.view(torch.uint8)
            .view(-1)[:num_scales]
            .clone(),
        }

    cuda_output, cutedsl_output = run_on_both_backends(run)
    major, minor = device_compute_capability()
    assert_cutedsl_kernel_registered(
        f"cutedsl_group_mxfp8_scaled_swiglu_sm{major * 10 + minor}_{DTYPE_TO_STR[in_dtype]}_"
        f"{FP8_TO_KEY[fp8_dtype]}_{'sbd' if first_dims is None else 'vfd'}_{int(swizzled)}_"
        f"{activation}"
    )
    tag = f"{case[0]}/{activation}/{DTYPE_TO_STR[in_dtype]}/{FP8_TO_STR[fp8_dtype]}"
    for name, cuda_bytes in cuda_output.items():
        assert torch.equal(
            cutedsl_output[name], cuda_bytes
        ), f"{tag}: {name} differ between backends"


@pytest.mark.parametrize("case", SCALED_SWIGLU_CASES, ids=get_scaled_swiglu_case_id)
@pytest.mark.parametrize("activation", SCALED_SWIGLU_ACTIVATIONS)
@pytest.mark.parametrize("in_dtype", IN_DTYPES, ids=get_dtype_id)
@pytest.mark.parametrize("fp8_dtype", FP8_DTYPES, ids=get_fp8_id)
@pytest.mark.parametrize("swizzled", SWIZZLE_MODES, ids=get_swizzle_id)
def test_group_scaled_swiglu(swizzled, fp8_dtype, in_dtype, activation, case):
    run_scaled_swiglu_test_case(case, activation, in_dtype, fp8_dtype, swizzled)


OUT_DTYPES = [torch.float32, torch.bfloat16, torch.float16]
DEQUANT_SHAPES = MATRIX_SIZES + [(100, 48)]


# Test cases for dequantization (mirrors C++ test's OperatorTest_DequantizeMXFP8).
# With both data copies present, dequantize reads the rowwise one.
@pytest.mark.parametrize("shape", DEQUANT_SHAPES, ids=get_shape_id)
@pytest.mark.parametrize("block_size", BLOCK_SIZES, ids=get_block_id)
@pytest.mark.parametrize("out_dtype", OUT_DTYPES, ids=get_dtype_id)
@pytest.mark.parametrize("fp8_dtype", FP8_DTYPES, ids=get_fp8_id)
@pytest.mark.parametrize("swizzled", SWIZZLE_MODES, ids=get_swizzle_id)
def test_dequantize(swizzled, fp8_dtype, out_dtype, block_size, shape):
    M, N = shape
    rowwise = block_size[1] != 1
    columnwise = block_size[0] != 1
    x, _ = generate_inputs(M, N, torch.bfloat16)
    set_cutedsl_backend(False)
    q = MXFP8Quantizer(fp8_dtype=fp8_dtype, rowwise=rowwise, columnwise=columnwise)
    q.optimize_for_gemm = swizzled
    qx = q(x)
    out_cuda = qx.dequantize(dtype=out_dtype)

    set_cutedsl_backend(True)
    try:
        out_cutedsl = qx.dequantize(dtype=out_dtype)
    finally:
        set_cutedsl_backend(False)

    major, minor = device_compute_capability()
    key = (
        f"cutedsl_mxfp8_dequant_sm{major * 10 + minor}_{FP8_TO_KEY[fp8_dtype]}_"
        f"{DTYPE_TO_STR[out_dtype]}_{int(rowwise)}_{int(columnwise)}_{int(swizzled)}"
    )
    assert tvm_ffi.get_global_func(key, allow_missing=True) is not None, (
        f"CuTeDSL kernel not registered for {key}; the CuTeDSL backend fell back "
        "to CUDA and this case compared CUDA against itself"
    )
    assert torch.equal(out_cutedsl, out_cuda)
