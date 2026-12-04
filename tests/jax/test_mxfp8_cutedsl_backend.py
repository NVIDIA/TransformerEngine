# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Cross-backend bit-exactness tests for the CuTeDSL MXFP8 quantize kernels, driven from jax."""

# Optional CuTeDSL dependencies must be checked before importing Transformer Engine.
# pylint: disable=wrong-import-position

import ctypes
import os

import jax
import jax.numpy as jnp
import numpy as np
import pytest

tvm_ffi = pytest.importorskip("tvm_ffi")
pytest.importorskip("cutlass")

from utils import assert_allclose

from transformer_engine.common import _get_shared_object_file
from transformer_engine.common.CuTeDSL.cast.mxfp8.group_quantize_mxfp8_common import (
    VARYING_FIRST_DIM,
)
from transformer_engine.common.CuTeDSL.utils import device_compute_capability
from transformer_engine.jax import cpp_extensions as tex
from transformer_engine.jax.cpp_extensions.activation import ActivationParams
from transformer_engine.jax.quantize import (
    QuantizerFactory,
    QuantizeLayout,
    ScaledTensor1x,
    ScalingMode,
    helper,
)

recipe_available, reason_for_no_recipe = helper.is_scaling_mode_supported(
    ScalingMode.MXFP8_1D_SCALING
)

CORE_LIB = ctypes.CDLL(str(_get_shared_object_file("core")))
cutedsl_built = hasattr(CORE_LIB, "nvte_is_cutedsl_backend_built") and bool(
    CORE_LIB.nvte_is_cutedsl_backend_built()
)
cutedsl_enabled = os.environ.get("NVTE_ENABLE_CUTEDSL_BACKEND", "0") != "0"
if not cutedsl_built:
    skip_reason = "Transformer Engine was built without NVTE_WITH_CUTEDSL=1"
elif not cutedsl_enabled:
    skip_reason = "NVTE_ENABLE_CUTEDSL_BACKEND is not set"
else:
    skip_reason = reason_for_no_recipe
pytestmark = pytest.mark.skipif(
    not (recipe_available and cutedsl_built and cutedsl_enabled),
    reason=skip_reason,
)

# CuTeDSL's divisibility assumption strictly requires 32x32 alignment, and the JAX
# MXFP8 scale shapes additionally require 128-alignment for the fused dact paths.
MATRIX_SIZES = [
    (128, 128),
    (256, 1024),
    (512, 512),
    (8192, 7168),
]
# QuantizeLayout.COLWISE is absent on purpose: every quantize wrapper diverts colwise-only to a
# pure-JAX implementation before reaching the FFI (_quantize_dbias_impl, act_lu,
# quantize_dact_dbias), so it cannot exercise the kernels. The colwise-only kernels themselves are
# covered by tests/pytorch/mxfp8/test_mxfp8_cutedsl_backend.py.
Q_LAYOUTS = [QuantizeLayout.ROWWISE, QuantizeLayout.ROWWISE_COLWISE]

# Every activation the CuTeDSL backend implements, as (JAX activation_type, name it goes by
# in the config key). The two differ for qgelu/srelu: JAX spells them quick_gelu/squared_relu
# (ActivationEnum in jax/cpp_extensions/activation.py), the backend uses the C++ spelling
# (Activation in common/util/cutedsl_utils.h). Gated variants go to a separate kernel and are
# covered by GATED_ACTIVATIONS below.
ACTIVATIONS = [
    (("gelu",), "gelu"),
    (("relu",), "relu"),
    (("silu",), "silu"),
    (("quick_gelu",), "qgelu"),
    (("squared_relu",), "srelu"),
]
# CAST_ONLY and CAST_DBIAS apply no activation, so their activation_type is never reached.
NO_ACT = (("gelu",), "none")
METHOD_ACT_CASES = [
    ("CAST_ONLY", *NO_ACT),
    ("CAST_DBIAS", *NO_ACT),
] + [
    (method, act_type, desc)
    for method in ("CAST_ACT", "CAST_DACT", "CAST_DBIAS_DACT")
    for act_type, desc in ACTIVATIONS
]
METHOD_ACT_IDS = [m if d == "none" else f"{m}X{d}" for m, _, d in METHOD_ACT_CASES]

IN_DTYPES = [jnp.float32, jnp.bfloat16, jnp.float16]
FP8_DTYPES = [jnp.float8_e4m3fn, jnp.float8_e5m2]
FP8_TO_KEY = {
    jnp.float8_e4m3fn: "Float8E4M3",
    jnp.float8_e5m2: "Float8E5M2",
}

get_shape_id = lambda s: f"{s[0]}x{s[1]}"
get_layout_id = lambda l: "rowwise" if l == QuantizeLayout.ROWWISE else "bidim"
DTYPE_TO_STR = {
    jnp.float32: "Float32",
    jnp.bfloat16: "BFloat16",
    jnp.float16: "Float16",
}
get_dtype_id = DTYPE_TO_STR.get
FP8_TO_STR = {jnp.float8_e4m3fn: "e4m3", jnp.float8_e5m2: "e5m2"}
get_fp8_id = FP8_TO_STR.get


def set_cutedsl_backend(enabled):
    CORE_LIB.nvte_set_cutedsl_backend(1 if enabled else 0)


@pytest.fixture(scope="module", autouse=True)
def _restore_backend_choice_from_env():
    """Restore the flag that decides the CuTeDSL / CUDA backend choice when this pytest module is done."""
    yield
    flag = os.getenv("NVTE_ENABLE_CUTEDSL_BACKEND")
    set_cutedsl_backend(flag is not None and not flag.startswith("0"))


def generate_inputs(M, N, in_dtype, seed=0):
    keys = jax.random.split(jax.random.PRNGKey(seed), 4)

    def fill(k_value, k_sign):
        # Mirrors InputsFillCase::uniform in fillCase_special (tests/cpp/test_common.cu) where the
        # uniform range is [-2, 1] and we apply a random sign flip
        v = jax.random.uniform(k_value, (M, N), jnp.float32, -2.0, 1.0)
        negate = jax.random.uniform(k_sign, (M, N), jnp.float32, -1.0, 1.0) < 0.0
        return jnp.where(negate, -v, v).astype(in_dtype)

    x = fill(keys[0], keys[1])
    # The activation input is replicated along the -2 axis, one entry per activation
    # in the (possibly gated) activation type.
    act_input = jnp.expand_dims(fill(keys[2], keys[3]), axis=-2)
    return x, act_input


def run_quantize(method, act_type, x, act_input, q_layout, fp8_dtype):
    """Quantize via the public dispatch; returns (scaled_tensor, dbias_or_None)."""
    quantizer = QuantizerFactory.create(
        scaling_mode=ScalingMode.MXFP8_1D_SCALING, q_dtype=fp8_dtype, q_layout=q_layout
    )
    if method == "CAST_ONLY":
        return tex.quantize(x, quantizer=quantizer), None
    if method == "CAST_DBIAS":
        return tex.quantize_dbias(x, quantizer=quantizer)
    if method == "CAST_ACT":
        return tex.act_lu(act_input, act_type, quantizer=quantizer), None
    if method == "CAST_DACT":
        out, _ = tex.quantize_dact_dbias(
            x, act_input, act_type, is_dbias=False, quantizer=quantizer
        )
        return out, None
    if method == "CAST_DBIAS_DACT":
        return tex.quantize_dact_dbias(x, act_input, act_type, is_dbias=True, quantizer=quantizer)
    raise ValueError(f"unknown method {method!r}")


def get_cfg_key(method, act_desc, in_dtype, fp8_dtype, q_layout):
    """Mirror of MXFP8QuantConfig::to_key (quantize_mxfp8_cutedsl.cuh): the name the CuTeDSL backend
    registers its compiled kernel under for this config.
    Used to check if the CuTeDSL implementation is registered
    """
    with_dbias = method in ("CAST_DBIAS", "CAST_DBIAS_DACT")
    with_dact = method in ("CAST_DACT", "CAST_DBIAS_DACT")
    with_act = method == "CAST_ACT"
    desc = "none"
    if with_act:
        desc = act_desc
    elif with_dact:
        desc = f"d{act_desc}"
    # MXFP8 never asks TE/common for an amax, and JAX quantize emits scales in the linear
    # (non-swizzled) layout -- the GEMM swizzle happens later, in JAX (see gemm.swizzled_scale).
    # trailing False is use_2d_quantization; JAX never requests 2D block scaling
    flags = (True, q_layout.has_colwise, False, False, with_dbias, with_dact, with_act, False)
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
        in_dtype == jnp.bfloat16
        and desc in ("gelu", "silu", "dgelu", "dsilu")
        and int(os.getenv("NVTE_ACTIVATION_TABLE") or 0)
    ):
        exact = desc == "dsilu" and int(os.getenv("NVTE_ACTIVATION_TABLE_EXACT_DSILU") or 0)
        key += "_table_exact" if exact else "_table_default"
    return key


def extract_quantized_output(out, dbias):
    """Pull the values to compare between backends onto the host.

    Materializing here is what makes the backend toggle safe: JAX dispatch is
    asynchronous, so the FFI handler that reads the toggle may not have run yet when the
    Python call returns.

    ScaledTensor1x carries scale_inv already trimmed to the unpadded shape (see its
    __post_init__), so there is no uninitialized scale padding to exclude.
    FP8 -0.0 (0x80) is folded into +0.0: both backends round to zero there and may differ only
    in its sign, which training does not depend on.
    """
    tensors = [out] if isinstance(out, ScaledTensor1x) else [out.rowwise_tensor, out.colwise_tensor]
    parts = {}
    for t in tensors:
        name = "colwise" if t.is_colwise else "rowwise"
        data = np.asarray(t.data.view(jnp.uint8))
        parts[f"{name} data"] = np.where(data == 0x80, 0, data).astype(np.uint8)
        parts[f"{name} scales"] = np.asarray(t.scale_inv.view(jnp.uint8))
    return parts, None if dbias is None else np.asarray(dbias)


def run_test_case(method, act_type, act_desc, shape, q_layout, in_dtype, fp8_dtype):
    """Assert the CuTeDSL and CUDA backends produce bit-identical outputs for the
    same input and config.
    """
    M, N = shape
    x, act_input = generate_inputs(M, N, in_dtype)

    set_cutedsl_backend(False)
    cuda_output, dbias_cuda = extract_quantized_output(
        *run_quantize(method, act_type, x, act_input, q_layout, fp8_dtype)
    )

    set_cutedsl_backend(True)
    try:
        cutedsl_output, dbias_cutedsl = extract_quantized_output(
            *run_quantize(method, act_type, x, act_input, q_layout, fp8_dtype)
        )
    finally:
        set_cutedsl_backend(False)

    # Guard against a silent CUDA fallback: every config in the matrix is one the
    # CuTeDSL backend supports, so its kernel must have been registered under the
    # config key. If not, the backend rejected or missed the config and the
    # comparison above was CUDA vs CUDA.
    key = get_cfg_key(method, act_desc, in_dtype, fp8_dtype, q_layout)
    assert tvm_ffi.get_global_func(key, allow_missing=True) is not None, (
        f"CuTeDSL kernel not registered for {key}; the CuTeDSL backend fell back "
        "to CUDA and this case compared CUDA against itself"
    )

    tag = (
        f"{method}/{act_desc}/{get_layout_id(q_layout)}/{M}x{N}/"
        f"{DTYPE_TO_STR[in_dtype]}/{FP8_TO_STR[fp8_dtype]}"
    )
    for name, cuda_bytes in cuda_output.items():
        assert np.array_equal(
            cutedsl_output[name], cuda_bytes
        ), f"{tag}: {name} differ between backends"
    if dbias_cuda is not None:
        # CuTeDSL kernel does dbias reduction in a slightly different order than the CUDA kernel,
        # due to the non-associativity of floating-point addition, this will not be bit-identical.
        assert_allclose(dbias_cutedsl, dbias_cuda, err_msg=f"{tag}: dbias differs between backends")


# Test cases with only cast kernels (mirrors C++ test's OperatorTest_FusedCastMXFP8_CastOnly).
@pytest.mark.parametrize("shape", MATRIX_SIZES, ids=get_shape_id)
@pytest.mark.parametrize("q_layout", Q_LAYOUTS, ids=get_layout_id)
@pytest.mark.parametrize("in_dtype", IN_DTYPES, ids=get_dtype_id)
@pytest.mark.parametrize("fp8_dtype", FP8_DTYPES, ids=get_fp8_id)
def test_cast_only(fp8_dtype, in_dtype, q_layout, shape):
    run_test_case("CAST_ONLY", *NO_ACT, shape, q_layout, in_dtype, fp8_dtype)


# Test cases with varying matrix shapes and quantize layouts
# (OperatorTest_FusedCastMXFP8_Sizes).
@pytest.mark.parametrize("shape", MATRIX_SIZES, ids=get_shape_id)
@pytest.mark.parametrize("q_layout", Q_LAYOUTS, ids=get_layout_id)
@pytest.mark.parametrize("method,act_type,act_desc", METHOD_ACT_CASES, ids=METHOD_ACT_IDS)
def test_sizes(method, act_type, act_desc, q_layout, shape):
    run_test_case(method, act_type, act_desc, shape, q_layout, jnp.bfloat16, jnp.float8_e4m3fn)


# Test cases with varying dtypes (OperatorTest_FusedCastMXFP8_Dtypes).
@pytest.mark.parametrize("in_dtype", IN_DTYPES, ids=get_dtype_id)
@pytest.mark.parametrize("fp8_dtype", FP8_DTYPES, ids=get_fp8_id)
@pytest.mark.parametrize("method,act_type,act_desc", METHOD_ACT_CASES, ids=METHOD_ACT_IDS)
def test_dtypes(method, act_type, act_desc, fp8_dtype, in_dtype):
    run_test_case(
        method,
        act_type,
        act_desc,
        (256, 384),
        QuantizeLayout.ROWWISE_COLWISE,
        in_dtype,
        fp8_dtype,
    )


# JAX's V2 grouped quantize emits GEMM-swizzled scales and supports common last
# dimensions, represented by device row counts even for equal-size groups.
# Varying last dimensions and grouped fused activations are covered
# through the C API / PyTorch, since JAX has no wrappers for those operations.
# (name, shape representation, input shape, optional device-resident row counts)
GROUP_CASES = [
    ("single_member", VARYING_FIRST_DIM, (1, 128, 128), None),
    ("same_both_multichunk", VARYING_FIRST_DIM, (3, 384, 384), None),
    ("varying_first", VARYING_FIRST_DIM, (768, 256), (128, 384, 256)),
    ("varying_first_multichunk", VARYING_FIRST_DIM, (1024, 384), (128, 256, 384, 256)),
    ("varying_first_empty", VARYING_FIRST_DIM, (512, 256), (128, 0, 384)),
]
GROUP_Q_LAYOUTS = [QuantizeLayout.ROWWISE, QuantizeLayout.COLWISE, QuantizeLayout.ROWWISE_COLWISE]


def get_group_cfg_key(shape_rep, in_dtype, fp8_dtype, q_layout):
    """Registry key for the grouped V2 kernel (swizzled 1D scaling, without dbias or activation)."""
    major, minor = device_compute_capability()
    # swizzled, with_dbias, with_dact, with_act, use_2d_quantization
    return (
        f"cutedsl_group_mxfp8_sm{major * 10 + minor}_{DTYPE_TO_STR[in_dtype]}_"
        f"{FP8_TO_KEY[fp8_dtype]}_{int(q_layout.has_rowwise)}_{int(q_layout.has_colwise)}_"
        f"{shape_rep}_1_0_0_0_0_none"
    )


@pytest.mark.parametrize("case", GROUP_CASES, ids=lambda c: c[0])
@pytest.mark.parametrize("q_layout", GROUP_Q_LAYOUTS, ids=lambda l: l.name.lower())
@pytest.mark.parametrize("in_dtype", IN_DTYPES, ids=get_dtype_id)
@pytest.mark.parametrize("fp8_dtype", FP8_DTYPES, ids=get_fp8_id)
def test_group_cast_only(case, q_layout, in_dtype, fp8_dtype):
    """Compare every grouped data/scale byte, including swizzled scales, across backends."""
    name, shape_rep, shape, row_counts = case
    x, _ = generate_inputs(int(np.prod(shape[:-1])), shape[-1], in_dtype)
    x = x.reshape(shape)
    group_sizes = None if row_counts is None else jnp.asarray(row_counts, dtype=jnp.int32)
    n_groups = shape[0] if row_counts is None else len(row_counts)
    quantizer = QuantizerFactory.create(
        scaling_mode=ScalingMode.MXFP8_1D_SCALING,
        q_dtype=fp8_dtype,
        q_layout=q_layout,
        n_groups=n_groups,
    )

    def run():
        out = tex.grouped_quantize(x, quantizer=quantizer, group_sizes=group_sizes)
        # Host materialization completes the FFI call before changing the backend flag.
        return extract_quantized_output(out, None)[0]

    set_cutedsl_backend(False)
    cuda_output = run()
    set_cutedsl_backend(True)
    try:
        cutedsl_output = run()
    finally:
        set_cutedsl_backend(False)

    key = get_group_cfg_key(shape_rep, in_dtype, fp8_dtype, q_layout)
    assert (
        tvm_ffi.get_global_func(key, allow_missing=True) is not None
    ), f"CuTeDSL kernel not registered for {key}; grouped quantization fell back to CUDA"
    for part, cuda_bytes in cuda_output.items():
        assert np.array_equal(cutedsl_output[part], cuda_bytes), (
            f"group/{name}/{get_dtype_id(in_dtype)}/{get_fp8_id(fp8_dtype)}/{q_layout.name}: "
            f"{part} differ between backends"
        )


# Cover the specialized kernels' shapes
# Note that JAX only emits linear scales and passes no noop tensor
SPECIALIZED_CASES = {
    # G2RRowwise2Lane: its four launch tiers (by output size).
    "g2r_rowwise2lane_tier0": ((1024, 4096), QuantizeLayout.ROWWISE, jnp.bfloat16),
    "g2r_rowwise2lane_tier1": ((4064, 4480), QuantizeLayout.ROWWISE, jnp.bfloat16),
    "g2r_rowwise2lane_tier2": ((8192, 8192), QuantizeLayout.ROWWISE, jnp.bfloat16),
    "g2r_rowwise2lane_tier3": ((16384, 8192), QuantizeLayout.ROWWISE, jnp.bfloat16),
    # G2RRowwise1Lane
    "g2r_rowwise1lane_fp16": ((1024, 4096), QuantizeLayout.ROWWISE, jnp.float16),
    # RegisterBidimensional: static N == 2048 / 4096, the wide tile with and without the
    # deep cluster, and the narrow tile (N % 512 != 0).
    "g2r_bidim_n2048": ((256, 2048), QuantizeLayout.ROWWISE_COLWISE, jnp.bfloat16),
    "g2r_bidim_n4096": ((256, 4096), QuantizeLayout.ROWWISE_COLWISE, jnp.bfloat16),
    "g2r_bidim_wide": ((256, 6144), QuantizeLayout.ROWWISE_COLWISE, jnp.bfloat16),
    "g2r_bidim_wide_cluster": ((4096, 16384), QuantizeLayout.ROWWISE_COLWISE, jnp.bfloat16),
    "g2r_bidim_narrow": ((160, 2304), QuantizeLayout.ROWWISE_COLWISE, jnp.bfloat16),
    # SpecializedBidimensional (g2s): fp16, or bf16 with N % 256 != 0.
    "g2s_bidim_fp16": ((256, 1024), QuantizeLayout.ROWWISE_COLWISE, jnp.float16),
    "g2s_bidim_bf16_n384": ((256, 384), QuantizeLayout.ROWWISE_COLWISE, jnp.bfloat16),
}


@pytest.mark.parametrize(
    "shape,q_layout,in_dtype", SPECIALIZED_CASES.values(), ids=SPECIALIZED_CASES.keys()
)
def test_specialized_kernels(shape, q_layout, in_dtype):
    run_test_case("CAST_ONLY", *NO_ACT, shape, q_layout, in_dtype, jnp.float8_e4m3fn)


# Gated activations (gated_mxfp8.cuh), as (JAX activation_type, name in the config key
# (GatedActivation in common/util/cutedsl_utils.h), activation parameters). The clamped SwiGLU
# parameters are chosen so that its clamps are active on the [-2, 2] inputs generate_inputs draws.
GATED_ACTIVATIONS = [
    (("gelu", "linear"), "geglu", {}),
    (("quick_gelu", "linear"), "qgeglu", {}),
    (("relu", "linear"), "reglu", {}),
    (("squared_relu", "linear"), "sreglu", {}),
    (("silu", "linear"), "swiglu", {}),
    (("sigmoid", "linear"), "glu", {}),
    (
        ("clamped_silu", "clamped_linear"),
        "clamped_swiglu",
        {"limit": 1.0, "alpha": 1.702, "glu_linear_offset": 0.5},
    ),
]
GATED_IDS = [desc for _, desc, _ in GATED_ACTIVATIONS]
get_direction_id = lambda is_bwd: "bwd" if is_bwd else "fwd"


def get_gated_cfg_key(act_desc, in_dtype, fp8_dtype, q_layout, is_bwd):
    """Mirror of MXFP8GatedQuantConfig::to_key (gated_mxfp8_cutedsl.cuh)."""
    # JAX quantize emits scales in the linear (non-swizzled) layout
    flags = (True, q_layout.has_colwise, False, is_bwd)
    major, minor = device_compute_capability()
    return (
        f"cutedsl_mxfp8_gated_sm{major * 10 + minor}_{DTYPE_TO_STR[in_dtype]}_"
        f"{FP8_TO_KEY[fp8_dtype]}_"
        + "_".join("1" if f else "0" for f in flags)
        + f"_{act_desc}"
    )


def run_gated_test_case(
    act_type, act_desc, act_kwargs, is_bwd, shape, q_layout, in_dtype, fp8_dtype
):
    """Assert the CuTeDSL and CUDA backends produce bit-identical gated activation outputs.
    shape is (M, N): the gated input is (M, 2, N), [act | gate] along axis -2.
    """
    M, N = shape
    # generate_inputs returns (M, N) and (M, 1, N) draws; stack them into the (M, 2, N) input
    act, gate = generate_inputs(M, N, in_dtype)
    x = jnp.concatenate([jnp.expand_dims(act, axis=-2), gate], axis=-2)
    grad, _ = generate_inputs(M, N, in_dtype, seed=1)
    act_params = ActivationParams.create(act_type, **act_kwargs)

    def run():
        quantizer = QuantizerFactory.create(
            scaling_mode=ScalingMode.MXFP8_1D_SCALING, q_dtype=fp8_dtype, q_layout=q_layout
        )
        if is_bwd:
            out, _ = tex.quantize_dact_dbias(
                grad, x, act_type, is_dbias=False, quantizer=quantizer, act_params=act_params
            )
        else:
            out = tex.act_lu(x, act_type, quantizer=quantizer, act_params=act_params)
        return extract_quantized_output(out, None)[0]

    set_cutedsl_backend(False)
    cuda_output = run()
    set_cutedsl_backend(True)
    try:
        cutedsl_output = run()
    finally:
        set_cutedsl_backend(False)

    key = get_gated_cfg_key(act_desc, in_dtype, fp8_dtype, q_layout, is_bwd)
    assert tvm_ffi.get_global_func(key, allow_missing=True) is not None, (
        f"CuTeDSL kernel not registered for {key}; the CuTeDSL backend fell back "
        "to CUDA and this case compared CUDA against itself"
    )

    tag = (
        f"{act_desc}/{get_direction_id(is_bwd)}/{get_layout_id(q_layout)}/{M}x{N}/"
        f"{DTYPE_TO_STR[in_dtype]}/{FP8_TO_STR[fp8_dtype]}"
    )
    for name, cuda_bytes in cuda_output.items():
        assert np.array_equal(
            cutedsl_output[name], cuda_bytes
        ), f"{tag}: {name} differ between backends"


@pytest.mark.parametrize("shape", MATRIX_SIZES, ids=get_shape_id)
@pytest.mark.parametrize("q_layout", Q_LAYOUTS, ids=get_layout_id)
@pytest.mark.parametrize("act_type,act_desc,act_kwargs", GATED_ACTIVATIONS, ids=GATED_IDS)
@pytest.mark.parametrize("is_bwd", [False, True], ids=get_direction_id)
def test_gated_sizes(is_bwd, act_type, act_desc, act_kwargs, q_layout, shape):
    run_gated_test_case(
        act_type,
        act_desc,
        act_kwargs,
        is_bwd,
        shape,
        q_layout,
        jnp.bfloat16,
        jnp.float8_e4m3fn,
    )


@pytest.mark.parametrize("in_dtype", IN_DTYPES, ids=get_dtype_id)
@pytest.mark.parametrize("fp8_dtype", FP8_DTYPES, ids=get_fp8_id)
@pytest.mark.parametrize("act_type,act_desc,act_kwargs", GATED_ACTIVATIONS, ids=GATED_IDS)
@pytest.mark.parametrize("is_bwd", [False, True], ids=get_direction_id)
def test_gated_dtypes(is_bwd, act_type, act_desc, act_kwargs, fp8_dtype, in_dtype):
    run_gated_test_case(
        act_type,
        act_desc,
        act_kwargs,
        is_bwd,
        (256, 384),
        QuantizeLayout.ROWWISE_COLWISE,
        in_dtype,
        fp8_dtype,
    )
