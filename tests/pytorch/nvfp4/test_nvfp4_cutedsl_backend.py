# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Cross-backend bit-exactness tests for the CuTeDSL NVFP4 quantize kernels, driven from pytorch.

Each case quantizes the same input with the CUDA backend and with the CuTeDSL backend and requires
identical bytes. The CuTeDSL backend picks one of three kernels per call: the register-resident
(g2r) rowwise or rowwise + columnwise kernel when the input is eligible, else the general
TMA-staged (g2s) kernel. Only configs the CuTeDSL backend serves are tested.

Stochastic rounding is checked statistically rather than byte for byte, since the g2r kernels draw
Philox per output block and the CUDA kernel per thread.

The kernels of NVFP4 quantization with the random Hadamard transform (RHT) are checked against
the reference in test_nvfp4_rht_quantize_exact.py. Here they get the stochastic rounding check, the
checks of the amax kernel's workspace (repeated calls, CUDA graphs, concurrent streams) and the
routing of large calls to CUDA.
"""

# pylint: disable=wrong-import-position

import ctypes
import math
import os

import pytest
import torch

tvm_ffi = pytest.importorskip("tvm_ffi")
pytest.importorskip("cutlass")

import transformer_engine.pytorch as te

from transformer_engine.common import _get_shared_object_file
from transformer_engine.common.CuTeDSL.utils import device_compute_capability
from transformer_engine.pytorch import NVFP4Quantizer
from transformer_engine.pytorch.custom_recipes import reference_utils
from transformer_engine.pytorch.custom_recipes.reference_nvfp4 import NVFP4QuantizerRef

recipe_available, reason_for_no_recipe = te.is_nvfp4_available(return_reason=True)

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

NVFP4_BLOCK_SIZE = 16
SEED = 1234

# The CuTeDSL backend takes BF16 input whose flattened dims are multiples of 32.
MATRIX_SIZES = [
    (32, 32),
    (32, 1024),
    (1024, 32),
    (96, 160),
    (128, 128),
    (256, 1024),
    (512, 512),
    (8, 32, 1024),  # rank > 2, flattened to (256, 1024)
    (8192, 7168),
]
# (rowwise, columnwise). The CuTeDSL backend serves row-scaled NVFP4 rowwise only.
DIRECTIONS = [(True, False), (True, True)]

get_shape_id = lambda s: "x".join(str(d) for d in s)
get_direction_id = lambda d: "rowwise-columnwise" if d[1] else "rowwise"
get_fast_math_id = lambda f: "fastmath" if f else "exact"


def set_cutedsl_backend(enabled):
    CORE_LIB.nvte_set_cutedsl_backend(1 if enabled else 0)


@pytest.fixture(autouse=True)
def _restore_backend_choice_from_env():
    """Start each test from the environment's choice of the CuTeDSL / CUDA backend, which the
    tests that compare the two change, and restore it after."""
    set_cutedsl_backend(cutedsl_enabled)
    yield
    set_cutedsl_backend(cutedsl_enabled)


def flat_dims(shape):
    return int(torch.tensor(shape[:-1]).prod()), shape[-1]


def generate_input(shape, seed=SEED):
    """Uniform noise scaled by a random power of two per 16-element block, so neighbouring blocks
    get different E4M3 scales."""
    rows, cols = flat_dims(shape)
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.empty(rows, cols, device="cuda").uniform_(-6.0, 6.0, generator=g)
    exponents = torch.randint(
        -6, 7, (rows, cols // NVFP4_BLOCK_SIZE, 1), device="cuda", generator=g
    )
    x = (x.view(rows, -1, NVFP4_BLOCK_SIZE) * torch.exp2(exponents.float())).view(rows, cols)
    return x.to(torch.bfloat16).view(shape)


def generate_e2m1_input(rows, cols):
    """E2M1 values with a 6.0 in every 16-element block, which makes the encode coefficient exactly
    1.0 and stochastic rounding exact, so the backends must agree byte for byte. 32 random rows
    are repeated down the matrix, so no full-size temporary is needed."""
    e2m1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device="cuda")
    e2m1 = torch.cat([-e2m1[1:], e2m1])
    g = torch.Generator(device="cuda").manual_seed(SEED)
    x = e2m1[torch.randint(0, len(e2m1), (32, cols), device="cuda", generator=g)]
    x[:, ::NVFP4_BLOCK_SIZE] = 6.0
    return x.to(torch.bfloat16).repeat(rows // 32, 1)


def make_quantizer(rowwise, columnwise, row_scaled=False, stochastic_rounding=False):
    return NVFP4Quantizer(
        rowwise=rowwise,
        columnwise=columnwise,
        row_scaled_nvfp4=row_scaled,
        stochastic_rounding=stochastic_rounding,
    )


def quantize(quantizer, x, noop_flag=None, out=None):
    # Stochastic rounding draws its Philox seed from the default CUDA generator.
    torch.cuda.manual_seed(SEED)
    if out is None:
        out = quantizer.make_empty(x.shape, dtype=x.dtype, device="cuda")
    return out.quantize_(x, noop_flag=noop_flag)


def get_cfg_key(stochastic_rounding, fast_math, row_scaled, columnwise, rht=None):
    """Mirror of NVFP4QuantConfig::to_key (quantize_transpose_nvfp4_cutedsl.cuh). For the RHT cast,
    rht = (rowwise, swizzled scales), default (True, True); columnwise is in flags."""
    major, minor = device_compute_capability()
    flags = (stochastic_rounding, fast_math, row_scaled, columnwise)
    key = f"cutedsl_nvfp4_sm{major * 10 + minor}_" + "_".join("1" if f else "0" for f in flags)
    if rht is not None:
        key += "_rht_" + "_".join("1" if f else "0" for f in rht)
    return key


def extract_quantized_output(out, shape, rowwise, columnwise):
    """The bytes both backends must agree on. Scale padding is not written, so only the valid
    region of the scales is taken, after GEMM-swizzled scales are put back in row-major order."""
    rows, cols = flat_dims(shape)
    swizzled = out._with_gemm_swizzled_scales
    recover = NVFP4QuantizerRef._recover_swizzled_scales
    parts = {}
    if rowwise:
        parts["rowwise data"] = out._rowwise_data.view(torch.uint8).clone()
        scales = recover(
            swizzled, out._rowwise_scale_inv.view(torch.uint8), rows, cols, NVFP4_BLOCK_SIZE
        )
        parts["rowwise scales"] = scales[:rows, : cols // NVFP4_BLOCK_SIZE].clone()
        parts["rowwise amax"] = out._amax_rowwise.clone()
    if columnwise:
        parts["columnwise data"] = out._columnwise_data.view(torch.uint8).clone()
        scales = recover(
            swizzled, out._columnwise_scale_inv.view(torch.uint8), cols, rows, NVFP4_BLOCK_SIZE
        )
        parts["columnwise scales"] = scales[:cols, : rows // NVFP4_BLOCK_SIZE].clone()
        parts["columnwise amax"] = out._amax_columnwise.clone()
    return parts


def run_test_case(shape, rowwise, columnwise, row_scaled=False, x=None, stochastic_rounding=False):
    """Assert the CuTeDSL and CUDA backends produce bit-identical outputs for the same input."""
    if x is None:
        x = generate_input(shape)
    fast_math = os.environ.get("NVTE_USE_FAST_MATH", "0") == "1"
    quantizer = make_quantizer(rowwise, columnwise, row_scaled, stochastic_rounding)

    set_cutedsl_backend(False)
    out_cuda = quantize(quantizer, x)
    cuda_output = extract_quantized_output(out_cuda, shape, rowwise, columnwise)

    set_cutedsl_backend(True)
    try:
        out_cutedsl = quantize(quantizer, x)
        cutedsl_output = extract_quantized_output(out_cutedsl, shape, rowwise, columnwise)
    finally:
        set_cutedsl_backend(False)

    # Guard against a silent CUDA fallback, which would compare CUDA against itself.
    key = get_cfg_key(stochastic_rounding, fast_math, row_scaled, columnwise)
    assert (
        tvm_ffi.get_global_func(key, allow_missing=True) is not None
    ), f"CuTeDSL kernel not registered for {key}; the backend fell back to CUDA"

    tag = f"{get_shape_id(shape)}/{get_direction_id((rowwise, columnwise))}"
    for name, cuda_bytes in cuda_output.items():
        assert torch.equal(cutedsl_output[name], cuda_bytes), f"{tag}: {name} differ"


@pytest.mark.parametrize("shape", MATRIX_SIZES, ids=get_shape_id)
@pytest.mark.parametrize("direction", DIRECTIONS, ids=get_direction_id)
@pytest.mark.parametrize("fast_math", [False, True], ids=get_fast_math_id)
def test_cast(fast_math, direction, shape, monkeypatch):
    monkeypatch.setenv("NVTE_USE_FAST_MATH", "1" if fast_math else "0")
    run_test_case(shape, *direction)


@pytest.mark.parametrize("fast_math", [False, True], ids=get_fast_math_id)
def test_row_scaled(fast_math, monkeypatch):
    monkeypatch.setenv("NVTE_USE_FAST_MATH", "1" if fast_math else "0")
    run_test_case((256, 1024), True, False, row_scaled=True)


@pytest.mark.parametrize("direction", DIRECTIONS, ids=get_direction_id)
@pytest.mark.parametrize("kind", ["zero-blocks", "negative-zero-blocks", "all-zero"])
def test_zero_blocks(kind, direction):
    """Zero block amaxes (and, for all-zero, a zero global amax) hit the clamped reciprocal;
    negative zero checks the sign of zero survives the scaling multiply as in CUDA."""
    shape = (256, 1024)
    if kind == "all-zero":
        x = torch.zeros(shape, dtype=torch.bfloat16, device="cuda")
    else:
        x = generate_input(shape)
        x.view(-1, NVFP4_BLOCK_SIZE)[::3].fill_(-0.0 if kind == "negative-zero-blocks" else 0.0)
    run_test_case(shape, *direction, x=x)


@pytest.mark.parametrize("direction", DIRECTIONS, ids=get_direction_id)
def test_unaligned_input_uses_g2s(direction):
    """A 16-byte-aligned input is not eligible for the g2r kernels' 32-byte loads, so the g2s
    kernel serves it."""
    shape = (256, 384)
    rows, cols = shape
    buffer = torch.empty(rows * cols + 8, dtype=torch.bfloat16, device="cuda")
    x = buffer[8:].view(shape)
    x.copy_(generate_input(shape))
    assert x.data_ptr() % 32 == 16
    run_test_case(shape, *direction, x=x)


def test_rowwise_g2r_grid_y_overflow_uses_g2s():
    """The rowwise g2r kernel covers 4 rows per CTA, so this shape needs grid.y = 65536 and the
    g2s kernel must serve it."""
    run_test_case((4 * 65536, 32), True, False)


def test_bidimensional_g2r_grid_y_overflow_uses_g2s():
    """The rowwise + columnwise g2r kernel covers 64 rows per CTA, so this shape needs
    grid.y = 65536 and the g2s kernel must serve it."""
    run_test_case((64 * 65536, 32), True, True)


@pytest.mark.skipif(
    device_compute_capability()[0] != 10, reason="CuTeDSL stochastic rounding needs SM 10.x"
)
def test_rowwise_g2r_stochastic_rounding_under_int32_limit():
    """Under stochastic rounding the rowwise g2r kernel takes inputs under 2**31 elements. This
    one is just under, so the g2r kernel serves it, while its bf16 byte offsets pass 2**31."""
    rows, cols = 65536, 32768 - 32
    x = generate_e2m1_input(rows, cols)
    run_test_case((rows, cols), True, False, x=x, stochastic_rounding=True)


@pytest.mark.skipif(
    device_compute_capability()[0] != 10, reason="CuTeDSL stochastic rounding needs SM 10.x"
)
def test_rowwise_g2r_stochastic_rounding_int32_overflow_uses_g2s():
    """Under stochastic rounding the rowwise g2r kernel uses 32-bit row strides and takes only
    inputs under 2**31 elements, so the g2s kernel must serve this one."""
    rows, cols = 65536 + 32, 32768
    x = generate_e2m1_input(rows, cols)
    run_test_case((rows, cols), True, False, x=x, stochastic_rounding=True)


@pytest.mark.parametrize("flag_is_set", [True, False], ids=["noop-set", "noop-clear"])
def test_cast_noop_flag(flag_is_set):
    """With the noop flag set the kernel must leave the output untouched."""
    shape = (256, 1024)
    quantizer = make_quantizer(True, False)
    x = generate_input(shape)
    flag = torch.full((1,), 1.0 if flag_is_set else 0.0, dtype=torch.float32, device="cuda")

    set_cutedsl_backend(True)
    try:
        expected = extract_quantized_output(quantize(quantizer, x), shape, True, False)
        out = quantize(quantizer, generate_input(shape, seed=SEED + 1))
        before = extract_quantized_output(out, shape, True, False)
        quantize(quantizer, x, noop_flag=flag, out=out)
        after = extract_quantized_output(out, shape, True, False)
    finally:
        set_cutedsl_backend(False)

    reference = before if flag_is_set else expected
    for name in ("rowwise data", "rowwise scales"):
        assert torch.equal(after[name], reference[name]), f"{name} differ"


# Edges of the tile walk of the CuTeDSL RHT cast's SR kernel (stochastic rounding, GEMM-swizzled
# scales), in 64x128 tiles per SM and tiles more: past three and four resident CTAs per SM, the
# first claimed tile, and both sides of 16 tiles per SM (four warp groups per CTA).
RHT_SR_WALK_EDGES = {
    "rht-swizzled-3-tiles-per-sm-plus-1": (3, 1),
    "rht-swizzled-4-tiles-per-sm-plus-1": (4, 1),
    "rht-swizzled-8-tiles-per-sm-plus-1": (8, 1),
    "rht-swizzled-16-tiles-per-sm-minus-1": (16, -1),
    "rht-swizzled-16-tiles-per-sm": (16, 0),
}


@pytest.mark.skipif(
    device_compute_capability()[0] != 10, reason="CuTeDSL stochastic rounding needs SM 10.x"
)
@pytest.mark.parametrize("direction", DIRECTIONS, ids=get_direction_id)
@pytest.mark.parametrize(
    "kernel",
    [
        "g2r",
        "g2s-unaligned",
        "g2s-fastmath",
        # The RHT with compact or GEMM-swizzled scales, on fewer 64x128 tiles than the resident
        # CTAs, on several times as many (waves), on 16 tiles per SM and 8 more (warp groups), and
        # at the edges of the SR kernel's tile walk
        "rht",
        "rht-swizzled",
        "rht-waves",
        "rht-swizzled-waves",
        "rht-warp-groups",
        "rht-swizzled-warp-groups",
        *RHT_SR_WALK_EDGES,
    ],
)
def test_stochastic_rounding(kernel, direction, monkeypatch):
    """Every 16-element block holds one exact 6.0, which makes the encode coefficient exactly 1.0,
    and the other elements are 2.75: 3/4 of the way from 2 to 3 on the E2M1 grid. Correct
    stochastic rounding sends them to 3 with probability 0.75 and is deterministic for a fixed
    seed. The g2s cases force the g2s kernel with a 16-byte-aligned input or fast math. With the
    RHT, the scales and amaxes of random input also equal those of round to nearest."""
    rowwise, columnwise = direction
    fast_math = kernel == "g2s-fastmath"
    monkeypatch.setenv("NVTE_USE_FAST_MATH", "1" if fast_math else "0")
    shape = (256, 1024)
    sms = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
    if kernel.endswith("-waves"):
        shape = (2048, 8192)
    elif kernel.endswith("-warp-groups"):
        shape = (64 * (2 * sms + 1), 1024)
    elif kernel in RHT_SR_WALK_EDGES:
        per_sm, more = RHT_SR_WALK_EDGES[kernel]
        shape = (64 * (per_sm * sms + more), 128)
    offset = 8 if kernel == "g2s-unaligned" else 0
    x = torch.full((shape[0] * shape[1] + offset,), 2.75, dtype=torch.bfloat16, device="cuda")
    x = x[offset:].view(shape)
    assert x.data_ptr() % 32 == 2 * offset
    x[::NVFP4_BLOCK_SIZE, :] = 6.0
    x[:, ::NVFP4_BLOCK_SIZE] = 6.0
    # Where the SR kernel widens the rows in tensor memory (SM 10.3 and 10.7), a
    # zero in column 1 sends the rows that hold it to its shared-memory path.
    x[:, 1] = 0.0
    probe = x == 2.75
    quantizer = make_quantizer(rowwise, columnwise, stochastic_rounding=True)
    rht = kernel.startswith("rht")
    swizzled = kernel.startswith("rht-swizzled")
    if rht:
        quantizer = make_rht_quantizer(rowwise, columnwise, swizzled, stochastic_rounding=True)
        # The columnwise output, the RHT's, takes its own input.
        x_col, probe_col = rht_columnwise_probe_input(quantizer, shape)
    else:
        x_col, probe_col = x, probe.T.contiguous()

    set_cutedsl_backend(True)
    try:
        out = extract_quantized_output(quantize(quantizer, x), shape, rowwise, columnwise)
        out_again = extract_quantized_output(quantize(quantizer, x), shape, rowwise, columnwise)
        if rht and columnwise:
            for o in (out, out_again):
                o["columnwise data"] = extract_quantized_output(
                    quantize(quantizer, x_col), shape, rowwise, columnwise
                )["columnwise data"]
        if rht:
            # Stochastic rounding changes only the data: scales and amaxes equal round to nearest's.
            x_rand = generate_input(shape)
            rn_quantizer = make_rht_quantizer(rowwise, columnwise, swizzled)
            sr = extract_quantized_output(quantize(quantizer, x_rand), shape, rowwise, columnwise)
            rn = extract_quantized_output(
                quantize(rn_quantizer, x_rand), shape, rowwise, columnwise
            )
            for name in sr:
                if "data" not in name:
                    assert torch.equal(sr[name], rn[name]), f"{name}: differs from round to nearest"
    finally:
        set_cutedsl_backend(False)
    key = get_cfg_key(True, fast_math, False, columnwise, rht=(rowwise, swizzled) if rht else None)
    assert tvm_ffi.get_global_func(key, allow_missing=True) is not None, key

    masks = {"rowwise data": probe}
    if columnwise:
        masks["columnwise data"] = probe_col
    for name, mask in masks.items():
        assert torch.equal(out[name], out_again[name]), f"{name}: not deterministic"
        data = out[name]
        nibbles = torch.stack([data & 0xF, data >> 4], dim=-1).flatten()[mask.flatten()]
        # E2M1 codes 4 and 5 are 2.0 and 3.0.
        assert bool(((nibbles == 4) | (nibbles == 5)).all()), f"{name}: probe outside {{2, 3}}"
        up_fraction = (nibbles == 5).float().mean().item()
        assert abs(up_fraction - 0.75) < 0.02, f"{name}: rounded up {up_fraction:.4f}, not 0.75"


def _philox4x32(key, counter, rounds):
    """Plain Philox4x32 (curanddx's philox4x32_native_state)."""
    mask = 0xFFFFFFFF
    k0, k1 = key
    c = list(counter)
    # Same magic numbers as philox_rng.py
    PHILOX_W32_0 = 0x9E3779B9
    PHILOX_W32_1 = 0xBB67AE85
    PHILOX_M4x32_0 = 0xD2511F53
    PHILOX_M4x32_1 = 0xCD9E8D57
    for r in range(rounds):
        if r > 0:
            k0, k1 = (k0 + PHILOX_W32_0) & mask, (k1 + PHILOX_W32_1) & mask
        p0, p1 = PHILOX_M4x32_0 * c[0], PHILOX_M4x32_1 * c[2]
        c = [(p1 >> 32) ^ c[1] ^ k0, p1 & mask, (p0 >> 32) ^ c[3] ^ k1, p0 & mask]
    return c


def test_block_philox_matches_philox4x32():
    """The g2r kernels' per-block draw is plain Philox4x32 of the counter
    {offset_lo, offset_hi, subsequence_lo, subsequence_hi} with key = seed, where
    subsequence_hi = logical_hi ^ hi(offset_lo * M0) ^ seed_hi (philox_rng.py)."""
    # pylint: disable=import-outside-toplevel
    import cutlass
    from cutlass import cute, Int32, Uint32, Uint64
    from cutlass.cute.runtime import from_dlpack
    from transformer_engine.common.CuTeDSL import philox_rng

    if not philox_rng.BLOCK_PHILOX_FOLD_SUPPORTED:
        pytest.skip("the per-block draw needs at least 3 Philox rounds")

    @cute.kernel
    def draw_kernel(mIn: cute.Tensor, mOut: cute.Tensor):
        t, _, _ = cute.arch.thread_idx()
        word = []
        for i in cutlass.range_constexpr(6):
            word.append(Uint32(mIn[t, i]))
        seed = Uint64(word[0]) | (Uint64(word[1]) << Uint64(32))
        offset = Uint64(word[2]) | (Uint64(word[3]) << Uint64(32))
        fold = philox_rng.make_block_philox_fold(
            philox_rng.make_block_philox(seed, offset), word[4]
        )
        draw = philox_rng.block_philox_draws([word[5]], fold)[0]
        for i in cutlass.range_constexpr(4):
            mOut[t, i] = Int32(draw[i])

    @cute.jit
    def draw(mIn: cute.Tensor, mOut: cute.Tensor):
        draw_kernel(mIn, mOut).launch(grid=[1, 1, 1], block=[mIn.shape[0], 1, 1])

    generator = torch.Generator().manual_seed(SEED)
    words = torch.randint(0, 2**32, (128, 6), dtype=torch.int64, generator=generator)
    words[0] = 0
    words[1] = 2**32 - 1
    draws = torch.zeros((128, 4), dtype=torch.int32, device="cuda")
    draw(from_dlpack(words.to(torch.int32).cuda()), from_dlpack(draws))

    for row, out in zip(words.tolist(), draws.cpu().tolist()):
        seed_lo, seed_hi, offset_lo, offset_hi, sub_lo, logical_hi = row
        sub_hi = logical_hi ^ ((offset_lo * 0xD2511F53) >> 32) ^ seed_hi
        expected = _philox4x32(
            (seed_lo, seed_hi), (offset_lo, offset_hi, sub_lo, sub_hi), philox_rng.NUM_PHILOX_ROUNDS
        )
        assert [w & 0xFFFFFFFF for w in out] == expected, f"draw for {row}"


# The CuTeDSL RHT kernels serve SM 10.x only; elsewhere the call stays on CUDA.
requires_rht_cutedsl = pytest.mark.skipif(
    device_compute_capability()[0] != 10, reason="the CuTeDSL RHT kernels need SM 10.x"
)


def make_rht_quantizer(rowwise, columnwise, swizzled_scales=False, stochastic_rounding=False):
    quantizer = NVFP4Quantizer(
        rowwise=rowwise,
        columnwise=columnwise,
        with_rht=True,
        with_post_rht_amax=True,
        stochastic_rounding=stochastic_rounding,
    )
    quantizer.optimize_for_gemm = swizzled_scales
    return quantizer


def rht_columnwise_probe_input(quantizer, shape):
    """An input whose 16-element blocks of the columnwise output, after the transform, each hold
    one 6.0 and fifteen 2.75s, and the mask of the 2.75s in that output."""
    rows, cols = shape
    # The columnwise output quantizes v @ rht_matrix for each 16-row block v of a column. The
    # matrix is orthogonal and this v is exact in BF16, so the transform returns y exactly.
    rht = quantizer.rht_matrix.double()
    y = torch.full((NVFP4_BLOCK_SIZE,), 2.75, dtype=torch.float64, device="cuda")
    y[0] = 6.0
    v = (y @ rht.T).to(torch.bfloat16)
    assert torch.equal(v.double() @ rht, y)
    x = v.repeat(rows // NVFP4_BLOCK_SIZE)[:, None].expand(shape).contiguous()
    probe = torch.arange(rows, device="cuda") % NVFP4_BLOCK_SIZE != 0
    return x, probe.expand(cols, rows)


# Waves of the CUDA kernel's grid above which RN calls with both outputs and compact scales stay on
# CUDA, on SM 10.x (lower on SM 10.7).
COMPACT_SCALES_MIN_WAVES = 2.5
COMPACT_SCALES_MIN_WAVES_SM107 = 1.45


@requires_rht_cutedsl
@pytest.mark.parametrize(
    "direction,swizzled_scales,stochastic_rounding,waves,cutedsl",
    [
        ((True, True), True, False, "many", True),
        ((True, True), False, False, "above", False),
        ((True, True), False, False, "below", True),
        ((True, False), False, False, "above", True),
        ((False, True), False, False, "above", True),
        ((True, True), False, True, "above", True),
        ((True, True), True, True, "many", True),
    ],
    ids=[
        "swizzled-many",
        "compact-above",
        "compact-below",
        "rowwise-compact-above",
        "columnwise-compact-above",
        "stochastic-compact-above",
        "stochastic-swizzled-many",
    ],
)
def test_rht_many_waves_use_cuda(direction, swizzled_scales, stochastic_rounding, waves, cutedsl):
    """A call with compact scales whose CUDA grid of 128x1024 tiles covers the SMs more times than
    the threshold stays on CUDA without a report if it rounds to nearest and has both outputs.
    Fewer waves, one output, or stochastic rounding stay on CuTeDSL, and so do GEMM-swizzled
    scales at many waves. A call on CuTeDSL runs the general kernel, or with GEMM-swizzled scales
    at many waves a bidimensional kernel (the SR one under stochastic rounding)."""
    if device_compute_capability() == (10, 7):
        min_waves = COMPACT_SCALES_MIN_WAVES_SM107
    else:
        min_waves = COMPACT_SCALES_MIN_WAVES
    rows = 16384
    sms = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
    if waves == "many":
        col_tiles = 18432 // 128
    else:
        col_tiles = math.ceil((math.floor(min_waves * sms) + 1) / (rows // 1024))
        col_tiles -= waves == "below"
    shape = (rows, 128 * col_tiles)
    quantizer = make_rht_quantizer(*direction, swizzled_scales, stochastic_rounding)
    x = generate_input(shape)
    quantize(quantizer, x)  # compile outside the profile
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
        quantize(quantizer, x)
    names = [event.name for event in prof.events()]
    # Any of the CuTeDSL RHT cast kernels (NVFP4QuantizeRHT*Kernel); the amax kernel does not match.
    assert any("NVFP4QuantizeRHT" in name for name in names) == cutedsl
    # GEMM-swizzled scales at many waves take the bidimensional kernels (the SR one under
    # stochastic rounding, with four warp groups per CTA); compact scales take the general kernel.
    kernel = (
        "NVFP4QuantizeRHTBidimensionalG2SKernel"
        if swizzled_scales
        else "NVFP4QuantizeRHTGeneralG2SKernel"
    )
    if swizzled_scales and stochastic_rounding:
        kernel = "NVFP4QuantizeRHTBidimensionalSRG2SKernel4WarpGroups"
    assert any(kernel in name for name in names) == cutedsl
    assert any("row_col_rht_gemm_device" in name for name in names) != cutedsl


RHT_DIRECTIONS = [(True, False), (False, True), (True, True)]

get_rht_direction_id = lambda d: "-".join(n for n, f in zip(("rowwise", "columnwise"), d) if f)


def amax_bits(out):
    """The amaxes of a quantized output as int32 bits, so NaN and the sign of zero compare too."""
    amaxes = {"rowwise amax": out._amax_rowwise, "columnwise amax": out._amax_columnwise}
    return {name: a.view(torch.int32).clone() for name, a in amaxes.items() if a is not None}


def rht_amax_bits(quantizer, x, out=None):
    """The amaxes the RHT quantizer computes for x. Also assert that the CuTeDSL RHT amax kernel was
    registered, so the CUDA kernels did not serve it."""
    out = quantize(quantizer, x, out=out)
    major, minor = device_compute_capability()
    flags = (out._amax_rowwise is not None, out._amax_columnwise is not None)
    key = f"cutedsl_nvfp4_rht_amax_sm{major * 10 + minor}_" + "_".join(
        "1" if f else "0" for f in flags
    )
    assert tvm_ffi.get_global_func(key, allow_missing=True) is not None, key
    return amax_bits(out)


def reference_amax_bits(quantizer, x):
    """The amaxes of x and of RHT(X^T) from the reference quantizer, as amax_bits gives them."""
    ref = NVFP4QuantizerRef(
        dtype=reference_utils.Fp4Formats.E2M1,
        rowwise=quantizer.rowwise_usage,
        columnwise=quantizer.columnwise_usage,
        with_rht=True,
    ).quantize(x)
    amaxes = {
        "rowwise amax": ref.global_amax_row if quantizer.rowwise_usage else None,
        "columnwise amax": ref.global_amax_col if quantizer.columnwise_usage else None,
    }
    return {name: a.view(torch.int32).clone() for name, a in amaxes.items() if a is not None}


def assert_same_bits(got, expected, tag):
    assert got.keys() == expected.keys(), tag
    for name, bits in expected.items():
        assert torch.equal(got[name], bits), f"{tag}: {name} {got[name]} != {bits}"


@requires_rht_cutedsl
@pytest.mark.parametrize("direction", RHT_DIRECTIONS, ids=get_rht_direction_id)
def test_rht_amax_eager(direction):
    """Eager calls into the same output, the second with smaller amaxes, each give their own amaxes:
    nothing of a call is left for the next."""
    shape = (1024, 2048)
    quantizer = make_rht_quantizer(*direction)
    inputs = [generate_input(shape), generate_input(shape, seed=SEED + 1) * 2.0**-8]
    out = quantizer.make_empty(shape, dtype=torch.bfloat16, device="cuda")
    for x in inputs + inputs:
        assert_same_bits(
            rht_amax_bits(quantizer, x, out=out),
            reference_amax_bits(quantizer, x),
            get_rht_direction_id(direction),
        )


@requires_rht_cutedsl
@pytest.mark.parametrize("direction", RHT_DIRECTIONS, ids=get_rht_direction_id)
def test_rht_amax_cuda_graph(direction):
    """A captured RHT quantize gives each replay the amaxes of an eager call."""
    shape = (1024, 2048)
    quantizer = make_rht_quantizer(*direction)
    inputs = [generate_input(shape, seed=SEED + i) * 2.0 ** (-4 * i) for i in range(3)]
    expected = [rht_amax_bits(quantizer, x) for x in inputs]
    x_static = inputs[0].clone()
    out = quantizer.make_empty(shape, dtype=torch.bfloat16, device="cuda")
    # Compile and load the kernels before the capture.
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        out.quantize_(x_static)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out.quantize_(x_static)
    for i in (1, 0, 2, 2, 1):
        x_static.copy_(inputs[i])
        graph.replay()
        assert_same_bits(amax_bits(out), expected[i], f"replay of input {i}")


@requires_rht_cutedsl
def test_rht_amax_cuda_graph_many_calls():
    """Graphs with more captured calls than one workspace chunk holds, captured one after another,
    give each call the amaxes of an eager call."""
    shape, calls = (64, 128), 1100
    quantizer = make_rht_quantizer(True, True)
    outs = [quantizer.make_empty(shape, dtype=torch.bfloat16, device="cuda") for _ in range(calls)]
    for capture in range(2):
        scale = 2.0 ** (-8 * capture)
        x = generate_input((calls * shape[0], shape[1]), seed=SEED + capture) * scale
        inputs = x.split(shape[0])
        expected = [rht_amax_bits(quantizer, x_i) for x_i in inputs]
        # Compile and load the kernels before the capture.
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            outs[0].quantize_(inputs[0])
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for x_i, out in zip(inputs, outs):
                out.quantize_(x_i)
        graph.replay()
        for i, out in enumerate(outs):
            assert_same_bits(amax_bits(out), expected[i], f"capture {capture}, call {i}")
        # The next capture may take this graph's workspace slots.
        del graph
        torch.cuda.synchronize()


@requires_rht_cutedsl
def test_rht_amax_concurrent_streams():
    """Calls on two streams at once each give the amaxes of an eager call on the default stream."""
    shape = (2048, 4096)
    quantizer = make_rht_quantizer(True, True)
    inputs = [generate_input(shape, seed=SEED + i) * 2.0 ** (-4 * i) for i in range(2)]
    expected = [rht_amax_bits(quantizer, x) for x in inputs]
    outs = [quantizer.make_empty(shape, dtype=torch.bfloat16, device="cuda") for _ in inputs]
    streams = [torch.cuda.Stream() for _ in inputs]
    for stream in streams:
        stream.wait_stream(torch.cuda.current_stream())
    for _ in range(8):
        for x, out, stream in zip(inputs, outs, streams):
            with torch.cuda.stream(stream):
                out.quantize_(x)
    for stream in streams:
        torch.cuda.current_stream().wait_stream(stream)
    for i, out in enumerate(outs):
        assert_same_bits(amax_bits(out), expected[i], f"stream {i}")
