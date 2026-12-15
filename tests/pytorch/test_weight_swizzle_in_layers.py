# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.
"""
Tests for eager GEMM-swizzling of weight scale factors during quantization.
Except for the case when primary weights are in fp8, we preswizzle the weights during quantization
instead of lazily swizzling inside every GEMM.

Primary MXFP8/NVFP4 weights keep compact scales; with ``is_first_microbatch`` set, the modules
swizzle them once into a cached view on the first micro-batch and reuse it afterwards.
"""

import pytest
import torch

import transformer_engine.pytorch as te
import transformer_engine_torch as tex
from transformer_engine.common.recipe import MXFP8BlockScaling, NVFP4BlockScaling
from transformer_engine.pytorch.module.grouped_linear import is_module_grouped_tensor_path_supported
from transformer_engine.pytorch.tensor.grouped_tensor import GroupedTensor
from utils import double_weight_values, record_weight_preparations


mxfp8_available, reason_for_no_mxfp8 = te.is_mxfp8_available(return_reason=True)
nvfp4_available, reason_for_no_nvfp4 = te.is_nvfp4_available(return_reason=True)

# Every recipe whose scale factors require a GEMM swizzle. Each entry is
# skipped individually when the hardware/recipe is unavailable.
_SWIZZLING_RECIPES = [
    pytest.param(
        "mxfp8",
        marks=pytest.mark.skipif(not mxfp8_available, reason=reason_for_no_mxfp8),
    ),
    pytest.param(
        "nvfp4-2d",
        marks=pytest.mark.skipif(not nvfp4_available, reason=reason_for_no_nvfp4),
    ),
    pytest.param(
        "nvfp4-1d",
        marks=pytest.mark.skipif(not nvfp4_available, reason=reason_for_no_nvfp4),
    ),
]

_LAYER_TYPES = ["Linear", "LayerNormLinear", "LayerNormMLP", "GroupedLinear"]

# 1024 is 128-aligned (NVFP4 swizzle fusion eligible). 1056 is valid MXFP8/NVFP4
# (divisible by 32) but not 128-aligned, so NVFP4 keeps compact cached scales.
_WEIGHT_SHAPES = [1024, 1056]


def _make_module(layer_type, in_features, out_features, device, num_gemms=1):
    common = dict(bias=True, params_dtype=torch.bfloat16)
    if layer_type == "Linear":
        return te.Linear(in_features, out_features, **common).to(device)
    if layer_type == "LayerNormLinear":
        return te.LayerNormLinear(in_features, out_features, **common).to(device)
    if layer_type == "LayerNormMLP":
        # fc1 (in->ffn) and fc2 (ffn->in) each own a weight, so two of each.
        return te.LayerNormMLP(in_features, out_features, **common).to(device)
    if layer_type == "GroupedLinear":
        return te.GroupedLinear(num_gemms, in_features, out_features, **common).to(device)
    raise ValueError(f"unknown layer type {layer_type}")


def _expected_num_weights(layer_type, num_gemms):
    """Number of quantized weights a module owns (workspaces / weight params)."""
    if layer_type == "GroupedLinear":
        return num_gemms  # one per expert
    if layer_type == "LayerNormMLP":
        return 2  # fc1 + fc2
    return 1


def _grouped_m_splits(layer_type, batch, num_gemms):
    """m_splits for GroupedLinear (even token split across experts), else None."""
    if layer_type != "GroupedLinear":
        return None
    return [batch // num_gemms] * num_gemms


def _make_recipe(recipe_name):
    """Instantiate a recipe with run-to-run nondeterminism disabled where it
    exists (NVFP4 stochastic rounding); MXFP8 has none."""
    if recipe_name == "mxfp8":
        return MXFP8BlockScaling()
    if recipe_name in ("nvfp4-2d", "nvfp4-1d"):
        return NVFP4BlockScaling(
            disable_stochastic_rounding=True,
            disable_2d_quantization=recipe_name == "nvfp4-1d",
        )
    raise ValueError(f"unknown recipe {recipe_name}")


def _forward_backward(module, x, is_first_microbatch, recipe, m_splits):
    """Run one fwd+bwd and return the weight quantizers (captured inside the
    autocast, where the module reports fp8 as enabled)."""
    with te.autocast(enabled=True, recipe=recipe):
        if m_splits is None:
            out = module(x, is_first_microbatch=is_first_microbatch)
        else:
            out = module(x, m_splits, is_first_microbatch=is_first_microbatch)
        weight_quantizers = module._get_weight_quantizers()
    out.sum().backward()
    return weight_quantizers


def _clone_params(src, dst):
    """Copy src's parameters into dst so both modules start identical."""
    with torch.no_grad():
        dst_params = dict(dst.named_parameters())
        for name, param in src.named_parameters():
            dst_params[name].copy_(param)


def _run_step(module, x, is_first_microbatch, recipe, m_splits):
    """One fwd+bwd; returns (output, dgrad, [wgrads]). Grads are reset each call
    so each microbatch is compared independently (no accumulation)."""
    x = x.detach().clone().requires_grad_(True)
    module.zero_grad(set_to_none=True)
    with te.autocast(enabled=True, recipe=recipe):
        if m_splits is None:
            out = module(x, is_first_microbatch=is_first_microbatch)
        else:
            out = module(x, m_splits, is_first_microbatch=is_first_microbatch)
    out.sum().backward()
    wgrads = [p.grad.detach().clone() for _, p in module.named_parameters() if p.grad is not None]
    return out.detach().clone(), x.grad.detach().clone(), wgrads


@pytest.mark.parametrize("layer_type", _LAYER_TYPES)
@pytest.mark.parametrize("recipe_name", _SWIZZLING_RECIPES)
def test_weight_swizzling_with_workspace_caching(layer_type, recipe_name):
    """Cached weights use preswizzled scales only when direct fusion is supported."""
    torch.manual_seed(1234)
    device = "cuda"
    in_features, out_features = 1024, 1024
    batch = 512
    num_gemms = 2 if layer_type == "GroupedLinear" else 1
    m_splits = _grouped_m_splits(layer_type, batch, num_gemms)
    recipe = _make_recipe(recipe_name)

    module = _make_module(layer_type, in_features, out_features, device, num_gemms)
    x = torch.randn(batch, in_features, dtype=torch.bfloat16, device=device, requires_grad=True)

    # is_first_microbatch=True caches the quantized weight.
    weight_quantizers = _forward_backward(module, x, True, recipe, m_splits)

    expect_preswizzle = recipe_name != "nvfp4-1d"
    for weight_quantizer in weight_quantizers:
        assert weight_quantizer is not None
        assert (
            weight_quantizer.optimize_for_gemm is expect_preswizzle
        ), f"unexpected optimize_for_gemm for cached {layer_type} weights"

    workspaces = module._fp8_workspaces
    assert len(workspaces) == _expected_num_weights(
        layer_type, num_gemms
    ), f"unexpected cached weight workspace count for {layer_type}: {len(workspaces)}"
    for name, ws in workspaces.items():
        assert (
            getattr(ws, "_with_gemm_swizzled_scales", False) is expect_preswizzle
        ), f"unexpected scale layout for cached weight workspace {name!r}"


@pytest.mark.parametrize("layer_type", _LAYER_TYPES)
@pytest.mark.parametrize("recipe_name", _SWIZZLING_RECIPES)
def test_weight_swizzling_with_primary_fp8_weights(layer_type, recipe_name):
    """With quantized_model_init the weight parameter is itself quantized and is
    all-gathered (FSDP2) / optimizer-updated in its unswizzled layout, so the
    eager-swizzle optimization must stay off: the weight quantizer must keep
    ``optimize_for_gemm`` disabled and the weight parameter must not have
    GEMM-swizzled scales. ``is_first_microbatch`` is left unset; the cached
    swizzled-scales view is covered by the cache tests below.
    """
    torch.manual_seed(1234)
    device = "cuda"
    in_features, out_features = 1024, 1024
    batch = 512
    num_gemms = 2 if layer_type == "GroupedLinear" else 1
    m_splits = _grouped_m_splits(layer_type, batch, num_gemms)
    recipe = _make_recipe(recipe_name)

    with te.quantized_model_init(enabled=True, recipe=recipe):
        module = _make_module(layer_type, in_features, out_features, device, num_gemms)
    x = torch.randn(batch, in_features, dtype=torch.bfloat16, device=device, requires_grad=True)

    weight_quantizers = _forward_backward(module, x, None, recipe, m_splits)

    for weight_quantizer in weight_quantizers:
        assert weight_quantizer is not None
        assert (
            weight_quantizer.optimize_for_gemm is False
        ), "quantized_model_init must not enable optimize_for_gemm on the weight quantizer"

    weight_params = [
        p for _, p in module.named_parameters() if hasattr(p, "_with_gemm_swizzled_scales")
    ]
    assert len(weight_params) == _expected_num_weights(
        layer_type, num_gemms
    ), f"unexpected quantized weight param count for {layer_type}: {len(weight_params)}"
    for w in weight_params:
        assert (
            w._with_gemm_swizzled_scales is False
        ), "quantized_model_init weight parameter must not have GEMM-swizzled scales"


@pytest.mark.parametrize("layer_type", _LAYER_TYPES)
@pytest.mark.skipif(not nvfp4_available, reason=reason_for_no_nvfp4)
def test_weight_optimize_for_gemm_disabled_without_swizzle_fusion(layer_type):
    """NVFP4 weights that cannot use in-kernel swizzle fusion must keep compact cached scales."""
    torch.manual_seed(1234)
    device = "cuda"
    # Valid for NVFP4 quantization, but not aligned to 128x128 swizzle tiles.
    in_features, out_features = 1056, 1056
    batch = 512
    num_gemms = 2 if layer_type == "GroupedLinear" else 1
    m_splits = _grouped_m_splits(layer_type, batch, num_gemms)
    recipe = NVFP4BlockScaling(disable_stochastic_rounding=True)

    module = _make_module(layer_type, in_features, out_features, device, num_gemms)
    x = torch.randn(batch, in_features, dtype=torch.bfloat16, device=device, requires_grad=True)

    weight_quantizers = _forward_backward(module, x, True, recipe, m_splits)

    for weight_quantizer in weight_quantizers:
        assert weight_quantizer is not None
        assert weight_quantizer.optimize_for_gemm is False

    for _, ws in module._fp8_workspaces.items():
        assert getattr(ws, "_with_gemm_swizzled_scales", False) is False


@pytest.mark.parametrize("layer_type", _LAYER_TYPES)
@pytest.mark.parametrize("recipe_name", _SWIZZLING_RECIPES)
@pytest.mark.parametrize("features", _WEIGHT_SHAPES)
def test_weight_caching_matches_no_caching(layer_type, recipe_name, features):
    """Caching the quantized (pre-swizzled) weight across microbatches must be
    numerically identical to the uncached flow that re-quantizes the weight every
    microbatch. Verified per microbatch for fprop output, dgrad and wgrad, across
    every swizzling recipe (MXFP8, NVFP4) and module type.

    The two paths are bit-comparable: the weights are constant (no optimizer
    step), so re-quantization yields the same FP4/MXFP8 values, and swizzling is
    a pure layout permutation -- the only difference is whether the swizzled
    weight is computed once and cached or recomputed every microbatch.
    """
    torch.manual_seed(1234)
    device = "cuda"
    in_features, out_features = features, features
    batch = 512
    microbatches = 4
    num_gemms = 2 if layer_type == "GroupedLinear" else 1
    m_splits = _grouped_m_splits(layer_type, batch, num_gemms)
    recipe = _make_recipe(recipe_name)

    # Identical modules: one drives the cached path, one the uncached path.
    cached = _make_module(layer_type, in_features, out_features, device, num_gemms)
    uncached = _make_module(layer_type, in_features, out_features, device, num_gemms)
    _clone_params(cached, uncached)

    # Distinct inputs per microbatch (mirrors gradient accumulation: different
    # data each microbatch, same weight).
    inputs = [
        torch.randn(batch, in_features, dtype=torch.bfloat16, device=device)
        for _ in range(microbatches)
    ]

    for mb in range(microbatches):
        # cached: is_first_microbatch=True on mb 0 quantizes+swizzles the weight
        # once and caches it; later microbatches reuse the cached workspace.
        # uncached: is_first_microbatch=None re-quantizes+re-swizzles every step.
        c_out, c_dgrad, c_wgrads = _run_step(cached, inputs[mb], mb == 0, recipe, m_splits)
        u_out, u_dgrad, u_wgrads = _run_step(uncached, inputs[mb], None, recipe, m_splits)
        torch.testing.assert_close(
            c_out, u_out, atol=0, rtol=0, msg=f"fprop output mismatch at microbatch {mb}"
        )
        torch.testing.assert_close(
            c_dgrad, u_dgrad, atol=0, rtol=0, msg=f"dgrad mismatch at microbatch {mb}"
        )
        assert len(c_wgrads) == len(u_wgrads)
        for i, (cg, ug) in enumerate(zip(c_wgrads, u_wgrads)):
            torch.testing.assert_close(
                cg, ug, atol=0, rtol=0, msg=f"wgrad[{i}] mismatch at microbatch {mb}"
            )


# Cached GEMM-swizzled scales of primary quantized weights

_BATCH = 256
_NUM_GEMMS = 2


def _make_primary_module(layer_type, recipe, features=1024):
    """Module whose weights are primary quantized tensors (``quantized_model_init``)."""
    common = dict(bias=True, params_dtype=torch.bfloat16, device="cuda")
    with te.quantized_model_init(enabled=True, recipe=recipe):
        if layer_type == "Linear":
            return te.Linear(features, features, **common)
        if layer_type == "LayerNormLinear":
            return te.LayerNormLinear(features, features, **common)
        if layer_type == "LayerNormMLP":
            return te.LayerNormMLP(features, features, **common)
        if layer_type == "GroupedLinear":
            return te.GroupedLinear(_NUM_GEMMS, features, features, **common)
    raise ValueError(f"unknown layer type {layer_type}")


def _quantized_weights(module):
    return [p for _, p in module.named_parameters() if hasattr(p, "_with_gemm_swizzled_scales")]


def _primary_step(module, x, is_first_microbatch, recipe):
    """One fwd+bwd; returns (output, dgrad, [wgrads]) with grads reset per call."""
    x = x.detach().clone().requires_grad_(True)
    module.zero_grad(set_to_none=True)
    with te.autocast(enabled=True, recipe=recipe):
        if isinstance(module, te.GroupedLinear):
            m_splits = [x.shape[0] // _NUM_GEMMS] * _NUM_GEMMS
            if module.single_grouped_weight:
                # A single grouped weight requires device-side splits.
                m_splits = torch.tensor(m_splits, dtype=torch.int64, device="cuda")
            out = module(x, m_splits, is_first_microbatch=is_first_microbatch)
        else:
            out = module(x, is_first_microbatch=is_first_microbatch)
    out.sum().backward()
    wgrads = [p.grad.detach().clone() for _, p in module.named_parameters() if p.grad is not None]
    return out.detach().clone(), x.grad.detach().clone(), wgrads


def _assert_steps_equal(actual, expected, what):
    a_out, a_dgrad, a_wgrads = actual
    e_out, e_dgrad, e_wgrads = expected
    torch.testing.assert_close(a_out, e_out, atol=0, rtol=0, msg=f"fprop mismatch ({what})")
    torch.testing.assert_close(a_dgrad, e_dgrad, atol=0, rtol=0, msg=f"dgrad mismatch ({what})")
    assert len(a_wgrads) == len(e_wgrads)
    for i, (a, e) in enumerate(zip(a_wgrads, e_wgrads)):
        torch.testing.assert_close(a, e, atol=0, rtol=0, msg=f"wgrad[{i}] mismatch ({what})")


def _scale_snapshot(weight):
    return [
        (s.data_ptr(), s.clone())
        for s in (weight._rowwise_scale_inv, weight._columnwise_scale_inv)
        if s is not None
    ]


def _count_swizzle_kernels(fn):
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
        fn()
        torch.cuda.synchronize()
    return sum(
        1 for e in prof.events() if "swizzle" in e.name.lower() and "quantize" not in e.name.lower()
    )


@pytest.mark.parametrize("layer_type", _LAYER_TYPES)
@pytest.mark.parametrize("recipe_name", _SWIZZLING_RECIPES)
@pytest.mark.parametrize("features", _WEIGHT_SHAPES)
def test_cached_view_matches_uncached(layer_type, recipe_name, features):
    """True/False micro-batches match swizzling in every GEMM, and the parameter is untouched."""
    torch.manual_seed(1234)
    recipe = _make_recipe(recipe_name)
    module = _make_primary_module(layer_type, recipe, features)
    weights = _quantized_weights(module)
    assert weights, "expected quantized weight parameters"
    snapshots = [_scale_snapshot(w) for w in weights]

    inputs = [torch.randn(_BATCH, features, dtype=torch.bfloat16, device="cuda") for _ in range(3)]
    for mb, x in enumerate(inputs):
        expected = _primary_step(module, x, None, recipe)
        actual = _primary_step(module, x, mb == 0, recipe)
        _assert_steps_equal(actual, expected, f"microbatch {mb}")

    # One cached swizzled view per quantized weight.
    views = list(module._fp8_workspaces.values())
    assert len(views) == len(weights)
    for view in views:
        assert view._with_gemm_swizzled_scales is True

    # The parameters keep their compact scales, in place.
    for w, snapshot in zip(weights, snapshots):
        assert w._with_gemm_swizzled_scales is False
        for (ptr, values), scales in zip(
            snapshot, (s for s in (w._rowwise_scale_inv, w._columnwise_scale_inv) if s is not None)
        ):
            assert scales.data_ptr() == ptr
            torch.testing.assert_close(scales, values, atol=0, rtol=0)


@pytest.mark.parametrize("layer_type", _LAYER_TYPES)
@pytest.mark.parametrize("recipe_name", _SWIZZLING_RECIPES)
def test_no_weight_swizzle_on_followup_microbatch(layer_type, recipe_name):
    """Micro-batches after the first launch fewer swizzle kernels than the uncached path."""
    torch.manual_seed(1234)
    recipe = _make_recipe(recipe_name)
    module = _make_primary_module(layer_type, recipe)
    x = torch.randn(_BATCH, 1024, dtype=torch.bfloat16, device="cuda")

    _primary_step(module, x, True, recipe)
    cached = _count_swizzle_kernels(lambda: _primary_step(module, x, False, recipe))
    uncached = _count_swizzle_kernels(lambda: _primary_step(module, x, None, recipe))
    # Uncached, each weight is swizzled in fprop and dgrad; GroupedLinear batches all
    # experts into one launch per GEMM.
    num_weight_launches = 1 if layer_type == "GroupedLinear" else len(_quantized_weights(module))
    assert uncached - cached >= 2 * num_weight_launches, (cached, uncached)


@pytest.mark.parametrize("layer_type", _LAYER_TYPES)
@pytest.mark.parametrize("recipe_name", _SWIZZLING_RECIPES)
def test_refresh_after_inplace_update(layer_type, recipe_name):
    """After an in-place weight update, the first micro-batch refreshes the cached scales."""
    torch.manual_seed(1234)
    recipe = _make_recipe(recipe_name)
    module = _make_primary_module(layer_type, recipe)
    x = torch.randn(_BATCH, 1024, dtype=torch.bfloat16, device="cuda")

    _primary_step(module, x, True, recipe)
    _primary_step(module, x, False, recipe)
    views_before = dict(module._fp8_workspaces)

    # Optimizer-style in-place update of every quantized weight.
    with torch.no_grad():
        for w in _quantized_weights(module):
            w.quantize_(torch.randn(w.shape, dtype=torch.bfloat16, device="cuda"))

    actual = _primary_step(module, x, True, recipe)
    expected = _primary_step(module, x, None, recipe)
    _assert_steps_equal(actual, expected, "first micro-batch after update")
    _assert_steps_equal(
        _primary_step(module, x, False, recipe), expected, "second micro-batch after update"
    )
    # The refresh reuses the cached views and their buffers.
    for key, view in module._fp8_workspaces.items():
        assert view is views_before[key]


@pytest.mark.parametrize("recipe_name", _SWIZZLING_RECIPES)
def test_view_rebuilt_on_buffer_replacement(recipe_name):
    """Replacing a weight's data buffer rebuilds the cached view instead of reading old memory."""
    torch.manual_seed(1234)
    recipe = _make_recipe(recipe_name)
    module = _make_primary_module("Linear", recipe)
    x = torch.randn(_BATCH, 1024, dtype=torch.bfloat16, device="cuda")

    _primary_step(module, x, True, recipe)
    old_view = module._fp8_workspaces["weight"]
    weight = module.weight
    weight._rowwise_data = torch.zeros_like(weight._rowwise_data)

    actual = _primary_step(module, x, False, recipe)
    expected = _primary_step(module, x, None, recipe)
    _assert_steps_equal(actual, expected, "after buffer replacement")
    assert module._fp8_workspaces["weight"] is not old_view


@pytest.mark.skipif(not nvfp4_available, reason=reason_for_no_nvfp4)
def test_rowwise_only_weight_cached_once_backward_adds_columnwise():
    """A weight without column-wise data is not cached until backward builds that data on it.

    NVFP4 derives column-wise data from compact row-wise scales, so a cached view (which holds
    swizzled scales) must not be asked to build it.
    """
    torch.manual_seed(1234)
    recipe = _make_recipe("nvfp4-2d")
    with torch.no_grad():
        module = _make_primary_module("Linear", recipe)
    weight = module.weight
    assert weight._columnwise_data is None, "weights built under no_grad hold row-wise data only"
    x = torch.randn(_BATCH, 1024, dtype=torch.bfloat16, device="cuda")

    first = _primary_step(module, x, True, recipe)
    assert "weight" not in module._fp8_workspaces
    assert weight._columnwise_data is not None
    expected = _primary_step(module, x, None, recipe)
    _assert_steps_equal(first, expected, "uncached first step")

    _assert_steps_equal(_primary_step(module, x, True, recipe), expected, "cached refresh")
    assert "weight" in module._fp8_workspaces
    _assert_steps_equal(_primary_step(module, x, False, recipe), expected, "cached reuse")


@pytest.mark.parametrize("recipe_name", _SWIZZLING_RECIPES)
def test_fsdp_managed_weight_not_cached(recipe_name):
    """Weights whose data buffers are reassigned between forward and backward (Megatron-FSDP)
    keep swizzling in the GEMMs."""
    torch.manual_seed(1234)
    recipe = _make_recipe(recipe_name)
    module = _make_primary_module("Linear", recipe)
    module.weight.__fsdp_param__ = True
    x = torch.randn(_BATCH, 1024, dtype=torch.bfloat16, device="cuda")

    expected = _primary_step(module, x, None, recipe)
    _assert_steps_equal(_primary_step(module, x, True, recipe), expected, "first micro-batch")
    _assert_steps_equal(_primary_step(module, x, False, recipe), expected, "later micro-batch")
    assert "weight" not in module._fp8_workspaces


def _assert_noop_respected(swizzle, view_scales):
    """``swizzle(noop)`` leaves the destination untouched for noop=1 and refills it for noop=0."""
    with pytest.raises(RuntimeError, match="noop.*CUDA"):
        swizzle(torch.ones(1, dtype=torch.float32, device="cpu"))
    reference = [s.clone() for s in view_scales]
    for s in view_scales:
        s.fill_(0xAB)
    swizzle(torch.ones(1, dtype=torch.float32, device="cuda"))
    for s in view_scales:
        assert bool((s == 0xAB).all()), "noop=1 must leave the destination untouched"
    swizzle(torch.zeros(1, dtype=torch.float32, device="cuda"))
    for s, ref in zip(view_scales, reference):
        torch.testing.assert_close(s, ref, atol=0, rtol=0)


@pytest.mark.parametrize("layer_type", ["Linear", "GroupedLinear"])
@pytest.mark.parametrize("recipe_name", _SWIZZLING_RECIPES)
def test_multi_tensor_swizzle_scales_for_gemm_into_noop(layer_type, recipe_name):
    """``multi_tensor_swizzle_scales_for_gemm_into_`` honors the device-side noop flag."""
    torch.manual_seed(1234)
    recipe = _make_recipe(recipe_name)
    module = _make_primary_module(layer_type, recipe)
    x = torch.randn(_BATCH, 1024, dtype=torch.bfloat16, device="cuda")
    _primary_step(module, x, True, recipe)
    weights = _quantized_weights(module)
    if layer_type == "GroupedLinear":
        views = [module._fp8_workspaces[f"weight{i}"] for i in range(len(weights))]
    else:
        views = [module._fp8_workspaces["weight"]]
    view_scales = [
        s
        for view in views
        for s in (view._rowwise_scale_inv, view._columnwise_scale_inv)
        if s is not None
    ]
    _assert_noop_respected(
        lambda noop: tex.multi_tensor_swizzle_scales_for_gemm_into_(weights, views, noop),
        view_scales,
    )


@pytest.mark.parametrize("recipe_name", _SWIZZLING_RECIPES)
def test_grouped_refresh_is_batched(recipe_name):
    """A first-micro-batch refresh of GroupedLinear experts uses no more swizzle launches than
    the uncached path, which swizzles all experts in one launch per GEMM."""
    torch.manual_seed(1234)
    recipe = _make_recipe(recipe_name)
    module = _make_primary_module("GroupedLinear", recipe)
    x = torch.randn(_BATCH, 1024, dtype=torch.bfloat16, device="cuda")

    _primary_step(module, x, True, recipe)
    refresh = _count_swizzle_kernels(lambda: _primary_step(module, x, True, recipe))
    uncached = _count_swizzle_kernels(lambda: _primary_step(module, x, None, recipe))
    assert refresh <= uncached, (refresh, uncached)


_single_grouped_weight_supported = mxfp8_available and is_module_grouped_tensor_path_supported(
    MXFP8BlockScaling(), torch.bfloat16
)
_requires_single_grouped_weight = pytest.mark.skipif(
    not _single_grouped_weight_supported, reason="MXFP8 GroupedTensor GEMM is unavailable."
)


def _make_single_grouped_weight_module(quantized_weight=True):
    with te.quantized_model_init(enabled=quantized_weight, recipe=MXFP8BlockScaling()):
        return te.GroupedLinear(
            _NUM_GEMMS,
            1024,
            1024,
            bias=False,
            params_dtype=torch.bfloat16,
            device="cuda",
            single_grouped_weight=True,
            use_grouped_tensor=True,
        )


@pytest.mark.skipif(not mxfp8_available, reason=reason_for_no_mxfp8)
@pytest.mark.parametrize("quantized_weight", [False, True])
@pytest.mark.parametrize(
    "layer_type",
    [*_LAYER_TYPES, pytest.param("PackedGroupedLinear", marks=_requires_single_grouped_weight)],
)
def test_mxfp8_weight_preparations_per_step(layer_type, quantized_weight):
    """Check native preparation counts and gradients over two optimizer steps."""
    torch.manual_seed(1234)
    recipe = MXFP8BlockScaling()
    if layer_type == "PackedGroupedLinear":
        module = _make_single_grouped_weight_module(quantized_weight)
    else:
        with te.quantized_model_init(enabled=quantized_weight, recipe=recipe):
            module = _make_module(layer_type, 1024, 1024, "cuda", _NUM_GEMMS)
    weights = [p for p in module.parameters() if p.ndim >= 2]
    # Discrete experts share a batched swizzle, but are quantized separately.
    if quantized_weight:
        preparations = ["swizzle"] * (2 if layer_type == "LayerNormMLP" else 1)
    else:
        preparations = ["quantize"] * len(weights)
    x = torch.randn(_BATCH, 1024, dtype=torch.bfloat16, device="cuda")
    for step in range(2):
        if step:
            double_weight_values(weights)
        with record_weight_preparations(weights) as calls:
            first = _primary_step(module, x, True, recipe)
            assert calls == preparations
            second = _primary_step(module, x, False, recipe)
            assert calls == preparations
        expected = _primary_step(module, x, None, recipe)
        _assert_steps_equal(first, expected, f"step {step} first micro-batch")
        _assert_steps_equal(second, expected, f"step {step} second micro-batch")


def _grouped_scales(tensor):
    return [s for s in (tensor.scale_inv, tensor.columnwise_scale_inv) if s is not None]


@_requires_single_grouped_weight
def test_single_grouped_weight_matches_uncached():
    """A primary MXFP8 single grouped weight caches one swizzled GroupedTensor view."""
    torch.manual_seed(1234)
    recipe = MXFP8BlockScaling()
    module = _make_single_grouped_weight_module()
    weight = module.weight
    snapshot = [(s.data_ptr(), s.clone()) for s in _grouped_scales(weight)]

    inputs = [torch.randn(_BATCH, 1024, dtype=torch.bfloat16, device="cuda") for _ in range(3)]
    for mb, x in enumerate(inputs):
        expected = _primary_step(module, x, None, recipe)
        actual = _primary_step(module, x, mb == 0, recipe)
        _assert_steps_equal(actual, expected, f"microbatch {mb}")

    view = module._fp8_workspaces["weight"]
    assert isinstance(view, GroupedTensor) and view._with_gemm_swizzled_scales
    assert view.rowwise_data.data_ptr() == weight.rowwise_data.data_ptr()
    assert weight._with_gemm_swizzled_scales is False
    for (ptr, values), scales in zip(snapshot, _grouped_scales(weight)):
        assert scales.data_ptr() == ptr
        torch.testing.assert_close(scales, values, atol=0, rtol=0)


@_requires_single_grouped_weight
def test_single_grouped_weight_no_swizzle_on_followup_microbatch():
    """Micro-batches after the first skip the grouped weight swizzle."""
    torch.manual_seed(1234)
    recipe = MXFP8BlockScaling()
    module = _make_single_grouped_weight_module()
    x = torch.randn(_BATCH, 1024, dtype=torch.bfloat16, device="cuda")

    _primary_step(module, x, True, recipe)
    refresh = _count_swizzle_kernels(lambda: _primary_step(module, x, True, recipe))
    cached = _count_swizzle_kernels(lambda: _primary_step(module, x, False, recipe))
    uncached = _count_swizzle_kernels(lambda: _primary_step(module, x, None, recipe))
    # Uncached, the weight is swizzled once in fprop and once in dgrad.
    assert uncached - cached >= 2, (cached, uncached)
    assert refresh <= uncached, (refresh, uncached)


@_requires_single_grouped_weight
def test_single_grouped_weight_refresh_after_inplace_update():
    """After an in-place update of the grouped weight, the first micro-batch refreshes the view."""
    torch.manual_seed(1234)
    recipe = MXFP8BlockScaling()
    module = _make_single_grouped_weight_module()
    weight = module.weight
    x = torch.randn(_BATCH, 1024, dtype=torch.bfloat16, device="cuda")

    _primary_step(module, x, True, recipe)
    _primary_step(module, x, False, recipe)
    view = module._fp8_workspaces["weight"]

    with torch.no_grad():
        source = torch.randn(weight.logical_shape, dtype=torch.bfloat16, device="cuda")
        tex.group_quantize(source, weight.quantizer, _NUM_GEMMS, None, output=weight)

    expected = _primary_step(module, x, None, recipe)
    _assert_steps_equal(_primary_step(module, x, True, recipe), expected, "first after update")
    _assert_steps_equal(_primary_step(module, x, False, recipe), expected, "second after update")
    assert module._fp8_workspaces["weight"] is view


@_requires_single_grouped_weight
def test_grouped_swizzle_for_gemm_into_noop():
    """``grouped_swizzle_for_gemm_into_`` honors the device-side noop flag."""
    torch.manual_seed(1234)
    recipe = MXFP8BlockScaling()
    module = _make_single_grouped_weight_module()
    x = torch.randn(_BATCH, 1024, dtype=torch.bfloat16, device="cuda")
    _primary_step(module, x, True, recipe)
    weight, view = module.weight, module._fp8_workspaces["weight"]
    _assert_noop_respected(
        lambda noop: tex.grouped_swizzle_for_gemm_into_(weight, view, noop),
        _grouped_scales(view),
    )
