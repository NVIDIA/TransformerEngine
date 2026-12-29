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
from transformer_engine.common.recipe import MXFP8BlockScaling, NVFP4BlockScaling
from transformer_engine.pytorch.module.grouped_linear import (
    is_module_grouped_tensor_path_supported,
)
from transformer_engine.pytorch.tensor.grouped_tensor import GroupedTensor
from transformer_engine.pytorch.tensor.utils import replace_raw_data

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


def _make_module(
    layer_type, in_features, out_features, device, num_gemms=1, grouped_layout="legacy"
):
    common = dict(bias=True, params_dtype=torch.bfloat16)
    if layer_type == "Linear":
        return te.Linear(in_features, out_features, **common).to(device)
    if layer_type == "LayerNormLinear":
        return te.LayerNormLinear(in_features, out_features, **common).to(device)
    if layer_type == "LayerNormMLP":
        # fc1 (in->ffn) and fc2 (ffn->in) each own a weight, so two of each.
        return te.LayerNormMLP(in_features, out_features, **common).to(device)
    if layer_type == "GroupedLinear":
        common["bias"] = grouped_layout != "packed"
        return te.GroupedLinear(
            num_gemms,
            in_features,
            out_features,
            single_grouped_weight=grouped_layout == "packed",
            use_grouped_tensor=grouped_layout != "legacy",
            **common,
        ).to(device)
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


def _run_step(module, x, is_first_microbatch, recipe, m_splits=None):
    """One fwd+bwd; returns (output, dgrad, [wgrads]). Grads are reset each call
    so each microbatch is compared independently (no accumulation)."""
    x = x.detach().clone().requires_grad_(True)
    module.zero_grad(set_to_none=True)
    if isinstance(module, te.GroupedLinear) and m_splits is None:
        m_splits = [x.shape[0] // module.num_gemms] * module.num_gemms
        if module.use_grouped_tensor:
            m_splits = torch.tensor(m_splits, dtype=torch.int64, device=x.device)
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


_BATCH = 256
_NUM_GEMMS = 2

_PRIMARY_CACHE_CASES = [
    ("Linear", "mxfp8", (128, 256), "legacy"),
    ("Linear", "nvfp4-2d", (128, 128), "legacy"),
    ("Linear", "nvfp4-1d", (128, 128), "legacy"),
    ("LayerNormLinear", "mxfp8", (128, 128), "legacy"),
    ("LayerNormMLP", "nvfp4-2d", (128, 256), "legacy"),
    ("GroupedLinear", "mxfp8", (128, 128), "legacy"),
    ("GroupedLinear", "mxfp8", (128, 128), "discrete"),
    ("GroupedLinear", "nvfp4-2d", (128, 128), "packed"),
]


def _require_recipe(recipe_name):
    if recipe_name == "mxfp8" and not mxfp8_available:
        pytest.skip(reason_for_no_mxfp8)
    if recipe_name.startswith("nvfp4") and not nvfp4_available:
        pytest.skip(reason_for_no_nvfp4)


def _weight_buffers(weight):
    attributes = (
        (
            "rowwise_data",
            "columnwise_data",
            "scale_inv",
            "columnwise_scale_inv",
            "amax",
            "columnwise_amax",
        )
        if isinstance(weight, GroupedTensor)
        else (
            "_rowwise_data",
            "_columnwise_data",
            "_rowwise_scale_inv",
            "_columnwise_scale_inv",
            "_amax_rowwise",
            "_amax_columnwise",
        )
    )
    return {
        attribute: getattr(weight, attribute)
        for attribute in attributes
        if getattr(weight, attribute, None) is not None
    }


def _scale_buffers(weight):
    return {name: buffer for name, buffer in _weight_buffers(weight).items() if "scale_inv" in name}


def _buffer_pointers(weight):
    return {name: buffer.data_ptr() for name, buffer in _weight_buffers(weight).items()}


@pytest.mark.parametrize(
    "layer_type,recipe_name,features,primary,grouped_layout",
    [
        (layer_type, recipe_name, (features, features), False, "legacy")
        for layer_type in _LAYER_TYPES
        for recipe_name in ("mxfp8", "nvfp4-2d", "nvfp4-1d")
        for features in _WEIGHT_SHAPES
    ]
    + [
        (layer_type, recipe_name, features, True, grouped_layout)
        for layer_type, recipe_name, features, grouped_layout in _PRIMARY_CACHE_CASES
    ],
)
def test_weight_caching_matches_no_caching(
    layer_type, recipe_name, features, primary, grouped_layout
):
    """Creation, reuse, refresh, and relocation preserve outputs, gradients, and primary storage."""
    _require_recipe(recipe_name)
    torch.manual_seed(1234)
    recipe = _make_recipe(recipe_name)
    if grouped_layout != "legacy" and not is_module_grouped_tensor_path_supported(
        recipe, torch.bfloat16
    ):
        pytest.skip("GroupedTensor GEMM is unavailable for this recipe.")
    with te.quantized_model_init(enabled=primary, recipe=recipe):
        module = _make_module(layer_type, *features, "cuda", _NUM_GEMMS, grouped_layout)
    weights = [parameter for parameter in module.parameters() if parameter.ndim >= 2]
    assert weights
    cached_views = {}
    cached_pointers = {}
    num_steps = 3 if primary and recipe_name.startswith("nvfp4") else 2
    for step in range(num_steps):
        relocate = step == 2
        if step:
            with torch.no_grad():
                for weight in weights:
                    if relocate:
                        if isinstance(weight, GroupedTensor):
                            weight.rowwise_data = weight.rowwise_data.clone()
                            weight.quantized_tensors = weight.split_into_quantized_tensors()
                        else:
                            replace_raw_data(weight, torch.empty_like(weight._rowwise_data))
                    if isinstance(weight, GroupedTensor):
                        weight.quantize(
                            [
                                torch.randn(shape, dtype=torch.bfloat16, device="cuda")
                                for shape in weight.tensor_shapes
                            ]
                        )
                    else:
                        updated = torch.randn(weight.shape, dtype=torch.bfloat16, device="cuda")
                        if primary:
                            weight.quantize_(updated)
                        else:
                            weight.copy_(updated)
        source_pointers = [_buffer_pointers(weight) for weight in weights] if primary else []
        source_scales = (
            [
                (buffer, buffer.clone())
                for weight in weights
                for buffer in _scale_buffers(weight).values()
            ]
            if primary
            else []
        )
        for microbatch in range(2):
            inputs = torch.randn(_BATCH, features[0], dtype=torch.bfloat16, device="cuda")
            expected = _run_step(module, inputs, None, recipe)
            try:
                if microbatch:
                    for buffer, _ in source_scales:
                        buffer.view(torch.uint8).bitwise_xor_(0x40)
                actual = _run_step(module, inputs, microbatch == 0, recipe)
                for buffer, saved in source_scales:
                    expected_scales = saved.view(torch.uint8)
                    if microbatch:
                        expected_scales = expected_scales.bitwise_xor(0x40)
                    torch.testing.assert_close(
                        buffer.view(torch.uint8), expected_scales, rtol=0, atol=0
                    )
            finally:
                if microbatch:
                    for buffer, saved in source_scales:
                        buffer.copy_(saved)
            torch.testing.assert_close(
                actual, expected, rtol=0, atol=0, msg=f"step {step}, microbatch {microbatch}"
            )
            assert len(module._fp8_workspaces) == len(weights)
            for weight, (name, view) in zip(weights, module._fp8_workspaces.items()):
                pointers = _buffer_pointers(view)
                if name not in cached_views or (relocate and microbatch == 0):
                    assert view is not cached_views.get(name)
                    cached_views[name], cached_pointers[name] = view, pointers
                assert view is cached_views[name]
                assert pointers == cached_pointers[name]
                if primary:
                    assert view._with_gemm_swizzled_scales
                    assert not view.requires_grad and view.grad_fn is None
                    for attribute, source in _weight_buffers(weight).items():
                        assert (pointers[attribute] != source.data_ptr()) == (
                            "scale_inv" in attribute
                        )
            for weight, pointers in zip(weights, source_pointers):
                assert _buffer_pointers(weight) == pointers
                assert not weight._with_gemm_swizzled_scales
                quantizer = (
                    weight.quantizer if isinstance(weight, GroupedTensor) else weight._quantizer
                )
                assert not quantizer.optimize_for_gemm
            for buffer, saved in source_scales:
                torch.testing.assert_close(buffer, saved, rtol=0, atol=0)
