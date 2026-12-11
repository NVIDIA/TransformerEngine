# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.
"""Tests for NVTE_NVFP4_WEIGHT_SWIZZLE_CACHE.

NVFP4 primary weights refreshed by ``post_all_gather_processing`` keep compact scales.
With the cache enabled, their GEMM-swizzled scales are built once per all-gather and
reused by the grouped GEMM with discrete weights and by the fused grouped MLP. These tests
check that cached GEMMs are bit-identical to uncached ones, launch fewer swizzle kernels,
follow weight updates made through ``post_all_gather_processing`` (also on CUDA graph
replay), and that cached buffers are released with their weights."""

import gc

import pytest
import torch

import transformer_engine.pytorch as te
from transformer_engine.pytorch import QuantizedTensor
from transformer_engine.pytorch.cpp_extensions import gemm as gemm_mod
from transformer_engine.common.recipe import NVFP4BlockScaling
from transformer_engine.pytorch.ops.fused import GroupedMLP_CuTeGEMMGLU
from transformer_engine.pytorch.tensor import utils as tensor_utils
from transformer_engine.pytorch.tensor.grouped_tensor import GroupedTensor
from transformer_engine.pytorch.tensor.nvfp4_tensor import NVFP4Quantizer
from transformer_engine.pytorch.utils import get_device_compute_capability

# Import after transformer_engine.pytorch, which loads the core library it links against.
import transformer_engine_torch as tex  # pylint: disable=wrong-import-order

recipe_available, reason_for_no_recipe = te.is_nvfp4_available(return_reason=True)

pytestmark = pytest.mark.skipif(not recipe_available, reason=reason_for_no_recipe)


@pytest.fixture
def swizzle_cache(monkeypatch):
    """Toggle the cache; tests switch it off to compute uncached references."""

    def set_enabled(enabled):
        monkeypatch.setattr(tensor_utils, "_NVFP4_WEIGHT_SWIZZLE_CACHE", enabled)

    set_enabled(True)
    yield set_enabled


def _swizzle_kernel_count(fn):
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
        fn()
        torch.cuda.synchronize()
    return sum(1 for e in prof.events() if "swizzle" in e.name)


def _make_weights(num, n, k):
    quantizer = NVFP4Quantizer(rowwise=True, columnwise=True, with_2d_quantization=True)
    weights = [
        quantizer(torch.randn(n, k, device="cuda", dtype=torch.bfloat16)) for _ in range(num)
    ]
    for w in weights:
        assert not w._with_gemm_swizzled_scales
    return weights


def _update_weights(weights):
    """Simulate an optimizer step plus parameter all-gather."""
    for w in weights:
        w.quantize_(torch.randn(w.shape, device="cuda", dtype=torch.bfloat16))
    tensor_utils.post_all_gather_processing(weights)


@pytest.mark.parametrize("layout", ["TN", "NN"])
def test_grouped_gemm_discrete_weights(swizzle_cache, layout):
    torch.manual_seed(0)
    num_groups, n, k = 4, 512, 1024
    m_splits = (256, 0, 128, 384)
    weights = _make_weights(num_groups, n, k)

    first_dims = torch.tensor(m_splits, dtype=torch.int64, device="cuda")
    m_total = sum(m_splits)
    in_features = k if layout == "TN" else n
    out_features = n if layout == "TN" else k
    x = torch.randn(m_total, in_features, device="cuda", dtype=torch.bfloat16)
    x_quantizer = NVFP4Quantizer(
        rowwise=True, columnwise=True, with_rht=True, with_post_rht_amax=True
    )
    x_quantizer.optimize_for_gemm = True
    grouped_x = tex.group_quantize(x, x_quantizer, num_groups, first_dims)

    def make_out():
        return GroupedTensor.make_grouped_tensor(
            num_tensors=num_groups,
            first_dims=first_dims,
            last_dims=None,
            logical_first_dim=m_total,
            logical_last_dim=out_features,
            quantizer=None,
            device="cuda",
            dtype=torch.bfloat16,
        )

    def gemm(out):
        gemm_mod.general_grouped_gemm_for_grouped_tensor(weights, grouped_x, out, layout=layout)
        return out.rowwise_data

    def reference():
        swizzle_cache(False)
        ref = gemm(make_out()).clone()
        swizzle_cache(True)
        return ref

    swizzle_cache(False)
    ref_out = make_out()
    num_ref = _swizzle_kernel_count(lambda: gemm(ref_out))
    swizzle_cache(True)

    # The first call marks the weights; the post-all-gather refresh builds the views.
    gemm(make_out())
    assert all(getattr(w, "_gsw_wanted", False) for w in weights)
    tensor_utils.post_all_gather_processing(weights)
    assert all(getattr(w, "_gsw_view", None) is not None for w in weights)
    out = make_out()
    num_cached = _swizzle_kernel_count(lambda: gemm(out))
    torch.testing.assert_close(out.rowwise_data, ref_out.rowwise_data, rtol=0, atol=0)
    assert 0 < num_ref and num_cached < num_ref, (num_ref, num_cached)

    # The refresh writes in place, so results follow the weights.
    _update_weights(weights)
    torch.testing.assert_close(gemm(make_out()), reference(), rtol=0, atol=0)

    # A captured CUDA graph reads the refreshed scales on replay.
    static_out = make_out()
    gemm(static_out)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        gemm(static_out)
    _update_weights(weights)
    graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(static_out.rowwise_data, reference(), rtol=0, atol=0)


def _discrete_cache_keys(weights):
    """Keys of the discrete-weight cache entries that hold any of ``weights``."""
    ids = {id(w) for w in weights}
    return [
        key for key in tensor_utils._DISCRETE_WEIGHT_SWIZZLE_CACHE if any(i in ids for i in key[1])
    ]


@pytest.fixture
def fused_grouped_mlp():
    """Skip unless the fused grouped MLP (Blackwell/Rubin, cuDNN frontend) is available."""
    if get_device_compute_capability()[0] != 10 or not GroupedMLP_CuTeGEMMGLU.is_supported():
        pytest.skip("Fused grouped MLP needs Blackwell/Rubin and a supported cuDNN frontend")


_NUM_GROUPS = 4
_HIDDEN = 256
_SPLITS = (256, 512, 0, 768)


def _mlp_recipe():
    return NVFP4BlockScaling(disable_rht=False, disable_stochastic_rounding=True)


def _make_mlp(quantized_weights):
    """Fused grouped MLP (discrete FC1/FC2 expert weights) and its weight params."""
    recipe = _mlp_recipe()
    with te.quantized_model_init(enabled=quantized_weights, recipe=recipe):
        fc1 = te.ops.GroupedLinear(
            _NUM_GROUPS,
            _HIDDEN,
            2 * _HIDDEN,
            bias=False,
            device="cuda",
            dtype=torch.bfloat16,
            split_alignment=256,
        )
        fc2 = te.ops.GroupedLinear(
            _NUM_GROUPS,
            _HIDDEN,
            _HIDDEN,
            bias=False,
            device="cuda",
            dtype=torch.bfloat16,
            split_alignment=256,
        )
    module = te.ops.Sequential(fc1, te.ops.ScaledSwiGLU(glu_interleave_size=32), fc2)
    weights = [getattr(fc, f"weight{i}") for fc in (fc1, fc2) for i in range(_NUM_GROUPS)]
    return module, weights


def _set_mlp_weights(weights, seed):
    """Deterministic weight update followed by the post-all-gather refresh."""
    gen = torch.Generator(device="cuda").manual_seed(seed)
    with torch.no_grad():
        for w in weights:
            value = torch.rand(w.shape, generator=gen, device="cuda", dtype=torch.float32)
            # Random per-row magnitudes, so block scales differ between weight updates.
            magnitude = torch.rand(w.shape[0], 1, generator=gen, device="cuda") * 0.5 + 0.01
            value = ((value - 0.5) * magnitude).to(torch.bfloat16)
            if isinstance(w, QuantizedTensor):
                w.quantize_(value)
            else:
                w.copy_(value)
    tensor_utils.post_all_gather_processing(weights)


def _mlp_inputs(seed):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    tokens = sum(_SPLITS)
    x = torch.rand(tokens, _HIDDEN, generator=gen, device="cuda") * 0.5 - 0.25
    probs = torch.rand(tokens, generator=gen, device="cuda")
    dy = torch.rand(tokens, _HIDDEN, generator=gen, device="cuda") * 0.5 - 0.25
    return x.to(torch.bfloat16), probs.to(torch.bfloat16), dy.to(torch.bfloat16)


def _assert_fused(module):
    forward_ops = module._module_groups[0]._forward_ops
    assert len(forward_ops) == 1 and isinstance(forward_ops[0][0], GroupedMLP_CuTeGEMMGLU)


def _run_mlp_eager(module, weights, seed):
    x, probs, dy = _mlp_inputs(seed)
    x.requires_grad_(True)
    probs.requires_grad_(True)
    splits = torch.tensor(_SPLITS, dtype=torch.int, device="cuda")
    with te.autocast(enabled=True, recipe=_mlp_recipe()):
        y = module(x, splits, probs, splits)
    grads = torch.autograd.grad(y, [x, probs] + weights, dy)
    return [y.detach()] + [g.detach() for g in grads]


def _assert_bitwise(outs, refs):
    assert len(outs) == len(refs)
    for i, (out, ref) in enumerate(zip(outs, refs)):
        assert torch.equal(out, ref), f"tensor {i} differs"


@pytest.mark.usefixtures("fused_grouped_mlp")
def test_fused_grouped_mlp_eager(swizzle_cache):
    """Cached fused MLP matches the uncached one; entries go away with the module."""

    def run(cache_on):
        swizzle_cache(cache_on)
        torch.manual_seed(0)
        module, weights = _make_mlp(quantized_weights=True)
        _set_mlp_weights(weights, seed=1)
        outs = [_run_mlp_eager(module, weights, seed=3)]
        _assert_fused(module)
        _set_mlp_weights(weights, seed=2)
        outs.append(_run_mlp_eager(module, weights, seed=4))
        outs.append(_run_mlp_eager(module, weights, seed=5))
        return module, weights, outs

    _, _, refs = run(False)
    module, weights, outs = run(True)
    for out, ref in zip(outs, refs):
        _assert_bitwise(out, ref)
    keys = _discrete_cache_keys(weights)
    # At least one forward (rowwise) and one backward (columnwise) operand is cached.
    cached = {key[0] for key in keys}
    assert cached == {False, True}, cached

    del module, weights, outs
    gc.collect()
    assert not any(key in tensor_utils._DISCRETE_WEIGHT_SWIZZLE_CACHE for key in keys)
