# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

import os
import random
from dataclasses import replace
from unittest.mock import Mock
from typing import Dict, List, Optional, Sequence

import pytest
import torch
import torch.nn as nn
from torch.nn import Parameter

import transformer_engine.pytorch as te
import transformer_engine.pytorch.module.grouped_linear as grouped_linear_module
from transformer_engine.common import recipe
from transformer_engine.pytorch import (
    Float8BlockQuantizer,
    Float8CurrentScalingQuantizer,
    Float8Quantizer,
    Fp8Padding,
    Fp8Unpadding,
    GroupedLinear,
    Linear,
    MXFP8Quantizer,
    NVFP4Quantizer,
    autocast,
    is_bf16_available,
    quantized_model_init,
)
from transformer_engine.pytorch.cpp_extensions import (
    general_gemm,
    general_grouped_gemm,
    general_grouped_gemm_for_grouped_tensor,
)
from transformer_engine.pytorch.constants import TE_DType
from transformer_engine.pytorch.module.grouped_linear import (
    _GroupedLinear,
    is_module_grouped_tensor_path_supported,
)
from transformer_engine.pytorch.quantization import (
    FP8GlobalStateManager,
    get_align_size_for_quantization,
)
from transformer_engine.pytorch.tensor.grouped_tensor import GroupedTensor, GroupedTensorStorage
from transformer_engine.pytorch.tensor.storage.nvfp4_tensor_storage import NVFP4TensorStorage
import transformer_engine_torch as tex
from utils import (
    ModelConfig,
    assert_close,
    recipe_id,
    reset_rng_states,
    skip_unsupported_backward_override,
)

# Only run FP8 tests on supported devices.
fp8_available, reason_for_no_fp8 = te.is_fp8_available(return_reason=True)
fp8_block_scaling_available, _ = te.is_fp8_block_scaling_available(return_reason=True)
mxfp8_available, reason_for_no_mxfp8 = te.is_mxfp8_available(return_reason=True)
nvfp4_available, reason_for_no_nvfp4 = te.is_nvfp4_available(return_reason=True)

seed = 1234
reset_rng_states()


@pytest.mark.parametrize("has_skip", [False, True])
@pytest.mark.parametrize("capturing", [False, True])
def test_grouped_linear_skip_update_capture_short_circuit(monkeypatch, has_skip, capturing):
    """Only an active capture skip tensor may override first-microbatch accumulation."""
    FP8GlobalStateManager.reset()
    module = GroupedLinear(2, 128, 128, bias=False, params_dtype=torch.bfloat16)
    x = torch.randn(256, 128, device="cuda", dtype=torch.bfloat16)
    skip = torch.ones(1, device="cuda") if has_skip else None
    monkeypatch.setattr(
        FP8GlobalStateManager.quantization_state, "skip_fp8_weight_update_tensor", skip
    )
    capture = Mock(return_value=capturing)
    monkeypatch.setattr(FP8GlobalStateManager, "fp8_graph_capturing", capture)
    original = _GroupedLinear.forward
    seen = []

    def forward(ctx, inp, fwd_args, *args):
        seen.append((fwd_args.is_first_microbatch, fwd_args.skip_fp8_weight_update))
        return original(ctx, inp, fwd_args, *args)

    monkeypatch.setattr(_GroupedLinear, "forward", forward)
    with torch.no_grad():
        module(x, [128, 128], is_first_microbatch=True)
    assert capture.call_count == int(has_skip)
    assert seen[0][0] == (not (has_skip and capturing))
    assert seen[0][1] is (skip if capturing else None)


NVTE_TEST_NVINSPECT_ENABLED = int(os.environ.get("NVTE_TEST_NVINSPECT_ENABLED", "0"))

if NVTE_TEST_NVINSPECT_ENABLED:
    import nvdlfw_inspect.api as debug_api

    debug_api.initialize(
        os.environ["NVTE_TEST_NVINSPECT_CONFIG_FILE"],
        feature_dirs=os.environ["NVTE_TEST_NVINSPECT_FEATURE_DIRS"],
    )


model_configs = {
    "126m": ModelConfig(1, 2048, 12, 64, num_layers=12),
}


def nvfp4_rht_and_2d_quantization():
    nvfp4_recipe = recipe.NVFP4BlockScaling()
    nvfp4_recipe.fp4_quant_fwd_inp = recipe.QParams(
        random_hadamard_transform=True, fp4_2d_quantization=False
    )
    nvfp4_recipe.fp4_quant_fwd_weight = recipe.QParams(
        random_hadamard_transform=False, fp4_2d_quantization=True
    )
    nvfp4_recipe.fp4_quant_bwd_grad = recipe.QParams(
        random_hadamard_transform=True, fp4_2d_quantization=False
    )
    return nvfp4_recipe


def nvfp4_row_scaled():
    return recipe.NVFP4BlockScaling(
        disable_rht=False,
        disable_stochastic_rounding=True,
        disable_2d_quantization=True,
        row_scaled_activation=True,
        row_scaled_weight=True,
        backward_override=None,
    )


def nvfp4_4over6():
    nvfp4_recipe = recipe.NVFP4BlockScaling(
        disable_rht=True,
        disable_stochastic_rounding=True,
        nvfp4_4over6="all",
    )
    nvfp4_recipe.fp4_quant_fwd_inp = recipe.QParams()
    nvfp4_recipe.fp4_quant_fwd_weight = recipe.QParams(fp4_2d_quantization=True)
    nvfp4_recipe.fp4_quant_bwd_grad = recipe.QParams()
    return nvfp4_recipe


def check_rht_usage(recipe: recipe.Recipe) -> bool:
    if recipe.nvfp4():
        if (
            recipe.fp4_quant_fwd_inp.random_hadamard_transform
            or recipe.fp4_quant_fwd_weight.random_hadamard_transform
            or recipe.fp4_quant_bwd_grad.random_hadamard_transform
        ):
            return True
    return False


def get_nvfp4_inp_supported_dtypes(recipe: recipe.Recipe, dtype: torch.dtype) -> bool:
    supported_input_dtypes = []
    if recipe.nvfp4():
        supported_input_dtypes.append(torch.bfloat16)
    if not check_rht_usage(recipe):
        supported_input_dtypes.append(torch.float32)
    return supported_input_dtypes


def dtype_tols(dtype: torch.dtype) -> Dict[str, float]:
    if dtype == torch.float32:
        return dict(rtol=1.3e-6, atol=1e-5)
    if dtype == torch.float16:
        return dict(rtol=1e-3, atol=1e-5)
    if dtype == torch.bfloat16:
        return dict(rtol=1.6e-2, atol=1e-5)
    raise ValueError(f"Unsupported dtype ({dtype})")


def ulp(x: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """Spacing of dtype values at the magnitude of each element of x"""
    _, exponent = torch.frexp(x)
    return torch.ldexp(torch.full_like(x, torch.finfo(dtype).eps), exponent - 1)


param_types = [torch.float32, torch.float16]
if is_bf16_available():
    param_types.append(torch.bfloat16)

batch_sizes = [1, 2]
all_boolean = [True, False]

fp8_recipes = []
if mxfp8_available:
    fp8_recipes.append(recipe.MXFP8BlockScaling())
if fp8_block_scaling_available:
    fp8_recipes.append(recipe.Float8BlockScaling())
if fp8_available:
    fp8_recipes.append(recipe.Float8CurrentScaling())
    fp8_recipes.append(recipe.DelayedScaling())
if nvfp4_available:
    fp8_recipes.append(nvfp4_rht_and_2d_quantization())
    fp8_recipes.append(nvfp4_4over6())
    fp8_recipes.append(nvfp4_row_scaled())

use_cutlass_grouped_gemm = [False]
if torch.cuda.get_device_capability() == (9, 0):
    use_cutlass_grouped_gemm.append(True)


class TorchGroupedLinearWithPadding(nn.Module):

    def __init__(
        self, num_gemms, in_features, out_features, bias, params_dtype, parallel_mode, fp8
    ) -> None:
        super().__init__()

        self.padding = Fp8Padding(num_gemms)
        self.linear_fn = GroupedLinear(
            num_gemms,
            in_features,
            out_features,
            bias=bias,
            params_dtype=params_dtype,
            parallel_mode=parallel_mode,
            device="cuda",
        )
        self.unpadding = Fp8Unpadding(num_gemms)

        self.fp8 = fp8

    def forward(self, inp: torch.Tensor, m_splits: List[int]) -> torch.Tensor:
        if self.fp8:
            orig_m_splits = m_splits
            inp, m_splits = self.padding(inp, m_splits)

        out = self.linear_fn(inp, m_splits)

        if self.fp8:
            out = self.unpadding(out, orig_m_splits)

        return out


def _test_grouped_linear_accuracy(
    block,
    num_gemms,
    bs,
    dtype,
    config,
    recipe,
    fp8,
    fuse_wgrad_accumulation,
    delay_wgrad_compute=False,
):
    reset_rng_states()
    if fp8:
        FP8GlobalStateManager.reset()

    inp_hidden_states = torch.randn(
        (config.max_seqlen_q, bs, config.hidden_size),
        dtype=dtype,
        device="cuda",
        requires_grad=True,
    )
    inp_hidden_states.retain_grad()

    if num_gemms > 1:
        split_size = 1
        if fp8:
            split_size = get_align_size_for_quantization(recipe)
        m = config.max_seqlen_q // split_size
        dist = torch.sort(torch.randint(0, m, (num_gemms - 2,))).values.tolist()
        dist.append(dist[-1])  # Manually add a zero
        m_splits = torch.tensor(dist + [m]) - torch.tensor([0] + dist)
        m_splits = m_splits * split_size
        assert m_splits.sum() == config.max_seqlen_q and len(m_splits) == num_gemms
    else:
        m_splits = torch.tensor([config.max_seqlen_q])

    with autocast(enabled=fp8, recipe=recipe):
        if isinstance(block, GroupedLinear):
            m_splits = m_splits * bs
            out = block(inp_hidden_states, m_splits.tolist())
        else:
            out = torch.cat(
                [
                    block[i](inp)
                    for i, inp in enumerate(torch.split(inp_hidden_states, m_splits.tolist()))
                ]
            )
    loss = out.sum()
    loss.backward()
    if delay_wgrad_compute:
        if isinstance(block, GroupedLinear):
            block.backward_dw()
        else:
            for i in range(num_gemms):
                block[i].backward_dw()

    torch.cuda.synchronize()
    outputs = [out, inp_hidden_states.grad]
    for p in block.parameters():
        if p.requires_grad:
            if getattr(p, "main_grad", None) is not None:
                outputs.append(p.main_grad)
                assert p.grad is None  # grad should be None if fuse_wgrad_accumulation is True
            else:
                outputs.append(p.grad)
    return outputs


@pytest.mark.parametrize("dtype", param_types, ids=str)
@pytest.mark.parametrize("num_gemms", [3, 6])
@pytest.mark.parametrize("bs", batch_sizes)
@pytest.mark.parametrize("model", ["126m"])
@pytest.mark.parametrize("recipe", fp8_recipes + [None], ids=recipe_id)
@pytest.mark.parametrize("fp8_model_params", all_boolean)
@pytest.mark.parametrize("fuse_wgrad_accumulation", all_boolean)
@pytest.mark.parametrize("bias", all_boolean)
@pytest.mark.parametrize("delay_wgrad_compute", all_boolean)
def test_grouped_linear_accuracy(
    dtype,
    num_gemms,
    bs,
    model,
    recipe,
    fp8_model_params,
    fuse_wgrad_accumulation,
    bias,
    delay_wgrad_compute,
    parallel_mode=None,
    use_cutlass=False,
):
    fp8 = recipe is not None
    if fp8 and fp8_model_params and NVTE_TEST_NVINSPECT_ENABLED:
        pytest.skip("FP8 parameters are not supported in debug mode.")
    if NVTE_TEST_NVINSPECT_ENABLED and delay_wgrad_compute:
        pytest.skip("Delayed wgrad compute is not supported in debug mode.")
    skip_unsupported_backward_override(
        "grouped_linear", recipe, getattr(recipe, "backward_override", None)
    )

    config = model_configs[model]
    if config.max_seqlen_q % 16 != 0 and fp8:
        pytest.skip("FP8 requires sequence length to be divisible by 16.")

    if recipe is not None and recipe.nvfp4():
        if dtype not in get_nvfp4_inp_supported_dtypes(recipe, dtype):
            pytest.skip(
                f"Input dtype {dtype} not supported for NVFP4 Recipe {recipe.__class__.__name__}"
            )

    with quantized_model_init(enabled=fp8 and fp8_model_params, recipe=recipe):
        grouped_linear = GroupedLinear(
            num_gemms,
            config.hidden_size,
            4 * config.hidden_size,
            bias=bias,
            params_dtype=dtype,
            parallel_mode=parallel_mode,
            device="cuda",
            fuse_wgrad_accumulation=fuse_wgrad_accumulation,
            delay_wgrad_compute=delay_wgrad_compute,
            save_original_input=False,
        ).eval()
        sequential_linear = torch.nn.ModuleList(
            [
                Linear(
                    config.hidden_size,
                    4 * config.hidden_size,
                    bias=bias,
                    params_dtype=dtype,
                    parallel_mode=parallel_mode,
                    device="cuda",
                    fuse_wgrad_accumulation=fuse_wgrad_accumulation,
                ).eval()
                for _ in range(num_gemms)
            ]
        )

    # Share params
    with torch.no_grad():
        for i in range(num_gemms):
            sequential_linear[i].weight = Parameter(getattr(grouped_linear, f"weight{i}").clone())
            if bias:
                sequential_linear[i].bias = Parameter(getattr(grouped_linear, f"bias{i}").clone())
            if fuse_wgrad_accumulation:
                weight_i = getattr(grouped_linear, f"weight{i}")
                weight_i.main_grad = torch.rand_like(weight_i, dtype=torch.float32)
                sequential_linear[i].weight.main_grad = weight_i.main_grad.clone()

    outputs_ref = _test_grouped_linear_accuracy(
        sequential_linear,
        num_gemms,
        bs,
        dtype,
        config,
        recipe,
        fp8,
        fuse_wgrad_accumulation,
        delay_wgrad_compute,
    )
    outputs = _test_grouped_linear_accuracy(
        grouped_linear,
        num_gemms,
        bs,
        dtype,
        config,
        recipe,
        fp8,
        fuse_wgrad_accumulation,
        delay_wgrad_compute,
    )

    for o, o_ref in zip(outputs, outputs_ref):
        if use_cutlass:
            torch.testing.assert_close(o, o_ref, rtol=1e-3, atol=1e-3)
        else:
            # cuBLAS implementation should be bit-wise match
            torch.testing.assert_close(o, o_ref, rtol=0, atol=0)


@pytest.mark.skipif(
    torch.cuda.get_device_capability() != (9, 0),
    reason="Only enable CUTLASS grouped gemm on Hopper",
)
@pytest.mark.parametrize("dtype", param_types, ids=str)
@pytest.mark.parametrize("num_gemms", [3, 6])
@pytest.mark.parametrize("bs", batch_sizes)
@pytest.mark.parametrize("model", ["126m"])
@pytest.mark.parametrize("fuse_wgrad_accumulation", all_boolean)
@pytest.mark.parametrize("delay_wgrad_compute", all_boolean)
def test_grouped_linear_accuracy_cutlass(
    dtype,
    num_gemms,
    bs,
    model,
    fuse_wgrad_accumulation,
    delay_wgrad_compute,
    monkeypatch,
):
    monkeypatch.setenv("NVTE_USE_CUTLASS_GROUPED_GEMM", "1")
    test_grouped_linear_accuracy(
        dtype,
        num_gemms,
        bs,
        model,
        None,
        False,
        fuse_wgrad_accumulation,
        False,
        delay_wgrad_compute,
        None,
        use_cutlass=True,
    )


@pytest.mark.parametrize("dtype", param_types, ids=str)
@pytest.mark.parametrize("num_gemms", [3])
@pytest.mark.parametrize("bs", [1])
@pytest.mark.parametrize("model", ["126m"])
@pytest.mark.parametrize("recipe", fp8_recipes + [None], ids=recipe_id)
@pytest.mark.parametrize("fp8_model_params", [False])
@pytest.mark.parametrize("fuse_wgrad_accumulation", [True])
@pytest.mark.parametrize("bias", [False])
@pytest.mark.parametrize("delay_wgrad_compute", [True])
def test_grouped_linear_accuracy_save_original_input(
    dtype,
    num_gemms,
    bs,
    model,
    recipe,
    fp8_model_params,
    fuse_wgrad_accumulation,
    bias,
    delay_wgrad_compute,
    parallel_mode=None,
):
    fp8 = recipe is not None
    if fp8 and fp8_model_params and NVTE_TEST_NVINSPECT_ENABLED:
        pytest.skip("FP8 parameters are not supported in debug mode.")
    if fp8 and recipe.delayed():
        pytest.skip("DelayedScaling recipe is not supported with save_original_input")
    if NVTE_TEST_NVINSPECT_ENABLED and delay_wgrad_compute:
        pytest.skip("Delayed wgrad compute is not supported in debug mode.")
    skip_unsupported_backward_override(
        "grouped_linear", recipe, getattr(recipe, "backward_override", None)
    )

    config = model_configs[model]
    if config.max_seqlen_q % 16 != 0 and fp8:
        pytest.skip("FP8 requires sequence length to be divisible by 16.")

    if recipe is not None and recipe.nvfp4():
        if dtype not in get_nvfp4_inp_supported_dtypes(recipe, dtype):
            pytest.skip(
                f"Input dtype {dtype} not supported for NVFP4 Recipe {recipe.__class__.__name__}"
            )

    with quantized_model_init(enabled=fp8 and fp8_model_params, recipe=recipe):
        grouped_linear = GroupedLinear(
            num_gemms,
            config.hidden_size,
            4 * config.hidden_size,
            bias=bias,
            params_dtype=dtype,
            parallel_mode=parallel_mode,
            device="cuda",
            fuse_wgrad_accumulation=fuse_wgrad_accumulation,
            delay_wgrad_compute=delay_wgrad_compute,
            save_original_input=True,
        ).eval()
        sequential_linear = torch.nn.ModuleList(
            [
                Linear(
                    config.hidden_size,
                    4 * config.hidden_size,
                    bias=bias,
                    params_dtype=dtype,
                    parallel_mode=parallel_mode,
                    device="cuda",
                    fuse_wgrad_accumulation=fuse_wgrad_accumulation,
                ).eval()
                for _ in range(num_gemms)
            ]
        )

    # Share params
    with torch.no_grad():
        for i in range(num_gemms):
            sequential_linear[i].weight = Parameter(getattr(grouped_linear, f"weight{i}").clone())
            if bias:
                sequential_linear[i].bias = Parameter(getattr(grouped_linear, f"bias{i}").clone())
            if fuse_wgrad_accumulation:
                weight_i = getattr(grouped_linear, f"weight{i}")
                weight_i.main_grad = torch.rand_like(weight_i, dtype=torch.float32)
                sequential_linear[i].weight.main_grad = weight_i.main_grad.clone()

    outputs_ref = _test_grouped_linear_accuracy(
        sequential_linear,
        num_gemms,
        bs,
        dtype,
        config,
        recipe,
        fp8,
        fuse_wgrad_accumulation,
        delay_wgrad_compute,
    )
    outputs = _test_grouped_linear_accuracy(
        grouped_linear,
        num_gemms,
        bs,
        dtype,
        config,
        recipe,
        fp8,
        fuse_wgrad_accumulation,
        delay_wgrad_compute,
    )

    # Should be bit-wise match
    for i, (o, o_ref) in enumerate(zip(outputs, outputs_ref)):
        torch.testing.assert_close(o, o_ref, rtol=0, atol=0)


@pytest.mark.parametrize("recipe", fp8_recipes + [None], ids=recipe_id)
def test_grouped_linear_accuracy_single_gemm(recipe):
    """Split the tests to save CI time"""
    test_grouped_linear_accuracy(
        dtype=torch.float32,
        num_gemms=1,
        bs=2,
        model="126m",
        recipe=recipe,
        fp8_model_params=True,
        fuse_wgrad_accumulation=True,
        bias=True,
        delay_wgrad_compute=False,
    )


def _test_padding_grouped_linear_accuracy(block, num_gemms, bs, dtype, config, recipe, fp8=False):

    def _pad_tensor_for_fp8(hidden_states, tokens_per_expert):
        align_size = get_align_size_for_quantization(recipe)
        padded_tokens_per_expert = [
            (num_tokens + align_size - 1) // align_size * align_size
            for num_tokens in tokens_per_expert
        ]
        hidden_states = torch.split(hidden_states, tokens_per_expert)
        padded_hidden_states = []
        for hidden_state, actual_num_tokens, padded_num_tokens in zip(
            hidden_states, tokens_per_expert, padded_tokens_per_expert
        ):
            padded_hidden_states.append(hidden_state)
            if padded_num_tokens > actual_num_tokens:
                pad_tensor = torch.zeros(
                    padded_num_tokens - actual_num_tokens,
                    hidden_state.shape[1],
                    dtype=hidden_state.dtype,
                    device=hidden_state.device,
                )
                padded_hidden_states.append(pad_tensor)
        padded_hidden_states = torch.cat(padded_hidden_states, dim=0)
        return padded_hidden_states, padded_tokens_per_expert

    def _unpad_tensor_for_fp8(padded_hidden_states, actual_tokens_per_expert, tokens_per_expert):
        inputmats = torch.split(
            padded_hidden_states.view(-1, padded_hidden_states.shape[-1]), tokens_per_expert
        )
        hidden_states = torch.cat(
            [
                grad_output_mat[: actual_tokens_per_expert[i]]
                for i, grad_output_mat in enumerate(inputmats)
            ],
            dim=0,
        )

        return hidden_states

    def _generate_random_numbers(n, total_sum):
        if n <= 0:
            return []

        # reset seed
        random.seed(seed)

        breaks = sorted(random.sample(range(1, total_sum), n - 1))
        random_numbers = (
            [breaks[0]]
            + [breaks[i] - breaks[i - 1] for i in range(1, n - 1)]
            + [total_sum - breaks[-1]]
        )

        return random_numbers

    reset_rng_states()
    if fp8:
        FP8GlobalStateManager.reset()

    inp_hidden_states = torch.randn(
        (config.max_seqlen_q * bs, config.hidden_size),
        dtype=dtype,
        device="cuda",
        requires_grad=True,
    )
    inp_hidden_states.retain_grad()

    m_splits = _generate_random_numbers(num_gemms, config.max_seqlen_q * bs)

    with autocast(enabled=fp8, recipe=recipe):
        if isinstance(block, TorchGroupedLinearWithPadding):
            out = block(inp_hidden_states, m_splits)
        else:
            if fp8:
                padded_inp_hidden_states, padding_m_splits = _pad_tensor_for_fp8(
                    inp_hidden_states, m_splits
                )
                padded_inp_hidden_states = block(padded_inp_hidden_states, padding_m_splits)
                out = _unpad_tensor_for_fp8(padded_inp_hidden_states, m_splits, padding_m_splits)
            else:
                out = block(inp_hidden_states, m_splits)

    loss = out.sum()
    loss.backward()

    torch.cuda.synchronize()
    outputs = [out, inp_hidden_states.grad]
    for p in block.parameters():
        if p.requires_grad:
            outputs.append(p.grad)
    return outputs


@pytest.mark.parametrize("dtype", param_types)
@pytest.mark.parametrize("num_gemms", [3, 6])
@pytest.mark.parametrize("bs", batch_sizes)
@pytest.mark.parametrize("model", ["126m"])
@pytest.mark.parametrize("fp8", [True])
@pytest.mark.parametrize("recipe", fp8_recipes, ids=recipe_id)
@pytest.mark.parametrize("fp8_model_params", all_boolean)
def test_padding_grouped_linear_accuracy(
    dtype,
    num_gemms,
    bs,
    model,
    fp8,
    recipe,
    fp8_model_params,
    parallel_mode=None,
):
    if fp8_model_params and NVTE_TEST_NVINSPECT_ENABLED:
        pytest.skip("FP8 parameters are not supported in debug mode.")
    skip_unsupported_backward_override(
        "grouped_linear", recipe, getattr(recipe, "backward_override", None)
    )

    config = model_configs[model]
    if config.max_seqlen_q % 16 != 0 and fp8:
        pytest.skip("FP8 requires sequence length to be divisible by 16.")

    if recipe is not None and recipe.nvfp4():
        if dtype not in get_nvfp4_inp_supported_dtypes(recipe, dtype):
            pytest.skip(
                f"Input dtype {dtype} not supported for NVFP4 Recipe {recipe.__class__.__name__}"
            )

    with quantized_model_init(enabled=fp8 and fp8_model_params, recipe=recipe):
        grouped_linear = TorchGroupedLinearWithPadding(
            num_gemms,
            config.hidden_size,
            4 * config.hidden_size,
            bias=False,
            params_dtype=dtype,
            parallel_mode=parallel_mode,
            fp8=fp8,
        ).eval()

    with quantized_model_init(enabled=fp8 and fp8_model_params, recipe=recipe):
        ref_grouped_linear = GroupedLinear(
            num_gemms,
            config.hidden_size,
            4 * config.hidden_size,
            bias=False,
            params_dtype=dtype,
            parallel_mode=parallel_mode,
            device="cuda",
            save_original_input=False,
        ).eval()

    # Share params
    with torch.no_grad():
        inner_grouped_linear = grouped_linear.linear_fn
        for i in range(num_gemms):
            setattr(
                ref_grouped_linear,
                f"weight{i}",
                Parameter(getattr(inner_grouped_linear, f"weight{i}").clone()),
            )

    outputs = _test_padding_grouped_linear_accuracy(
        grouped_linear, num_gemms, bs, dtype, config, recipe, fp8
    )
    outputs_ref = _test_padding_grouped_linear_accuracy(
        ref_grouped_linear, num_gemms, bs, dtype, config, recipe, fp8
    )

    # Should be bit-wise match
    for i, (o, o_ref) in enumerate(zip(outputs, outputs_ref)):
        torch.testing.assert_close(o, o_ref, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", param_types)
@pytest.mark.parametrize("num_gemms", [3])
@pytest.mark.parametrize("bs", [1])
@pytest.mark.parametrize("model", ["126m"])
@pytest.mark.parametrize("fp8", [True])
@pytest.mark.parametrize("recipe", fp8_recipes, ids=recipe_id)
@pytest.mark.parametrize("fp8_model_params", [False])
def test_padding_grouped_linear_accuracy_save_original_input(
    dtype,
    num_gemms,
    bs,
    model,
    fp8,
    recipe,
    fp8_model_params,
    parallel_mode=None,
):
    if fp8_model_params and NVTE_TEST_NVINSPECT_ENABLED:
        pytest.skip("FP8 parameters are not supported in debug mode.")
    if fp8 and recipe.delayed():
        pytest.skip("DelayedScaling recipe is not supported with save_original_input")
    skip_unsupported_backward_override(
        "grouped_linear", recipe, getattr(recipe, "backward_override", None)
    )

    config = model_configs[model]
    if config.max_seqlen_q % 16 != 0 and fp8:
        pytest.skip("FP8 requires sequence length to be divisible by 16.")

    if recipe is not None and recipe.nvfp4():
        if dtype not in get_nvfp4_inp_supported_dtypes(recipe, dtype):
            pytest.skip(
                f"Input dtype {dtype} not supported for NVFP4 Recipe {recipe.__class__.__name__}"
            )

    with quantized_model_init(enabled=fp8 and fp8_model_params, recipe=recipe):
        grouped_linear = TorchGroupedLinearWithPadding(
            num_gemms,
            config.hidden_size,
            4 * config.hidden_size,
            bias=False,
            params_dtype=dtype,
            parallel_mode=parallel_mode,
            fp8=fp8,
        ).eval()

    with quantized_model_init(enabled=fp8 and fp8_model_params, recipe=recipe):
        ref_grouped_linear = GroupedLinear(
            num_gemms,
            config.hidden_size,
            4 * config.hidden_size,
            bias=False,
            params_dtype=dtype,
            parallel_mode=parallel_mode,
            device="cuda",
            save_original_input=True,
        ).eval()

    # Share params
    with torch.no_grad():
        inner_grouped_linear = grouped_linear.linear_fn
        for i in range(num_gemms):
            setattr(
                ref_grouped_linear,
                f"weight{i}",
                Parameter(getattr(inner_grouped_linear, f"weight{i}").clone()),
            )

    outputs = _test_padding_grouped_linear_accuracy(
        grouped_linear, num_gemms, bs, dtype, config, recipe, fp8
    )
    outputs_ref = _test_padding_grouped_linear_accuracy(
        ref_grouped_linear, num_gemms, bs, dtype, config, recipe, fp8
    )

    # Should be bit-wise match
    for i, (o, o_ref) in enumerate(zip(outputs, outputs_ref)):
        torch.testing.assert_close(o, o_ref, rtol=0, atol=0)


@pytest.mark.parametrize(
    "shape",
    [
        (1, 127, 128, 512),
        (8, 15, 128, 512),
        (8, 1027, 128, 512),
        (16, 10027, 128, 512),
    ],
)
@pytest.mark.parametrize("dtype", param_types, ids=str)
@pytest.mark.parametrize("layout", ["TN", "NN", "NT"])
@pytest.mark.parametrize("accumulate", [False, True])
@pytest.mark.parametrize("use_cutlass", use_cutlass_grouped_gemm)
def test_grouped_gemm(shape, dtype, layout, accumulate, use_cutlass, monkeypatch):
    torch.manual_seed(0)
    z, m, k, n = shape

    dist = torch.sort(torch.randint(0, m, (z - 1,))).values.tolist()
    m_splits = torch.tensor(dist + [m]) - torch.tensor([0] + dist)
    assert m_splits.sum() == m and len(m_splits) == z
    m_splits = m_splits.tolist()

    if layout == "TN":
        A = [torch.randn(n, k, dtype=dtype, device="cuda") for _ in range(z)]  # weight
        B = list(torch.split(torch.randn(m, k, dtype=dtype, device="cuda"), m_splits))  # input
        out = [torch.randn(m, n, dtype=dtype, device="cuda")]  # output
        out_ref = [o.clone() for o in torch.split(out[0], m_splits)]
        grad = False
        single_output = True
    elif layout == "NN":
        A = [torch.randn(n, k, dtype=dtype, device="cuda") for _ in range(z)]  # weight
        B = list(
            torch.split(torch.randn(m, n, dtype=dtype, device="cuda"), m_splits)
        )  # grad_output
        out = [torch.randn(m, k, dtype=dtype, device="cuda")]  # dgrad
        out_ref = [o.clone() for o in torch.split(out[0], m_splits)]
        grad = True
        single_output = True
    else:  # layout == "NT"
        A = list(torch.split(torch.randn(m, k, dtype=dtype, device="cuda"), m_splits))  # input
        B = list(
            torch.split(torch.randn(m, n, dtype=dtype, device="cuda"), m_splits)
        )  # grad_output
        out = [torch.randn(n, k, dtype=dtype, device="cuda") for _ in range(z)]  # wgrad
        out_ref = [o.clone() for o in out]
        grad = True
        single_output = False

    if use_cutlass:
        monkeypatch.setenv("NVTE_USE_CUTLASS_GROUPED_GEMM", "1")

    for i in range(z):
        general_gemm(
            A[i],
            B[i],
            dtype,
            grad=grad,
            accumulate=accumulate,
            layout=layout,
            out=out_ref[i],
        )
    if single_output:
        out_ref = [torch.cat(out_ref)]

    general_grouped_gemm(
        A,
        B,
        out,
        [None] * z,
        dtype,
        m_splits=m_splits,
        grad=grad,
        accumulate=accumulate,
        layout=layout,
        single_output=single_output,
    )

    for o, o_ref in zip(out, out_ref):
        if not use_cutlass:
            # cublas implementation should be bit-wise match
            torch.testing.assert_close(o, o_ref, rtol=0, atol=0)
        else:
            torch.testing.assert_close(o, o_ref, rtol=1.5e-2, atol=1.5e-2)


@pytest.mark.skipif(
    torch.cuda.get_device_capability() != (9, 0),
    reason="Only enable CUTLASS grouped gemm on Hopper",
)
@pytest.mark.parametrize("layout", ["TN", "NN", "NT"])
def test_grouped_gemm_cutlass_empty_groups(layout, monkeypatch):
    dtype = torch.bfloat16
    z, k, n = 1, 2048, 1536
    m_splits = [0] * z

    if layout == "TN":
        A = [torch.randn(n, k, dtype=dtype, device="cuda") for _ in range(z)]  # weight
        B = [torch.empty(0, k, dtype=dtype, device="cuda") for _ in range(z)]  # input
        out = [torch.empty(0, n, dtype=dtype, device="cuda")]  # output
        grad = False
        single_output = True
    elif layout == "NN":
        A = [torch.randn(n, k, dtype=dtype, device="cuda") for _ in range(z)]  # weight
        B = [torch.empty(0, n, dtype=dtype, device="cuda") for _ in range(z)]  # grad_output
        out = [torch.empty(0, k, dtype=dtype, device="cuda")]  # dgrad
        grad = True
        single_output = True
    else:  # layout == "NT"
        A = [torch.empty(0, k, dtype=dtype, device="cuda") for _ in range(z)]  # input
        B = [torch.empty(0, n, dtype=dtype, device="cuda") for _ in range(z)]  # grad_output
        out = [torch.randn(n, k, dtype=dtype, device="cuda") for _ in range(z)]  # wgrad
        grad = True
        single_output = False

    monkeypatch.setenv("NVTE_USE_CUTLASS_GROUPED_GEMM", "1")
    general_grouped_gemm(
        A,
        B,
        out,
        [None] * z,
        dtype,
        m_splits=m_splits,
        grad=grad,
        layout=layout,
        single_output=single_output,
    )
    torch.cuda.synchronize()

    for tensor in out:
        torch.testing.assert_close(tensor, torch.zeros_like(tensor), rtol=0, atol=0)


def _pack_grouped_tensor(grouped_tensor: GroupedTensor, tensors: List[torch.Tensor]) -> None:
    data = grouped_tensor.rowwise_data
    if data is None:
        data = grouped_tensor.columnwise_data
    if data is None:
        raise ValueError("GroupedTensor has no data buffers to pack.")
    offset = 0
    for tensor in tensors:
        numel = tensor.numel()
        data[offset : offset + numel].copy_(tensor.reshape(-1))
        offset += numel


def _make_grouped_tensor_from_splits(
    m_sizes: List[int],
    last_dim: int,
    device: torch.device,
    dtype: torch.dtype,
) -> GroupedTensor:
    first_dims = torch.tensor(m_sizes, device=device, dtype=torch.int64)
    return GroupedTensor.make_grouped_tensor(
        num_tensors=len(m_sizes),
        first_dims=first_dims,
        last_dims=None,
        logical_first_dim=sum(m_sizes),
        logical_last_dim=last_dim,
        quantizer=None,
        device=device,
        dtype=dtype,
    )


def _make_grouped_tensor_uniform(
    num_tensors: int,
    first_dim: int,
    last_dim: int,
    device: torch.device,
    dtype: torch.dtype,
) -> GroupedTensor:
    return GroupedTensor.make_grouped_tensor(
        num_tensors=num_tensors,
        first_dims=None,
        last_dims=None,
        logical_first_dim=num_tensors * first_dim,
        logical_last_dim=last_dim,
        quantizer=None,
        device=device,
        dtype=dtype,
    )


def _apply_grouped_bias_ref(
    base_outs: List[torch.Tensor],
    bias: Optional[List[torch.Tensor]],
    bias_scale: Optional[torch.Tensor],
    m_sizes: List[int],
    dtype: torch.dtype,
) -> List[torch.Tensor]:
    """Reference: add (optionally per-row scaled) bias to each group's output, cast to ``dtype``."""
    if bias is None:
        return list(base_outs)
    if bias_scale is None:
        return [(o.float() + b.float()).to(dtype) for o, b in zip(base_outs, bias)]
    out = []
    offset = 0
    for i, ms in enumerate(m_sizes):
        s = bias_scale[offset : offset + ms].unsqueeze(-1)
        out.append((base_outs[i].float() + bias[i].float() * s).to(dtype))
        offset += ms
    return out


@pytest.mark.parametrize(
    "z, m, n, k",
    [
        (4, 256, 256, 256),
        (4, 512, 256, 512),
        (4, 512, 512, 256),
        (8, 512, 256, 512),
    ],
)
@pytest.mark.parametrize("case", ["no_discrete", "discrete_in", "discrete_out"])
@pytest.mark.parametrize("layout", ["TN", "NN", "NT"])
@pytest.mark.parametrize("accumulate", [False, True])
@pytest.mark.parametrize("use_bias_scale", [False, True])
def test_grouped_gemm_grouped_tensor(z, m, n, k, case, layout, accumulate, use_bias_scale) -> None:
    if torch.cuda.get_device_capability() < (9, 0):
        pytest.skip("Grouped GEMM requires Hopper (SM90) or newer.")
    if torch.cuda.get_device_capability() < (10, 0):
        if tex.get_cublasLt_version() < 130400:
            pytest.skip("Grouped GEMM on Hopper requires cuBLAS 13.4+.")
    if tex.get_cublasLt_version() < 130300:
        pytest.skip("Grouped GEMM requires cuBLAS 13.3+.")
    if not is_bf16_available():
        pytest.skip("bfloat16 is required for grouped GEMM test.")

    torch.manual_seed(0)

    dtype = torch.bfloat16

    split_points = torch.randperm(m - 1)[: z - 1] + 1
    split_points = torch.sort(split_points).values.tolist()
    m_sizes = [split_points[0]]
    m_sizes += [b - a for a, b in zip(split_points[:-1], split_points[1:])]
    m_sizes.append(m - split_points[-1])
    assert sum(m_sizes) == m and len(m_sizes) == z

    if layout == "NT":
        A = [torch.randn(ms, k, dtype=dtype, device="cuda") for ms in m_sizes]  # input
        B = [torch.randn(ms, n, dtype=dtype, device="cuda") for ms in m_sizes]  # grad_output
        out = [torch.randn(n, k, dtype=dtype, device="cuda") for _ in range(z)]  # wgrad
        out_ref = [torch.matmul(B[i].transpose(0, 1).float(), A[i].float()) for i in range(z)]
    else:
        A = [torch.randn(n, k, dtype=dtype, device="cuda") for _ in range(z)]  # weight
        B = [
            torch.randn(ms, k if layout == "TN" else n, dtype=dtype, device="cuda")
            for ms in m_sizes
        ]  # TN --> input, NN --> grad_output
        out = [
            torch.randn(ms, n if layout == "TN" else k, dtype=dtype, device="cuda")
            for ms in m_sizes
        ]  # TN --> output, NN --> dgrad
        if layout == "NN":
            out_ref = [torch.matmul(B[i].float(), A[i].float()) for i in range(z)]
        else:  # layout == "TN"
            out_ref = [torch.matmul(B[i].float(), A[i].transpose(0, 1).float()) for i in range(z)]

    # With host alpha/beta, cuBLAS accumulates in place and rounds the GEMM result to the output
    # dtype before adding it, so the reference does too.
    gemm_ref = out_ref
    if accumulate:
        out_ref = [out[i].float() + o.to(dtype).float() for i, o in enumerate(out_ref)]

    # Bias is applied after GEMM (broadcasted along rows)
    # Match kernel behavior: GEMM output is already in output dtype when bias is added.
    out_ref_no_bias = [o.to(dtype) for o in out_ref]
    if layout == "TN":
        bias_last_dim = n
    else:  # layout == "NT" or "NN"
        bias_last_dim = k
    bias = (
        [torch.randn(1, bias_last_dim, dtype=dtype, device="cuda") for _ in range(z)]
        if case != "discrete_out"
        else None
    )
    bias_scale = None
    if use_bias_scale and bias is not None and layout != "NT":
        bias_scale = torch.randn(m, device="cuda", dtype=torch.float32)
    # Bias add in grouped kernel accumulates in FP32 for BF16/FP16.
    out_ref = _apply_grouped_bias_ref(out_ref_no_bias, bias, bias_scale, m_sizes, dtype)
    # Create grouped tensors based on case
    device = A[0].device
    grouped_A = A
    grouped_out = out
    grouped_out_bias = [o.clone() for o in out]
    grouped_out_no_bias = [o.clone() for o in out]
    grouped_bias = None
    if layout == "TN":
        grouped_A = (
            _make_grouped_tensor_uniform(z, n, k, device, dtype) if case != "discrete_in" else A
        )  # weight
        grouped_B = _make_grouped_tensor_from_splits(m_sizes, k, device, dtype)  # input
        if case != "discrete_out":
            grouped_out = _make_grouped_tensor_from_splits(m_sizes, n, device, dtype)  # output
            grouped_out_bias = _make_grouped_tensor_from_splits(m_sizes, n, device, dtype)
            grouped_out_no_bias = _make_grouped_tensor_from_splits(m_sizes, n, device, dtype)
    elif layout == "NN":
        grouped_A = (
            _make_grouped_tensor_uniform(z, n, k, device, dtype) if case != "discrete_in" else A
        )  # weight
        grouped_B = _make_grouped_tensor_from_splits(m_sizes, n, device, dtype)  # grad_output
        if case != "discrete_out":
            grouped_out = _make_grouped_tensor_from_splits(m_sizes, k, device, dtype)
            grouped_out_bias = _make_grouped_tensor_from_splits(m_sizes, k, device, dtype)
            grouped_out_no_bias = _make_grouped_tensor_from_splits(m_sizes, k, device, dtype)
    else:  # layout == "NT"
        grouped_A = (
            _make_grouped_tensor_from_splits(m_sizes, k, device, dtype)
            if case != "discrete_in"
            else A
        )  # input
        grouped_B = _make_grouped_tensor_from_splits(m_sizes, n, device, dtype)  # grad_output
        if case != "discrete_out":
            grouped_out = _make_grouped_tensor_uniform(z, n, k, device, dtype)  # wgrad
            grouped_out_bias = _make_grouped_tensor_uniform(z, n, k, device, dtype)
            grouped_out_no_bias = _make_grouped_tensor_uniform(z, n, k, device, dtype)
    _pack_grouped_tensor(grouped_B, B)
    if case != "discrete_out":
        _pack_grouped_tensor(grouped_out, out)
        _pack_grouped_tensor(grouped_out_bias, out)
        _pack_grouped_tensor(grouped_out_no_bias, out)
    if case != "discrete_in":
        _pack_grouped_tensor(grouped_A, A)

    if bias is not None:
        grouped_bias = _make_grouped_tensor_uniform(z, 1, bias_last_dim, device, dtype)
        _pack_grouped_tensor(grouped_bias, bias)

    general_grouped_gemm_for_grouped_tensor(
        grouped_A,
        grouped_B,
        grouped_out_no_bias,
        layout=layout,
        accumulate=accumulate,
        bias=None,
    )
    general_grouped_gemm_for_grouped_tensor(
        grouped_A,
        grouped_B,
        grouped_out_bias,
        layout=layout,
        accumulate=accumulate,
        bias=grouped_bias,
        bias_scale=bias_scale,
    )
    out_grouped_no_bias = (
        grouped_out_no_bias
        if isinstance(grouped_out_no_bias, list)
        else grouped_out_no_bias.split_into_quantized_tensors()
    )
    out_grouped_bias = (
        grouped_out_bias
        if isinstance(grouped_out_bias, list)
        else grouped_out_bias.split_into_quantized_tensors()
    )

    out_grouped_manual_bias = _apply_grouped_bias_ref(
        out_grouped_no_bias, bias, bias_scale, m_sizes, dtype
    )
    tols = dtype_tols(dtype)
    for o, o_ref, g in zip(out_grouped_no_bias, out_ref_no_bias, gemm_ref):
        if accumulate:
            # The kernel sums the GEMM result in a different order than the reference, so it may
            # round to a neighboring value. Kernels that add before rounding (device alpha/beta)
            # differ by less. Allow one ulp of the GEMM result.
            g_ulp = ulp(g, dtype)
            o, o_ref = o.float(), o_ref.float()
            o_ref = o_ref + (o - o_ref).clamp(-g_ulp, g_ulp)
        torch.testing.assert_close(o, o_ref, **tols)
    if bias is not None:
        for o, o_ref in zip(out_grouped_bias, out_grouped_manual_bias):
            torch.testing.assert_close(o, o_ref, **tols)


@pytest.mark.parametrize("out_kind", ["discrete", "grouped"])
@pytest.mark.parametrize("out_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("accumulate", [False, True])
def test_grouped_gemm_grouped_tensor_unaligned_out(out_kind, out_dtype, accumulate) -> None:
    """An output that is not 16-byte aligned raises an error instead of faulting on the device.

    A view into a larger buffer need not be aligned, e.g. a Megatron-LM expert main_grad in a
    gradient buffer that packs parameters without padding.
    """
    if not is_module_grouped_tensor_path_supported(None, torch.bfloat16):
        pytest.skip("Grouped GEMM is not supported on this device or cuBLASLt version.")

    torch.manual_seed(0)
    dtype = torch.bfloat16
    device = torch.device("cuda")
    n, k = 256, 128
    m_sizes = [64, 32, 96]
    z = len(m_sizes)
    grouped_A = _make_grouped_tensor_from_splits(m_sizes, k, device, dtype)  # input
    grouped_B = _make_grouped_tensor_from_splits(m_sizes, n, device, dtype)  # grad_output
    _pack_grouped_tensor(
        grouped_A, [torch.randn(ms, k, dtype=dtype, device=device) for ms in m_sizes]
    )
    _pack_grouped_tensor(
        grouped_B, [torch.randn(ms, n, dtype=dtype, device=device) for ms in m_sizes]
    )

    # wgrads in one buffer, starting one element past a 16-byte boundary
    buffer = torch.randn(1 + z * n * k, dtype=out_dtype, device=device)
    before = buffer.clone()
    if out_kind == "discrete":
        out = list(buffer[1:].view(z, n, k).unbind(0))
    else:
        out = GroupedTensor.make_grouped_tensor_from_rowwise_data(
            num_tensors=z, tensor_shape=(n, k), rowwise_data=buffer[1:], dtype=out_dtype
        )

    with pytest.raises(RuntimeError, match="data pointer must be 16-byte aligned"):
        general_grouped_gemm_for_grouped_tensor(
            grouped_A, grouped_B, out, layout="NT", accumulate=accumulate
        )
    torch.cuda.synchronize()  # no asynchronous CUDA error is left behind
    torch.testing.assert_close(buffer, before, rtol=0, atol=0)


def test_grouped_gemm_grouped_tensor_unaligned_input() -> None:
    """An input that is not 16-byte aligned raises an error instead of faulting on the device."""
    if not is_module_grouped_tensor_path_supported(None, torch.bfloat16):
        pytest.skip("Grouped GEMM is not supported on this device or cuBLASLt version.")

    dtype = torch.bfloat16
    device = torch.device("cuda")
    n, k = 256, 128
    m_sizes = [64, 32, 96]
    z = len(m_sizes)
    buffer = torch.randn(1 + z * n * k, dtype=dtype, device=device)
    weights = GroupedTensor.make_grouped_tensor_from_rowwise_data(
        num_tensors=z, tensor_shape=(n, k), rowwise_data=buffer[1:], dtype=dtype
    )
    grouped_x = _make_grouped_tensor_from_splits(m_sizes, k, device, dtype)
    _pack_grouped_tensor(
        grouped_x, [torch.randn(ms, k, dtype=dtype, device=device) for ms in m_sizes]
    )
    grouped_y = _make_grouped_tensor_from_splits(m_sizes, n, device, dtype)

    with pytest.raises(RuntimeError, match="A data pointer must be 16-byte aligned"):
        general_grouped_gemm_for_grouped_tensor(weights, grouped_x, grouped_y, layout="TN")
    torch.cuda.synchronize()  # no asynchronous CUDA error is left behind


@pytest.mark.parametrize("use_bias_scale", [False, True])
def test_grouped_gemm_grouped_tensor_zero_work_bias(use_bias_scale) -> None:
    """A grouped bias operation is a no-op when every group has zero rows.

    Zero-sized CUDA tensors may legally have a null data pointer. Exercise both bias entry points
    so neither the ordinary nor scaled path mistakes that pointer for missing output storage.
    This BF16 case runs on both Hopper and Blackwell when grouped cuBLASLt GEMM is available.
    """
    if not is_module_grouped_tensor_path_supported(
        None,
        torch.bfloat16,
    ):
        pytest.skip("BF16 GroupedTensor GEMM is unavailable.")

    num_groups = 4
    in_features = 256
    out_features = 256
    m_sizes = [0] * num_groups
    dtype = torch.bfloat16
    device = torch.device("cuda")

    weights = [
        torch.randn(out_features, in_features, dtype=dtype, device=device)
        for _ in range(num_groups)
    ]
    biases = [torch.randn(1, out_features, dtype=dtype, device=device) for _ in range(num_groups)]
    grouped_weights = _make_grouped_tensor_uniform(
        num_groups, out_features, in_features, device, dtype
    )
    grouped_input = _make_grouped_tensor_from_splits(m_sizes, in_features, device, dtype)
    grouped_output = _make_grouped_tensor_from_splits(m_sizes, out_features, device, dtype)
    grouped_bias = _make_grouped_tensor_uniform(num_groups, 1, out_features, device, dtype)
    _pack_grouped_tensor(grouped_weights, weights)
    _pack_grouped_tensor(grouped_bias, biases)

    bias_scale = torch.empty(0, dtype=torch.float32, device=device) if use_bias_scale else None
    general_grouped_gemm_for_grouped_tensor(
        grouped_weights,
        grouped_input,
        grouped_output,
        layout="TN",
        bias=grouped_bias,
        bias_scale=bias_scale,
    )
    torch.cuda.synchronize()

    assert grouped_output.rowwise_data.numel() == 0


@pytest.mark.parametrize("layout", ["TN", "NN", "NT"])
@pytest.mark.parametrize("accumulate", [False, True])
@pytest.mark.parametrize(
    "quant_type", ["bf16", "fp8_current_scaling", "mxfp8", "fp8_block_scaling"]
)
def test_grouped_gemm_grouped_tensor_zero_work(layout, accumulate, quant_type) -> None:
    """Grouped GEMM with all-zero split sizes (zero total work).

    For wgrad (NT layout) the output should be zero when not accumulating,
    or unchanged when accumulating with beta=1.
    """
    if not is_bf16_available():
        pytest.skip("bfloat16 is required for grouped GEMM test.")

    z = 4
    k, n = 256, 256
    dtype = torch.bfloat16
    device = torch.device("cuda")

    test_recipe = {
        "bf16": None,
        "fp8_current_scaling": recipe.Float8CurrentScaling(),
        "mxfp8": recipe.MXFP8BlockScaling(),
        "fp8_block_scaling": recipe.Float8BlockScaling(),
    }[quant_type]
    if not is_module_grouped_tensor_path_supported(
        test_recipe,
        dtype,
    ):
        pytest.skip(f"{quant_type} grouped-tensor GEMM is unavailable")

    transa = layout[0] == "T"
    transb = layout[1] == "T"
    zero_first_dims = torch.zeros(z, dtype=torch.int64, device=device)

    def _make_quantizer(fp8_dtype, rowwise, columnwise):
        if quant_type == "fp8_current_scaling":
            quantizer = Float8CurrentScalingQuantizer(fp8_dtype=fp8_dtype, device=device)
            quantizer.set_usage(rowwise=rowwise, columnwise=columnwise)
        elif quant_type == "mxfp8":
            quantizer = MXFP8Quantizer(
                fp8_dtype=fp8_dtype,
                rowwise=rowwise,
                columnwise=columnwise,
            )
        elif quant_type == "fp8_block_scaling":
            quantizer = Float8BlockQuantizer(
                fp8_dtype=fp8_dtype,
                rowwise=rowwise,
                columnwise=columnwise,
                force_pow_2_scales=True,
                amax_epsilon=0.0,
                block_scaling_dim=1,
            )
        else:
            raise ValueError(f"Unsupported quantized zero-work test type {quant_type}")
        quantizer.optimize_for_gemm = True
        return quantizer

    def _make_zero_tokens_grouped_tensor(logical_last_dim, is_a):
        """Create a GroupedTensor with non-zero logical_shape but zero first_dims."""
        buf = torch.randn(0, logical_last_dim, dtype=dtype, device=device)
        if test_recipe is not None:
            if is_a:
                rowwise, columnwise = transa, not transa
            else:
                rowwise, columnwise = not transb, transb
            fp8_dtype = TE_DType[torch.float8_e4m3fn]
            quantizer = _make_quantizer(fp8_dtype, rowwise, columnwise)
            return tex.group_quantize(buf, quantizer, z, zero_first_dims)
        return GroupedTensor.make_grouped_tensor(
            num_tensors=z,
            first_dims=zero_first_dims,
            last_dims=None,
            logical_first_dim=k,
            logical_last_dim=logical_last_dim,
            quantizer=None,
            device=device,
            dtype=dtype,
        )

    if layout in ("TN", "NN"):
        weight_tensors = [torch.randn(n, k, dtype=dtype, device=device) for _ in range(z)]
        if test_recipe is not None:
            grouped_weight = torch.cat(weight_tensors, dim=0)
            weight_quantizer = _make_quantizer(
                TE_DType[torch.float8_e4m3fn],
                rowwise=transa,
                columnwise=not transa,
            )
            grouped_A = tex.group_quantize(
                grouped_weight,
                weight_quantizer,
                z,
                torch.full((z,), n, dtype=torch.int64, device=device),
            )
        else:
            grouped_A = _make_grouped_tensor_uniform(z, n, k, device, dtype)
            _pack_grouped_tensor(grouped_A, weight_tensors)
    else:  # NT
        grouped_A = _make_zero_tokens_grouped_tensor(k, is_a=True)

    b_last_dim = k if layout == "TN" else n
    grouped_B = _make_zero_tokens_grouped_tensor(b_last_dim, is_a=False)

    if layout == "NT":
        out = [torch.randn(n, k, dtype=dtype, device=device) for _ in range(z)]
        grouped_out = _make_grouped_tensor_uniform(z, n, k, device, dtype)
        _pack_grouped_tensor(grouped_out, out)
    else:
        out = [torch.zeros(0, dtype=dtype, device=device) for _ in range(z)]
        out_last_dim = n if layout == "TN" else k
        grouped_out = GroupedTensor.make_grouped_tensor(
            num_tensors=z,
            first_dims=zero_first_dims,
            last_dims=None,
            logical_first_dim=k,
            logical_last_dim=out_last_dim,
            quantizer=None,
            device=device,
            dtype=dtype,
        )

    out_before = [o.clone() for o in out]

    general_grouped_gemm_for_grouped_tensor(
        grouped_A,
        grouped_B,
        grouped_out,
        layout=layout,
        accumulate=accumulate,
    )

    out_result = (
        grouped_out if isinstance(grouped_out, list) else grouped_out.split_into_quantized_tensors()
    )
    for i in range(z):
        if out_result[i].numel() == 0:
            continue
        if accumulate:
            torch.testing.assert_close(out_result[i], out_before[i])
        else:
            torch.testing.assert_close(out_result[i], torch.zeros_like(out_result[i]))


def _make_grouped_tensor_quantized_mxfp8(
    tensors: List[torch.Tensor],
    *,
    rowwise: bool,
    columnwise: bool,
    device: torch.device,
    is_weight: bool = False,
) -> GroupedTensor:
    """Create a quantized MXFP8 GroupedTensor from a list of per-expert tensors.

    For weights (uniform per-expert shape), we generally won't keep it swizzled since we
    might need for future dequantize operations. Swizzling is done internally within
    general_grouped_gemm_for_grouped_tensor call.

    For non-weight tensors (inputs / grad_outputs), we still pass
    ``first_dims`` and keep ``optimize_for_gemm=True``; so the kernel must emit the
    already-swizzled layout up front.
    """
    if not tensors:
        raise ValueError("Expected non-empty tensor list for grouped quantization.")
    quantizer = MXFP8Quantizer(
        fp8_dtype=te.DType.kFloat8E4M3,
        rowwise=rowwise,
        columnwise=columnwise,
    )
    quantizer.optimize_for_gemm = not is_weight
    grouped_input = torch.cat(tensors, dim=0)
    if is_weight:
        first_dims = None
    else:
        first_dims = torch.tensor([t.shape[0] for t in tensors], dtype=torch.int64, device=device)
    return tex.group_quantize(grouped_input, quantizer, len(tensors), first_dims)


def _per_tensor_quantize_mxfp8(
    tensors: List[torch.Tensor],
    *,
    rowwise: bool,
    columnwise: bool,
) -> List:
    """Quantize each tensor individually with MXFP8.
    Used to build reference discrete inputs for grouped GEMM.
    """
    quantizer = MXFP8Quantizer(
        fp8_dtype=te.DType.kFloat8E4M3,
        rowwise=rowwise,
        columnwise=columnwise,
    )
    return [quantizer(t) for t in tensors]


@pytest.mark.parametrize(
    "shape",
    [
        (1, 128, 128, 512),
        (8, 1024, 128, 512),
        (16, 4096, 128, 512),
        (2, 256, 2880, 2880),
    ],
)
@pytest.mark.parametrize("accumulate", [False, True])
@pytest.mark.parametrize("layout", ["TN", "NN", "NT"])
@pytest.mark.parametrize("case", ["no_discrete", "discrete_in", "discrete_out"])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_grouped_gemm_grouped_tensor_mxfp8(
    shape, accumulate, layout: str, case: str, dtype: torch.dtype
) -> None:
    if tex.get_cublasLt_version() < 130300:
        pytest.skip("Grouped GEMM requires cuBLAS 13.3+.")
    if torch.cuda.get_device_capability() < (10, 0):
        pytest.skip("Grouped GEMM requires Blackwell (SM100) or newer.")
    if dtype == torch.bfloat16 and not is_bf16_available():
        pytest.skip("bfloat16 is required for grouped GEMM test.")

    torch.manual_seed(0)
    z, m, k, n = shape
    m_sizes = [m // z] * z

    if layout == "TN":
        A = [torch.randn(n, k, dtype=dtype, device="cuda") for _ in range(z)]  # weight
        B = [torch.randn(ms, k, dtype=dtype, device="cuda") for ms in m_sizes]  # input
        out = [torch.randn(ms, n, dtype=dtype, device="cuda") for ms in m_sizes]  # output
        grad = False
    elif layout == "NN":
        A = [torch.randn(n, k, dtype=dtype, device="cuda") for _ in range(z)]  # weight
        B = [torch.randn(ms, n, dtype=dtype, device="cuda") for ms in m_sizes]  # grad_output
        out = [torch.randn(ms, k, dtype=dtype, device="cuda") for ms in m_sizes]  # dgrad
        grad = True
    else:  # layout == "NT"
        A = [torch.randn(ms, k, dtype=dtype, device="cuda") for ms in m_sizes]  # input
        B = [torch.randn(ms, n, dtype=dtype, device="cuda") for ms in m_sizes]  # grad_output
        out = [torch.randn(n, k, dtype=dtype, device="cuda") for _ in range(z)]  # wgrad
        grad = True

    out_ref = [o.clone() for o in out]

    transa = layout[0] == "T"
    transb = layout[1] == "T"
    a_is_weight = all(t.shape == A[0].shape for t in A)
    a_rowwise, a_columnwise = transa, not transa
    b_rowwise, b_columnwise = not transb, transb
    grouped_A = _make_grouped_tensor_quantized_mxfp8(
        A,
        rowwise=a_rowwise,
        columnwise=a_columnwise,
        device="cuda",
        is_weight=a_is_weight,
    )
    grouped_B = _make_grouped_tensor_quantized_mxfp8(
        B, rowwise=b_rowwise, columnwise=b_columnwise, device="cuda"
    )
    A_fp8 = _per_tensor_quantize_mxfp8(A, rowwise=a_rowwise, columnwise=a_columnwise)
    B_fp8 = _per_tensor_quantize_mxfp8(B, rowwise=b_rowwise, columnwise=b_columnwise)

    general_grouped_gemm(
        A_fp8,
        B_fp8,
        out_ref,
        [None] * z,
        dtype,
        m_splits=m_sizes,
        grad=grad,
        accumulate=accumulate,
        layout=layout,
        single_output=False,
    )

    device = A[0].device

    grouped_out = None
    if case != "discrete_out":
        if layout == "TN":
            grouped_out = _make_grouped_tensor_from_splits(m_sizes, n, device, dtype)
        elif layout == "NN":
            grouped_out = _make_grouped_tensor_from_splits(m_sizes, k, device, dtype)
        else:  # layout == "NT"
            grouped_out = _make_grouped_tensor_uniform(z, n, k, device, dtype)
        _pack_grouped_tensor(grouped_out, out)

    grouped_out_input = out if case == "discrete_out" else grouped_out
    grouped_A_input = A_fp8 if case == "discrete_in" else grouped_A
    general_grouped_gemm_for_grouped_tensor(
        grouped_A_input,
        grouped_B,
        grouped_out_input,
        layout=layout,
        accumulate=accumulate,
    )

    out_grouped = out if case == "discrete_out" else grouped_out.split_into_quantized_tensors()
    tols = dict(rtol=0.125, atol=0.0675)  # mxfp8 tolerance

    for o, o_ref in zip(out_grouped, out_ref):
        torch.testing.assert_close(o, o_ref, **tols)


def _fp8bs_grouped_gemm_available() -> bool:
    """Whether grouped-tensor GEMM supports FP8 block scaling on this system."""
    cc = torch.cuda.get_device_capability()
    if not (9, 0) <= cc <= (11, 0):  # cuBLASLt grouped GEMM window
        return False
    return tex.get_cublasLt_version() >= (130600 if cc < (10, 0) else 130300)


def _tile_scaled_randn(shape, dtype) -> torch.Tensor:
    """Random tensor whose 128x128 tiles have different power-of-2 magnitudes."""
    # Block scales then differ across tiles, so a GEMM that reads the wrong block's scale fails.
    rows, cols = shape
    pow2 = torch.tensor([2.0**e for e in range(-3, 4)], device="cuda")
    tile_grid = ((rows + 127) // 128, (cols + 127) // 128)
    factors = pow2[torch.randint(0, pow2.numel(), tile_grid, device="cuda")]
    factors = factors.repeat_interleave(128, dim=0).repeat_interleave(128, dim=1)
    return (torch.randn(shape, device="cuda") * factors[:rows, :cols]).to(dtype)


def _quantize_fp8bs(tensors, *, rowwise, columnwise, block_scaling_dim, grouped, is_weight):
    quantizer = Float8BlockQuantizer(
        fp8_dtype=te.DType.kFloat8E4M3,
        rowwise=rowwise,
        columnwise=columnwise,
        force_pow_2_scales=True,
        amax_epsilon=0.0,
        block_scaling_dim=block_scaling_dim,
    )
    if not grouped:
        return [quantizer(t) for t in tensors]
    first_dims = (
        None
        if is_weight
        else torch.tensor([t.shape[0] for t in tensors], dtype=torch.int64, device="cuda")
    )
    return tex.group_quantize(torch.cat(tensors, dim=0), quantizer, len(tensors), first_dims)


def _run_fp8bs_grouped_gemm(
    z, m_sizes, k, n, layout, case, weight_block_dim, accumulate, dtype
) -> None:
    if layout == "TN":
        A = [_tile_scaled_randn((n, k), dtype) for _ in range(z)]  # weight
        B = [_tile_scaled_randn((ms, k), dtype) for ms in m_sizes]  # input
        out = [torch.randn(ms, n, dtype=dtype, device="cuda") for ms in m_sizes]  # output
    elif layout == "NN":
        A = [_tile_scaled_randn((n, k), dtype) for _ in range(z)]  # weight
        B = [_tile_scaled_randn((ms, n), dtype) for ms in m_sizes]  # grad_output
        out = [torch.randn(ms, k, dtype=dtype, device="cuda") for ms in m_sizes]  # dgrad
    else:  # layout == "NT"
        A = [_tile_scaled_randn((ms, k), dtype) for ms in m_sizes]  # input
        B = [_tile_scaled_randn((ms, n), dtype) for ms in m_sizes]  # grad_output
        out = [torch.randn(n, k, dtype=dtype, device="cuda") for _ in range(z)]  # wgrad

    out_ref = [o.clone() for o in out]

    transa = layout[0] == "T"
    transb = layout[1] == "T"
    a_is_weight = layout != "NT"
    a_kwargs = dict(
        # Weights always keep rowwise data, as in GroupedLinear (non-grouped 2D quantize also
        # needs rowwise output allocated).
        rowwise=transa or a_is_weight,
        columnwise=not transa,
        block_scaling_dim=weight_block_dim if a_is_weight else 1,
        is_weight=a_is_weight,
    )
    b_kwargs = dict(rowwise=not transb, columnwise=transb, block_scaling_dim=1, is_weight=False)
    A_fp8 = _quantize_fp8bs(A, grouped=False, **a_kwargs)
    B_fp8 = _quantize_fp8bs(B, grouped=False, **b_kwargs)
    grouped_A = A_fp8 if case == "discrete_in" else _quantize_fp8bs(A, grouped=True, **a_kwargs)
    grouped_B = _quantize_fp8bs(B, grouped=True, **b_kwargs)

    general_grouped_gemm(
        A_fp8,
        B_fp8,
        out_ref,
        [None] * z,
        dtype,
        m_splits=m_sizes,
        grad=layout != "TN",
        accumulate=accumulate,
        layout=layout,
        single_output=False,
    )

    device = A[0].device
    grouped_out = None
    if case != "discrete_out":
        if layout == "TN":
            grouped_out = _make_grouped_tensor_from_splits(m_sizes, n, device, dtype)
        elif layout == "NN":
            grouped_out = _make_grouped_tensor_from_splits(m_sizes, k, device, dtype)
        else:
            grouped_out = _make_grouped_tensor_uniform(z, n, k, device, dtype)
        _pack_grouped_tensor(grouped_out, out)

    general_grouped_gemm_for_grouped_tensor(
        grouped_A,
        grouped_B,
        out if case == "discrete_out" else grouped_out,
        layout=layout,
        accumulate=accumulate,
    )
    results = out if case == "discrete_out" else grouped_out.split_into_quantized_tensors()

    tols = dict(rtol=0.125, atol=0.0675)  # same as the MXFP8 test
    for o, o_ref in zip(results, out_ref):
        torch.testing.assert_close(o, o_ref, **tols)


@pytest.mark.parametrize(
    "shape",
    [
        (1, 128, 128, 512),
        (8, 1024, 128, 512),
        (16, 4096, 128, 512),
        # Grouped FP8 block-scaling quantize of the weights requires n to be a multiple of 128.
        (2, 256, 2880, 2944),
    ],
)
@pytest.mark.parametrize("splits", ["uniform", "varying", "zero_experts"])
@pytest.mark.parametrize("weight_block_dim", [1, 2], ids=["w1D", "w2D"])
@pytest.mark.parametrize("accumulate", [False, True])
@pytest.mark.parametrize("layout", ["TN", "NN", "NT"])
@pytest.mark.parametrize("case", ["no_discrete", "discrete_in", "discrete_out"])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_grouped_gemm_grouped_tensor_fp8_block_scaling(
    shape, splits, weight_block_dim, accumulate, layout, case, dtype
) -> None:
    if not _fp8bs_grouped_gemm_available():
        pytest.skip("Grouped GEMM with FP8 block scaling is unavailable on this system.")
    if dtype == torch.bfloat16 and not is_bf16_available():
        pytest.skip("bfloat16 is required for grouped GEMM test.")
    if layout == "NT" and weight_block_dim == 2:
        pytest.skip("NT (wgrad) has no weight operand.")
    z, m, k, n = shape
    if splits != "uniform" and z == 1:
        pytest.skip("Non-uniform splits need more than one expert.")
    torch.manual_seed(0)
    if splits == "uniform":
        m_sizes = [m // z] * z
    elif splits == "varying":
        m_sizes = [128 * (i % 3 + 1) for i in range(z)]
    else:  # Empty experts first, in the middle and, for z=16, last.
        m_sizes = [128 * (i % 3) for i in range(z)]
    # Grouped FP8 block-scaling quantize requires every expert's token count to be a multiple of
    # 128 (its per-expert check is a device assert that release builds strip).
    assert all(ms % 128 == 0 for ms in m_sizes)
    _run_fp8bs_grouped_gemm(z, m_sizes, k, n, layout, case, weight_block_dim, accumulate, dtype)


@pytest.mark.parametrize("layout", ["TN", "NN", "NT"])
@pytest.mark.parametrize("quant_type", ["mxfp8", "fp8_block_scaling"])
def test_grouped_gemm_grouped_tensor_cuda_graph_changed_splits(quant_type, layout) -> None:
    """Grouped quantize and GEMM in a CUDA graph, replayed with changed per-expert splits."""
    if quant_type == "fp8_block_scaling":
        if not _fp8bs_grouped_gemm_available():
            pytest.skip("Grouped GEMM with FP8 block scaling is unavailable on this system.")
    else:
        # As test_grouped_gemm_grouped_tensor_mxfp8, within the cuBLASLt grouped GEMM window.
        if tex.get_cublasLt_version() < 130300:
            pytest.skip("Grouped GEMM requires cuBLAS 13.3+.")
        if not (10, 0) <= torch.cuda.get_device_capability() <= (11, 0):
            pytest.skip("Grouped GEMM with MXFP8 requires Blackwell (SM100 to SM110).")
    if not is_bf16_available():
        pytest.skip("bfloat16 is required for grouped GEMM test.")

    torch.manual_seed(0)
    dtype = torch.bfloat16
    device = torch.device("cuda")
    z, k, n = 4, 256, 384
    capacity = 1024
    # Per-expert token counts: the capture-time splits, then changed splits with zero-token
    # experts (in the middle and at both ends) and fewer tokens than the capacity. Grouped
    # quantization requires every count to be a multiple of 128.
    split_schedule = [
        [256, 128, 384, 256],
        [128, 0, 512, 128],
        [0, 384, 128, 0],
        [384, 256, 0, 384],
    ]
    for splits in split_schedule:
        assert len(splits) == z and sum(splits) <= capacity
        assert all(ms % 128 == 0 for ms in splits)

    transa = layout[0] == "T"
    transb = layout[1] == "T"
    # A is the weight (uniform [n, k] per expert) for TN and NN, and the input for NT. B is the
    # input for TN and the grad output for NN and NT.
    a_is_weight = layout != "NT"
    b_last_dim = k if layout == "TN" else n
    out_last_dim = n if layout == "TN" else k
    static_a = torch.empty(z * n if a_is_weight else capacity, k, dtype=dtype, device=device)
    static_b = torch.empty(capacity, b_last_dim, dtype=dtype, device=device)
    static_first_dims = torch.zeros(z, dtype=torch.int64, device=device)
    if layout == "NT":
        grouped_wgrad = _make_grouped_tensor_uniform(z, n, k, device, dtype)
        static_out = grouped_wgrad.rowwise_data.view(z * n, k)
    else:
        static_out = torch.empty(capacity, out_last_dim, dtype=dtype, device=device)

    def _make_quantizer(*, rowwise, columnwise, is_weight, optimize_for_gemm=True):
        if quant_type == "mxfp8":
            quantizer = MXFP8Quantizer(
                fp8_dtype=te.DType.kFloat8E4M3, rowwise=rowwise, columnwise=columnwise
            )
        else:
            quantizer = Float8BlockQuantizer(
                fp8_dtype=te.DType.kFloat8E4M3,
                rowwise=rowwise,
                columnwise=columnwise,
                force_pow_2_scales=True,
                amax_epsilon=0.0,
                block_scaling_dim=2 if is_weight else 1,
            )
        # GEMM-ready scales, as GroupedLinear requests (FP8 block scaling keeps compact scales).
        quantizer.optimize_for_gemm = optimize_for_gemm
        return quantizer

    a_usage = dict(rowwise=transa or a_is_weight, columnwise=not transa, is_weight=a_is_weight)
    b_usage = dict(rowwise=not transb, columnwise=transb, is_weight=False)
    quantizer_a = _make_quantizer(**a_usage)
    quantizer_b = _make_quantizer(**b_usage)
    # Per-expert quantizers for the split-tensor reference GEMM.
    ref_quantizer_a = _make_quantizer(**a_usage, optimize_for_gemm=False)
    ref_quantizer_b = _make_quantizer(**b_usage, optimize_for_gemm=False)

    def _run():
        """Quantize both operands and run the grouped GEMM without reading splits on the host."""
        if a_is_weight:
            grouped_a = tex.group_quantize(static_a, quantizer_a, z, None)
        else:
            grouped_a = tex.group_quantize(
                static_a,
                quantizer_a,
                z,
                static_first_dims,
                tensor_offsets=tex.splits_to_offsets(static_first_dims, k),
            )
        grouped_b = tex.group_quantize(
            static_b,
            quantizer_b,
            z,
            static_first_dims,
            tensor_offsets=tex.splits_to_offsets(static_first_dims, b_last_dim),
        )
        if layout == "NT":
            grouped_out = grouped_wgrad
        else:
            grouped_out = _GroupedLinear._make_grouped_tensor(
                static_out,
                num_gemms=z,
                split_sizes=static_first_dims,
                tensor_offsets=tex.splits_to_offsets(static_first_dims, out_last_dim),
                last_dim=out_last_dim,
                dtype=dtype,
            )
        general_grouped_gemm_for_grouped_tensor(grouped_a, grouped_b, grouped_out, layout=layout)
        return grouped_a, grouped_b, grouped_out

    def _prepare(splits):
        """Update the device-side splits and refill every static buffer in place."""
        static_first_dims.copy_(torch.tensor(splits, dtype=torch.int64))
        static_a.copy_(_tile_scaled_randn(tuple(static_a.shape), dtype))
        static_b.copy_(_tile_scaled_randn(tuple(static_b.shape), dtype))
        # Values from an earlier run must not survive in the output.
        static_out.copy_(torch.randn_like(static_out))

    def _check(splits, run_name):
        bounds = [0]
        for ms in splits:
            bounds.append(bounds[-1] + ms)
        experts = range(z)
        b_parts = [static_b[bounds[e] : bounds[e + 1]] for e in experts]
        if a_is_weight:
            a_parts = [static_a[e * n : (e + 1) * n] for e in experts]
            results = [static_out[bounds[e] : bounds[e + 1]] for e in experts]
        else:
            a_parts = [static_a[bounds[e] : bounds[e + 1]] for e in experts]
            results = [static_out[e * n : (e + 1) * n] for e in experts]
        expected = [torch.empty_like(r) for r in results]
        general_grouped_gemm(
            [ref_quantizer_a(a) for a in a_parts],
            [ref_quantizer_b(b) for b in b_parts],
            expected,
            [None] * z,
            dtype,
            m_splits=splits,
            grad=layout != "TN",
            layout=layout,
            single_output=False,
        )
        for e in experts:
            torch.testing.assert_close(
                results[e],
                expected[e],
                rtol=0.125,
                atol=0.0675,
                msg=lambda m, e=e: f"{run_name}, splits {splits}, expert {e}: {m}",
            )

    # Eager warm-up outside the capture: initializes kernels, cuBLASLt and the cached grouped
    # GEMM workspaces, and separates eager failures from graph-replay failures.
    _prepare(split_schedule[0])
    _run()
    torch.cuda.synchronize()
    _check(split_schedule[0], "eager")

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured_outputs = _run()  # Keep the captured outputs alive across replays.

    for replay, splits in enumerate(split_schedule):
        _prepare(splits)
        graph.replay()
        torch.cuda.synchronize()
        _check(splits, f"replay {replay}")


@pytest.mark.parametrize(
    "shape",
    [
        (1, 128, 128, 512),
        (8, 1024, 128, 512),
        (16, 4096, 128, 512),
    ],
)
@pytest.mark.parametrize("accumulate", [False, True])
def test_fp8_grouped_gemm(shape, accumulate):
    if not fp8_available:
        pytest.skip(reason_for_no_fp8)

    z, m, k, n = shape
    m_splits = [m // z] * z

    dtype = torch.bfloat16
    A = [torch.randn(n, k, dtype=dtype, device="cuda") for _ in range(z)]  # weight
    B = torch.split(torch.randn(m, k, dtype=dtype, device="cuda"), m_splits)  # input
    out = torch.split(torch.randn(m, n, dtype=dtype, device="cuda"), m_splits)  # output
    out_ref = [o.clone() for o in out]

    # fp8 should be robust enough to this fake scale
    scale = 1 + torch.rand(1, dtype=torch.float32, device="cuda").squeeze()
    amax = torch.zeros(1, 1, dtype=torch.float32, device="cuda")

    a_quantizers = [
        Float8Quantizer(
            scale.clone(),
            amax.clone(),
            te.DType.kFloat8E4M3,
        )
        for _ in range(z)
    ]
    b_quantizers = [
        Float8Quantizer(
            scale.clone(),
            amax.clone(),
            te.DType.kFloat8E4M3,
        )
        for _ in range(z)
    ]

    A_fp8 = []
    B_fp8 = []

    for i in range(z):
        A_fp8.append(a_quantizers[i](A[i]))
        B_fp8.append(b_quantizers[i](B[i]))

    # baseline
    for i in range(z):
        general_gemm(
            A_fp8[i],
            B_fp8[i],
            dtype,
            out=out_ref[i],
            accumulate=accumulate,
        )
    general_grouped_gemm(
        A_fp8,
        B_fp8,
        out,
        [None] * z,
        dtype,
        m_splits=m_splits,
        accumulate=accumulate,
    )

    # should be bit-wise match
    for o, o_ref in zip(out, out_ref):
        torch.testing.assert_close(o, o_ref, rtol=0, atol=0)


_FUSED_GROUPED_GEMM_ENV = "NVTE_GROUPED_LINEAR_USE_FUSED_GROUPED_GEMM"
_ALL_BOOLEAN = all_boolean
_fp8_available, _reason_for_no_fp8 = fp8_available, reason_for_no_fp8
_mxfp8_available, _reason_for_no_mxfp8 = mxfp8_available, reason_for_no_mxfp8
_nvfp4_available, _reason_for_no_nvfp4 = nvfp4_available, reason_for_no_nvfp4
_fp8_block_scaling_available, _reason_for_no_fp8_block_scaling = te.is_fp8_block_scaling_available(
    return_reason=True
)


@pytest.fixture(autouse=True)
def _reset_fp8_state(monkeypatch):
    monkeypatch.delenv(_FUSED_GROUPED_GEMM_ENV, raising=False)
    yield
    FP8GlobalStateManager.reset()
    monkeypatch.delenv(_FUSED_GROUPED_GEMM_ENV, raising=False)


@pytest.mark.parametrize("use_op_fuser", (False, True), ids=("module", "op"))
@pytest.mark.parametrize(
    "single_grouped_weight,single_grouped_bias",
    [(None, None), (False, False), (True, False), (False, True), (True, True)],
    ids=("default", "discrete", "single-weight", "single-bias", "single-weight-and-bias"),
)
def test_grouped_parameter_layout_selected_by_constructor(
    use_op_fuser, single_grouped_weight, single_grouped_bias
):
    """Constructor options alone select registered parameters; defaults stay per-expert."""
    kwargs = {}
    if single_grouped_weight is not None:
        kwargs.update(
            single_grouped_weight=single_grouped_weight,
            single_grouped_bias=single_grouped_bias,
        )
    if use_op_fuser:
        linear = te.ops.GroupedLinear(2, 64, 64, device="cuda", dtype=torch.bfloat16, **kwargs)
    else:
        linear = GroupedLinear(
            2,
            64,
            64,
            device="cuda",
            params_dtype=torch.bfloat16,
            use_grouped_tensor=True,
            **kwargs,
        )

    assert linear.single_grouped_weight is bool(single_grouped_weight)
    assert linear.single_grouped_bias is bool(single_grouped_bias)
    parameters = dict(linear.named_parameters())
    expected_weights = {"weight"} if single_grouped_weight else {"weight0", "weight1"}
    expected_biases = {"bias"} if single_grouped_bias else {"bias0", "bias1"}
    assert parameters.keys() == expected_weights | expected_biases
    if single_grouped_weight:
        assert isinstance(parameters["weight"], GroupedTensor)
    if single_grouped_bias:
        assert isinstance(parameters["bias"], GroupedTensor)


@pytest.mark.parametrize(
    "m_splits,exception",
    [([256, 256], ValueError), (torch.tensor([256, 256]), ValueError)],
    ids=["python-list", "cpu-tensor"],
)
def test_single_grouped_weight_rejects_host_m_splits(m_splits, exception):
    """A single parent parameter must never fall back to host-split per-expert GEMMs."""
    if not is_module_grouped_tensor_path_supported(
        None,
        torch.bfloat16,
    ):
        pytest.skip("Native GroupedTensor GEMM is unavailable on this system.")

    grouped_linear = GroupedLinear(
        2,
        64,
        64,
        bias=False,
        params_dtype=torch.bfloat16,
        device="cuda",
        single_grouped_weight=True,
        use_grouped_tensor=True,
    )
    x = torch.randn(512, 64, dtype=torch.bfloat16, device="cuda")
    with pytest.raises(exception, match="requires.*CUDA"):
        grouped_linear(x, m_splits)


@pytest.mark.parametrize(
    "fp8_recipe",
    [
        pytest.param(None, id="bf16"),
        pytest.param(
            recipe.Float8CurrentScaling(),
            marks=pytest.mark.skipif(not _fp8_available, reason=_reason_for_no_fp8),
            id="fp8-current-scaling",
        ),
        pytest.param(
            recipe.MXFP8BlockScaling(),
            marks=pytest.mark.skipif(not _mxfp8_available, reason=_reason_for_no_mxfp8),
            id="mxfp8",
        ),
        pytest.param(
            recipe.Float8BlockScaling(),
            marks=pytest.mark.skipif(
                not _fp8_block_scaling_available,
                reason=_reason_for_no_fp8_block_scaling,
            ),
            id="fp8-block-scaling",
        ),
        pytest.param(
            recipe.NVFP4BlockScaling(
                disable_stochastic_rounding=True,
                disable_2d_quantization=True,
                row_scaled_activation=True,
                row_scaled_weight=True,
            ),
            marks=pytest.mark.skipif(not _nvfp4_available, reason=_reason_for_no_nvfp4),
            id="nvfp4-row-scaled",
        ),
    ],
)
def test_single_grouped_weight_matches_discrete_grouped_tensor_path(fp8_recipe):
    """Match single and discrete weights while both use CUDA m_splits and grouped GEMM."""
    if not is_module_grouped_tensor_path_supported(
        fp8_recipe,
        torch.bfloat16,
    ):
        pytest.skip("Recipe is not supported with a single grouped weight on this system.")

    FP8GlobalStateManager.reset()

    num_gemms = 3
    in_features = 256
    out_features = 256
    m_splits = torch.tensor([256, 512, 256], dtype=torch.int64, device="cuda")
    total_tokens = int(m_splits.sum())
    weights = torch.randn(
        num_gemms,
        out_features,
        in_features,
        dtype=torch.bfloat16,
        device="cuda",
    )

    discrete = GroupedLinear(
        num_gemms,
        in_features,
        out_features,
        bias=False,
        params_dtype=torch.bfloat16,
        device="cuda",
        use_grouped_tensor=True,
    )
    single = GroupedLinear(
        num_gemms,
        in_features,
        out_features,
        bias=False,
        params_dtype=torch.bfloat16,
        device="cuda",
        single_grouped_weight=True,
        use_grouped_tensor=True,
    )
    with torch.no_grad():
        for idx in range(num_gemms):
            getattr(discrete, f"weight{idx}").copy_(weights[idx])
        single.weight.rowwise_data.view_as(weights).copy_(weights)

    x = torch.randn(total_tokens, in_features, dtype=torch.bfloat16, device="cuda")
    dy = torch.randn(total_tokens, out_features, dtype=torch.bfloat16, device="cuda")
    x_discrete = x.detach().clone().requires_grad_(True)
    x_single = x.detach().clone().requires_grad_(True)

    with autocast(enabled=fp8_recipe is not None, recipe=fp8_recipe):
        y_discrete = discrete(x_discrete, m_splits)
        y_single = single(x_single, m_splits)
    y_discrete.backward(dy)
    y_single.backward(dy)

    tolerances = dict(rtol=1e-2, atol=5e-3)
    torch.testing.assert_close(y_single.float(), y_discrete.float(), **tolerances)
    torch.testing.assert_close(x_single.grad.float(), x_discrete.grad.float(), **tolerances)
    discrete_wgrad = torch.stack(
        [getattr(discrete, f"weight{idx}").grad for idx in range(num_gemms)]
    )
    torch.testing.assert_close(single.weight.grad.float(), discrete_wgrad.float(), **tolerances)


@pytest.mark.skipif(not _mxfp8_available, reason=_reason_for_no_mxfp8)
def test_single_grouped_weight_mxfp8_workspace_cache():
    """BF16 primary weights update one persistent MXFP8 grouped workspace per iteration."""
    mxfp8_recipe = recipe.MXFP8BlockScaling()
    if not is_module_grouped_tensor_path_supported(
        mxfp8_recipe,
        torch.bfloat16,
    ):
        pytest.skip("MXFP8 single-weight GroupedTensor path is unavailable on this system.")
    FP8GlobalStateManager.reset()
    grouped_linear = GroupedLinear(
        2,
        256,
        256,
        bias=False,
        params_dtype=torch.bfloat16,
        device="cuda",
        single_grouped_weight=True,
        use_grouped_tensor=True,
    )

    x = torch.randn(512, 256, dtype=torch.bfloat16, device="cuda", requires_grad=True)
    m_splits = torch.tensor([256, 256], dtype=torch.int64, device="cuda")

    with autocast(enabled=True, recipe=mxfp8_recipe):
        grouped_linear(x, m_splits, is_first_microbatch=True)
        workspace = grouped_linear._fp8_workspaces["weight"]
        assert isinstance(workspace, GroupedTensor)
        pointers = (
            workspace.rowwise_data.data_ptr(),
            workspace.columnwise_data.data_ptr(),
            workspace.scale_inv.data_ptr(),
            workspace.columnwise_scale_inv.data_ptr(),
        )
        old_data = workspace.rowwise_data.clone()

        with torch.no_grad():
            grouped_linear.weight.rowwise_data.add_(1)
        grouped_linear(x, m_splits, is_first_microbatch=False)
        assert torch.equal(workspace.rowwise_data, old_data)

        grouped_linear(x, m_splits, is_first_microbatch=True)
        assert pointers == (
            workspace.rowwise_data.data_ptr(),
            workspace.columnwise_data.data_ptr(),
            workspace.scale_inv.data_ptr(),
            workspace.columnwise_scale_inv.data_ptr(),
        )
        assert not torch.equal(workspace.rowwise_data, old_data)


@pytest.mark.skipif(not _mxfp8_available, reason=_reason_for_no_mxfp8)
@pytest.mark.parametrize("fp8_recipe", [recipe.MXFP8BlockScaling()], ids=recipe_id)
def test_single_grouped_weight_with_disabled_weight_preswizzle(fp8_recipe):
    """Grouped weight preparation preserves a disabled preswizzle decision."""
    FP8GlobalStateManager.reset()
    with quantized_model_init(enabled=True, recipe=fp8_recipe):
        grouped_linear = GroupedLinear(
            2,
            256,
            256,
            bias=False,
            params_dtype=torch.bfloat16,
            device="cuda",
            single_grouped_weight=True,
            use_grouped_tensor=True,
        )

    weight_quantizer = grouped_linear.weight.quantizer
    assert weight_quantizer is not None
    preswizzle = grouped_linear._enable_weight_preswizzle(
        weight_quantizer,
        grouped_linear.weight,
    )
    assert preswizzle is False
    weight_quantizer.optimize_for_gemm = preswizzle
    grouped_weight, new_workspaces = _GroupedLinear._prepare_weights_for_grouped_tensor_gemm(
        (grouped_linear.weight,),
        [weight_quantizer],
        [None],
        num_gemms=grouped_linear.num_gemms,
        single_grouped_weight=True,
        with_quantized_compute=True,
        columnwise_usage=True,
        activation_dtype=torch.bfloat16,
        is_first_microbatch=True,
        skip_fp8_weight_update=None,
        cache_weight=True,
    )

    assert weight_quantizer.optimize_for_gemm is False
    assert len(new_workspaces) == 1
    assert new_workspaces[0] is None
    assert grouped_weight is grouped_linear.weight
    assert hasattr(grouped_weight, "_with_gemm_swizzled_scales")
    assert grouped_weight._with_gemm_swizzled_scales is False


@pytest.mark.skipif(not _mxfp8_available, reason=_reason_for_no_mxfp8)
def test_single_grouped_primary_mxfp8_bypasses_weight_workspace():
    """An MXFP8 primary grouped parameter is already GEMM-ready and is not requantized."""
    mxfp8_recipe = recipe.MXFP8BlockScaling()
    if not is_module_grouped_tensor_path_supported(
        mxfp8_recipe,
        torch.bfloat16,
    ):
        pytest.skip("MXFP8 single-weight GroupedTensor path is unavailable on this system.")
    FP8GlobalStateManager.reset()
    with quantized_model_init(enabled=True, recipe=mxfp8_recipe):
        grouped_linear = GroupedLinear(
            2,
            256,
            256,
            bias=False,
            params_dtype=torch.bfloat16,
            device="cuda",
            single_grouped_weight=True,
            use_grouped_tensor=True,
        )

    x = torch.randn(512, 256, dtype=torch.bfloat16, device="cuda")
    m_splits = torch.tensor([256, 256], dtype=torch.int64, device="cuda")
    with torch.no_grad(), autocast(enabled=True, recipe=mxfp8_recipe):
        grouped_linear(x, m_splits, is_first_microbatch=True)
    assert grouped_linear.weight.quantizer is not None
    assert "weight" not in grouped_linear._fp8_workspaces


@pytest.mark.skipif(not _mxfp8_available, reason=_reason_for_no_mxfp8)
@pytest.mark.parametrize("primary_fp8", [False, True])
@pytest.mark.parametrize("save_original_input", [False, True])
def test_grouped_runtime_usage_transitions(primary_fp8, save_original_input):
    """Preserve primary usages and rebuild missing columnwise workspaces after inference."""
    from transformer_engine.pytorch.distributed import activation_recompute_forward

    fp8_recipe = recipe.MXFP8BlockScaling()
    if not is_module_grouped_tensor_path_supported(fp8_recipe, torch.bfloat16):
        pytest.skip("Native MXFP8 grouped GEMM is unavailable.")
    FP8GlobalStateManager.reset()
    with quantized_model_init(enabled=primary_fp8, recipe=fp8_recipe):
        module = GroupedLinear(
            2,
            128,
            128,
            bias=False,
            params_dtype=torch.bfloat16,
            single_grouped_weight=True,
            use_grouped_tensor=True,
            save_original_input=save_original_input,
        )
    splits = torch.tensor([128, 128], device="cuda")
    x = torch.randn(256, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)

    def run(*, grad_enabled=True, first=False):
        with torch.set_grad_enabled(grad_enabled), autocast(enabled=True, recipe=fp8_recipe):
            return module(x, splits, is_first_microbatch=first)

    run(first=True).sum().backward()
    reference_grad = x.grad.clone()
    reference_wgrad = module.weight.grad.clone()
    weight_q = module.weight.quantizer if primary_fp8 else module._get_weight_quantizers()[0]
    assert weight_q.columnwise_usage
    module.eval()
    run(grad_enabled=False, first=True)
    # Persistent parameters retain columnwise usage; temporary workspaces follow this call.
    assert weight_q.columnwise_usage == primary_fp8
    # Force a rowwise-only workspace, as on a first inference microbatch.
    if not primary_fp8:
        module._fp8_workspaces.clear()
        run(grad_enabled=False, first=True)
        assert module._fp8_workspaces["weight"].columnwise_data is None
    module.train()
    module.weight.grad = None
    x.grad = None
    # Keep two forwards alive before either backward; quantizers are shared references.
    y1, y2 = run(), run()
    assert weight_q.columnwise_usage
    y1.sum().backward()
    y2.sum().backward()
    torch.testing.assert_close(x.grad, 2 * reference_grad, rtol=1e-2, atol=5e-3)
    torch.testing.assert_close(module.weight.grad, 2 * reference_wgrad, rtol=1e-2, atol=5e-3)
    with activation_recompute_forward(activation_recompute=True, recompute_phase=False):
        run(grad_enabled=False, first=True)
    assert weight_q.columnwise_usage
    with activation_recompute_forward(activation_recompute=True, recompute_phase=True):
        run().sum().backward()
    assert weight_q.columnwise_usage
    module.weight.requires_grad_(False)
    run().sum().backward()
    input_q = module.quantizers["scaling_fwd"][module._offsets["input"]]
    assert not input_q.columnwise_usage


@pytest.mark.skipif(not _mxfp8_available, reason=_reason_for_no_mxfp8)
def test_grouped_runtime_recipe_rebuild():
    """Recipe rebuilds replace cached quantizers while preserving saved forwards."""
    recipes = [
        recipe.MXFP8BlockScaling(),
        recipe.Float8CurrentScaling(),
        recipe.MXFP8BlockScaling(),
    ]
    if not all(is_module_grouped_tensor_path_supported(r, torch.bfloat16) for r in recipes):
        pytest.skip("Required native grouped GEMM recipes are unavailable.")
    FP8GlobalStateManager.reset()
    module = GroupedLinear(
        2,
        128,
        128,
        bias=False,
        params_dtype=torch.bfloat16,
        single_grouped_weight=True,
        use_grouped_tensor=True,
    )
    reference = GroupedLinear(
        2,
        128,
        128,
        bias=False,
        params_dtype=torch.bfloat16,
        use_grouped_tensor=True,
    )
    reference.load_state_dict(module.state_dict())
    x = torch.randn(256, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    ref_x = x.detach().clone().requires_grad_(True)
    splits = torch.tensor([128, 128], device="cuda")
    pending = []
    workspaces = []
    for fp8_recipe in recipes:
        with autocast(enabled=True, recipe=fp8_recipe):
            y = module(x, splits, is_first_microbatch=True)
            ref_y = reference(ref_x, splits, is_first_microbatch=True)
        pending.append((y, ref_y))
        workspace = module._fp8_workspaces["weight"]
        assert workspace.quantizer is module._get_weight_quantizers()[0]
        assert all(workspace.quantizer is not old.quantizer for old in workspaces)
        workspaces.append(workspace)
    for y, ref_y in reversed(pending):
        torch.testing.assert_close(y, ref_y, rtol=1e-2, atol=5e-3)
        y.sum().backward()
        ref_y.sum().backward()
    torch.testing.assert_close(x.grad, ref_x.grad, rtol=1e-2, atol=5e-3)
    ref_wgrad = torch.stack([reference.weight0.grad, reference.weight1.grad])
    torch.testing.assert_close(module.weight.grad, ref_wgrad, rtol=1e-2, atol=5e-3)


@pytest.mark.parametrize(
    "use_grouped_tensor,single_bias", [(False, False), (True, False), (True, True)]
)
@pytest.mark.parametrize("use_bias", [False, True])
def test_grouped_linear_return_bias_with_frozen_weights(use_grouped_tensor, single_bias, use_bias):
    """A trainable returned bias keeps the output differentiable when input/weight are frozen."""
    if use_grouped_tensor and not is_module_grouped_tensor_path_supported(None, torch.bfloat16):
        pytest.skip("Native grouped GEMM is unavailable.")
    module = GroupedLinear(
        2,
        128,
        128,
        bias=use_bias,
        return_bias=True,
        params_dtype=torch.bfloat16,
        single_grouped_weight=single_bias,
        single_grouped_bias=single_bias,
        use_grouped_tensor=use_grouped_tensor,
    )
    for weight in _grouped_linear_weight_params(module):
        weight.requires_grad_(False)
    x = torch.randn(256, 128, device="cuda", dtype=torch.bfloat16)
    splits = torch.tensor([128, 128], device="cuda" if use_grouped_tensor else "cpu")
    y, biases = module(x, splits)
    assert y.requires_grad == use_bias
    if not use_bias:
        assert isinstance(biases, list) and len(biases) == 2
        assert all(b.numel() == 0 for b in biases)
        return
    params = _grouped_linear_bias_params(module)
    returned = [biases] if single_bias else biases
    assert len(returned) == len(params)
    assert all(value is param for value, param in zip(returned, params))
    (y.sum() + sum(value.sum() for value in returned)).backward()
    for param in params:
        torch.testing.assert_close(param.grad, torch.ones_like(param.grad), rtol=0, atol=0)


def _clone_outputs(outputs):
    return [None if out is None else out.detach().clone() for out in outputs]


def _grouped_linear_weight_params(module):
    if module.single_grouped_weight:
        return [module.weight]
    return [getattr(module, f"weight{i}") for i in range(module.num_gemms)]


def _grouped_linear_bias_params(module):
    if not module.use_bias:
        return []
    if module.single_grouped_bias:
        return [module.bias]
    return [getattr(module, f"bias{i}") for i in range(module.num_gemms)]


def _run_grouped_parameter_layout(
    *,
    use_grouped_tensor,
    fp8_recipe,
    single_grouped_weight,
    single_grouped_bias,
    use_bias,
    delay_wgrad_compute,
    fuse_wgrad_accumulation,
    x_base,
    dy,
    weights,
    biases,
    m_splits,
    save_original_input=False,
):
    """Run one layout and return all numerically observable forward/backward results."""
    FP8GlobalStateManager.reset()
    num_gemms, out_features, in_features = weights.shape
    module = GroupedLinear(
        num_gemms,
        in_features,
        out_features,
        bias=use_bias,
        params_dtype=torch.bfloat16,
        device="cuda",
        fuse_wgrad_accumulation=fuse_wgrad_accumulation,
        delay_wgrad_compute=delay_wgrad_compute,
        single_grouped_weight=single_grouped_weight,
        single_grouped_bias=single_grouped_bias,
        use_grouped_tensor=use_grouped_tensor,
        save_original_input=save_original_input,
    )

    with torch.no_grad():
        if single_grouped_weight:
            module.weight.rowwise_data.view_as(weights).copy_(weights)
        else:
            for i in range(num_gemms):
                getattr(module, f"weight{i}").copy_(weights[i])
        if use_bias:
            if single_grouped_bias:
                module.bias.rowwise_data.view_as(biases).copy_(biases)
            else:
                for i in range(num_gemms):
                    getattr(module, f"bias{i}").copy_(biases[i])

    flat_main_grad = None
    initial_main_grad = None
    weight_params = _grouped_linear_weight_params(module)
    if fuse_wgrad_accumulation:
        # MCore owns one flat FP32 grad buffer. Discrete parameters receive per-expert
        # views, while a single grouped parameter receives one view over the full range.
        flat_main_grad = torch.full(
            (weights.numel(),),
            0.25,
            dtype=torch.float32,
            device="cuda",
        )
        packed_main_grad = flat_main_grad.view_as(weights)
        main_grad_views = (
            [packed_main_grad]
            if single_grouped_weight
            else [packed_main_grad[i] for i in range(num_gemms)]
        )
        for param, main_grad in zip(weight_params, main_grad_views):
            param.main_grad = main_grad
            param.overwrite_main_grad = False
            param.zero_out_wgrad = False
            param.grad_added_to_main_grad = False
            assert (
                param.main_grad.untyped_storage().data_ptr()
                == flat_main_grad.untyped_storage().data_ptr()
            )
        initial_main_grad = flat_main_grad.clone()

    x = x_base.detach().clone().requires_grad_(True)
    m_splits_arg = (
        torch.tensor(m_splits, dtype=torch.int64, device="cuda") if use_grouped_tensor else m_splits
    )
    with autocast(enabled=fp8_recipe is not None, recipe=fp8_recipe):
        y = module(
            x,
            m_splits_arg,
            is_first_microbatch=False if fuse_wgrad_accumulation else None,
        )
    y.backward(dy)

    if fuse_wgrad_accumulation and delay_wgrad_compute:
        torch.testing.assert_close(flat_main_grad, initial_main_grad, rtol=0, atol=0)

    # The grouped-tensor path computes dbias during the main backward even when dW is delayed.
    if use_bias and use_grouped_tensor:
        assert all(param.grad is not None for param in _grouped_linear_bias_params(module))

    if delay_wgrad_compute:
        module.backward_dw()

    if fuse_wgrad_accumulation:
        assert not torch.equal(flat_main_grad, initial_main_grad)
        for param in weight_params:
            assert param.grad_added_to_main_grad
            assert (
                param.main_grad.untyped_storage().data_ptr()
                == flat_main_grad.untyped_storage().data_ptr()
            )
        packed_wgrad = flat_main_grad.view_as(weights)
    elif single_grouped_weight:
        packed_wgrad = module.weight.grad.view_as(weights)
    else:
        packed_wgrad = torch.stack([param.grad for param in weight_params])

    packed_dbias = None
    if use_bias:
        bias_params = _grouped_linear_bias_params(module)
        if single_grouped_bias:
            packed_dbias = bias_params[0].grad.view_as(biases)
        else:
            packed_dbias = torch.stack([param.grad for param in bias_params])

    return {
        "output": y.detach().clone(),
        "dgrad": x.grad.detach().clone(),
        "wgrad": packed_wgrad.detach().clone(),
        "dbias": None if packed_dbias is None else packed_dbias.detach().clone(),
    }


_GROUPED_PARAMETER_LAYOUTS = [
    pytest.param(False, False, False, id="no-bias-discrete-weight"),
    pytest.param(False, True, False, id="no-bias-single-weight"),
    pytest.param(True, False, False, id="bias-discrete-weight-discrete-bias"),
    pytest.param(True, True, False, id="bias-single-weight-discrete-bias"),
    pytest.param(True, False, True, id="bias-discrete-weight-single-bias"),
    pytest.param(True, True, True, id="bias-single-weight-single-bias"),
]


@pytest.mark.parametrize(
    "use_bias,single_grouped_weight,single_grouped_bias", _GROUPED_PARAMETER_LAYOUTS
)
@pytest.mark.parametrize(
    "fp8_recipe",
    [
        pytest.param(None, id="bf16"),
        pytest.param(
            recipe.Float8CurrentScaling(),
            marks=pytest.mark.skipif(not _fp8_available, reason=_reason_for_no_fp8),
            id="fp8-current-scaling",
        ),
        pytest.param(
            recipe.MXFP8BlockScaling(),
            marks=pytest.mark.skipif(not _mxfp8_available, reason=_reason_for_no_mxfp8),
            id="mxfp8",
        ),
        pytest.param(
            recipe.Float8BlockScaling(),
            marks=pytest.mark.skipif(
                not _fp8_block_scaling_available,
                reason=_reason_for_no_fp8_block_scaling,
            ),
            id="fp8-block-scaling",
        ),
    ],
)
@pytest.mark.parametrize("delay_wgrad_compute", _ALL_BOOLEAN)
@pytest.mark.parametrize("fuse_wgrad_accumulation", _ALL_BOOLEAN)
def test_grouped_parameter_layout_matches_cpu_m_splits(
    use_bias,
    single_grouped_weight,
    single_grouped_bias,
    fp8_recipe,
    delay_wgrad_compute,
    fuse_wgrad_accumulation,
):
    """Match CUDA m_splits and all meaningful parameter layouts against the legacy path."""
    if not is_module_grouped_tensor_path_supported(
        fp8_recipe,
        torch.bfloat16,
    ):
        pytest.skip("Recipe is not supported by the module GroupedTensor path on this system.")
    FP8GlobalStateManager.reset()

    torch.manual_seed(1234)
    # MXFP8 and the grouped FP8 recipes require aligned expert problems. Use the same
    # 256-aligned shapes for every recipe so all precision modes exercise one layout.
    num_gemms = 2
    in_features = 256
    out_features = 256
    m_splits = [256, 512]
    total_tokens = sum(m_splits)
    x_base = (0.1 * torch.randn(total_tokens, in_features, device="cuda")).to(torch.bfloat16)
    dy = (0.1 * torch.randn(total_tokens, out_features, device="cuda")).to(torch.bfloat16)
    weights = (0.1 * torch.randn(num_gemms, out_features, in_features, device="cuda")).to(
        torch.bfloat16
    )
    biases = None
    if use_bias:
        biases = (0.1 * torch.randn(num_gemms, out_features, device="cuda")).to(torch.bfloat16)

    # The CPU m_splits baseline is explicitly the legacy, discrete-parameter contract.
    reference = _run_grouped_parameter_layout(
        use_grouped_tensor=False,
        fp8_recipe=fp8_recipe,
        single_grouped_weight=False,
        single_grouped_bias=False,
        use_bias=use_bias,
        delay_wgrad_compute=delay_wgrad_compute,
        fuse_wgrad_accumulation=fuse_wgrad_accumulation,
        x_base=x_base,
        dy=dy,
        weights=weights,
        biases=biases,
        m_splits=m_splits,
    )

    # The explicit layout flags select discrete or grouped parameters for the CUDA target.
    result = _run_grouped_parameter_layout(
        use_grouped_tensor=True,
        fp8_recipe=fp8_recipe,
        single_grouped_weight=single_grouped_weight,
        single_grouped_bias=single_grouped_bias,
        use_bias=use_bias,
        delay_wgrad_compute=delay_wgrad_compute,
        fuse_wgrad_accumulation=fuse_wgrad_accumulation,
        x_base=x_base,
        dy=dy,
        weights=weights,
        biases=biases,
        m_splits=m_splits,
    )

    tolerances = dict(rtol=1e-2, atol=5e-3)

    for name in ("output", "dgrad", "wgrad", "dbias"):
        if reference[name] is None:
            assert result[name] is None
        else:
            torch.testing.assert_close(
                result[name].float(),
                reference[name].float(),
                **tolerances,
                msg=f"Mismatch for {name}",
            )


@pytest.mark.parametrize(
    "fp8_recipe",
    [
        pytest.param(None, id="bf16"),
        pytest.param(
            recipe.Float8CurrentScaling(),
            marks=pytest.mark.skipif(not _fp8_available, reason=_reason_for_no_fp8),
            id="fp8-current-scaling",
        ),
        pytest.param(
            recipe.MXFP8BlockScaling(),
            marks=pytest.mark.skipif(not _mxfp8_available, reason=_reason_for_no_mxfp8),
            id="mxfp8",
        ),
        pytest.param(
            recipe.Float8BlockScaling(),
            marks=pytest.mark.skipif(
                not _fp8_block_scaling_available,
                reason=_reason_for_no_fp8_block_scaling,
            ),
            id="fp8-block-scaling",
        ),
        pytest.param(
            recipe.NVFP4BlockScaling(disable_stochastic_rounding=True),
            marks=pytest.mark.skipif(not _nvfp4_available, reason=_reason_for_no_nvfp4),
            id="nvfp4",
        ),
    ],
)
@pytest.mark.parametrize("single_grouped_weight", _ALL_BOOLEAN)
def test_grouped_tensor_save_original_input_matches_saved_grouped_input(
    monkeypatch,
    fp8_recipe,
    single_grouped_weight,
):
    """Saving raw input must preserve native grouped forward, dgrad, and wgrad numerics."""
    if not is_module_grouped_tensor_path_supported(fp8_recipe, torch.bfloat16):
        pytest.skip("Recipe is not supported by the module GroupedTensor path on this system.")
    if single_grouped_weight and fp8_recipe is not None and fp8_recipe.nvfp4():
        pytest.skip("NVFP4 grouped quantization does not support 2D weight quantization.")

    def reject_split_fallback(*_args, **_kwargs):
        pytest.fail("save_original_input unexpectedly selected the split-quantize path")

    monkeypatch.setattr(
        "transformer_engine.pytorch.module._split_quantization._split_quantize",
        reject_split_fallback,
    )

    torch.manual_seed(1234)
    num_gemms = 2
    in_features = 256
    out_features = 256
    m_splits = [256, 512]
    total_tokens = sum(m_splits)
    x_base = (0.1 * torch.randn(total_tokens, in_features, device="cuda")).to(torch.bfloat16)
    dy = (0.1 * torch.randn(total_tokens, out_features, device="cuda")).to(torch.bfloat16)
    weights = (0.1 * torch.randn(num_gemms, out_features, in_features, device="cuda")).to(
        torch.bfloat16
    )

    saved_grouped = _run_grouped_parameter_layout(
        use_grouped_tensor=True,
        fp8_recipe=fp8_recipe,
        single_grouped_weight=single_grouped_weight,
        single_grouped_bias=False,
        use_bias=False,
        delay_wgrad_compute=False,
        fuse_wgrad_accumulation=False,
        x_base=x_base,
        dy=dy,
        weights=weights,
        biases=None,
        m_splits=m_splits,
        save_original_input=False,
    )
    saved_original = _run_grouped_parameter_layout(
        use_grouped_tensor=True,
        fp8_recipe=fp8_recipe,
        single_grouped_weight=single_grouped_weight,
        single_grouped_bias=False,
        use_bias=False,
        delay_wgrad_compute=False,
        fuse_wgrad_accumulation=False,
        x_base=x_base,
        dy=dy,
        weights=weights,
        biases=None,
        m_splits=m_splits,
        save_original_input=True,
    )

    for name in ("output", "dgrad", "wgrad"):
        torch.testing.assert_close(
            saved_original[name].float(),
            saved_grouped[name].float(),
            rtol=1e-2,
            atol=5e-3,
            msg=f"Mismatch for {name}",
        )


def _run_grouped_linear_path(
    *,
    enable_grouped_tensor_path: bool,
    fp8_recipe,
    bias: bool,
    fp8_model_params: bool,
    delay_wgrad_compute: bool,
    x_base: torch.Tensor,
    dy: torch.Tensor,
    weights,
    biases,
    m_splits,
    monkeypatch,
):
    FP8GlobalStateManager.reset()
    monkeypatch.setenv(_FUSED_GROUPED_GEMM_ENV, "1" if enable_grouped_tensor_path else "0")

    dtype = x_base.dtype
    num_gemms = len(m_splits)
    in_features = weights[0].size(1)
    out_features = weights[0].size(0)
    use_fp8 = fp8_recipe is not None

    x = x_base.detach().clone().requires_grad_(True)
    with quantized_model_init(enabled=fp8_model_params, recipe=fp8_recipe):
        grouped_linear = GroupedLinear(
            num_gemms,
            in_features,
            out_features,
            bias=bias,
            params_dtype=dtype,
            device="cuda",
            delay_wgrad_compute=delay_wgrad_compute,
        )
    with torch.no_grad():
        for i in range(num_gemms):
            getattr(grouped_linear, f"weight{i}").copy_(weights[i])
            if bias:
                getattr(grouped_linear, f"bias{i}").copy_(biases[i])

    # The fused path is the graph-safe path and accepts a CUDA tensor for split metadata.
    # The legacy path still expects Python split sections in several places.
    m_splits_arg = (
        torch.tensor(m_splits, dtype=torch.int64, device="cuda")
        if enable_grouped_tensor_path
        else m_splits
    )
    with autocast(enabled=use_fp8, recipe=fp8_recipe):
        y = grouped_linear(x, m_splits_arg)
    y.backward(dy)
    if delay_wgrad_compute:
        grouped_linear.backward_dw()

    outputs = [y, x.grad]
    for i in range(num_gemms):
        outputs.append(getattr(grouped_linear, f"weight{i}").grad)
        if bias:
            outputs.append(getattr(grouped_linear, f"bias{i}").grad)
    return _clone_outputs(outputs)


_nvfp4_dequantized_recipes = [
    recipe.NVFP4BlockScaling(
        disable_stochastic_rounding=True,
        row_scaled_activation=True,
        backward_override="dequantized",
    ),
    recipe.NVFP4BlockScaling(
        disable_stochastic_rounding=True,
        disable_2d_quantization=True,
        row_scaled_activation=True,
        row_scaled_weight=True,
        backward_override="dequantized",
    ),
]
_nvfp4_dequantized_recipe_ids = [
    "nvfp4_row_scaled_activation_dequantized",
    "nvfp4_row_scaled_dequantized",
]

_grouped_tensor_path_recipes = [
    None,
    pytest.param(
        recipe.Float8CurrentScaling(),
        marks=pytest.mark.skipif(not _fp8_available, reason=_reason_for_no_fp8),
    ),
    pytest.param(
        recipe.MXFP8BlockScaling(),
        marks=pytest.mark.skipif(not _mxfp8_available, reason=_reason_for_no_mxfp8),
    ),
    pytest.param(
        recipe.MXFP8BlockScaling(enable_2d_quantization=True),
        marks=pytest.mark.skipif(not _mxfp8_available, reason=_reason_for_no_mxfp8),
    ),
    pytest.param(
        recipe.NVFP4BlockScaling(disable_stochastic_rounding=True),
        marks=pytest.mark.skipif(not _nvfp4_available, reason=_reason_for_no_nvfp4),
    ),
    pytest.param(
        recipe.NVFP4BlockScaling(
            disable_stochastic_rounding=True,
            disable_2d_quantization=True,
            row_scaled_activation=True,
            row_scaled_weight=True,
        ),
        marks=pytest.mark.skipif(not _nvfp4_available, reason=_reason_for_no_nvfp4),
    ),
    pytest.param(
        recipe.Float8BlockScaling(),
        marks=pytest.mark.skipif(
            not _fp8_block_scaling_available, reason=_reason_for_no_fp8_block_scaling
        ),
    ),
    *(
        pytest.param(r, marks=pytest.mark.skipif(not _nvfp4_available, reason=_reason_for_no_nvfp4))
        for r in _nvfp4_dequantized_recipes
    ),
]
_grouped_tensor_path_recipe_ids = [
    "bf16",
    "fp8_current_scaling",
    "mxfp8",
    "mxfp8_2d",
    "nvfp4",
    "nvfp4_row_scaled",
    "fp8_block_scaling",
    *_nvfp4_dequantized_recipe_ids,
]


def test_single_grouped_weight_nvfp4_dequantized_backward_matches_discrete():
    """Compare grouped and discrete NVFP4 primary weights with row-scaled dequantized backward."""
    if not _nvfp4_available:
        pytest.skip(_reason_for_no_nvfp4)

    fp8_recipe = _nvfp4_dequantized_recipes[1]
    dtype = torch.bfloat16
    if not is_module_grouped_tensor_path_supported(fp8_recipe, dtype):
        pytest.skip("Recipe is not supported by the module GroupedTensor path on this system.")

    in_features, out_features = 128, 256
    split_sizes = [128, 256]
    m_splits = torch.tensor(split_sizes, dtype=torch.int64, device="cuda")
    torch.manual_seed(1234)
    x_base = (0.1 * torch.randn(sum(split_sizes), in_features, device="cuda")).to(dtype)
    dy = (0.1 * torch.randn(sum(split_sizes), out_features, device="cuda")).to(dtype)

    def run(single_grouped_weight):
        FP8GlobalStateManager.reset()
        # Initialize the same expert weights before the constructor packs them.
        torch.manual_seed(4321)
        with quantized_model_init(enabled=True, recipe=fp8_recipe):
            module = GroupedLinear(
                len(split_sizes),
                in_features,
                out_features,
                bias=False,
                params_dtype=dtype,
                device="cuda",
                single_grouped_weight=single_grouped_weight,
                use_grouped_tensor=True,
            )

        x = x_base.detach().clone().requires_grad_(True)
        with autocast(enabled=True, recipe=fp8_recipe):
            y = module(x, m_splits)
        assert y.grad_fn.use_grouped_tensor_path
        y.backward(dy)

        if single_grouped_weight:
            assert isinstance(module.weight, GroupedTensor)
            assert module.weight.quantizer is not None
            wgrad = module.weight.grad
        else:
            weights = _grouped_linear_weight_params(module)
            assert all(isinstance(weight, NVFP4TensorStorage) for weight in weights)
            wgrad = torch.stack([weight.grad for weight in weights])
        return {"output": y, "dgrad": x.grad, "wgrad": wgrad}

    discrete = run(single_grouped_weight=False)
    single = run(single_grouped_weight=True)
    for name in ("output", "dgrad", "wgrad"):
        torch.testing.assert_close(
            single[name].float(),
            discrete[name].float(),
            rtol=1e-2,
            atol=5e-3,
            msg=f"Mismatch for {name}",
        )


@pytest.mark.parametrize(
    "fp8_recipe", _grouped_tensor_path_recipes, ids=_grouped_tensor_path_recipe_ids
)
@pytest.mark.parametrize("bias", _ALL_BOOLEAN)
@pytest.mark.parametrize("fp8_model_params", _ALL_BOOLEAN)
@pytest.mark.parametrize("delay_wgrad_compute", _ALL_BOOLEAN)
def test_grouped_linear_grouped_tensor_path_matches_legacy(
    fp8_recipe, bias, fp8_model_params, delay_wgrad_compute, monkeypatch
):
    use_fp8 = fp8_recipe is not None
    dtype = torch.bfloat16
    if not is_module_grouped_tensor_path_supported(
        fp8_recipe,
        dtype,
    ):
        pytest.skip("Recipe is not supported by the module GroupedTensor path on this system.")

    if fp8_model_params and not use_fp8:
        pytest.skip("fp8_model_params requires FP8")

    num_gemms = 3
    in_features = 128
    out_features = 128
    m_splits = [128, 256, 384]
    total_tokens = sum(m_splits)

    torch.manual_seed(1234)
    x_base = (0.1 * torch.randn(total_tokens, in_features, device="cuda")).to(dtype)
    dy = (0.1 * torch.randn(total_tokens, out_features, device="cuda")).to(dtype)
    weights = [
        (0.1 * torch.randn(out_features, in_features, device="cuda")).to(dtype)
        for _ in range(num_gemms)
    ]
    biases = None
    if bias:
        biases = [
            (0.1 * torch.randn(out_features, device="cuda")).to(dtype) for _ in range(num_gemms)
        ]

    outputs_legacy = _run_grouped_linear_path(
        enable_grouped_tensor_path=False,
        fp8_recipe=fp8_recipe,
        bias=bias,
        fp8_model_params=fp8_model_params,
        delay_wgrad_compute=delay_wgrad_compute,
        x_base=x_base,
        dy=dy,
        weights=weights,
        biases=biases,
        m_splits=m_splits,
        monkeypatch=monkeypatch,
    )
    outputs_grouped_tensor = _run_grouped_linear_path(
        enable_grouped_tensor_path=True,
        fp8_recipe=fp8_recipe,
        bias=bias,
        fp8_model_params=fp8_model_params,
        delay_wgrad_compute=delay_wgrad_compute,
        x_base=x_base,
        dy=dy,
        weights=weights,
        biases=biases,
        m_splits=m_splits,
        monkeypatch=monkeypatch,
    )

    tols = dict(rtol=1e-2, atol=5e-3)
    if use_fp8:
        tols = dict(rtol=0.05, atol=0.05)
    for grouped_tensor_out, legacy_out in zip(outputs_grouped_tensor, outputs_legacy):
        assert grouped_tensor_out is not None
        assert legacy_out is not None
        torch.testing.assert_close(grouped_tensor_out.float(), legacy_out.float(), **tols)


@pytest.mark.parametrize(
    "fp8_recipe", _grouped_tensor_path_recipes, ids=_grouped_tensor_path_recipe_ids
)
@pytest.mark.parametrize("bias", _ALL_BOOLEAN)
def test_grouped_linear_weight_only_backward(fp8_recipe, bias):
    dtype = torch.bfloat16
    if not is_module_grouped_tensor_path_supported(fp8_recipe, dtype):
        pytest.skip("Recipe is not supported by the module GroupedTensor path on this system.")

    m_splits = torch.tensor([128, 0, 384], dtype=torch.int64, device="cuda")
    num_gemms = m_splits.numel()
    torch.manual_seed(1234)
    x_base = (0.1 * torch.randn(512, 128, device="cuda")).to(dtype)
    dy = (0.1 * torch.randn(512, 256, device="cuda")).to(dtype)
    module = GroupedLinear(
        num_gemms,
        128,
        256,
        bias=bias,
        params_dtype=dtype,
        device="cuda",
        use_grouped_tensor=True,
    )

    def run(input_requires_grad):
        FP8GlobalStateManager.reset()
        module.zero_grad(set_to_none=True)
        x = x_base.detach().clone().requires_grad_(input_requires_grad)
        with autocast(enabled=fp8_recipe is not None, recipe=fp8_recipe):
            y = module(x, m_splits)
        y.backward(dy)
        return [p.grad.clone() for p in module.parameters()]

    expected = run(True)
    actual = run(False)
    for got, ref in zip(actual, expected):
        torch.testing.assert_close(got, ref, rtol=0, atol=0)


def test_grouped_linear_grouped_tensor_path_single_grouped_bias_delay_wgrad(monkeypatch):
    if not is_module_grouped_tensor_path_supported(
        None,
        torch.bfloat16,
    ):
        pytest.skip("BF16 GroupedTensor path is unavailable on this system.")

    monkeypatch.setenv(_FUSED_GROUPED_GEMM_ENV, "1")

    dtype = torch.bfloat16
    num_gemms = 3
    in_features = 64
    out_features = 64
    total_tokens = 64 + 96 + 128
    m_splits = torch.tensor([64, 96, 128], dtype=torch.int64, device="cuda")
    x = torch.randn(total_tokens, in_features, dtype=dtype, device="cuda").requires_grad_()
    dy = torch.randn(x.size(0), out_features, dtype=dtype, device="cuda")

    grouped_linear = GroupedLinear(
        num_gemms,
        in_features,
        out_features,
        bias=True,
        params_dtype=dtype,
        device="cuda",
        delay_wgrad_compute=True,
        single_grouped_bias=True,
    )

    y = grouped_linear(x, m_splits)
    y.backward(dy)
    grouped_linear.backward_dw()


def test_grouped_linear_returns_single_grouped_bias_parameter():
    """return_bias preserves the grouped parent and accumulates dbias into it.

    This mirrors how MCore applies a returned MoE bias::

        x -> GroupedLinear (bias not applied) -> output
                                                   +
        grouped bias [2, 128]
                 |
                 +-> repeat_interleave([256, 256])
                       -> per-token bias [512, 128]
                              |
                              * routing probabilities
                              |
                              +-> loss.backward() -> grouped bias.grad

    Since the loss sums every output feature, each feature of expert ``i`` receives
    ``sum(probs_for_expert_i)``. The identity assertion also ensures that TE returns the
    registered grouped parent rather than copied or split bias tensors.
    """
    if not is_module_grouped_tensor_path_supported(
        None,
        torch.bfloat16,
    ):
        pytest.skip("BF16 GroupedTensor path is unavailable on this system.")

    dtype = torch.bfloat16
    num_gemms = 2
    in_features = 128
    out_features = 128
    m_splits = torch.tensor([256, 256], dtype=torch.int64, device="cuda")
    total_tokens = 512
    grouped_linear = GroupedLinear(
        num_gemms,
        in_features,
        out_features,
        bias=True,
        return_bias=True,
        params_dtype=dtype,
        device="cuda",
        single_grouped_weight=False,
        single_grouped_bias=True,
        use_grouped_tensor=True,
    )

    x = torch.randn(
        total_tokens,
        in_features,
        dtype=dtype,
        device="cuda",
        requires_grad=True,
    )

    probs = torch.cat(
        (
            torch.full((256,), 0.25, dtype=dtype, device="cuda"),
            torch.full((256,), 0.5, dtype=dtype, device="cuda"),
        )
    )
    output, returned_bias = grouped_linear(x, m_splits)

    assert returned_bias is grouped_linear.bias
    assert returned_bias.shape == (num_gemms, out_features)

    bias_per_token = torch.repeat_interleave(
        returned_bias,
        m_splits,
        dim=0,
        output_size=total_tokens,
    )
    biased_output = (output + bias_per_token * probs.reshape(-1, 1)).to(output.dtype)
    biased_output.sum().backward()

    # For token t and output feature j, the externally applied bias contributes
    # bias[expert(t), j] * probs[t] to the summed loss. Therefore every bias feature for
    # expert e receives sum(probs[t]) over that expert's token range. m_splits places the
    # first 256 tokens on expert 0 and the remaining 256 tokens on expert 1.
    expected_dbias = (
        torch.stack(
            (probs[:256].float().sum(), probs[256:].float().sum()),
        )
        .unsqueeze(-1)
        .expand(num_gemms, out_features)
    )
    assert grouped_linear.bias.grad is not None
    # Megatron applies the packed bias in BF16. Compare its gradient against an independently
    # accumulated FP32 reference with a tolerance appropriate for a 256-element BF16 reduction.
    torch.testing.assert_close(
        grouped_linear.bias.grad.float(),
        expected_dbias,
        rtol=5e-2,
        atol=5e-3,
    )


@pytest.mark.parametrize("use_fused_path", [False, True], ids=["legacy", "grouped_tensor"])
@pytest.mark.parametrize("supply", ["out", "dgrad_out", "both"])
def test_grouped_linear_caller_output_buffers(use_fused_path, supply, monkeypatch):
    """Caller-provided forward out and/or backward dgrad_out buffers.

    Checks that a supplied buffer is written in place (bit-for-bit vs internal allocation)
    and, on the fused path with a padded input, that only the valid rows are touched.
    """
    if use_fused_path and not is_module_grouped_tensor_path_supported(
        None,
        torch.bfloat16,
    ):
        pytest.skip("BF16 GroupedTensor path is unavailable on this system.")

    monkeypatch.setenv(_FUSED_GROUPED_GEMM_ENV, "1" if use_fused_path else "0")
    give_out = supply in ("out", "both")
    give_dgrad = supply in ("dgrad_out", "both")

    dtype = torch.bfloat16
    num_gemms = 3
    in_features = 128
    out_features = 128
    m_splits_list = [64, 96, 80]
    valid_tokens = sum(m_splits_list)  # 240
    # The fused path supports a padded input; the legacy path requires tight packing.
    num_rows = valid_tokens + (80 if use_fused_path else 0)
    m_splits = (
        torch.tensor(m_splits_list, dtype=torch.int64, device="cuda")
        if use_fused_path
        else m_splits_list
    )

    torch.manual_seed(1234)
    x_base = (0.1 * torch.randn(num_rows, in_features, device="cuda")).to(dtype)
    dy = torch.zeros(num_rows, out_features, dtype=dtype, device="cuda")
    dy[:valid_tokens] = (0.1 * torch.randn(valid_tokens, out_features, device="cuda")).to(dtype)

    grouped_linear = GroupedLinear(
        num_gemms,
        in_features,
        out_features,
        bias=False,
        params_dtype=dtype,
        device="cuda",
    )

    # Reference: internal allocation.
    x_ref = x_base.detach().clone().requires_grad_(True)
    y_ref = grouped_linear(x_ref, m_splits)
    y_ref.backward(dy)

    # Caller-provided buffers with a sentinel-filled tail (only the requested ones).
    sentinel = 7.0
    out_buf = (
        torch.full((num_rows, out_features), sentinel, dtype=dtype, device="cuda")
        if give_out
        else None
    )
    dgrad_buf = (
        torch.full((num_rows, in_features), sentinel, dtype=dtype, device="cuda")
        if give_dgrad
        else None
    )
    x = x_base.detach().clone().requires_grad_(True)
    y = grouped_linear(x, m_splits, out=out_buf, dgrad_out=dgrad_buf)

    if give_out:
        # Forward output is the caller buffer itself (no copy); padded tail untouched.
        assert y.data_ptr() == out_buf.data_ptr()
        assert tuple(y.shape) == (num_rows, out_features)
        assert torch.all(out_buf[valid_tokens:] == sentinel)
    torch.testing.assert_close(y[:valid_tokens], y_ref[:valid_tokens], rtol=0, atol=0)

    y.backward(dy)

    if give_dgrad:
        # dgrad written into the caller buffer; padded tail untouched.
        assert torch.all(dgrad_buf[valid_tokens:] == sentinel)
        torch.testing.assert_close(
            dgrad_buf[:valid_tokens], x_ref.grad[:valid_tokens], rtol=0, atol=0
        )
    torch.testing.assert_close(x.grad[:valid_tokens], x_ref.grad[:valid_tokens], rtol=0, atol=0)

    # A buffer whose row count does not match the input rows is rejected.
    bad_out = torch.empty(num_rows + 1, out_features, dtype=dtype, device="cuda")
    with pytest.raises(ValueError):
        grouped_linear(x, m_splits, out=bad_out)


@pytest.mark.skipif(not _nvfp4_available, reason=_reason_for_no_nvfp4)
def test_grouped_linear_grouped_tensor_path_skips_non_rht_nvfp4():
    """Non-RHT NVFP4 falls back to split-quantize for discrete parameters.

    Graph-safe grouped quantization currently requires RHT. Discrete parameters have a valid
    split-quantize fallback, so enabling the grouped-tensor path is a preference rather than a
    hard requirement for this parameter layout.
    """
    if torch.cuda.get_device_capability() < (10, 0):
        pytest.skip("NVFP4 GroupedTensor grouped GEMM path requires SM100+")

    FP8GlobalStateManager.reset()

    dtype = torch.bfloat16
    num_gemms = 3
    in_features = 128
    out_features = 128
    m_splits = [128, 256, 384]
    total_tokens = sum(m_splits)

    torch.manual_seed(1234)
    x_base = (0.1 * torch.randn(total_tokens, in_features, device="cuda")).to(dtype)
    dy = (0.1 * torch.randn(total_tokens, out_features, device="cuda")).to(dtype)
    weights = [
        (0.1 * torch.randn(out_features, in_features, device="cuda")).to(dtype)
        for _ in range(num_gemms)
    ]

    fp8_recipe = recipe.NVFP4BlockScaling(
        disable_rht=True,
        disable_stochastic_rounding=True,
    )

    grouped_linear = GroupedLinear(
        num_gemms,
        in_features,
        out_features,
        bias=False,
        params_dtype=dtype,
        device="cuda",
        use_grouped_tensor=True,
    )
    with torch.no_grad():
        for i in range(num_gemms):
            getattr(grouped_linear, f"weight{i}").copy_(weights[i])

    x = x_base.detach().clone().requires_grad_(True)
    with autocast(enabled=True, recipe=fp8_recipe):
        y = grouped_linear(x, m_splits)
    y.backward(dy)

    ref_linears = torch.nn.ModuleList(
        [
            Linear(in_features, out_features, bias=False, params_dtype=dtype, device="cuda")
            for _ in range(num_gemms)
        ]
    )
    with torch.no_grad():
        for i in range(num_gemms):
            ref_linears[i].weight.copy_(weights[i])

    x_ref = x_base.detach().clone().requires_grad_(True)
    with autocast(enabled=True, recipe=fp8_recipe):
        y_ref = torch.cat(
            [ref_linears[i](x_i) for i, x_i in enumerate(torch.split(x_ref, m_splits))]
        )
    y_ref.backward(dy)

    tols = dict(rtol=0, atol=0)
    torch.testing.assert_close(y.float(), y_ref.float(), **tols)
    torch.testing.assert_close(x.grad.float(), x_ref.grad.float(), **tols)
    for i in range(num_gemms):
        torch.testing.assert_close(
            getattr(grouped_linear, f"weight{i}").grad.float(),
            ref_linears[i].weight.grad.float(),
            **tols,
        )


@pytest.mark.parametrize(
    "use_grouped_tensor,single_weight,single_bias",
    [
        (False, False, False),
        (True, False, False),
        (True, True, False),
        (True, False, True),
        (True, True, True),
    ],
    ids=["split", "grouped-discrete", "single-weight", "single-bias", "single-both"],
)
@pytest.mark.parametrize(
    "recipe_name", ["bf16", "delayed", "current", "mxfp8", "high_precision", "dequantized"]
)
@pytest.mark.parametrize("freeze_weight", [False, True])
@pytest.mark.parametrize("input_requires_grad", [False, True])
@pytest.mark.parametrize("delay_wgrad", [False, True])
@pytest.mark.parametrize("grad_storage", ["grad", "preallocated_grad", "main_grad"])
def test_grouped_linear_bias_gradient_accumulation(
    use_grouped_tensor,
    single_weight,
    single_bias,
    recipe_name,
    freeze_weight,
    input_requires_grad,
    delay_wgrad,
    grad_storage,
):
    """Bias gradients accumulate during main backward, independently of deferred/frozen weights."""
    if recipe_name == "bf16":
        fp8_recipe = None
    elif recipe_name == "delayed":
        fp8_recipe = recipe.DelayedScaling()
    elif recipe_name == "current":
        fp8_recipe = recipe.Float8CurrentScaling()
        # Use exact power-of-two scales for the analytical FP32 main_grad reference.
        fp8_recipe.fp8_quant_fwd_inp = recipe.QParams(power_2_scale=True)
        fp8_recipe.fp8_quant_fwd_weight = recipe.QParams(power_2_scale=True)
        fp8_recipe.fp8_quant_bwd_grad = recipe.QParams(power_2_scale=True)
    else:
        if not mxfp8_available:
            pytest.skip(reason_for_no_mxfp8)
        fp8_recipe = recipe.MXFP8BlockScaling(
            backward_override=None if recipe_name == "mxfp8" else recipe_name
        )
    if fp8_recipe is not None and not fp8_available:
        pytest.skip(reason_for_no_fp8)
    if use_grouped_tensor and not is_module_grouped_tensor_path_supported(
        fp8_recipe, torch.bfloat16
    ):
        pytest.skip("Recipe is unsupported by the native grouped-tensor path")

    FP8GlobalStateManager.reset()
    module = GroupedLinear(
        2,
        128,
        128,
        bias=True,
        params_dtype=torch.bfloat16,
        use_grouped_tensor=use_grouped_tensor,
        single_grouped_weight=single_weight,
        single_grouped_bias=single_bias,
        delay_wgrad_compute=delay_wgrad,
        fuse_wgrad_accumulation=grad_storage == "main_grad",
    )
    weights = _grouped_linear_weight_params(module)
    biases = _grouped_linear_bias_params(module)
    with torch.no_grad():
        for param in weights:
            data = param.rowwise_data if isinstance(param, GroupedTensor) else param
            data.fill_(0.125)
            param.requires_grad_(not freeze_weight)
        for param in biases:
            data = param.rowwise_data if isinstance(param, GroupedTensor) else param
            data.fill_(0.5)

    hook_calls = {id(param): 0 for param in module.parameters()}
    flat_main_grad = torch.zeros(2 * 128 * 128, device="cuda", dtype=torch.float32)
    weight_views = flat_main_grad.view(2, 128, 128)
    weight_views = [weight_views] if single_weight else list(weight_views.unbind())
    main_grad_ptrs = []
    if grad_storage == "main_grad":
        # Model MCore's ownership: weight GEMM accumulates into an external flat buffer,
        # while parameter hooks move unfused grads to main_grad and clear the handoff.
        for param, view in zip(weights, weight_views):
            param.main_grad = view
            param.grad_added_to_main_grad = False
            param.overwrite_main_grad = False
            main_grad_ptrs.append(view.data_ptr())
        for param in biases:
            param.main_grad = torch.zeros(param.shape, device="cuda", dtype=torch.float32)
            param.grad_added_to_main_grad = False

        def accumulate(param):
            hook_calls[id(param)] += 1
            if param.grad is not None and not param.grad_added_to_main_grad:
                param.main_grad.add_(param.grad)
            param.grad = None

        for param in module.parameters():
            if not param.requires_grad:
                continue
            if getattr(param, "skip_backward_post_hook", False):
                module.register_wgrad_accumulation_and_reduce_hooks(
                    lambda param=param: accumulate(param)
                )
            else:
                param.register_post_accumulate_grad_hook(accumulate)
    elif grad_storage == "preallocated_grad":
        for param in biases:
            param.grad = torch.zeros(param.shape, device="cuda", dtype=param.dtype)

    splits = torch.tensor([128, 128], dtype=torch.int64, device="cuda")
    total_scale = 0
    try:
        # Decreasing dY avoids delayed-scaling overflow from a larger second amax.
        # Powers of two make output and gradients exactly representable in all tested recipes.
        for step, scale in enumerate((2, 1)):
            total_scale += scale
            for param in weights:
                param.grad = None
            x = torch.full(
                (256, 128),
                0.25,
                device="cuda",
                dtype=torch.bfloat16,
                requires_grad=input_requires_grad,
            )
            with autocast(enabled=fp8_recipe is not None, recipe=fp8_recipe):
                y = module(x, splits, is_first_microbatch=step == 0)
            torch.testing.assert_close(y, torch.full_like(y, 4.5), rtol=0, atol=0)
            y.backward(torch.full_like(y, scale))
            if input_requires_grad:
                torch.testing.assert_close(
                    x.grad, torch.full_like(x.grad, 16 * scale), rtol=0, atol=0
                )
            else:
                assert x.grad is None

            def check_bias_grads():
                for param in biases:
                    grad = param.main_grad if grad_storage == "main_grad" else param.grad
                    assert grad is not None, "bias gradient was not returned by main backward"
                    torch.testing.assert_close(
                        grad, torch.full_like(grad, 128 * total_scale), rtol=0, atol=0
                    )
                    if grad_storage == "main_grad":
                        assert param.grad is None
                        assert hook_calls[id(param)] == step + 1

            check_bias_grads()
            if delay_wgrad:
                module.backward_dw()
                check_bias_grads()  # Deferred weight hooks must not add dbias a second time.
            for param in weights:
                if freeze_weight:
                    assert param.grad is None
                    continue
                grad = param.main_grad if grad_storage == "main_grad" else param.grad
                assert grad is not None
                expected = 32 * (total_scale if grad_storage == "main_grad" else scale)
                torch.testing.assert_close(grad, torch.full_like(grad, expected), rtol=0, atol=0)
            if grad_storage == "main_grad":
                assert [param.main_grad.data_ptr() for param in weights] == main_grad_ptrs
    finally:
        FP8GlobalStateManager.reset()


@pytest.mark.parametrize("device", ["cuda", "meta"])
@pytest.mark.parametrize("single_weight", [False, True])
@pytest.mark.parametrize("single_bias", [False, True])
def test_grouped_linear_delayed_wgrad_hook_ownership(device, single_weight, single_bias):
    """Only weight hooks are deferred, including before meta parameters are materialized."""
    module = GroupedLinear(
        2,
        128,
        128,
        bias=True,
        device=device,
        params_dtype=torch.bfloat16,
        use_grouped_tensor=True,
        single_grouped_weight=single_weight,
        single_grouped_bias=single_bias,
        delay_wgrad_compute=True,
    )
    for name, param in module.named_parameters():
        assert getattr(param, "skip_backward_post_hook", False) == name.startswith("weight")


@pytest.mark.parametrize("backward_override", [None, "high_precision", "dequantized"])
def test_grouped_linear_delay_wgrad_rejects_implicit_fallback(monkeypatch, backward_override):
    """Delayed wgrad reports when a grouped-tensor request used the legacy path."""
    if backward_override is not None and not mxfp8_available:
        pytest.skip(reason_for_no_mxfp8)
    monkeypatch.setattr(
        "transformer_engine.pytorch.module.grouped_linear.is_module_grouped_tensor_path_supported",
        lambda *_args, **_kwargs: False,
    )
    grouped_linear = GroupedLinear(
        2,
        64,
        64,
        bias=True,
        params_dtype=torch.bfloat16,
        device="cuda",
        delay_wgrad_compute=True,
        use_grouped_tensor=True,
    )
    x = torch.randn(64, 64, dtype=torch.bfloat16, device="cuda", requires_grad=True)
    m_splits = torch.tensor([32, 32], dtype=torch.int64, device="cuda")

    with autocast(
        enabled=backward_override is not None,
        recipe=recipe.MXFP8BlockScaling(backward_override=backward_override),
    ):
        grouped_linear(x, m_splits).sum().backward()
    with pytest.raises(
        RuntimeError,
        match="implicit fallback is unsupported with delay_wgrad_compute=True",
    ):
        grouped_linear.backward_dw()


def test_is_module_grouped_tensor_path_supported_nvfp4_dequantized_backward(monkeypatch):
    """Only supported NVFP4 recipes may use the grouped dequantized backward path."""
    monkeypatch.setattr(
        grouped_linear_module, "get_device_compute_capability", lambda device: (10, 0)
    )
    monkeypatch.setattr(tex, "get_cublasLt_build_version", lambda: 130400)
    cublaslt_version = Mock(return_value=130400)
    monkeypatch.setattr(tex, "get_cublasLt_version", cublaslt_version)

    standard_nvfp4 = recipe.NVFP4BlockScaling(
        disable_rht=False,
        row_scaled_activation=False,
        row_scaled_weight=False,
        nvfp4_4over6="none",
        backward_override="dequantized",
    )
    unsupported_recipes = [
        replace(standard_nvfp4, disable_rht=True),
        replace(standard_nvfp4, fp8_format=recipe.Format.UE5M3),
        recipe.NVFP4BlockScaling(row_scaled_activation=True, backward_override="high_precision"),
        recipe.NVFP4BlockScaling(
            disable_rht=False,
            row_scaled_activation=False,
            row_scaled_weight=False,
            nvfp4_4over6="all",
            backward_override="dequantized",
        ),
        recipe.MXFP8BlockScaling(backward_override="dequantized"),
    ]
    dtype = torch.bfloat16
    device = torch.device("cuda:0")
    support_cache = grouped_linear_module._is_module_grouped_tensor_path_supported
    support_cache.cache_clear()
    try:
        for fp8_recipe in [standard_nvfp4, *_nvfp4_dequantized_recipes]:
            assert is_module_grouped_tensor_path_supported(fp8_recipe, dtype, device)
            assert not is_module_grouped_tensor_path_supported(fp8_recipe, torch.float16, device)
        for fp8_recipe in unsupported_recipes:
            assert not is_module_grouped_tensor_path_supported(fp8_recipe, dtype, device)

        cublaslt_version.return_value = 130300
        support_cache.cache_clear()
        assert is_module_grouped_tensor_path_supported(standard_nvfp4, dtype, device)
        for fp8_recipe in _nvfp4_dequantized_recipes:
            assert not is_module_grouped_tensor_path_supported(fp8_recipe, dtype, device)
    finally:
        support_cache.cache_clear()


@pytest.mark.parametrize("single_grouped_weight", _ALL_BOOLEAN)
def test_grouped_linear_graph_safe_nvfp4_dequantized_backward_plumbing(
    monkeypatch, single_grouped_weight
):
    """Save rowwise NVFP4 operands and use dequantized operands for dgrad and delayed wgrad."""
    fp8_recipe = _nvfp4_dequantized_recipes[int(single_grouped_weight)]
    dtype = torch.bfloat16
    num_gemms, in_features, out_features = 2, 8, 4
    inp = torch.zeros(6, in_features, dtype=dtype, requires_grad=True)
    split_sizes = torch.tensor([2, 4], dtype=torch.int64)
    base_offsets = torch.tensor([0, 2, 6], dtype=torch.int64)
    offsets = (base_offsets, base_offsets * in_features, base_offsets * out_features)
    monkeypatch.setattr(tex, "splits_to_offsets_multi", Mock(return_value=(split_sizes, offsets)))
    gemm = Mock()
    monkeypatch.setattr(grouped_linear_module, "general_grouped_gemm_for_grouped_tensor", gemm)
    monkeypatch.setattr(FP8GlobalStateManager, "is_first_fp8_module", Mock(return_value=True))
    reduce = Mock()
    monkeypatch.setattr(FP8GlobalStateManager, "reduce_and_update_fp8_tensors", reduce)

    quantized = {}

    def group_quantize(input_tensor, quantizer, num_tensors, first_dims, *, tensor_offsets=None):
        tensor = GroupedTensorStorage(
            shape=(input_tensor.numel() // input_tensor.size(-1), input_tensor.size(-1)),
            dtype=dtype,
            num_tensors=num_tensors,
            quantizer=quantizer,
            data=torch.zeros(input_tensor.numel() // 2, dtype=torch.uint8),
            scale_inv=torch.ones(num_tensors, dtype=torch.uint8),
            first_dims=first_dims,
            tensor_offsets=tensor_offsets,
        )
        quantized[quantizer] = tensor
        return tensor

    dequantized = {}

    def group_dequantize(input_tensor, otype):
        assert input_tensor.rowwise_data is not None
        assert input_tensor.scale_inv is not None
        assert otype == TE_DType[dtype]
        output = GroupedTensorStorage(
            shape=input_tensor.logical_shape,
            dtype=dtype,
            num_tensors=input_tensor.num_tensors,
            data=torch.zeros(input_tensor.logical_shape, dtype=dtype),
            first_dims=input_tensor.first_dims,
            tensor_offsets=input_tensor.tensor_offsets,
        )
        dequantized[input_tensor] = output
        return output

    monkeypatch.setattr(tex, "group_quantize", group_quantize)
    group_dequantize_mock = Mock(side_effect=group_dequantize)
    monkeypatch.setattr(tex, "group_dequantize", group_dequantize_mock)

    weight_data = torch.zeros(num_gemms, out_features, in_features, dtype=dtype)
    quantized_weights = []
    if single_grouped_weight:
        weights = [
            GroupedTensor.make_grouped_tensor_from_rowwise_data(
                num_tensors=num_gemms,
                tensor_shape=(out_features, in_features),
                rowwise_data=weight_data.view(-1),
            ).requires_grad_()
        ]
    else:
        weights = [weight.requires_grad_() for weight in weight_data.unbind()]
        for weight in weights:
            fp4_weight = NVFP4TensorStorage(
                rowwise_data=torch.zeros(out_features, in_features // 2, dtype=torch.uint8),
                rowwise_scale_inv=torch.ones(out_features, 1, dtype=torch.uint8),
                columnwise_data=None,
                columnwise_scale_inv=None,
                amax_rowwise=torch.ones(1),
                amax_columnwise=None,
                fp4_dtype=te.DType.kFloat4E2M1,
                scale_dtype=te.DType.kFloat8E4M3,
                quantizer=None,
                with_gemm_swizzled_scales=False,
                fake_dtype=dtype,
            )
            fp4_weight.dequantize = Mock(return_value=weight.detach())
            fp4_weight.update_usage = Mock()
            quantized_weights.append(fp4_weight)
        monkeypatch.setattr(
            grouped_linear_module,
            "quantize_weight",
            Mock(side_effect=[(weight, None) for weight in quantized_weights]),
        )

    input_quantizer = Mock()
    weight_quantizers = [Mock() for _ in weights]
    grad_output_quantizer = Mock()
    wgrad_store = grouped_linear_module.WeightGradStore(delay_wgrad_compute=True)
    fwd_args = grouped_linear_module.GroupedLinearFwdArgs(
        inp=inp,
        weights=weights,
        biases=[],
        weight_workspaces=[],
        out=torch.zeros(inp.size(0), out_features, dtype=dtype),
        dgrad_out=torch.zeros_like(inp),
        skip_fp8_weight_update=None,
        m_splits_tensor=split_sizes,
        input_requires_grad=True,
        weights_requires_grad=True,
        input_quantizers=[input_quantizer],
        weight_quantizers=weight_quantizers,
        output_quantizers=[],
        grad_input_quantizers=[],
        grad_weight_quantizers=[],
        grad_output_quantizers=[grad_output_quantizer],
        m_splits=None,
        num_gemms=num_gemms,
        activation_dtype=dtype,
        fp8=True,
        fp8_calibration=False,
        save_original_input=False,
        backward_override=fp8_recipe.backward_override,
        fp8_recipe=fp8_recipe,
        debug=False,
        is_first_microbatch=None,
        cache_weight=False,
        use_grouped_tensor_path=True,
        single_grouped_weight=single_grouped_weight,
        single_grouped_bias=False,
        use_bias=False,
        fuse_wgrad_accumulation=False,
        wgrad_store=wgrad_store,
        cpu_offloading=False,
        is_grad_enabled=True,
    )

    out, _ = _GroupedLinear.apply(inp, fwd_args, *weights)
    assert out.grad_fn.use_grouped_tensor_path
    assert not out.grad_fn.backward_objects.fp8
    assert not out.grad_fn.backward_objects.reduce_and_update_bwd_fp8_tensors
    input_quantizer.set_usage.assert_called_once_with(rowwise=True, columnwise=False)
    for quantizer in weight_quantizers:
        quantizer.set_usage.assert_called_once_with(rowwise=True, columnwise=False)

    out.backward(torch.ones_like(out))
    grad_output_quantizer.set_usage.assert_not_called()
    reduce.assert_not_called()
    for weight in quantized_weights:
        weight.dequantize.assert_called_once_with(dtype=dtype)
        weight.update_usage.assert_not_called()

    assert [call.kwargs["layout"] for call in gemm.call_args_list] == ["TN", "NN"]
    assert all(weight.grad is None for weight in weights)
    wgrad_store.pop()
    assert gemm.call_args.kwargs["layout"] == "NT"
    assert gemm.call_args.args[0] is dequantized[quantized[input_quantizer]]
    assert gemm.call_args.args[1] is gemm.call_args_list[1].args[1]
    assert set(dequantized) == set(quantized.values())
    assert group_dequantize_mock.call_count == 1 + int(single_grouped_weight)
    if single_grouped_weight:
        assert gemm.call_args_list[1].args[0] is dequantized[quantized[weight_quantizers[0]]]
    else:
        for dequantized_weight, quantized_weight in zip(
            gemm.call_args_list[1].args[0], quantized_weights
        ):
            assert dequantized_weight is quantized_weight.dequantize.return_value


@pytest.mark.parametrize("single_grouped_weight", _ALL_BOOLEAN)
def test_grouped_linear_graph_safe_nvfp4_dequantized_distributed_dgrad(
    monkeypatch, single_grouped_weight
):
    """Distributed dgrad must dequantize the rematerialized rowwise weights."""
    dtype = torch.bfloat16
    num_gemms, in_features, out_features = 2, 8, 4
    weights = [Mock() for _ in range(1 if single_grouped_weight else num_gemms)]
    if single_grouped_weight:
        weight_quantizers = [Mock(internal=True)]
        group_shape = (num_gemms * out_features, in_features)
        group_size = num_gemms * out_features * in_features
        group_args = dict(
            shape=group_shape,
            dtype=dtype,
            num_tensors=num_gemms,
            shapes=[(out_features, in_features)] * num_gemms,
        )
        weight_data = torch.zeros(group_size, dtype=dtype)
        materialized = [GroupedTensorStorage(**group_args, quantizer=None, data=weight_data)]
        quantized_group = GroupedTensorStorage(
            **group_args,
            quantizer=weight_quantizers[0],
            data=torch.zeros(group_size // 2, dtype=torch.uint8),
            scale_inv=torch.ones(num_gemms * out_features, dtype=torch.uint8),
        )

        def group_quantize(source, weight_quantizer, num_tensors, first_dims):
            assert source.data_ptr() == weight_data.data_ptr()
            assert source.shape == group_shape
            assert weight_quantizer is weight_quantizers[0]
            assert weight_quantizer.internal is True
            assert num_tensors == num_gemms
            assert first_dims is None
            return quantized_group

        group_dequantize = Mock(
            return_value=GroupedTensorStorage(**group_args, data=torch.zeros_like(weight_data))
        )
        monkeypatch.setattr(tex, "group_quantize", group_quantize)
        monkeypatch.setattr(tex, "group_dequantize", group_dequantize)
    else:
        weight_quantizers = [Mock() for _ in range(num_gemms)]
        materialized = [
            torch.zeros(out_features, in_features, dtype=dtype) for _ in range(num_gemms)
        ]
        quantized_weights = []
        for weight in materialized:
            fp4_weight = NVFP4TensorStorage(
                rowwise_data=torch.zeros(out_features, in_features // 2, dtype=torch.uint8),
                rowwise_scale_inv=torch.ones(out_features, 1, dtype=torch.uint8),
                columnwise_data=None,
                columnwise_scale_inv=None,
                amax_rowwise=torch.ones(1),
                amax_columnwise=None,
                fp4_dtype=te.DType.kFloat4E2M1,
                scale_dtype=te.DType.kFloat8E4M3,
                quantizer=None,
                with_gemm_swizzled_scales=False,
                fake_dtype=dtype,
            )
            fp4_weight.dequantize = Mock(return_value=weight.detach())
            fp4_weight.update_usage = Mock()
            quantized_weights.append(fp4_weight)
        quantize_weight = Mock(side_effect=[(weight, None) for weight in quantized_weights])
        monkeypatch.setattr(grouped_linear_module, "quantize_weight", quantize_weight)

    materialize = Mock(return_value=materialized)
    monkeypatch.setattr(grouped_linear_module, "materialize_weight_for_backward", materialize)
    gemm = Mock()
    monkeypatch.setattr(grouped_linear_module, "general_grouped_gemm_for_grouped_tensor", gemm)

    offsets = torch.tensor([0, 2, 6], dtype=torch.int64)
    args = grouped_linear_module.GroupedLinearGraphSafeBwdArgs(
        grad_output=torch.ones(6, out_features, dtype=dtype),
        weights_fp8=weights,
        m_splits_tensor=torch.tensor([2, 4], dtype=torch.int64),
        input_tensor_offsets=offsets * in_features,
        output_tensor_offsets=offsets * out_features,
        is_dist_weight=True,
        num_gemms=num_gemms,
        in_features=in_features,
        out_features=out_features,
        activation_dtype=dtype,
        fp8=False,
        weights_requires_grad=False,
        grad_output_quantizers=[None] * num_gemms,
        weight_quantizers=weight_quantizers,
        requires_dgrad=True,
        single_grouped_weight=single_grouped_weight,
        backward_override="dequantized",
    )
    grouped_linear_module._grouped_linear_graph_safe_backward(args)

    materialize.assert_called_once_with(weights)
    for quantizer in weight_quantizers:
        quantizer.set_usage.assert_called_once_with(rowwise=True, columnwise=False)
    gemm.assert_called_once()
    assert gemm.call_args.kwargs["layout"] == "NN"
    if single_grouped_weight:
        group_dequantize.assert_called_once_with(quantized_group, TE_DType[dtype])
        assert gemm.call_args.args[0] is group_dequantize.return_value
    else:
        assert quantize_weight.call_count == num_gemms
        for idx, call in enumerate(quantize_weight.call_args_list):
            assert call.kwargs["tensor"] is materialized[idx]
            assert call.kwargs["quantizer"] is weight_quantizers[idx]
            assert call.kwargs["cache"] is False
        for fp4_weight in quantized_weights:
            fp4_weight.dequantize.assert_called_once_with(dtype=dtype)
            fp4_weight.update_usage.assert_not_called()
        assert gemm.call_args.args[0] == [w.dequantize.return_value for w in quantized_weights]


@pytest.mark.parametrize(
    "fp8_recipe",
    [
        None,
        pytest.param(
            recipe.Float8CurrentScaling(),
            marks=pytest.mark.skipif(not _fp8_available, reason=_reason_for_no_fp8),
        ),
        pytest.param(
            recipe.MXFP8BlockScaling(),
            marks=pytest.mark.skipif(not _mxfp8_available, reason=_reason_for_no_mxfp8),
        ),
        pytest.param(
            recipe.NVFP4BlockScaling(disable_stochastic_rounding=True),
            marks=pytest.mark.skipif(not _nvfp4_available, reason=_reason_for_no_nvfp4),
        ),
        pytest.param(
            recipe.Float8BlockScaling(),
            marks=pytest.mark.skipif(
                not _fp8_block_scaling_available, reason=_reason_for_no_fp8_block_scaling
            ),
        ),
        *(
            pytest.param(
                r, marks=pytest.mark.skipif(not _nvfp4_available, reason=_reason_for_no_nvfp4)
            )
            for r in _nvfp4_dequantized_recipes
        ),
    ],
    ids=[
        "bf16",
        "fp8_current_scaling",
        "mxfp8",
        "nvfp4",
        "fp8_block_scaling",
        *_nvfp4_dequantized_recipe_ids,
    ],
)
@pytest.mark.parametrize("bias", _ALL_BOOLEAN)
def test_grouped_linear_fused_path_cuda_graph_safe(fp8_recipe, bias, monkeypatch):
    """Fused GroupedTensor GEMM path should be CUDA graph capturable."""
    use_fp8 = fp8_recipe is not None
    dtype = torch.bfloat16
    if not is_module_grouped_tensor_path_supported(
        fp8_recipe,
        dtype,
    ):
        pytest.skip("Recipe is not supported by the module GroupedTensor path on this system.")

    monkeypatch.setenv(_FUSED_GROUPED_GEMM_ENV, "1")
    FP8GlobalStateManager.reset()

    device = "cuda"
    num_gemms = 3
    in_features = 128
    out_features = 128
    split_sizes = [128, 256, 384]
    total_tokens = sum(split_sizes)
    static_m_splits = torch.tensor(split_sizes, dtype=torch.int64, device=device)

    grouped_linear = GroupedLinear(
        num_gemms,
        in_features,
        out_features,
        bias=bias,
        params_dtype=dtype,
        device=device,
    )
    reference_grouped_linear = GroupedLinear(
        num_gemms,
        in_features,
        out_features,
        bias=bias,
        params_dtype=dtype,
        device=device,
    )
    reference_grouped_linear.load_state_dict(grouped_linear.state_dict())

    static_x = torch.randn(total_tokens, in_features, dtype=dtype, device=device)
    static_x.requires_grad_(True)
    static_dy = torch.randn(total_tokens, out_features, dtype=dtype, device=device)
    static_out_buf = torch.empty(total_tokens, out_features, dtype=dtype, device=device)

    def _zero_grads():
        if static_x.grad is not None:
            static_x.grad.zero_()
        for param in grouped_linear.parameters():
            if param.grad is None:
                param.grad = torch.zeros_like(param)
            else:
                param.grad.zero_()

    def _clone_param_grads():
        return [param.grad.detach().clone() for param in grouped_linear.parameters()]

    def _train_step(x, dy, out_buf, *, use_graphed):
        with autocast(enabled=use_fp8, recipe=fp8_recipe):
            out = (
                graphed_grouped_linear(x, static_m_splits)
                if use_graphed
                else grouped_linear(x, static_m_splits)
            )
        out.backward(dy)
        out_buf.copy_(out)
        return out_buf

    graphed_grouped_linear = te.make_graphed_callables(
        grouped_linear,
        (static_x, static_m_splits),
        num_warmup_iters=3,
        enabled=use_fp8,
        recipe=fp8_recipe,
    )

    fresh_x = torch.randn_like(static_x)
    fresh_dy = torch.randn_like(static_dy)
    with torch.no_grad():
        static_x.copy_(fresh_x)
        static_dy.copy_(fresh_dy)

    _zero_grads()
    graph_out = (
        _train_step(
            static_x,
            static_dy,
            static_out_buf,
            use_graphed=True,
        )
        .detach()
        .clone()
    )
    torch.cuda.synchronize()
    graph_dx = static_x.grad.detach().clone()
    graph_param_grads = _clone_param_grads()

    _zero_grads()
    expected_x = fresh_x.detach().clone().requires_grad_(True)
    expected_dy = fresh_dy.detach().clone()
    with autocast(enabled=use_fp8, recipe=fp8_recipe):
        expected_out = reference_grouped_linear(expected_x, static_m_splits)
    expected_out.backward(expected_dy)

    tols = dict(rtol=1e-2, atol=5e-3)
    if use_fp8:
        tols = dict(rtol=0.05, atol=0.05)
    torch.testing.assert_close(graph_out.float(), expected_out.float(), **tols)
    torch.testing.assert_close(graph_dx.float(), expected_x.grad.float(), **tols)
    for graph_grad, param in zip(graph_param_grads, reference_grouped_linear.parameters()):
        assert param.grad is not None
        torch.testing.assert_close(graph_grad.float(), param.grad.float(), **tols)


def test_fp8_block_scaling_grouped_tensor_path_matches_mxfp8_support():
    """FP8 block scaling takes the grouped-tensor path wherever MXFP8 does, and on Hopper."""
    from transformer_engine.pytorch.ops.basic.grouped_linear import (
        is_op_fuser_grouped_tensor_path_supported,
    )

    dtype = torch.bfloat16
    cc = torch.cuda.get_device_capability()
    for predicate in (
        is_module_grouped_tensor_path_supported,
        is_op_fuser_grouped_tensor_path_supported,
    ):
        fp8bs = predicate(recipe.Float8BlockScaling(), dtype)
        if cc >= (10, 0):
            assert fp8bs == predicate(recipe.MXFP8BlockScaling(), dtype), predicate.__name__
        elif cc >= (9, 0):
            assert fp8bs == (tex.get_cublasLt_version() >= 130600), predicate.__name__


@pytest.mark.parametrize("swizzle_type", ["mxfp8_rowwise", "mxfp8_columnwise", "nvfp4"])
def test_swizzle_scales_and_pack_ptrs_for_discrete_weights(
    swizzle_type: str,
    num_tensors: int = 4,
    shape: Sequence[int] = (160, 96),
):
    """Helper function for preparing discrete weights for cuDNN group GEMM kernel"""

    # Skip unsupported configurations
    if not mxfp8_available and swizzle_type in ("mxfp8_rowwise", "mxfp8_columnwise"):
        pytest.skip(reason_for_no_mxfp8)
    if not nvfp4_available and swizzle_type == "nvfp4":
        pytest.skip(reason_for_no_nvfp4)

    # Construct quantizer
    quantizer = None
    if swizzle_type in ("mxfp8_rowwise", "mxfp8_columnwise"):
        quantizer = MXFP8Quantizer(
            fp8_dtype=te.DType.kFloat8E4M3,
            rowwise=swizzle_type == "mxfp8_rowwise",
            columnwise=swizzle_type == "mxfp8_columnwise",
        )
    elif swizzle_type == "nvfp4":
        quantizer = NVFP4Quantizer(
            columnwise=False,
            with_rht=False,
            with_post_rht_amax=False,
            with_2d_quantization=False,
            stochastic_rounding=False,
            with_random_sign_mask=False,
        )

    # Per-expert tensors: unquantized, quantized with compact scales,
    # quantized with swizzled scales
    device = torch.device("cuda")
    unquantized_tensors = [
        torch.randn(shape, dtype=torch.bfloat16, device=device) for _ in range(num_tensors)
    ]
    quantizer.optimize_for_gemm = False
    tensors_with_compact_scales = [quantizer(t) for t in unquantized_tensors]
    quantizer.optimize_for_gemm = True
    tensors_with_swizzled_scales = [quantizer(t) for t in unquantized_tensors]

    # Extract data and scale buffers
    if swizzle_type in ("mxfp8_rowwise", "nvfp4"):
        data_tensors = [qx._rowwise_data for qx in tensors_with_compact_scales]
        scale_tensors = [qx._rowwise_scale_inv for qx in tensors_with_compact_scales]
        ref_scale_tensors = [qx._rowwise_scale_inv for qx in tensors_with_swizzled_scales]
    elif swizzle_type == "mxfp8_columnwise":
        data_tensors = [qx._columnwise_data for qx in tensors_with_compact_scales]
        scale_tensors = [qx._columnwise_scale_inv for qx in tensors_with_compact_scales]
        ref_scale_tensors = [qx._columnwise_scale_inv for qx in tensors_with_swizzled_scales]
    else:
        raise ValueError("Unrecogized swizzle type")

    # Call the helper function
    data_ptrs, scale_ptrs, swizzled_scales_buffer = (
        tex.grouped_mlp_experimental.swizzle_scales_and_pack_ptrs_for_discrete_weights(
            data_tensors,
            scale_tensors,
            swizzle_type,
            device,
        )
    )

    # Check data pointer values
    expected_data_ptrs = torch.tensor(
        [t.data_ptr() for t in data_tensors],
        dtype=torch.int64,
        device="cpu",
    )
    assert_close(data_ptrs, expected_data_ptrs)

    # Check scale pointer values
    scale_bytes = scale_tensors[0].numel() * scale_tensors[0].element_size()
    expected_scale_ptrs = torch.tensor(
        [swizzled_scales_buffer.data_ptr() + i * scale_bytes for i in range(num_tensors)],
        dtype=torch.int64,
        device="cpu",
    )
    assert_close(scale_ptrs, expected_scale_ptrs)

    # Check swizzled scale values
    swizzled_scales_buffer = swizzled_scales_buffer.view(torch.uint8)
    expected_swizzled_scales_buffer = (
        torch.cat(ref_scale_tensors).view(torch.uint8).view_as(swizzled_scales_buffer)
    )
    assert_close(
        swizzled_scales_buffer,
        expected_swizzled_scales_buffer,
    )

    # Poison the padded compact scales
    if swizzle_type == "mxfp8_rowwise":
        unpadded_scale_shape = (shape[0], shape[1] // 32)
    elif swizzle_type == "mxfp8_columnwise":
        unpadded_scale_shape = (shape[0] // 32, shape[1])
    elif swizzle_type == "nvfp4":
        unpadded_scale_shape = (shape[0], shape[1] // 16)
    for scale in scale_tensors:
        scale[unpadded_scale_shape[0] :, :].view(torch.uint8).fill_(-1)
        scale[:, unpadded_scale_shape[1] :].view(torch.uint8).fill_(-1)

    # Check that swizzling removes poisoned pad scales
    _, _, swizzled_scales_buffer = (
        tex.grouped_mlp_experimental.swizzle_scales_and_pack_ptrs_for_discrete_weights(
            data_tensors,
            scale_tensors,
            swizzle_type,
            device,
        )
    )
    assert_close(
        swizzled_scales_buffer,
        expected_swizzled_scales_buffer,
    )
