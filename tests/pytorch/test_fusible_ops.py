# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

from __future__ import annotations


from collections.abc import Iterable, Sequence
import io
import os
import math
import random
from typing import Optional

import pytest

import transformer_engine
import torch

import transformer_engine.common.recipe
import transformer_engine.pytorch as te
import transformer_engine.pytorch.ops as te_ops
from transformer_engine.pytorch.ops.basic import basic_linear
from transformer_engine.pytorch.ops.basic.grouped_linear import (
    OUTPUT_BUFFER_KEY,
    GRAD_INPUT_BUFFER_KEY,
)
from transformer_engine.pytorch.ops.fuser import OperationFuser
from transformer_engine.pytorch._extra_state import UNSAFE_PICKLE_EXTRA_STATE_ENV

from transformer_engine.pytorch.ops.fused import (
    BackwardActivationBias,
    BackwardAddRMSNorm,
    BackwardLinearAdd,
    BackwardLinearScale,
    ForwardLinearBiasActivation,
    ForwardLinearBiasAdd,
    ForwardLinearScaleAdd,
)
from transformer_engine.pytorch import (
    QuantizedTensor,
    Float8BlockQuantizer,
    Float8CurrentScalingQuantizer,
    Float8Quantizer,
    MXFP8Quantizer,
    NVFP4Quantizer,
    QuantizerRole,
    is_bf16_available,
)

# Import utility functions
from utils import (
    check_weight_cache_graph,
    MegatronTrainingHelper,
    assert_close,
    assert_close_grads,
    dtype_tols,
    make_recipe,
    nvfp4_variant_names,
    quantization_tols,
    record_weight_preparations,
    reset_rng_states,
    update_weight_values,
)

# Check for supported quantization schemes
fp8_available, reason_for_no_fp8 = te.is_fp8_available(return_reason=True)
mxfp8_available, reason_for_no_mxfp8 = te.is_mxfp8_available(return_reason=True)
nvfp4_available, reason_for_no_nvfp4 = te.is_nvfp4_available(return_reason=True)
fp8_block_scaling_available, reason_for_no_fp8_block_scaling = te.is_fp8_block_scaling_available(
    return_reason=True
)
fp8_ue5m3_available, reason_for_no_fp8_ue5m3 = te.is_fp8_ue5m3_available(return_reason=True)

# Supported data types
_dtypes: list[torch.dtype] = [torch.float32, torch.float16]
if is_bf16_available():  # bf16 requires sm_80 or higher
    _dtypes.append(torch.bfloat16)

# Supported devices
_devices: list[torch.device] = [torch.device("cpu"), torch.device("cuda")]

# Supported quantization recipes
_quantization_list: list[Optional[str]] = [None]
if fp8_available:
    _quantization_list.extend(("fp8_delayed_scaling", "fp8_current_scaling"))
if mxfp8_available:
    _quantization_list.append("mxfp8")
if nvfp4_available:
    _quantization_list.append("nvfp4")
    _quantization_list.append("nvfp4_4over6")
    if fp8_ue5m3_available:
        _quantization_list.append("nvfp4_rht_ue5m3")
if fp8_block_scaling_available:
    _quantization_list.append("fp8_block_scaling")


@pytest.fixture(autouse=True, scope="function")
def _reset_rng_states_per_test():
    """Restore torch, CUDA, and Python ``random`` before each test in this module."""
    reset_rng_states()
    yield


def maybe_skip_quantization(
    quantization: Optional[str],
    *,
    dims: Optional[Iterable[int] | int] = None,
    device: Optional[torch.device | str] = None,
    dtype: Optional[torch.dtype] = None,
) -> None:
    """Skip test case if a quantization scheme is not supported"""

    # Don't skip if there is no quantization
    if quantization is None:
        return

    # Check if quantization scheme is supported on device
    if device is not None and torch.device(device).type != "cuda":
        pytest.skip("Quantization is only supported on CUDA devices")
    if quantization in ("fp8", "fp8_delayed_scaling", "fp8_current_scaling") and not fp8_available:
        pytest.skip(reason_for_no_fp8)
    if quantization == "mxfp8" and not mxfp8_available:
        pytest.skip(reason_for_no_mxfp8)
    if quantization in nvfp4_variant_names and not nvfp4_available:
        pytest.skip(reason_for_no_nvfp4)
    if quantization in ("nvfp4_ue5m3", "nvfp4_rht_ue5m3") and not fp8_ue5m3_available:
        pytest.skip(reason_for_no_fp8_ue5m3)
    if quantization == "fp8_block_scaling" and not fp8_block_scaling_available:
        pytest.skip(reason_for_no_fp8_block_scaling)

    # Check dims
    if dims is not None:
        if not isinstance(dims, Iterable):
            dims = (dims,)
        if quantization in ("fp8", "fp8_delayed_scaling", "fp8_current_scaling"):
            if math.prod(dims[:-1]) % 16 != 0 or dims[-1] % 16 != 0:
                pytest.skip("FP8 GEMMs require dims that are divisible by 16")
        elif quantization == "mxfp8":
            if math.prod(dims[:-1]) % 32 != 0 or dims[-1] % 32 != 0:
                pytest.skip("MXFP8 GEMMs require dims that are divisible by 32")
        elif quantization == "fp8_block_scaling":
            if math.prod(dims[:-1]) % 128 != 0 or dims[-1] % 128 != 0:
                pytest.skip("FP8 block scaling requires dims that are divisible by 128")
        elif quantization in nvfp4_variant_names:
            if math.prod(dims[:-1]) % 16 != 0 or dims[-1] % 16 != 0:
                pytest.skip("NVFP4 GEMMs require dims that are divisible by 16")

    # Check dtype
    if dtype is not None:
        if quantization in nvfp4_variant_names and dtype != torch.bfloat16:
            pytest.skip("NVFP4 quantization is only supported with BF16 data")


def test_operation_fuser_caches_plans_by_grad_requirement(monkeypatch) -> None:
    """Cache and restore fusion plans for checkpoint forward and recompute."""

    # Count fusion-plan construction without depending on any particular real
    # fusion implementation. Each distinct fusion configuration invokes this
    # hook once, while a cache hit must bypass it entirely.
    fusion_calls = 0

    def track_fusion(ops, *, recipe):  # pylint: disable=unused-argument
        nonlocal fusion_calls
        fusion_calls += 1
        # Preserve the operation list so this hook observes plan construction
        # without changing the topology under test.
        return ops

    # The fusion registries are class attributes shared by every OperationFuser.
    # pytest's monkeypatch fixture restores all three after the test, preventing
    # this synthetic fusion function from leaking into other tests. Keep only a
    # joint forward-backward fusion hook so each plan build has one countable
    # callback and no registered TE fusion can affect the result.
    monkeypatch.setattr(OperationFuser, "forward_backward_fusion_functions", [track_fusion])
    monkeypatch.setattr(OperationFuser, "forward_fusion_functions", [])
    monkeypatch.setattr(OperationFuser, "backward_fusion_functions", [])

    # One Identity op is enough to exercise the cache. With one basic op,
    # first_op_requiring_backward has an intentionally simple interpretation:
    #   0: backward starts at the Identity op;
    #   1: the boundary is past the only op, so no backward work is required.
    fuser = OperationFuser([te_ops.Identity()])
    x = torch.ones(1, requires_grad=True)
    # maybe_fuse_ops expects one extra-input collection per basic op. Identity
    # has no extra inputs, so its collection is an empty tuple.
    extra_inputs = [()]

    # Phase 1: the original checkpointed forward runs with grad disabled. This
    # is the first invocation, so the fuser must construct and cache the no-grad
    # configuration. The runtime backward boundary is past the only op.
    fuser.maybe_fuse_ops(False, None, x, extra_inputs)
    assert fusion_calls == 1
    assert fuser.first_op_requiring_backward == 1
    no_grad_forward_ops = fuser._forward_ops
    no_grad_backward_ops = fuser._backward_ops

    # Phase 2: backward replays the checkpointed region with grad enabled. The
    # backward boundary is part of the fusion key, allowing future fusion rules
    # to choose a training-specific topology. The first grad-enabled invocation
    # therefore constructs and caches a second configuration.
    fuser.maybe_fuse_ops(True, None, x, extra_inputs)
    assert fusion_calls == 2
    assert fuser.first_op_requiring_backward == 0
    grad_forward_ops = fuser._forward_ops
    grad_backward_ops = fuser._backward_ops
    assert grad_forward_ops is not no_grad_forward_ops
    assert grad_backward_ops is not no_grad_backward_ops

    # Phase 3: the next checkpointed forward must select the exact no-grad lists
    # cached in phase 1. Before the cache was added, every boundary transition
    # rebuilt the fused operations and called track_fusion again.
    fuser.maybe_fuse_ops(False, None, x, extra_inputs)
    assert fusion_calls == 2
    assert fuser.first_op_requiring_backward == 1
    assert fuser._forward_ops is no_grad_forward_ops
    assert fuser._backward_ops is no_grad_backward_ops

    # Phase 4: another recomputation must likewise restore the grad-enabled
    # lists from phase 2. The full alternating sequence has built only the two
    # configurations represented by its two fusion keys.
    fuser.maybe_fuse_ops(True, None, x, extra_inputs)
    assert fusion_calls == 2
    assert fuser.first_op_requiring_backward == 0
    assert fuser._forward_ops is grad_forward_ops
    assert fuser._backward_ops is grad_backward_ops


def test_operation_fuser_resets_recipe_state_independently_from_plan_cache(monkeypatch) -> None:
    """Track recipe-state resets independently from fusion-plan construction."""

    fusion_calls = 0

    def track_fusion(ops, *, recipe):  # pylint: disable=unused-argument
        nonlocal fusion_calls
        fusion_calls += 1
        return ops

    # Replace the process-wide fusion registries so one callback corresponds to
    # one plan construction. monkeypatch restores the registries after the test.
    monkeypatch.setattr(OperationFuser, "forward_backward_fusion_functions", [track_fusion])
    monkeypatch.setattr(OperationFuser, "forward_fusion_functions", [])
    monkeypatch.setattr(OperationFuser, "backward_fusion_functions", [])

    op = te_ops.Identity()
    reset_recipes = []
    first_forward_calls = 0

    def track_recipe_reset(*, recipe):
        reset_recipes.append(recipe)

    def track_first_forward():
        nonlocal first_forward_calls
        first_forward_calls += 1

    # Identity has no quantizers, so replace its state hooks with counters. This
    # keeps the test CPU-only and isolates OperationFuser's reset decisions.
    monkeypatch.setattr(op, "reset_recipe_state", track_recipe_reset)
    monkeypatch.setattr(op, "pre_first_fuser_forward", track_first_forward)

    fuser = OperationFuser([op])
    x = torch.ones(1)
    extra_inputs = [()]

    current_scaling = transformer_engine.common.recipe.Float8CurrentScaling(backward_override=None)
    fuser.maybe_fuse_ops(False, current_scaling, x, extra_inputs)
    assert reset_recipes == [current_scaling]
    assert first_forward_calls == 1
    assert fusion_calls == 1

    # A fresh but equivalent recipe does not invalidate state or the plan.
    equivalent_current_scaling = transformer_engine.common.recipe.Float8CurrentScaling(
        backward_override=None
    )
    fuser.maybe_fuse_ops(False, equivalent_current_scaling, x, extra_inputs)
    assert reset_recipes == [current_scaling]
    assert first_forward_calls == 1
    assert fusion_calls == 1

    # A recipe representation change selects a new plan without resetting the
    # op's quantizers when the changed setting does not affect their state.
    equivalent_current_scaling.fp8_dpa = True
    fuser.maybe_fuse_ops(False, equivalent_current_scaling, x, extra_inputs)
    assert reset_recipes == [current_scaling]
    assert fusion_calls == 2

    # Backward override affects both recipe state and fusion topology, so it
    # triggers one reset and constructs a distinct cached plan.
    overridden_current_scaling = transformer_engine.common.recipe.Float8CurrentScaling(
        backward_override="high_precision"
    )
    fuser.maybe_fuse_ops(False, overridden_current_scaling, x, extra_inputs)
    assert reset_recipes == [current_scaling, overridden_current_scaling]
    assert first_forward_calls == 1
    assert fusion_calls == 3

    delayed_scaling = transformer_engine.common.recipe.DelayedScaling(
        amax_history_len=8,
        backward_override=None,
    )
    fuser.maybe_fuse_ops(False, delayed_scaling, x, extra_inputs)
    assert reset_recipes == [current_scaling, overridden_current_scaling, delayed_scaling]
    assert first_forward_calls == 1
    assert fusion_calls == 4

    # Amax history length changes the recipe representation, so reset the
    # delayed-scaling state and build a new fusion plan.
    resized_delayed_scaling = transformer_engine.common.recipe.DelayedScaling(
        amax_history_len=16,
        backward_override=None,
    )
    fuser.maybe_fuse_ops(False, resized_delayed_scaling, x, extra_inputs)
    assert reset_recipes == [
        current_scaling,
        overridden_current_scaling,
        delayed_scaling,
        resized_delayed_scaling,
    ]
    assert first_forward_calls == 1
    assert fusion_calls == 5

    # Repeating the exact recipe parameters performs neither operation again.
    fuser.maybe_fuse_ops(False, resized_delayed_scaling, x, extra_inputs)
    assert len(reset_recipes) == 4
    assert first_forward_calls == 1
    assert fusion_calls == 5


def test_operation_fuser_rebuilds_for_extra_recipe_attribute(monkeypatch) -> None:
    """A monkey-patched recipe flag must select a new fusion plan."""

    seen_flags = []

    def track_fusion(ops, *, recipe):
        seen_flags.append(getattr(recipe, "enable_cutedsl_fused_grouped_mlp", False))
        return ops

    monkeypatch.setattr(OperationFuser, "forward_backward_fusion_functions", [track_fusion])
    monkeypatch.setattr(OperationFuser, "forward_fusion_functions", [])
    monkeypatch.setattr(OperationFuser, "backward_fusion_functions", [])

    op = te_ops.Identity()
    monkeypatch.setattr(op, "reset_recipe_state", lambda **_: None)
    monkeypatch.setattr(op, "pre_first_fuser_forward", lambda: None)
    fuser = OperationFuser([op])
    recipe = transformer_engine.common.recipe.CustomRecipe(qfactory=lambda role: None)
    x = torch.ones(1)
    extra_inputs = [()]

    fuser.maybe_fuse_ops(False, recipe, x, extra_inputs)
    assert seen_flags == [False]

    recipe.enable_cutedsl_fused_grouped_mlp = True
    fuser.maybe_fuse_ops(False, recipe, x, extra_inputs)
    fuser.maybe_fuse_ops(False, recipe, x, extra_inputs)
    assert seen_flags == [False, True]

    recipe.enable_cutedsl_fused_grouped_mlp = False
    fuser.maybe_fuse_ops(False, recipe, x, extra_inputs)
    assert seen_flags == [False, True, False]

    del recipe.enable_cutedsl_fused_grouped_mlp
    fuser.maybe_fuse_ops(False, recipe, x, extra_inputs)
    assert seen_flags == [False, True, False]


@torch.no_grad()
def make_reference_and_test_tensors(
    shape: int | Iterable[int],
    *,
    min: float = 0.0,
    max: float = 1.0,
    quantization: Optional[str] = None,
    ref_dtype: torch.dtype = torch.float64,
    ref_device: torch.device = "cpu",
    test_dtype: torch.dtype = torch.float32,
    test_device: torch.device = "cuda",
    test_is_quantized: bool = False,
    quantizer_role: Optional[QuantizerRole] = None,
    requires_grad: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Construct tensors with the same values

    The reference tensor is intended for use in plain PyTorch
    operations in high precision. The test tensor is intended for use
    in Transformer Engine operations.

    If a quantization scheme is provided, the tensor values are
    quantized so that they are representable.

    """

    # Random reference tensor
    ref = torch.empty(shape, dtype=ref_dtype, device=ref_device)
    ref.uniform_(min, max)

    # Construct test tensor from reference tensor
    test = ref.to(device=test_device, dtype=test_dtype)
    if quantization is None:
        if test_is_quantized:
            raise ValueError("Quantization scheme not provided")
        if test.data_ptr() == ref.data_ptr():
            test = test.clone()
    elif quantization in ("fp8", "fp8_delayed_scaling"):
        quantizer = Float8Quantizer(
            scale=torch.ones(1, dtype=torch.float32, device=test_device).squeeze(),
            amax=torch.zeros(1, dtype=torch.float32, device=test_device),
            fp8_dtype=te.DType.kFloat8E4M3,
        )
        test = quantizer(test)
    elif quantization == "fp8_current_scaling":
        quantizer = Float8CurrentScalingQuantizer(
            fp8_dtype=te.DType.kFloat8E4M3,
            device=test_device,
        )
        test = quantizer(test)
    elif quantization == "mxfp8":
        test = MXFP8Quantizer(fp8_dtype=te.DType.kFloat8E4M3)(test)
    elif quantization == "fp8_block_scaling":
        tensor_type = "input"
        if quantizer_role is not None:
            tensor_type = quantizer_role.tensor_type
        # Weights use 2D (128x128) blocks; everything else 1D (1x128).
        test = Float8BlockQuantizer(
            fp8_dtype=te.DType.kFloat8E4M3,
            rowwise=True,
            columnwise=True,
            block_scaling_dim=2 if tensor_type == "weight" else 1,
        )(test)
    elif quantization in (
        "nvfp4",
        "nvfp4_row_scaled",
        "nvfp4_rht",
        "nvfp4_ue5m3",
        "nvfp4_rht_ue5m3",
    ):
        tensor_type = "input"
        if quantizer_role is not None:
            tensor_type = quantizer_role.tensor_type
        with_rht = quantization in ("nvfp4_rht", "nvfp4_rht_ue5m3") and tensor_type != "weight"
        scale_dtype = (
            te.DType.kFloat8UE5M3
            if quantization in ("nvfp4_ue5m3", "nvfp4_rht_ue5m3")
            else te.DType.kFloat8E4M3
        )
        disable_second_level_scale = scale_dtype == te.DType.kFloat8UE5M3 and tensor_type == "input"
        test = NVFP4Quantizer(
            scale_dtype=scale_dtype,
            with_rht=with_rht,
            with_post_rht_amax=with_rht,
            with_2d_quantization=False,
            stochastic_rounding=False,
            with_random_sign_mask=False,
            disable_second_level_scale=disable_second_level_scale,
        )(test)
    elif quantization == "nvfp4_4over6":
        tensor_type = "input"
        if quantizer_role is not None:
            tensor_type = quantizer_role.tensor_type

        nvfp4_use_4over6 = False
        with_2d_quantization = False
        nvfp4_e4m3_max = 448
        if tensor_type not in ("grad_output", "grad_input"):
            nvfp4_use_4over6 = True
            nvfp4_e4m3_max = 256
            if tensor_type == "weight":
                with_2d_quantization = True

        test = NVFP4Quantizer(
            with_rht=False,
            with_post_rht_amax=False,
            with_2d_quantization=with_2d_quantization,
            stochastic_rounding=False,
            with_random_sign_mask=False,
            nvfp4_use_4over6=nvfp4_use_4over6,
            nvfp4_e4m3_max=nvfp4_e4m3_max,
        )(test)
    else:
        raise ValueError(f"Unsupported quantization scheme ({quantization})")
    if isinstance(test, QuantizedTensor) and not test_is_quantized:
        test = test.dequantize()

    # Make sure reference and test tensors match each other
    ref.copy_(test.to(dtype=ref.dtype))

    ref.requires_grad_(requires_grad)
    test.requires_grad_(requires_grad)
    return ref, test


def to_cpu(tensor: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
    """Convert to an FP64 CPU tensor"""
    if tensor is None:
        return None
    out = tensor.detach()
    if isinstance(out, QuantizedTensor):
        out = out.dequantize()
    out = out.to(dtype=torch.float64, device="cpu")
    out = out.requires_grad_(requires_grad=tensor.requires_grad)
    return out


class TestSequentialContainer:
    """Tests for sequential container"""

    @pytest.mark.parametrize("quantization", ("mxfp8", "nvfp4"))
    def test_sequential_microbatch(self, monkeypatch, quantization):
        """An optimizer step refreshes both linears. Replacement updates the autograd inputs."""
        maybe_skip_quantization(quantization)
        recipe = make_recipe(quantization)
        options = dict(device="cuda", dtype=torch.bfloat16)
        fc1 = te_ops.BasicLinear(128, 128, **options)
        fc2 = te_ops.BasicLinear(128, 128, **options)
        model = te_ops.Sequential(fc1, torch.nn.Identity(), fc2)
        x = torch.randn(128, 128, **options, requires_grad=True)
        calls = []
        prepare = basic_linear.quantize_weight

        def record(**kwargs):
            calls.append(kwargs["tensor"])
            return prepare(**kwargs)

        monkeypatch.setattr(basic_linear, "quantize_weight", record)
        with te.autocast(recipe=recipe):
            for step in range(2):
                for microbatch in range(16):
                    model(x, is_first_microbatch=microbatch == 0)
                assert len(calls) == 2 * (step + 1)
            old = fc1.weight
            fc1.weight = torch.nn.Parameter(torch.randn_like(old))
            y = model(x, is_first_microbatch=False)
            assert len(calls) == 5 and calls[-1] is fc1.weight
            y.sum().backward()
            assert fc1.weight.grad is not None and old.grad is None
            # A source tensor can be rematerialized at the same address by FSDP.
            fc1.weight._mfsdp_parameter_group = object()
            model(x, is_first_microbatch=False)
            assert fc1._weight_cache._value is None
            model(x)
            assert fc2._weight_cache._value is None

    def test_modules(self) -> None:
        """Check that list of modules can be manipulated as expected"""

        # Construct sequential container
        modules = [
            te_ops.Identity(),
            te_ops.Identity(),
            torch.nn.Identity(),
            te_ops.Identity(),
        ]
        model = te_ops.Sequential(*modules)

        # Length
        assert len(model) == len(modules)

        # Iterator
        for module1, module2 in zip(model, modules):
            assert module1 is module2

        # Index by int
        for i, module in enumerate(modules):
            assert model[i] is module
            assert model[i - len(modules)] is module

        # Index by slice
        model_subset = model[1:-1]
        modules_subset = modules[1:-1]
        assert isinstance(model_subset, te_ops.Sequential)
        for module1, module2 in zip(model_subset, modules_subset):
            assert module1 is module2

        # Set element
        new_module = torch.nn.Identity()
        idx = 1
        modules[idx] = new_module
        model[idx] = new_module
        for module1, module2 in zip(model, modules):
            assert module1 is module2

        # Delete element
        idx = 1
        del modules[idx]
        del model[idx]
        for module1, module2 in zip(model, modules):
            assert module1 is module2

        # Append
        new_module = torch.nn.Identity()
        modules.append(new_module)
        model.append(new_module)
        for module1, module2 in zip(model, modules):
            assert module1 is module2

        # Extend
        new_modules = [te_ops.Identity(), te_ops.Identity()]
        modules.extend(new_modules)
        model.extend(new_modules)
        for module1, module2 in zip(model, modules):
            assert module1 is module2

        # Insert
        new_module = te_ops.Identity()
        idx = 2
        modules.insert(idx, new_module)
        model.insert(idx, new_module)
        for module1, module2 in zip(model, modules):
            assert module1 is module2

        # Pop
        idx = 2
        assert model.pop(idx) is modules.pop(idx)
        for module1, module2 in zip(model, modules):
            assert module1 is module2

        # Out-of-place add
        new_modules = [torch.nn.Identity(), te_ops.Identity()]
        added_modules = modules + new_modules
        added_model = model + te_ops.Sequential(*new_modules)
        for module1, module2 in zip(model, modules):
            assert module1 is module2
        for module1, module2 in zip(added_model, added_modules):
            assert module1 is module2

        # In-place add
        new_modules = [te_ops.Identity(), torch.nn.Identity()]
        modules += new_modules
        model += te_ops.Sequential(*new_modules)
        for module1, module2 in zip(model, modules):
            assert module1 is module2

    def test_module_groups(self) -> None:
        """Check that modules are grouped together correctly"""
        model = te_ops.Sequential(
            te_ops.Identity(),
            te_ops.Identity(),
            torch.nn.Identity(),
            torch.nn.Identity(),
            te_ops.Identity(),
            torch.nn.Identity(),
            te_ops.Identity(),
            te_ops.Identity(),
            te_ops.Identity(),
        )
        model(torch.zeros(1))
        assert len(model._module_groups) == 6

    def test_extra_tensors(self, size: int = 16) -> None:
        """Check that extra inputs are distributed properly between module groups
        and that extra outputs are properly collected"""

        # Construct sequential container
        bias = te_ops.Bias(size=size, device="cpu")
        with torch.no_grad():
            bias.bias.copy_(torch.rand((size,)))
        model = te_ops.Sequential(  #                 | Inputs  | Outputs
            torch.nn.Identity(),  #                   | x1      | x1
            te_ops.MakeExtraOutput(in_place=True),  # | x1      | x1 [x1]
            bias,  #                                  | x1      | h1 (= x1 + b)
            te_ops.MakeExtraOutput(in_place=True),  # | h1      | h1 [h1]
            te_ops.AddExtraInput(in_place=True),  #   | h1 [x2] | x2 (= x2 + h1)
            te_ops.MakeExtraOutput(in_place=True),  # | x2      | x2 [x2]
            torch.nn.Identity(),  #                   | x2      | x2
            bias,  #                                  | x2      | h2 (= x2 + b)
            te_ops.AddExtraInput(in_place=True),  #   | h2 [x3] | x3 (= x3 + h2)
            te_ops.MakeExtraOutput(in_place=True),  # | x3      | x3 [x3]
            te_ops.AddExtraInput(in_place=True),  #   | x3 [x4] | x4 (= x4 + x3)
            torch.nn.Identity(),  #                   | x4      | x4
            te_ops.Identity(),  #                     | x4      | x4
            te_ops.MakeExtraOutput(in_place=True),  # | x4      | x4 [x4]
            te_ops.Identity(),  #                     | x4      | x4
        )

        # Create input tensors
        x1 = torch.rand((size,))
        x2 = torch.rand((size,))
        x3 = torch.rand((size,))
        x4 = torch.rand((size,))

        # Save original input tensor values
        x1_orig = x1.clone()
        x2_orig = x2.clone()
        x3_orig = x3.clone()
        x4_orig = x4.clone()

        # Run forward
        ys = model(x1, x2, x3, x4)

        # Check whether outputs match (x4, x1, h1, x2, x3, x4)
        assert len(ys) == 6
        assert ys[0].data_ptr() == x4.data_ptr()
        assert ys[1].data_ptr() == x1.data_ptr()
        assert ys[2].data_ptr() not in [x.data_ptr() for x in (x1, x2, x3, x4)]
        assert ys[3].data_ptr() == x2.data_ptr()
        assert ys[4].data_ptr() == x3.data_ptr()
        assert ys[5].data_ptr() == x4.data_ptr()

        # Check whether tensors have correct values
        b = bias.bias
        h1 = ys[2]
        torch.testing.assert_close(x1, x1_orig)
        torch.testing.assert_close(h1, x1_orig + b)
        torch.testing.assert_close(x2, x2_orig + h1)
        torch.testing.assert_close(x3, x3_orig + x2 + b)
        torch.testing.assert_close(x4, x4_orig + x3)


class _DualExtraOutput(te_ops.BasicOperation):
    """Test helper: one op with two scaled extra outputs."""

    num_extra_outputs = 2

    def __init__(self, scales: tuple[float, float] = (1.0, 1.0)) -> None:
        super().__init__()
        self._scales = scales

    def op_forward(self, *args, **kwargs):
        raise RuntimeError("_DualExtraOutput uses fuser_forward")

    def op_backward(self, *args, **kwargs):
        raise RuntimeError("_DualExtraOutput uses fuser_backward")

    def fuser_forward(self, basic_op_ctxs, input_, *, basic_op_extra_inputs, **unused):
        del basic_op_ctxs, basic_op_extra_inputs
        s0, s1 = self._scales
        return input_, [(s0 * input_, s1 * input_)]

    def fuser_backward(self, basic_op_ctxs, grad_output, *, basic_op_grad_extra_outputs):
        del basic_op_ctxs
        s0, s1 = self._scales
        g0, g1 = basic_op_grad_extra_outputs[0]
        grad_extra = torch.zeros_like(grad_output)
        if g0 is not None:
            grad_extra = grad_extra + s0 * g0
        if g1 is not None:
            grad_extra = grad_extra + s1 * g1
        return grad_output + grad_extra, [()], [()]


class TestExtraTensorChannels:
    """Error handling and grad coverage for named extra-tensor channels."""

    @pytest.mark.parametrize("with_extra_grad", (True, False))
    def test_internal_residual_connection(
        self,
        with_extra_grad: bool,
        size: int = 16,
    ) -> None:
        """A channel can keep a residual connection inside a Sequential."""
        residual = te_ops.MakeExtraOutput()
        body = te_ops.Bias(size=size, device="cpu")
        add_residual = te_ops.AddExtraInput()
        residual.set_extra_output_channel(0, "residual")
        add_residual.set_extra_input_channel(0, "residual")

        model = te_ops.Sequential(residual, body, add_residual)
        x = torch.rand((size,), requires_grad=True)
        y, residual_out = model(x)

        torch.testing.assert_close(y, 2 * x + body.bias)
        torch.testing.assert_close(residual_out, x)
        dy = torch.rand_like(y)
        if with_extra_grad:
            dresidual = torch.rand_like(residual_out)
            torch.autograd.backward((y, residual_out), (dy, dresidual))
            expected_dx = 2 * dy + dresidual
        else:
            y.backward(dy)
            expected_dx = 2 * dy
        torch.testing.assert_close(x.grad, expected_dx)
        torch.testing.assert_close(body.bias.grad, dy)

    @pytest.mark.parametrize("output_to_caller", (True, False))
    def test_unconsumed_extra_output(
        self,
        output_to_caller: bool,
        size: int = 16,
    ) -> None:
        """Unused public or hidden-unconsumed MakeExtraOutput treats None grad as zero."""
        residual = te_ops.MakeExtraOutput()
        body = te_ops.Bias(size=size, device="cpu")
        if not output_to_caller:
            residual.set_extra_output_channel(0, "unused", output_to_caller=False)

        model = te_ops.Sequential(residual, body)
        x = torch.rand((size,), requires_grad=True)
        outputs = model(x)
        if output_to_caller:
            y, residual_out = outputs
            torch.testing.assert_close(residual_out, x)
        else:
            assert isinstance(outputs, torch.Tensor)
            y = outputs

        torch.testing.assert_close(y, x + body.bias)
        dy = torch.rand_like(y)
        y.backward(dy)
        torch.testing.assert_close(x.grad, dy)
        torch.testing.assert_close(body.bias.grad, dy)

    @pytest.mark.parametrize("fusion_kind", ("forward", "backward", "forward_backward"))
    @pytest.mark.parametrize("output_to_caller", (True, False))
    def test_fused_internal_residual_connection(
        self,
        fusion_kind: str,
        output_to_caller: bool,
        size: int = 16,
    ) -> None:
        """Forward, backward, and joint fusions can own an internal channel."""

        class FusedResidual(te_ops.FusedOperation):
            """Fuse MakeExtraOutput, Bias, and AddExtraInput."""

            _enabled = True

            def __init__(self, residual, body, add_residual) -> None:
                super().__init__((residual, body, add_residual))

            def fuser_forward(
                self,
                basic_op_ctxs,
                input_,
                *,
                basic_op_extra_inputs,
                **unused,
            ):
                del basic_op_ctxs
                # The consumer slot is internal to this fusion, so the
                # OperationFuser deliberately leaves it unset.
                assert basic_op_extra_inputs[2][0] is None
                residual_out = input_ if output_to_caller else None
                return 2 * input_ + self.basic_ops[1].bias, [(residual_out,), (), ()]

            def fuser_backward(
                self,
                basic_op_ctxs,
                grad_output,
                *,
                basic_op_grad_extra_outputs,
            ):
                del basic_op_ctxs
                # The fusion owns the internal residual edge. The fuser also
                # supplies a gradient when the residual is a public output.
                grad_residual = basic_op_grad_extra_outputs[0][0]
                return (
                    2 * grad_output
                    + (torch.zeros_like(grad_output) if grad_residual is None else grad_residual),
                    [(), (grad_output,), ()],
                    [(), (), (grad_output,)],
                )

        def fuse_residual(ops, **unused):
            if not FusedResidual._enabled:
                return ops
            if (
                len(ops) == 3
                and isinstance(ops[0], te_ops.MakeExtraOutput)
                and isinstance(ops[1], te_ops.Bias)
                and isinstance(ops[2], te_ops.AddExtraInput)
            ):
                # We want to enable this fusion just for this test.
                # Hence disable it after fusing it once in the test.
                FusedResidual._enabled = False
                return [FusedResidual(*ops)]
            return ops

        residual = te_ops.MakeExtraOutput()
        body = te_ops.Bias(size=size, device="cpu")
        add_residual = te_ops.AddExtraInput()
        residual.set_extra_output_channel(
            0,
            "residual",
            output_to_caller=output_to_caller,
        )
        add_residual.set_extra_input_channel(0, "residual")
        model = te_ops.Sequential(residual, body, add_residual)

        if fusion_kind == "forward":
            te_ops.register_forward_fusion(fuse_residual, prepend=True)
        elif fusion_kind == "backward":
            te_ops.register_backward_fusion(fuse_residual, prepend=True)
        else:
            te_ops.register_forward_backward_fusion(fuse_residual, prepend=True)
        x = torch.rand((size,), requires_grad=True)
        outputs = model(x)
        if output_to_caller:
            y, residual_out = outputs
        else:
            assert isinstance(outputs, torch.Tensor)
            y = outputs

        forward_ops = model._module_groups[0]._forward_ops
        backward_ops = model._module_groups[0]._backward_ops
        if fusion_kind in ("forward", "forward_backward"):
            assert len(forward_ops) == 1
            assert isinstance(forward_ops[0][0], FusedResidual)
        else:
            assert len(forward_ops) == 3
        if fusion_kind in ("backward", "forward_backward"):
            assert len(backward_ops) == 1
            assert isinstance(backward_ops[0][0], FusedResidual)
        else:
            assert len(backward_ops) == 3
        if fusion_kind == "forward_backward":
            assert backward_ops[0][0] is forward_ops[0][0]
        torch.testing.assert_close(y, 2 * x + body.bias)
        dy = torch.rand_like(y)
        if output_to_caller:
            dresidual = torch.rand_like(residual_out)
            torch.autograd.backward((y, residual_out), (dy, dresidual))
            expected_dx = 2 * dy + dresidual
        else:
            y.backward(dy)
            expected_dx = 2 * dy
        torch.testing.assert_close(x.grad, expected_dx)
        torch.testing.assert_close(body.bias.grad, dy)

    def test_internal_extra_tensor_channel_fanout(self, size: int = 16) -> None:
        """An internal extra output can feed multiple later consumers."""
        producer = te_ops.MakeExtraOutput()
        consumer1 = te_ops.AddExtraInput()
        consumer2 = te_ops.AddExtraInput()
        producer.set_extra_output_channel(0, "route")
        consumer1.set_extra_input_channel(0, "route")
        consumer2.set_extra_input_channel(0, "route")
        model = te_ops.Sequential(producer, consumer1, consumer2)

        x = torch.rand((size,), requires_grad=True)
        y, route = model(x)

        # Main path: x -> x + route -> x + route + route.
        torch.testing.assert_close(y, 3 * x)
        torch.testing.assert_close(route, x)
        dy = torch.rand_like(y)
        droute = torch.rand_like(route)
        torch.autograd.backward((y, route), (dy, droute))
        # The channel fan-out contributes two independent gradient paths.
        torch.testing.assert_close(x.grad, 3 * dy + droute)

        # Internal slots are unavailable before forward, so grad discovery
        # must tolerate them when no public input requires gradients.
        x_no_grad = x.detach()
        y_no_grad, route_no_grad = model(x_no_grad)
        torch.testing.assert_close(y_no_grad, 3 * x_no_grad)
        torch.testing.assert_close(route_no_grad, x_no_grad)

    def test_internal_extra_tensor_channel_can_be_hidden(self, size: int = 16) -> None:
        """A non-public channel still propagates forward and backward."""
        producer = te_ops.MakeExtraOutput()
        consumer1 = te_ops.AddExtraInput()
        consumer2 = te_ops.AddExtraInput()
        producer.set_extra_output_channel(0, "route", output_to_caller=False)
        consumer1.set_extra_input_channel(0, "route")
        consumer2.set_extra_input_channel(0, "route")
        model = te_ops.Sequential(producer, consumer1, consumer2)

        x = torch.rand((size,), requires_grad=True)
        y = model(x)
        assert isinstance(y, torch.Tensor)
        torch.testing.assert_close(y, 3 * x)

        dy = torch.rand_like(y)
        y.backward(dy)
        torch.testing.assert_close(x.grad, 3 * dy)

    def test_internal_and_external_extra_tensor_inputs(self, size: int = 16) -> None:
        """Unbound slots remain public when other slots use internal channels."""
        producer = te_ops.MakeExtraOutput()
        internal_consumer = te_ops.AddExtraInput()
        external_consumer = te_ops.AddExtraInput()
        producer.set_extra_output_channel(0, "route")
        internal_consumer.set_extra_input_channel(0, "route")
        model = te_ops.Sequential(producer, internal_consumer, external_consumer)

        x = torch.rand((size,), requires_grad=True)
        extra = torch.rand((size,), requires_grad=True)
        y, route = model(x, extra)

        torch.testing.assert_close(y, 2 * x + extra)
        torch.testing.assert_close(route, x)
        dy = torch.rand_like(y)
        y.backward(dy)
        torch.testing.assert_close(x.grad, 2 * dy)
        torch.testing.assert_close(extra.grad, dy)

    def test_named_extra_input_requires_producer(self) -> None:
        """A named input cannot fall back to a caller-provided tensor."""
        consumer = te_ops.AddExtraInput()
        consumer.set_extra_input_channel(0, "missing")
        with pytest.raises(ValueError, match="has no producer"):
            OperationFuser([consumer])

    def test_consumer_before_producer(self) -> None:
        """Channels only connect forward; a later producer does not satisfy an earlier consumer."""
        consumer = te_ops.AddExtraInput()
        producer = te_ops.MakeExtraOutput()
        consumer.set_extra_input_channel(0, "route")
        producer.set_extra_output_channel(0, "route")
        with pytest.raises(ValueError, match="has no earlier producer"):
            OperationFuser([consumer, producer])

    def test_set_extra_channel_rejects_invalid_index(self) -> None:
        """Slot indices must be in range; negatives and OOB are rejected at bind time."""
        producer = te_ops.MakeExtraOutput()
        consumer = te_ops.AddExtraInput()

        with pytest.raises(IndexError, match="out of range"):
            producer.set_extra_output_channel(-1, "route")
        with pytest.raises(IndexError, match="out of range"):
            producer.set_extra_output_channel(1, "route")
        with pytest.raises(IndexError, match="out of range"):
            consumer.set_extra_input_channel(-1, "route")
        with pytest.raises(IndexError, match="out of range"):
            consumer.set_extra_input_channel(1, "route")

    def test_set_extra_channel_rejects_invalid_name(self) -> None:
        """Channel names must be non-empty strings."""
        producer = te_ops.MakeExtraOutput()
        consumer = te_ops.AddExtraInput()

        with pytest.raises(ValueError, match="non-empty string"):
            producer.set_extra_output_channel(0, "")
        with pytest.raises(ValueError, match="non-empty string"):
            consumer.set_extra_input_channel(0, "")
        with pytest.raises(ValueError, match="non-empty string"):
            producer.set_extra_output_channel(0, 123)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="output_to_caller must be a bool"):
            producer.set_extra_output_channel(
                0,
                "route",
                output_to_caller=1,  # type: ignore[arg-type]
            )

    def test_extra_channels_lock_after_capture(self, size: int = 16) -> None:
        """Channel bindings freeze once a fuser captures them."""
        producer = te_ops.MakeExtraOutput()
        consumer = te_ops.AddExtraInput()
        producer.set_extra_output_channel(0, "route")
        consumer.set_extra_input_channel(0, "route")
        assert not producer._extra_tensor_channels_locked

        # Construction alone locks channels, before any forward pass.
        OperationFuser([producer, consumer])
        assert producer._extra_tensor_channels_locked
        assert consumer._extra_tensor_channels_locked
        with pytest.raises(RuntimeError, match="already captured its channel routing"):
            producer.set_extra_output_channel(0, None)

        # Fresh ops for the Sequential path.
        producer = te_ops.MakeExtraOutput()
        consumer = te_ops.AddExtraInput()
        producer.set_extra_output_channel(0, "route")
        consumer.set_extra_input_channel(0, "route")
        model = te_ops.Sequential(producer, consumer)

        x = torch.rand((size,))
        y, route = model(x)
        torch.testing.assert_close(y, 2 * x)
        torch.testing.assert_close(route, x)

        with pytest.raises(RuntimeError, match="already captured its channel routing"):
            consumer.set_extra_input_channel(0, None)
        with pytest.raises(RuntimeError, match="already captured its channel routing"):
            producer.set_extra_output_channel(0, "route", output_to_caller=False)

    @pytest.mark.parametrize("layout", ("two_ops", "same_op"))
    def test_duplicate_extra_output_channel_names(self, layout: str) -> None:
        """A channel name may have at most one producer, across ops or slots."""
        consumer = te_ops.AddExtraInput()
        consumer.set_extra_input_channel(0, "route")
        if layout == "two_ops":
            producer1 = te_ops.MakeExtraOutput()
            producer2 = te_ops.MakeExtraOutput()
            producer1.set_extra_output_channel(0, "route")
            producer2.set_extra_output_channel(0, "route")
            ops = [producer1, producer2, consumer]
        else:
            producer = _DualExtraOutput()
            producer.set_extra_output_channel(0, "route")
            producer.set_extra_output_channel(1, "route")
            ops = [producer, consumer]
        with pytest.raises(ValueError, match="multiple producers"):
            OperationFuser(ops)

    def test_one_extra_input_has_single_source(self, size: int = 16) -> None:
        """Rebinding selects one source and leaves the other output public."""
        producer_a = te_ops.MakeExtraOutput()
        producer_b = te_ops.MakeExtraOutput()
        consumer = te_ops.AddExtraInput()
        producer_a.set_extra_output_channel(0, "a")
        producer_b.set_extra_output_channel(0, "b")
        consumer.set_extra_input_channel(0, "a")
        consumer.set_extra_input_channel(0, "b")
        fuser = OperationFuser([producer_a, producer_b, consumer])
        assert fuser._basic_op_extra_input_sources[2] == [(1, 0)]
        assert fuser.num_extra_inputs == 0

        x = torch.rand((size,))
        y, output_a, output_b = fuser(x)
        torch.testing.assert_close(y, 2 * x)
        torch.testing.assert_close(output_a, x)
        torch.testing.assert_close(output_b, x)

    def test_mixed_public_and_hidden_channel_outputs(self, size: int = 16) -> None:
        """Only configured public outputs are returned, in slot order."""
        producer = _DualExtraOutput(scales=(2.0, 3.0))
        consumer = te_ops.AddExtraInput()
        producer.set_extra_output_channel(0, "internal", output_to_caller=False)
        producer.set_extra_output_channel(1, "public")
        consumer.set_extra_input_channel(0, "internal")
        model = te_ops.Sequential(producer, consumer)

        x = torch.rand((size,), requires_grad=True)
        y, public = model(x)
        torch.testing.assert_close(y, 3 * x)
        torch.testing.assert_close(public, 3 * x)

        dy = torch.rand_like(y)
        dpublic = torch.rand_like(public)
        torch.autograd.backward((y, public), (dy, dpublic))
        torch.testing.assert_close(x.grad, 3 * dy + 3 * dpublic)

    @pytest.mark.parametrize("output_to_caller", (True, False))
    def test_fused_op_cannot_omit_required_channel_output(
        self,
        output_to_caller: bool,
        size: int = 16,
    ) -> None:
        """A fusion must materialize public outputs and cross-fusion channels."""

        class FusedProducer(te_ops.FusedOperation):
            _enabled = True

            def __init__(self, producer) -> None:
                super().__init__((producer,))

            def fuser_forward(self, basic_op_ctxs, input_, **unused):
                del basic_op_ctxs
                return input_, [(None,)]

        def fuse_producer(ops, **unused):
            if (
                FusedProducer._enabled
                and len(ops) == 2
                and isinstance(ops[0], te_ops.MakeExtraOutput)
                and isinstance(ops[1], te_ops.AddExtraInput)
            ):
                FusedProducer._enabled = False
                return [FusedProducer(ops[0]), ops[1]]
            return ops

        producer = te_ops.MakeExtraOutput()
        consumer = te_ops.AddExtraInput()
        producer.set_extra_output_channel(
            0,
            "route",
            output_to_caller=output_to_caller,
        )
        consumer.set_extra_input_channel(0, "route")
        model = te_ops.Sequential(producer, consumer)
        te_ops.register_forward_fusion(fuse_producer, prepend=True)

        x = torch.rand((size,), requires_grad=True)
        error = "is public" if output_to_caller else "outside its forward fusion"
        with pytest.raises(RuntimeError, match=error):
            model(x)

    def test_fresh_internal_output_preserves_grad_requirement(self) -> None:
        """A freshly computed internal channel still receives a consumer gradient."""

        # A BasicOperation with one extra output that is freshly computed instead of
        # retrieved from a previous op's tensor.
        class MakeScale(te_ops.BasicOperation):
            num_extra_outputs = 1

            def op_forward(self, *args, **kwargs):
                raise RuntimeError("MakeScale uses fuser_forward")

            def op_backward(self, *args, **kwargs):
                raise RuntimeError("MakeScale uses fuser_backward")

            def fuser_forward(self, basic_op_ctxs, input_, *, basic_op_extra_inputs, **unused):
                del basic_op_extra_inputs
                basic_op_ctxs[0].save_for_backward(input_)
                return input_, [(input_.square().mean(dim=-1),)]

            def fuser_backward(self, basic_op_ctxs, grad_output, *, basic_op_grad_extra_outputs):
                (input_,) = basic_op_ctxs[0].saved_tensors
                grad_scale = basic_op_grad_extra_outputs[0][0]
                assert grad_scale is not None
                grad_input = grad_output + grad_scale.unsqueeze(-1) * 2 * input_ / input_.size(-1)
                return grad_input, [()], [()]

        class ScaleByExtra(te_ops.BasicOperation):
            num_extra_inputs = 1

            def op_forward(self, *args, **kwargs):
                raise RuntimeError("ScaleByExtra uses fuser_forward")

            def op_backward(self, *args, **kwargs):
                raise RuntimeError("ScaleByExtra uses fuser_backward")

            def fuser_forward(self, basic_op_ctxs, input_, *, basic_op_extra_inputs, **unused):
                scale = basic_op_extra_inputs[0][0]
                ctx = basic_op_ctxs[0]
                # Match scaled activations: only compute scale grads when the
                # fuser marked this fresh internal channel as requiring grad.
                ctx.extra_input_requires_grad = scale.requires_grad
                ctx.save_for_backward(input_, scale)
                return input_ * scale.unsqueeze(-1), [()]

            def fuser_backward(self, basic_op_ctxs, grad_output, *, basic_op_grad_extra_outputs):
                del basic_op_grad_extra_outputs
                ctx = basic_op_ctxs[0]
                input_, scale = ctx.saved_tensors
                grad_input = grad_output * scale.unsqueeze(-1)
                grad_scale = (
                    (grad_output * input_).sum(dim=-1) if ctx.extra_input_requires_grad else None
                )
                return grad_input, [()], [(grad_scale,)]

        producer = MakeScale()
        consumer = ScaleByExtra()
        producer.set_extra_output_channel(0, "scale", output_to_caller=False)
        consumer.set_extra_input_channel(0, "scale")
        model = te_ops.Sequential(producer, consumer)

        x_ref = torch.randn((5, 8), requires_grad=True)
        x_test = x_ref.detach().clone().requires_grad_(True)
        scale_ref = x_ref.square().mean(dim=-1)
        y_ref = x_ref * scale_ref.unsqueeze(-1)
        y_test = model(x_test)
        assert isinstance(y_test, torch.Tensor)
        torch.testing.assert_close(y_test, y_ref)

        dy = torch.rand_like(y_ref)
        y_ref.backward(dy)
        y_test.backward(dy)
        torch.testing.assert_close(x_test.grad, x_ref.grad)


class TestFuser:
    """Tests for operation fusion infrastructure"""

    @pytest.mark.skipif(not fp8_available, reason=reason_for_no_fp8)
    def test_fp8_scale_update(
        self,
        size: int = 16,
        dtype: torch.dtype = torch.float32,
        device: torch.device = "cuda",
    ):
        """Test FP8 scaling factors with delayed scaling recipe"""

        # FP8 recipe
        margin = 2
        fp8_format = transformer_engine.common.recipe.Format.HYBRID
        recipe = transformer_engine.common.recipe.DelayedScaling(
            margin=margin,
            fp8_format=fp8_format,
            amax_history_len=8,
            amax_compute_algo="max",
        )

        # Construct model
        with te.quantized_model_init(recipe=recipe):
            model = te_ops.basic.BasicLinear(
                size,
                size,
                device=device,
                dtype=dtype,
            )

        # Training steps
        w_vals = [2, 5, 3, 11]
        x_vals = [7, 3, 5]
        dy_vals = [1, 2, 1]
        with torch.no_grad():
            model.weight.fill_(w_vals[0])
        for step in range(3):

            # Data tensors
            x = torch.full(
                (size, size),
                x_vals[step],
                dtype=dtype,
                device=device,
                requires_grad=True,
            )
            dy = torch.full(
                (size, size),
                dy_vals[step],
                dtype=dtype,
                device=device,
            )

            # Training step
            with te.autocast(recipe=recipe):
                y = model(x)
            y.backward(dy)
            with torch.no_grad():
                model.weight.fill_(w_vals[step + 1])

            # Check that output tensors match expected
            tols = dict(rtol=0, atol=0)
            y_val_ref = w_vals[step] * x_vals[step] * size
            dx_val_ref = w_vals[step] * dy_vals[step] * size
            torch.testing.assert_close(
                y,
                torch.full_like(y, y_val_ref),
                **quantization_tols("fp8_delayed_scaling"),
            )
            torch.testing.assert_close(
                x.grad,
                torch.full_like(x.grad, dx_val_ref),
                **quantization_tols("fp8_delayed_scaling"),
            )

            # Check that scaling factors match expected
            w_amax_ref = max(w_vals[: step + 1])
            x_amax_ref = max(x_vals[: step + 1])
            dy_amax_ref = max(dy_vals[: step + 1])
            w_scale_ref = (fp8_format.value.max_fwd / w_amax_ref) / (2**margin)
            x_scale_ref = (fp8_format.value.max_fwd / x_amax_ref) / (2**margin)
            dy_scale_ref = (fp8_format.value.max_bwd / dy_amax_ref) / (2**margin)
            w_scale = model.get_quantizer("forward", 1).scale
            x_scale = model.get_quantizer("forward", 0).scale
            dy_scale = model.get_quantizer("backward", 0).scale
            torch.testing.assert_close(w_scale, torch.full_like(w_scale, w_scale_ref))
            torch.testing.assert_close(x_scale, torch.full_like(x_scale, x_scale_ref))
            torch.testing.assert_close(dy_scale, torch.full_like(dy_scale, dy_scale_ref))

    @pytest.mark.parametrize("init_dtype", _dtypes)
    @pytest.mark.parametrize("final_dtype", _dtypes)
    @pytest.mark.parametrize("quantization", _quantization_list)
    def test_dtype_cast(
        self,
        *,
        size: int = 32,
        init_dtype: torch.dtype,
        final_dtype: torch.dtype,
        device: torch.device = "cuda",
        quantization: Optional[str],
    ) -> None:
        """Check dtype cast functions"""

        # Skip invalid configurations
        in_shape = (size, size)
        with_quantization = quantization is not None
        maybe_skip_quantization(quantization, dims=in_shape, device=device, dtype=init_dtype)
        maybe_skip_quantization(quantization, dtype=final_dtype)

        # Random data
        dtype = torch.float32
        if torch.float16 in (init_dtype, final_dtype):
            dtype = torch.float16
        if torch.bfloat16 in (init_dtype, final_dtype):
            dtype = torch.bfloat16
        w_ref, w_test = make_reference_and_test_tensors(
            (size, size),
            quantization=quantization,
            test_dtype=dtype,
            test_device=device,
            quantizer_role=QuantizerRole(tensor_type="weight"),
        )

        # Construct operation
        with te.quantized_model_init(enabled=with_quantization, recipe=make_recipe(quantization)):
            op = te_ops.Linear(size, size, bias=False, device=device, dtype=init_dtype)
        with torch.no_grad():
            op.weight.copy_(w_test)
            del w_test

        # Cast operation dtype
        if final_dtype == torch.float32:
            op.float()
        elif final_dtype == torch.float16:
            op.half()
        elif final_dtype == torch.bfloat16:
            op.bfloat16()

        # Check weights
        assert isinstance(op.weight, QuantizedTensor) == with_quantization
        assert op.weight.dtype == final_dtype
        w_test = op.weight.to(dtype=torch.float64, device="cpu")
        torch.testing.assert_close(w_test, w_ref, **dtype_tols(dtype))

        # Check forward and backward pass
        x = torch.zeros(
            in_shape,
            dtype=init_dtype,
            device=device,
            requires_grad=True,
        )
        y = op(x)
        y.backward(torch.zeros_like(y))
        assert y.dtype == final_dtype
        assert x.grad.dtype == init_dtype
        assert op.weight.grad.dtype == final_dtype

    @pytest.mark.parametrize("model_dtype", _dtypes)
    @pytest.mark.parametrize("autocast_dtype", _dtypes)
    @pytest.mark.parametrize("quantization", _quantization_list)
    def test_pyt_autocast(
        self,
        *,
        size: int = 32,
        model_dtype: torch.dtype,
        autocast_dtype: torch.dtype,
        device: torch.device = "cuda",
        quantization: Optional[str],
        quantized_weights: bool = False,
    ) -> None:
        """Test with PyTorch autocast"""
        device = torch.device(device)

        # Skip invalid configurations
        in_shape = (size, size)
        quantized_compute = quantization is not None
        maybe_skip_quantization(quantization, dims=in_shape, device=device, dtype=model_dtype)
        maybe_skip_quantization(quantization, dtype=autocast_dtype)

        # Construct operation
        recipe = make_recipe(quantization)
        with te.quantized_model_init(enabled=quantized_weights, recipe=recipe):
            op = te_ops.Linear(size, size, bias=False, device=device, dtype=model_dtype)

        # Check forward and backward pass
        x = torch.zeros(
            in_shape,
            dtype=model_dtype,
            device=device,
            requires_grad=True,
        )
        with te.autocast(enabled=quantized_compute, recipe=recipe):
            with torch.autocast(device_type=device.type, dtype=autocast_dtype):
                y = op(x)
        y.backward(torch.zeros_like(y))
        assert y.dtype == autocast_dtype
        assert x.grad.dtype == model_dtype
        assert op.weight.grad.dtype == model_dtype

        # Check forward and backward pass (swapped context order)
        if quantized_compute:
            x.grad = None
            op.weight.grad = None
            with torch.autocast(device_type=device.type, dtype=autocast_dtype):
                with te.autocast(enabled=quantized_compute, recipe=recipe):
                    y = op(x)
            y.backward(torch.zeros_like(y))
            assert y.dtype == autocast_dtype
            assert x.grad.dtype == model_dtype
            assert op.weight.grad.dtype == model_dtype

    @staticmethod
    def _make_op(
        op_type: str,
        *,
        size: int,
        num_groups: int,
        dtype: torch.dtype,
        device: torch.device | str,
    ) -> torch.nn.Module:
        """Construct an op for the deferred initialization tests"""
        kwargs = {"device": device, "dtype": dtype}
        if op_type == "basic_linear":
            return te_ops.BasicLinear(size, size, **kwargs)
        if op_type == "bias":
            return te_ops.Bias(size, **kwargs)
        if op_type == "layer_norm":
            return te_ops.LayerNorm(size, **kwargs)
        if op_type == "rmsnorm":
            return te_ops.RMSNorm(size, **kwargs)
        if op_type == "grouped_linear":
            return te_ops.GroupedLinear(num_groups, size, size, bias=True, **kwargs)
        if op_type == "batched_linear":
            return te_ops.BatchedLinear(num_groups, size, size, bias=True, **kwargs)
        if op_type == "linear":
            return te_ops.Linear(size, size, bias=True, **kwargs)
        if op_type == "sequential":
            return te_ops.Sequential(
                te_ops.LayerNorm(size, **kwargs),
                te_ops.GELU(),
                te_ops.Linear(size, size, bias=True, **kwargs),
            )
        raise ValueError(f"Unsupported op type ({op_type})")

    @staticmethod
    def _reset_parameters(op: torch.nn.Module, *, submodules: bool) -> None:
        """Initialize params in an op or in each of its submodules"""
        if not submodules:
            op.reset_parameters()
            return
        for module in op.modules():
            if isinstance(module, (te_ops.FusibleOperation, te_ops.Sequential)):
                module.reset_parameters()

    @pytest.mark.parametrize(
        "op_type",
        (
            "basic_linear",
            "bias",
            "layer_norm",
            "rmsnorm",
            "grouped_linear",
            "batched_linear",
            "linear",
            "sequential",
        ),
    )
    @pytest.mark.parametrize("reset_submodules", (False, True))
    def test_deferred_param_init(
        self,
        *,
        op_type: str,
        reset_submodules: bool,
        size: int = 32,
        num_groups: int = 2,
        dtype: torch.dtype = torch.bfloat16,
        device: torch.device = "cuda",
    ) -> None:
        """Test op constructed on meta device"""

        # Inputs
        in_shape = (size, size)
        extra_inputs = []
        if op_type == "grouped_linear":
            in_shape = (size * num_groups, size)
            extra_inputs.append(torch.full((num_groups,), size, dtype=torch.int, device=device))
        if op_type == "batched_linear":
            in_shape = (num_groups, size, size)
        x = torch.randn(in_shape, dtype=dtype, device=device, requires_grad=True)
        x_ref = x.detach().clone().requires_grad_()

        # Construct op on meta device
        op_kwargs = {"size": size, "num_groups": num_groups, "dtype": dtype}
        op = self._make_op(op_type, device="meta", **op_kwargs)
        with pytest.raises(RuntimeError, match="reset_parameters"):
            op(x, *extra_inputs)

        # Materialize params
        self._reset_parameters(op, submodules=reset_submodules)
        params = dict(op.named_parameters())
        for name, param in params.items():
            assert param.device.type == device, f"{name} is on {param.device}"

        # Reference op constructed on device with same param values
        ref_op = self._make_op(op_type, device=device, **op_kwargs)
        ref_params = dict(ref_op.named_parameters())
        assert params.keys() == ref_params.keys()
        with torch.no_grad():
            for name, ref_param in ref_params.items():
                ref_param.copy_(params[name])

        # Forward and backward pass
        y = op(x, *extra_inputs)
        dy = torch.randn_like(y)
        y.backward(dy)
        y_ref = ref_op(x_ref, *extra_inputs)
        y_ref.backward(dy)

        # Check results
        tols = dtype_tols(dtype)
        assert_close(y, y_ref, **tols)
        assert_close_grads(x, x_ref, **tols)
        for name, param in params.items():
            assert_close_grads(param, ref_params[name], **tols)

    @pytest.mark.parametrize("op_type", ("linear", "grouped_linear", "batched_linear"))
    @pytest.mark.parametrize("quantization", _quantization_list)
    @pytest.mark.parametrize("reset_submodules", (False, True))
    def test_deferred_param_init_quantized(
        self,
        *,
        op_type: str,
        quantization: Optional[str],
        reset_submodules: bool,
        size: int = 128,
        num_groups: int = 2,
        dtype: torch.dtype = torch.bfloat16,
        device: torch.device = "cuda",
    ) -> None:
        """Test op with quantized params constructed on meta device"""

        # Skip invalid configurations
        in_shape = (size, size)
        extra_inputs = []
        if op_type == "grouped_linear":
            in_shape = (size * num_groups, size)
            extra_inputs.append(torch.full((num_groups,), size, dtype=torch.int, device=device))
        if op_type == "batched_linear":
            in_shape = (num_groups, size, size)
        if quantization is None:
            pytest.skip("Quantization scheme is not specified")
        if op_type == "grouped_linear" and quantization == "nvfp4_4over6":
            pytest.skip("NVFP4 4over6 grouped quantization is not supported")
        maybe_skip_quantization(quantization, dims=in_shape, device=device, dtype=dtype)

        # Construct op on meta device and materialize params
        recipe = make_recipe(quantization)
        with te.quantized_model_init(recipe=recipe):
            op = self._make_op(
                op_type, size=size, num_groups=num_groups, dtype=dtype, device="meta"
            )
        self._reset_parameters(op, submodules=reset_submodules)
        for name, param in op.named_parameters():
            assert param.device.type == device, f"{name} is on {param.device}"
            if "weight" in name:
                assert isinstance(param, QuantizedTensor), f"{name} is not quantized"

        # Forward and backward pass
        x = torch.randn(in_shape, dtype=dtype, device=device, requires_grad=True)
        with te.autocast(recipe=recipe):
            y = op(x, *extra_inputs)
        y.backward(torch.randn_like(y))
        assert x.grad is not None
        for name, param in op.named_parameters():
            assert param.grad is not None, f"{name} has no grad"


class TestBasicOps:
    """Tests for individual operations"""

    @pytest.mark.parametrize("dtype", _dtypes)
    @pytest.mark.parametrize("device", ("cuda", "cpu"))
    @pytest.mark.parametrize("quantization", _quantization_list)
    def test_identity(
        self,
        *,
        in_shape: Iterable[int] = (32, 32),
        dtype: torch.dtype,
        device: torch.device,
        quantization: Optional[str],
    ) -> None:

        # Skip invalid configurations
        with_quantization = quantization is not None
        maybe_skip_quantization(quantization, dims=in_shape, device=device, dtype=dtype)

        # Random data
        x_ref, x_test = make_reference_and_test_tensors(
            in_shape,
            quantization=quantization,
            test_dtype=dtype,
            test_device=device,
            test_is_quantized=with_quantization,
        )
        dy_ref, dy_test = make_reference_and_test_tensors(
            in_shape,
            quantization=quantization,
            test_dtype=dtype,
            test_device=device,
            test_is_quantized=with_quantization,
            requires_grad=False,
        )

        # Plain PyTorch implementation
        y_ref = x_ref
        dx_ref = dy_ref

        # Implementation with fusible operation
        op = te_ops.Identity()
        y_test = op(x_test)
        y_test.backward(dy_test)

        # Check results
        tols = dict(rtol=0, atol=0)  # Identity is exact
        y_test = y_test.to(dtype=torch.float64, device="cpu")
        dx_test = x_test.grad.to(dtype=torch.float64, device="cpu")
        torch.testing.assert_close(y_test, y_ref, **tols)
        torch.testing.assert_close(dx_test, dx_ref, **tols)

        # Make sure we are not trivially passing the test
        with pytest.raises(AssertionError):
            torch.testing.assert_close(y_test, -y_ref, **tols)
        with pytest.raises(AssertionError):
            torch.testing.assert_close(dx_test, -dx_ref, **tols)

    @pytest.mark.parametrize(
        "shapes",
        (
            ((1, 2, 3, 4), (2, 12)),
            ((5, 4, 3, 2), (-1, 6)),
            ((30,), (2, 3, -1)),
            ((6, 7), (3, -1, 7)),
        ),
    )
    @pytest.mark.parametrize("dtype", _dtypes)
    @pytest.mark.parametrize("quantization", (None, "fp8_current_scaling"))
    def test_reshape(
        self,
        *,
        shapes: tuple[Iterable[int], Iterable[int]],
        dtype: torch.dtype,
        device: torch.device = "cuda",
        memory_format: torch.memory_format = torch.contiguous_format,
        quantization: Optional[str],
    ) -> None:
        in_shape, out_shape = shapes

        # Skip invalid configurations
        if memory_format == torch.channels_last and len(in_shape) != 4:
            pytest.skip("torch.channels_last only supports 4D tensors")
        maybe_skip_quantization(quantization, device=device, dtype=dtype)
        with_quantization = quantization is not None

        # Random data
        x_ref, x_test = make_reference_and_test_tensors(
            in_shape,
            quantization=quantization,
            test_dtype=dtype,
            test_device=device,
            test_is_quantized=with_quantization,
        )
        x_test = x_test.contiguous(memory_format=memory_format)
        x_test = x_test.detach().requires_grad_()
        dy_ref, dy_test = make_reference_and_test_tensors(
            x_ref.reshape(out_shape).size(),
            quantization=quantization,
            test_dtype=dtype,
            test_device=device,
            test_is_quantized=with_quantization,
            requires_grad=False,
        )

        # Plain PyTorch implementation
        y_ref = x_ref.reshape(out_shape)
        y_ref.backward(dy_ref)

        # Implementation with fusible operation
        op = te_ops.Reshape(out_shape)
        y_test = op(x_test)
        y_test.backward(dy_test)

        # Check results
        tols = dict(rtol=0, atol=0)  # Reshape is exact
        y_test = y_test.to(
            dtype=torch.float64,
            device="cpu",
            memory_format=torch.contiguous_format,
        )
        dx_test = x_test.grad.to(
            dtype=torch.float64,
            device="cpu",
            memory_format=torch.contiguous_format,
        )
        torch.testing.assert_close(y_test, y_ref, **tols)
        torch.testing.assert_close(dx_test, x_ref.grad, **tols)

    @pytest.mark.parametrize("size", (1, 7, 32))
    @pytest.mark.parametrize("in_shape", ((-1,), (1, 3, -1), (4, 3, 8, -1)))
    @pytest.mark.parametrize("dtype", _dtypes)
    @pytest.mark.parametrize("device", _devices)
    @pytest.mark.parametrize("quantization", _quantization_list)
    def test_bias(
        self,
        *,
        size: int,
        in_shape: Iterable[int],
        dtype: torch.dtype,
        device: torch.device,
        quantization: Optional[str],
    ) -> None:

        # Make input and bias shapes consistent
        in_shape = list(in_shape)[:-1] + [size]

        # Skip invalid configurations
        with_quantization = quantization is not None
        maybe_skip_quantization(quantization, dims=in_shape, device=device, dtype=dtype)

        # Random data
        x_ref, x_test = make_reference_and_test_tensors(
            in_shape,
            quantization=quantization,
            test_dtype=dtype,
            test_device=device,
            test_is_quantized=with_quantization,
        )
        b_ref, b_test = make_reference_and_test_tensors(
            size,
            test_dtype=dtype,
            test_device=device,
        )
        dy_ref, dy_test = make_reference_and_test_tensors(
            in_shape,
            quantization=quantization,
            test_dtype=dtype,
            test_device=device,
            test_is_quantized=with_quantization,
            requires_grad=False,
        )

        # Plain PyTorch implementation
        y_ref = x_ref + b_ref.reshape([1] * (len(in_shape) - 1) + [size])
        y_ref.backward(dy_ref)

        # Implementation with fusible operation
        op = te_ops.Bias(size, device=device, dtype=dtype)
        with torch.no_grad():
            op.bias.copy_(b_test)
            del b_test
        y_test = op(x_test)
        y_test.backward(dy_test)

        # Check results
        tols = dtype_tols(dtype)
        y_test = y_test.to(dtype=torch.float64, device="cpu")
        dx_test = x_test.grad.to(dtype=torch.float64, device="cpu")
        db_test = op.bias.grad.to(dtype=torch.float64, device="cpu")
        torch.testing.assert_close(y_test, y_ref, **tols)
        torch.testing.assert_close(dx_test, x_ref.grad, **tols)
        torch.testing.assert_close(db_test, b_ref.grad, **tols)

    @pytest.mark.parametrize("quantization", _quantization_list)
    @pytest.mark.parametrize("cast_forward", (False, True))
    @pytest.mark.parametrize("cast_backward", (False, True))
    def test_quantize(
        self,
        *,
        in_shape: Iterable[int] = (32, 32),
        dtype: torch.dtype = torch.bfloat16,
        device: torch.device = "cuda",
        quantization: str,
        cast_forward: bool,
        cast_backward: bool,
    ) -> None:
        """Quantize"""

        # Skip invalid configurations
        with_quantization = quantization is not None
        maybe_skip_quantization(quantization, device=device, dtype=dtype)
        if quantization == "mxfp8":
            maybe_skip_quantization(quantization, dims=in_shape)

        # Random data
        x_ref, x_test = make_reference_and_test_tensors(
            in_shape,
            quantization=quantization,
            test_dtype=dtype,
            test_device=device,
            requires_grad=True,
        )
        grad_quantization = quantization
        if quantization == "nvfp4_4over6" and cast_backward:
            # 4over6 is not applied to gradient quantizers.
            grad_quantization = "nvfp4"
        dy_ref, dy_test = make_reference_and_test_tensors(
            in_shape,
            quantization=grad_quantization,
            test_dtype=dtype,
            test_device=device,
            requires_grad=False,
        )

        # Plain PyTorch implementation
        y_ref = x_ref
        dx_ref = dy_ref

        # Implementation with fusible operation
        op = te_ops.Quantize(forward=cast_forward, backward=cast_backward)
        recipe = make_recipe(quantization)
        with te.autocast(enabled=with_quantization, recipe=recipe):
            y_test = op(x_test)
        y_test.backward(dy_test)

        # Check tensor types
        if with_quantization:
            assert isinstance(y_test, QuantizedTensor) == cast_forward
            assert isinstance(x_test.grad, QuantizedTensor) == cast_backward

        # Check values
        tols = dict(rtol=0, atol=0)
        y_test = y_test.to(dtype=torch.float64, device="cpu")
        dx_test = x_test.grad.to(dtype=torch.float64, device="cpu")
        torch.testing.assert_close(y_test, y_ref, **tols)
        torch.testing.assert_close(dx_test, dx_ref, **tols)

    def _test_basic_linear(
        self,
        *,
        weight_shape: tuple[int, int] = (32, 32),
        in_shape: Iterable[int] = (32, -1),
        dtype: torch.dtype = torch.float32,
        device: torch.device = "cuda",
        quantization: Optional[str] = None,
        quantized_compute: bool = False,
        quantized_input: bool = False,
        quantized_weight: bool = False,
        quantized_output: bool = False,
        quantized_grad_output: bool = False,
        quantized_grad_input: bool = False,
        accumulate_into_main_grad: bool = False,
    ) -> None:
        """Helper function for tests with GEMM"""

        # Make input and weight shapes consistent
        out_features, in_features = weight_shape
        in_shape = list(in_shape)[:-1] + [in_features]
        out_shape = in_shape[:-1] + [out_features]

        # Skip invalid configurations
        maybe_skip_quantization(quantization, dims=in_shape, device=device, dtype=dtype)
        maybe_skip_quantization(quantization, dims=out_shape)
        quantization_needed = any(
            (
                quantized_compute,
                quantized_input,
                quantized_weight,
                quantized_output,
                quantized_grad_output,
                quantized_grad_input,
            )
        )
        if quantization is None and quantization_needed:
            pytest.skip("Quantization scheme is not specified")
        if quantization is not None and not quantization_needed:
            pytest.skip("Quantization scheme is not used")
        if quantization in ("fp8", "fp8_delayed_scaling", "fp8_current_scaling"):
            if quantized_output and not quantized_compute:
                pytest.skip("FP8 output is only supported with FP8 GEMMs")
            if quantized_grad_input and not quantized_compute:
                pytest.skip("FP8 grad input is only supported with FP8 GEMMs")
        if quantization not in (None, "fp8", "fp8_delayed_scaling"):
            if quantized_output or quantized_grad_input:
                pytest.skip("Recipe does not support quantized GEMM output")

        # Random data
        x_ref, x_test = make_reference_and_test_tensors(
            in_shape,
            quantization=quantization,
            test_dtype=dtype,
            test_device=device,
            test_is_quantized=quantized_input,
            quantizer_role=QuantizerRole(tensor_type="input"),
        )
        w_ref, w_test = make_reference_and_test_tensors(
            (out_features, in_features),
            quantization=quantization,
            test_dtype=dtype,
            test_device=device,
            quantizer_role=QuantizerRole(tensor_type="weight"),
        )
        dy_ref, dy_test = make_reference_and_test_tensors(
            out_shape,
            quantization=quantization,
            test_dtype=dtype,
            test_device=device,
            test_is_quantized=quantized_grad_output,
            quantizer_role=QuantizerRole(tensor_type="grad_output"),
            requires_grad=False,
        )

        # Plain PyTorch implementation
        y_ref = torch.nn.functional.linear(x_ref, w_ref)
        y_ref.backward(dy_ref)

        # Implementation with fusible operation
        recipe = make_recipe(quantization)
        with te.quantized_model_init(enabled=quantized_weight, recipe=recipe):
            op = te_ops.BasicLinear(
                in_features,
                out_features,
                device=device,
                dtype=dtype,
                accumulate_into_main_grad=accumulate_into_main_grad,
            )
            forward = te_ops.Sequential(
                te_ops.Quantize(forward=quantized_input, backward=quantized_grad_input),
                op,
                te_ops.Quantize(forward=quantized_output, backward=quantized_grad_output),
            )
        with torch.no_grad():
            op.weight.copy_(w_test)
            del w_test
            op.weight.main_grad = torch.full_like(op.weight, 0.5, dtype=torch.float32)
        if accumulate_into_main_grad:
            MegatronTrainingHelper.init_main_grad_buffers(
                [op.weight], fill_value=0.5, overwrite_main_grad=False, zero_out_wgrad=True
            )
        with te.autocast(enabled=quantized_compute, recipe=recipe):
            y_test = forward(x_test)
        y_test.backward(dy_test)

        # Expected numerical error
        tols = dtype_tols(dtype)
        if dtype == torch.float32:
            tols = dtype_tols(torch.float16)  # TF32 GEMM
        if quantized_compute or quantized_output or quantized_grad_input:
            tols = quantization_tols(quantization)

        # Check results
        y_test = y_test.to(dtype=torch.float64, device="cpu")
        dx_test = x_test.grad.to(dtype=torch.float64, device="cpu")
        torch.testing.assert_close(y_test, y_ref, **tols)
        torch.testing.assert_close(dx_test, x_ref.grad, **tols)
        if accumulate_into_main_grad:
            MegatronTrainingHelper.verify_main_grad_accumulation(
                [op.weight], expected_main_grads=[w_ref.grad + 0.5], **tols
            )
            dw_test = op.weight.main_grad.to(dtype=torch.float64, device="cpu") - 0.5
        else:
            dw_test = op.weight.grad.to(dtype=torch.float64, device="cpu")
            torch.testing.assert_close(
                op.weight.main_grad,
                torch.full_like(op.weight.main_grad, 0.5),
                rtol=0,
                atol=0,
            )
        torch.testing.assert_close(dw_test, w_ref.grad, **tols)

    # (128, 128) + a 128-token in_shape keep FP8 block scaling (128-divisible dims) unskipped.
    @pytest.mark.parametrize("weight_shape", ((64, 32), (3, 5), (128, 128)))
    @pytest.mark.parametrize("in_shape", ((-1,), (5, 1, -1), (4, 2, 4, -1), (128, -1)))
    @pytest.mark.parametrize("dtype", _dtypes)
    @pytest.mark.parametrize("quantization", _quantization_list)
    @pytest.mark.parametrize("accumulate_into_main_grad", (False, True))
    def test_basic_linear(
        self,
        *,
        weight_shape: tuple[int, int],
        in_shape: Iterable[int],
        dtype: torch.dtype,
        quantization: Optional[str],
        accumulate_into_main_grad: bool,
    ) -> None:
        """GEMM"""
        self._test_basic_linear(
            weight_shape=weight_shape,
            in_shape=in_shape,
            dtype=dtype,
            quantization=quantization,
            quantized_compute=quantization is not None,
            accumulate_into_main_grad=accumulate_into_main_grad,
        )

    @pytest.mark.skipif(not fp8_available, reason=reason_for_no_fp8)
    @pytest.mark.parametrize("quantization", _quantization_list)
    @pytest.mark.parametrize("quantized_compute", (False, True))
    @pytest.mark.parametrize("quantized_input", (False, True))
    @pytest.mark.parametrize("quantized_weight", (False, True))
    @pytest.mark.parametrize("quantized_output", (False, True))
    @pytest.mark.parametrize("quantized_grad_output", (False, True))
    @pytest.mark.parametrize("quantized_grad_input", (False, True))
    def test_basic_linear_quantized(
        self,
        *,
        quantization: str,
        quantized_compute: bool,
        quantized_input: bool,
        quantized_weight: bool,
        quantized_output: bool,
        quantized_grad_output: bool,
        quantized_grad_input: bool,
    ) -> None:
        """GEMM with FP8 inputs and outputs"""
        if quantization is None:
            pytest.skip("Skipping case without quantization")
        self._test_basic_linear(
            dtype=torch.bfloat16,
            quantization=quantization,
            quantized_compute=quantized_compute,
            quantized_input=quantized_input,
            quantized_weight=quantized_weight,
            quantized_output=quantized_output,
            quantized_grad_output=quantized_grad_output,
            quantized_grad_input=quantized_grad_input,
        )

    @pytest.mark.parametrize("bias", (False, True))
    @pytest.mark.parametrize("quantization", _quantization_list)
    @pytest.mark.parametrize("quantized_compute", (False, True))
    @pytest.mark.parametrize("quantized_weight", (False, True))
    @pytest.mark.parametrize("input_requires_grad", (False, True))
    @pytest.mark.parametrize("weight_requires_grad", (False, True))
    def test_linear(
        self,
        *,
        bias: bool,
        weight_shape: tuple[int, int] = (32, 32),
        in_shape: Iterable[int] = (32, -1),
        dtype: torch.dtype = torch.float32,
        device: torch.device = "cuda",
        quantization: Optional[str],
        quantized_compute: bool,
        quantized_weight: bool,
        input_requires_grad: bool,
        weight_requires_grad: bool,
    ) -> None:
        """GEMM + bias"""

        # Make input and weight shapes consistent
        out_features, in_features = weight_shape
        in_shape = list(in_shape)[:-1] + [in_features]
        out_shape = in_shape[:-1] + [out_features]

        # Skip invalid configurations
        maybe_skip_quantization(quantization, dims=in_shape, device=device, dtype=dtype)
        maybe_skip_quantization(quantization, dims=out_shape)
        if quantization is None and (quantized_compute or quantized_weight):
            pytest.skip("Quantization scheme is not specified")
        if quantization is not None and not (quantized_compute or quantized_weight):
            pytest.skip("Quantization scheme is not used")

        # Random data
        x_ref, x_test = make_reference_and_test_tensors(
            in_shape,
            quantization=quantization,
            test_dtype=dtype,
            test_device=device,
        )
        w_ref, w_test = make_reference_and_test_tensors(
            (out_features, in_features),
            quantization=quantization,
            test_dtype=dtype,
            test_device=device,
            quantizer_role=QuantizerRole(tensor_type="weight"),
        )
        b_ref, b_test = None, None
        if bias:
            b_ref, b_test = make_reference_and_test_tensors(
                out_features,
                test_dtype=dtype,
                test_device=device,
            )
        dy_ref, dy_test = make_reference_and_test_tensors(
            out_shape,
            quantization=quantization,
            test_dtype=dtype,
            test_device=device,
            requires_grad=False,
        )

        # Plain PyTorch implementation
        y_ref = torch.nn.functional.linear(x_ref, w_ref, bias=b_ref)
        y_ref.backward(dy_ref)

        # Implementation with fusible operation
        recipe = make_recipe(quantization)
        with te.quantized_model_init(enabled=quantized_weight, recipe=recipe):
            op = te_ops.Linear(
                in_features,
                out_features,
                bias=bias,
                device=device,
                dtype=dtype,
            )
        with torch.no_grad():
            op.weight.copy_(w_test)
            if bias:
                op.bias.copy_(b_test)
            del w_test
            del b_test
            for param in op.parameters():
                param.requires_grad_(requires_grad=weight_requires_grad)
        with te.autocast(enabled=quantized_compute, recipe=recipe):
            y_test = op(x_test)
        if input_requires_grad or weight_requires_grad:
            y_test.backward(dy_test)

        # Expected numerical error
        tols = dtype_tols(dtype)
        if dtype == torch.float32:
            tols = dtype_tols(torch.float16)  # TF32 GEMM
        if quantized_compute:
            tols = quantization_tols(quantization)

        # Check results
        y_test = y_test.to(dtype=torch.float64, device="cpu")
        torch.testing.assert_close(y_test, y_ref, **tols)
        if input_requires_grad:
            dx_test = x_test.grad.to(dtype=torch.float64, device="cpu")
            torch.testing.assert_close(dx_test, x_ref.grad, **tols)
        if weight_requires_grad:
            dw_test = op.weight.grad.to(dtype=torch.float64, device="cpu")
            torch.testing.assert_close(dw_test, w_ref.grad, **tols)
            if bias:
                db_test = op.bias.grad.to(dtype=torch.float64, device="cpu")
                torch.testing.assert_close(db_test, b_ref.grad, **tols)

    @pytest.mark.parametrize("weight_shape", ((7, 2), (32,)))
    @pytest.mark.parametrize("in_shape", ((-1,), (6, 16, -1)))
    @pytest.mark.parametrize("dtype", _dtypes)
    @pytest.mark.parametrize("zero_centered_gamma", (False, True))
    @pytest.mark.parametrize("quantization", _quantization_list)
    def test_layer_norm(
        self,
        *,
        weight_shape: Iterable[int],
        in_shape: Iterable[int],
        dtype: torch.dtype,
        device: torch.device = "cuda",
        eps: float = 0.3,
        zero_centered_gamma: bool,
        quantization: Optional[str],
    ) -> None:
        """Layer norm"""

        # Make input and weight shapes consistent
        in_shape = list(in_shape)[:-1] + list(weight_shape)

        # Skip invalid configurations
        maybe_skip_quantization(quantization, dims=in_shape, device=device, dtype=dtype)

        # Random data
        x_ref, x_test = make_reference_and_test_tensors(
            in_shape,
            test_dtype=dtype,
            test_device=device,
        )
        w_ref, w_test = make_reference_and_test_tensors(
            weight_shape,
            test_dtype=dtype,
            test_device=device,
        )
        b_ref, b_test = make_reference_and_test_tensors(
            weight_shape,
            test_dtype=dtype,
            test_device=device,
        )
        dy_ref, dy_test = make_reference_and_test_tensors(
            in_shape,
            test_dtype=dtype,
            test_device=device,
            requires_grad=False,
        )

        # Plain PyTorch implementation
        y_ref = torch.nn.functional.layer_norm(
            x_ref,
            weight_shape,
            weight=(w_ref + 1 if zero_centered_gamma else w_ref),
            bias=b_ref,
            eps=eps,
        )
        y_ref.backward(dy_ref)

        # Implementation with fusible operation
        op = te_ops.LayerNorm(
            weight_shape,
            eps=eps,
            device=device,
            dtype=dtype,
            zero_centered_gamma=zero_centered_gamma,
        )
        with torch.no_grad():
            op.weight.copy_(w_test)
            op.bias.copy_(b_test)
            del w_test
            del b_test
        quantized_compute = quantization is not None
        recipe = make_recipe(quantization)
        forward = te_ops.Sequential(
            op,
            te_ops.Quantize(forward=quantized_compute, backward=False),
        )
        with te.autocast(enabled=quantized_compute, recipe=recipe):
            y_test = forward(x_test)
        y_test.backward(dy_test)

        # Expected numerical error
        tols = dtype_tols(dtype)
        if quantized_compute:
            tols = quantization_tols(quantization)

        # Check results
        y_test = y_test.to(dtype=torch.float64, device="cpu")
        dx_test = x_test.grad.to(dtype=torch.float64, device="cpu")
        dw_test = op.weight.grad.to(dtype=torch.float64, device="cpu")
        db_test = op.bias.grad.to(dtype=torch.float64, device="cpu")
        torch.testing.assert_close(y_test, y_ref, **tols)
        torch.testing.assert_close(dx_test, x_ref.grad, **tols)
        torch.testing.assert_close(dw_test, w_ref.grad, **tols)
        torch.testing.assert_close(db_test, b_ref.grad, **tols)

    def test_layer_norm_autocast(
        self,
        *,
        weight_shape: Iterable[int] = (32,),
        in_shape: Iterable[int] = (32,),
        dtype: torch.dtype = torch.float16,
        autocast_dtype: torch.dtype = torch.float32,
        device: torch.device = "cuda",
        eps: float = 0.3,
    ) -> None:
        """Layer norm with PyTorch autocast"""

        # Make input and weight shapes consistent
        in_shape = list(in_shape)[:-1] + list(weight_shape)

        # Random data
        x_ref, x_test = make_reference_and_test_tensors(
            in_shape,
            test_dtype=autocast_dtype,
            test_device=device,
        )
        w_ref, w_test = make_reference_and_test_tensors(
            weight_shape,
            test_dtype=dtype,
            test_device=device,
        )
        b_ref, b_test = make_reference_and_test_tensors(
            weight_shape,
            test_dtype=dtype,
            test_device=device,
        )
        dy_ref, dy_test = make_reference_and_test_tensors(
            in_shape,
            test_dtype=autocast_dtype,
            test_device=device,
            requires_grad=False,
        )

        # Plain PyTorch implementation
        y_ref = torch.nn.functional.layer_norm(
            x_ref,
            weight_shape,
            weight=w_ref,
            bias=b_ref,
            eps=eps,
        )
        y_ref.backward(dy_ref)

        # Implementation with fusible operation
        op = te_ops.LayerNorm(
            weight_shape,
            eps=eps,
            device=device,
            dtype=dtype,
        )
        with torch.no_grad():
            op.weight.copy_(w_test)
            op.bias.copy_(b_test)
            del w_test
            del b_test
        with torch.autocast(device, dtype=autocast_dtype):
            y_test = op(x_test)
        y_test.backward(dy_test)

        # Check results
        assert y_test.dtype == autocast_dtype
        y_test = y_test.to(dtype=torch.float64, device="cpu")
        dx_test = x_test.grad.to(dtype=torch.float64, device="cpu")
        dw_test = op.weight.grad.to(dtype=torch.float64, device="cpu")
        db_test = op.bias.grad.to(dtype=torch.float64, device="cpu")
        torch.testing.assert_close(y_test, y_ref, **dtype_tols(autocast_dtype))
        torch.testing.assert_close(dx_test, x_ref.grad, **dtype_tols(autocast_dtype))
        torch.testing.assert_close(dw_test, w_ref.grad, **dtype_tols(dtype))
        torch.testing.assert_close(db_test, b_ref.grad, **dtype_tols(dtype))

    @pytest.mark.parametrize("weight_shape", ((19,), (64,)))
    @pytest.mark.parametrize("in_shape", ((-1,), (6, 16, -1)))
    @pytest.mark.parametrize("dtype", _dtypes)
    @pytest.mark.parametrize("zero_centered_gamma", (False, True))
    @pytest.mark.parametrize("quantization", _quantization_list)
    def test_rmsnorm(
        self,
        *,
        weight_shape: Iterable[int],
        in_shape: Iterable[int],
        dtype: torch.dtype,
        device: torch.device = "cuda",
        eps: float = 0.3,
        zero_centered_gamma: bool,
        quantization: Optional[str],
    ) -> None:
        """Layer norm"""

        # Make input and weight shapes consistent
        in_shape = list(in_shape)[:-1] + list(weight_shape)

        # Skip invalid configurations
        maybe_skip_quantization(quantization, dims=in_shape, device=device, dtype=dtype)

        # Random data
        x_ref, x_test = make_reference_and_test_tensors(
            in_shape,
            test_dtype=dtype,
            test_device=device,
        )
        w_ref, w_test = make_reference_and_test_tensors(
            weight_shape,
            test_dtype=dtype,
            test_device=device,
        )
        dy_ref, dy_test = make_reference_and_test_tensors(
            in_shape,
            test_dtype=dtype,
            test_device=device,
            requires_grad=False,
        )

        # Plain PyTorch implementation
        inner_dims = tuple(range(len(in_shape) - len(weight_shape), len(in_shape)))
        var_ref = x_ref.square().sum(dim=inner_dims, keepdim=True) / math.prod(weight_shape)
        if zero_centered_gamma:
            y_ref = x_ref / torch.sqrt(eps + var_ref) * (1 + w_ref)
        else:
            y_ref = x_ref / torch.sqrt(eps + var_ref) * w_ref
        y_ref.backward(dy_ref)

        # Implementation with fusible operation
        op = te_ops.RMSNorm(
            weight_shape,
            eps=eps,
            device=device,
            dtype=dtype,
            zero_centered_gamma=zero_centered_gamma,
        )
        with torch.no_grad():
            op.weight.copy_(w_test)
            del w_test
        quantized_compute = quantization is not None
        recipe = make_recipe(quantization)
        forward = te_ops.Sequential(
            op,
            te_ops.Quantize(forward=quantized_compute, backward=False),
        )
        with te.autocast(enabled=quantized_compute, recipe=recipe):
            y_test = forward(x_test)
        y_test.backward(dy_test)

        # Expected numerical error
        tols = dtype_tols(dtype)
        if quantized_compute:
            tols = quantization_tols(quantization)

        # Check results
        y_test = y_test.to(dtype=torch.float64, device="cpu")
        dx_test = x_test.grad.to(dtype=torch.float64, device="cpu")
        dw_test = op.weight.grad.to(dtype=torch.float64, device="cpu")
        torch.testing.assert_close(y_test, y_ref, **tols)
        torch.testing.assert_close(dx_test, x_ref.grad, **tols)
        torch.testing.assert_close(dw_test, w_ref.grad, **tols)

    @pytest.mark.parametrize("in_shape", ((1, 37, 16, 128), (6, 16, 64)))
    @pytest.mark.parametrize("dtype", _dtypes)
    def test_silu_gate(
        self,
        *,
        in_shape: Iterable[int],
        dtype: torch.dtype,
        device: torch.device = "cuda",
    ) -> None:
        """SiLU gate"""

        # Random data
        x_ref, x_test = make_reference_and_test_tensors(
            in_shape,
            test_dtype=dtype,
            test_device=device,
        )
        # Signed gates cover SiLU's negative side, where its derivative changes sign
        g_ref, g_test = make_reference_and_test_tensors(
            in_shape,
            min=-6.0,
            max=4.0,
            test_dtype=dtype,
            test_device=device,
        )
        dy_ref, dy_test = make_reference_and_test_tensors(
            in_shape,
            test_dtype=dtype,
            test_device=device,
            requires_grad=False,
        )

        # Plain PyTorch implementation
        y_ref = x_ref * torch.nn.functional.silu(g_ref)
        y_ref.backward(dy_ref)

        # Implementation with fusible operation
        op = te_ops.SiLUGate()
        y_test = op(x_test, g_test)
        y_test.backward(dy_test)

        # Expected numerical error
        tols = dtype_tols(dtype)

        # Check results
        assert_close(y_test, y_ref, **tols)
        assert_close_grads(x_test, x_ref, **tols)
        assert_close_grads(g_test, g_ref, **tols)

    @pytest.mark.parametrize("in_shape", ((1, 37, 16, 128), (6, 16, 64)))
    @pytest.mark.parametrize("dtype", (torch.float32, torch.bfloat16))
    @pytest.mark.parametrize("zero_centered_gamma", (False, True))
    @pytest.mark.parametrize("gate_layout", ("contiguous", "strided"))
    def test_rmsnorm_silu_gate(
        self,
        *,
        in_shape: Iterable[int],
        dtype: torch.dtype,
        device: torch.device = "cuda",
        eps: float = 1e-6,
        zero_centered_gamma: bool,
        gate_layout: str,
    ) -> None:
        """RMSNorm with SiLU gate"""

        # Skip unsupported BF16
        if dtype == torch.bfloat16 and not is_bf16_available():
            pytest.skip("BF16 requires sm_80 or higher")

        # Make input and weight shapes consistent
        in_shape = list(in_shape)
        weight_shape = (in_shape[-1],)

        # Random data
        x_ref, x_test = make_reference_and_test_tensors(
            in_shape,
            test_dtype=dtype,
            test_device=device,
        )
        w_ref, w_test = make_reference_and_test_tensors(
            weight_shape,
            test_dtype=dtype,
            test_device=device,
        )
        dy_ref, dy_test = make_reference_and_test_tensors(
            in_shape,
            test_dtype=dtype,
            test_device=device,
            requires_grad=False,
        )

        # Gate tensor, optionally a non-contiguous view of a larger tensor
        if gate_layout == "contiguous":
            g_ref, g_test = make_reference_and_test_tensors(
                in_shape,
                min=-6.0,
                max=4.0,
                test_dtype=dtype,
                test_device=device,
            )
        else:
            g_base_ref, g_base_test = make_reference_and_test_tensors(
                [*in_shape[:-1], 2 * in_shape[-1]],
                test_dtype=dtype,
                test_device=device,
            )
            g_ref = g_base_ref[..., ::2]
            g_test = g_base_test[..., ::2]
            g_ref.retain_grad()
            g_test.retain_grad()
            assert not g_test.is_contiguous()

        # Plain PyTorch implementation
        var_ref = x_ref.square().mean(dim=-1, keepdim=True)
        gamma_ref = 1 + w_ref if zero_centered_gamma else w_ref
        n_ref = x_ref * torch.rsqrt(eps + var_ref) * gamma_ref
        # RMSNorm returns the normalized output and SiLUGate passes its
        # gradient back in the input dtype. Round both in the reference:
        # with signed gates, positive and negative contributions can nearly
        # cancel, so comparing against an unrounded BF16 reference fails
        # near zero even for a correct implementation.
        n_ref = n_ref + (n_ref.to(dtype).to(n_ref.dtype) - n_ref).detach()
        n_ref.register_hook(lambda grad: grad.to(dtype).to(grad.dtype))
        y_ref = n_ref * torch.nn.functional.silu(g_ref)
        y_ref.backward(dy_ref)

        # Implementation with fusible operation
        op = te_ops.RMSNorm(
            weight_shape,
            eps=eps,
            device=device,
            dtype=dtype,
            zero_centered_gamma=zero_centered_gamma,
        )
        with torch.no_grad():
            op.weight.copy_(w_test)
            del w_test
        forward = te_ops.Sequential(op, te_ops.SiLUGate())
        y_test = forward(x_test, g_test)
        y_test.backward(dy_test)

        # Expected numerical error
        tols = dtype_tols(dtype)

        # Check results
        assert_close(y_test, y_ref, **tols)
        assert_close_grads(x_test, x_ref, **tols)
        assert_close_grads(op.weight, w_ref, **tols)
        assert_close_grads(g_test, g_ref, **tols)

    @pytest.mark.parametrize("in_shape", ((32,), (6, 16, 64), (32, 64)))
    @pytest.mark.parametrize("dtype", _dtypes)
    def test_l2normalization(
        self,
        *,
        in_shape: Iterable[int],
        dtype: torch.dtype,
        device: torch.device = "cuda",
        eps: float = 1e-6,
    ) -> None:
        """L2 Normalization"""

        # Random data
        x_ref, x_test = make_reference_and_test_tensors(
            in_shape,
            test_dtype=dtype,
            test_device=device,
        )
        dy_ref, dy_test = make_reference_and_test_tensors(
            in_shape,
            test_dtype=dtype,
            test_device=device,
            requires_grad=False,
        )

        # Plain PyTorch implementation
        # L2 norm: x / ||x||_2 = x / sqrt(sum(x^2) + eps)
        l2_norm_squared = x_ref.pow(2).sum(dim=-1, keepdim=True)
        rsqrt_norm = torch.rsqrt(l2_norm_squared + eps)
        y_ref = x_ref * rsqrt_norm
        y_ref.backward(dy_ref)

        # Implementation with fusible operation
        op = te_ops.L2Normalization(
            eps=eps,
        )
        y_test = op(x_test)
        y_test.backward(dy_test)

        # Expected numerical error
        tols = dtype_tols(dtype)

        # Check results
        y_test = y_test.to(dtype=torch.float64, device="cpu")
        dx_test = x_test.grad.to(dtype=torch.float64, device="cpu")

        torch.testing.assert_close(y_test, y_ref, **tols)
        torch.testing.assert_close(dx_test, x_ref.grad, **tols)

    @pytest.mark.parametrize("in_place", (True, False))
    @pytest.mark.parametrize("dtype", _dtypes)
    @pytest.mark.parametrize("device", ("cuda", "cpu"))
    @pytest.mark.parametrize("quantization", _quantization_list)
    def test_add_extra_input(
        self,
        *,
        in_shape: Iterable[int] = (32, 32),
        in_place: bool,
        dtype: torch.dtype,
        device: torch.device,
        quantization: Optional[str],
    ) -> None:
        """Add two tensors

        Join in compute graph.

        """

        # Skip invalid configurations
        with_quantization = quantization is not None
        maybe_skip_quantization(quantization, dims=in_shape, device=device, dtype=dtype)

        # Random data
        x1_ref, x1_test = make_reference_and_test_tensors(
            in_shape,
            quantization=quantization,
            test_dtype=dtype,
            test_device=device,
            test_is_quantized=with_quantization,
        )
        x2_ref, x2_test = make_reference_and_test_tensors(
            in_shape,
            quantization=quantization,
            test_dtype=dtype,
            test_device=device,
            test_is_quantized=with_quantization,
        )
        dy_ref, dy_test = make_reference_and_test_tensors(
            in_shape,
            quantization=quantization,
            test_dtype=dtype,
            test_device=device,
            test_is_quantized=with_quantization,
            requires_grad=False,
        )

        # Plain PyTorch implementation
        y_ref = x2_ref.detach()
        y_ref += x1_ref
        dx1_ref = dy_ref
        dx2_ref = dy_ref

        # Implementation with fusible operation
        op = te_ops.AddExtraInput(in_place=in_place)
        y_test = op(x1_test, x2_test)
        y_test.backward(dy_test)

        # Check results
        tols = dtype_tols(dtype)
        if in_place:
            if quantization in ("fp8_delayed_scaling", "fp8_current_scaling", "mxfp8"):
                tols = dtype_tols(x1_test._fp8_dtype)
            elif quantization in nvfp4_variant_names:
                tols = dtype_tols(x1_test._fp4_dtype)
        y_test = y_test.to(dtype=torch.float64, device="cpu")
        dx1_test = x1_test.grad.to(dtype=torch.float64, device="cpu")
        dx2_test = x2_test.grad.to(dtype=torch.float64, device="cpu")
        torch.testing.assert_close(y_test, y_ref, **tols)
        torch.testing.assert_close(dx1_test, dx1_ref, rtol=0, atol=0)
        torch.testing.assert_close(dx2_test, dx2_ref, rtol=0, atol=0)

    @pytest.mark.parametrize("in_place", (True, False))
    @pytest.mark.parametrize("dtype", _dtypes)
    @pytest.mark.parametrize("device", ("cuda", "cpu"))
    @pytest.mark.parametrize("quantization", _quantization_list)
    def test_make_extra_output(
        self,
        *,
        in_shape: Iterable[int] = (32, 32),
        in_place: bool,
        dtype: torch.dtype,
        device: torch.device,
        quantization: Optional[str],
    ) -> None:
        """Output tensor twice

        Split in compute graph.

        """

        # Skip invalid configurations
        with_quantization = quantization is not None
        maybe_skip_quantization(quantization, dims=in_shape, device=device, dtype=dtype)

        # Random data
        x_ref, x_test = make_reference_and_test_tensors(
            in_shape,
            quantization=quantization,
            test_dtype=dtype,
            test_device=device,
            test_is_quantized=with_quantization,
        )
        dy1_ref, dy1_test = make_reference_and_test_tensors(
            in_shape,
            quantization=quantization,
            test_dtype=dtype,
            test_device=device,
            test_is_quantized=with_quantization,
            requires_grad=False,
        )
        dy2_ref, dy2_test = make_reference_and_test_tensors(
            in_shape,
            quantization=quantization,
            test_dtype=dtype,
            test_device=device,
            test_is_quantized=with_quantization,
            requires_grad=False,
        )

        # Plain PyTorch implementation
        y1_ref = x_ref
        y2_ref = x_ref
        (y1_ref * dy1_ref + y2_ref * dy2_ref).sum().backward()

        # Implementation with fusible operation
        op = te_ops.MakeExtraOutput(in_place=in_place)
        y1_test, y2_test = op(x_test)
        (y1_test * dy1_test + y2_test * dy2_test).sum().backward()

        # Check results
        tols = dtype_tols(dtype)
        y1_test = y1_test.to(dtype=torch.float64, device="cpu")
        y2_test = y2_test.to(dtype=torch.float64, device="cpu")
        dx_test = x_test.grad.to(dtype=torch.float64, device="cpu")
        torch.testing.assert_close(y1_test, y1_ref, rtol=0, atol=0)
        torch.testing.assert_close(y2_test, y2_ref, rtol=0, atol=0)
        torch.testing.assert_close(dx_test, x_ref.grad, **tols)

    @pytest.mark.parametrize(
        "activation",
        (
            "gelu",
            "geglu",
            "qgelu",
            "qgeglu",
            "relu",
            "reglu",
            "glu",
            "srelu",
            "sreglu",
            "silu",
            "swiglu",
        ),
    )
    @pytest.mark.parametrize("out_shape", ((37,), (2, 13), (32, 1, 32)))
    @pytest.mark.parametrize("dtype", _dtypes)
    @pytest.mark.parametrize("quantization", _quantization_list)
    @pytest.mark.parametrize("cache_quantized_input", (False, True))
    def test_activation(
        self,
        *,
        activation: str,
        out_shape: Iterable[int],
        dtype: torch.dtype,
        device: torch.device = "cuda",
        quantization: Optional[str],
        cache_quantized_input: bool,
    ) -> None:
        """Activation functions"""

        # Tensor dimensions
        in_shape = list(out_shape)
        if activation in ("geglu", "glu", "qgeglu", "reglu", "sreglu", "swiglu"):
            in_shape[-1] *= 2

        # Skip invalid configurations
        quantized_compute = quantization is not None
        maybe_skip_quantization(quantization, dims=in_shape, device=device, dtype=dtype)
        if cache_quantized_input:
            maybe_skip_quantization("fp8_current_scaling", device=device)

        # Random data
        x_ref, x_test = make_reference_and_test_tensors(
            in_shape,
            quantization="fp8_current_scaling" if cache_quantized_input else None,
            test_dtype=dtype,
            test_device=device,
        )
        dy_ref, dy_test = make_reference_and_test_tensors(
            out_shape,
            test_dtype=dtype,
            test_device=device,
            requires_grad=False,
        )

        # Plain PyTorch implementation
        y_ref: torch.Tensor
        if activation == "gelu":
            y_ref = torch.nn.functional.gelu(x_ref, approximate="tanh")
        elif activation == "geglu":
            x1, x2 = x_ref.chunk(2, dim=-1)
            y_ref = torch.nn.functional.gelu(x1, approximate="tanh") * x2
        elif activation == "qgelu":
            y_ref = x_ref * torch.sigmoid(1.702 * x_ref)
        elif activation == "qgeglu":
            x1, x2 = x_ref.chunk(2, dim=-1)
            y_ref = x1 * torch.sigmoid(1.702 * x1) * x2
        elif activation == "relu":
            y_ref = torch.nn.functional.relu(x_ref)
        elif activation == "reglu":
            x1, x2 = x_ref.chunk(2, dim=-1)
            y_ref = torch.nn.functional.relu(x1) * x2
        elif activation == "sigmoid":
            y_ref = torch.nn.functional.sigmoid(x_ref)
        elif activation == "glu":
            x = x_ref.reshape(*in_shape[:-1], 2, in_shape[-1] // 2)
            x = x.flip(-2)  # PyTorch GLU swaps gate and linear unit
            x = x.reshape(in_shape)
            y_ref = torch.nn.functional.glu(x)
        elif activation == "srelu":
            y_ref = torch.nn.functional.relu(x_ref) ** 2
        elif activation == "sreglu":
            x1, x2 = x_ref.chunk(2, dim=-1)
            y_ref = torch.nn.functional.relu(x1) ** 2 * x2
        elif activation == "silu":
            y_ref = torch.nn.functional.silu(x_ref)
        elif activation == "swiglu":
            x1, x2 = x_ref.chunk(2, dim=-1)
            y_ref = torch.nn.functional.silu(x1) * x2
        else:
            raise ValueError(f"Unexpected activation function ({activation})")
        y_ref.backward(dy_ref)

        # Implementation with fusible operation
        recipe = make_recipe(quantization)
        make_op = dict(
            gelu=te_ops.GELU,
            geglu=te_ops.GEGLU,
            glu=te_ops.GLU,
            qgelu=te_ops.QGELU,
            qgeglu=te_ops.QGEGLU,
            relu=te_ops.ReLU,
            reglu=te_ops.ReGLU,
            srelu=te_ops.SReLU,
            sreglu=te_ops.SReGLU,
            silu=te_ops.SiLU,
            swiglu=te_ops.SwiGLU,
        )[activation]
        forward = te_ops.Sequential(
            te_ops.Quantize(forward=False, backward=quantized_compute),
            make_op(cache_quantized_input=cache_quantized_input),
            te_ops.Quantize(forward=quantized_compute, backward=False),
        )
        with te.autocast(enabled=quantized_compute, recipe=recipe):
            y_test = forward(x_test)
        y_test.backward(dy_test)

        # Expected numerical error
        tols = dtype_tols(dtype)
        if quantized_compute:
            tols = quantization_tols(quantization)
        elif cache_quantized_input:
            tols = quantization_tols("fp8_current_scaling")

        # Check results
        y_test = y_test.to(dtype=torch.float64, device="cpu")
        dx_test = x_test.grad.to(dtype=torch.float64, device="cpu")
        torch.testing.assert_close(y_test, y_ref, **tols)
        torch.testing.assert_close(dx_test, x_ref.grad, **tols)

    @pytest.mark.parametrize("dtype", _dtypes)
    @pytest.mark.parametrize("quantization", _quantization_list)
    @pytest.mark.parametrize("quantize_forward", (False, True))
    @pytest.mark.parametrize("quantize_backward", (False, True))
    def test_swiglu(
        self,
        *,
        out_shape: Iterable[int] = (32, 32),
        dtype: torch.dtype,
        device: torch.device = "cuda",
        quantization: Optional[str],
        quantize_forward: bool,
        quantize_backward: bool,
        glu_interleave_size: Optional[int] = None,
    ):

        # Tensor dimensions
        in_shape = list(out_shape)
        in_shape[-1] *= 2

        # Skip invalid configurations
        quantized_compute = quantization is not None
        if not quantized_compute and (quantize_forward or quantize_backward):
            pytest.skip("Quantization scheme has not been provided")
        maybe_skip_quantization(quantization, dims=in_shape, device=device, dtype=dtype)

        # Random data
        x_ref, x_test = make_reference_and_test_tensors(
            in_shape,
            test_dtype=dtype,
            test_device=device,
        )
        dy_ref, dy_test = make_reference_and_test_tensors(
            out_shape,
            test_dtype=dtype,
            test_device=device,
            requires_grad=False,
        )

        # Plain PyTorch implementation
        x = x_ref
        if glu_interleave_size is not None:
            x = x.reshape(
                *in_shape[:-1],
                in_shape[-1] // (2 * glu_interleave_size),
                2,
                glu_interleave_size,
            )
            x = x.transpose(-3, -2)
            x = x.reshape(in_shape)
        x1, x2 = x.chunk(2, dim=-1)
        y_ref = torch.nn.functional.silu(x1) * x2
        y_ref.backward(dy_ref)

        # Implementation with fusible operation
        recipe = make_recipe(quantization)
        forward = te_ops.Sequential(
            te_ops.Quantize(forward=False, backward=quantize_backward),
            te_ops.SwiGLU(glu_interleave_size=glu_interleave_size),
            te_ops.Quantize(forward=quantize_forward, backward=False),
        )
        with te.autocast(enabled=quantized_compute, recipe=recipe):
            y_test = forward(x_test)
        y_test.backward(dy_test)

        # Expected numerical error
        tols = dtype_tols(dtype)
        if quantized_compute:
            tols = quantization_tols(quantization)

        # Check results
        assert_close(y_test, y_ref, **tols)
        assert_close_grads(x_test, x_ref, **tols)

    def test_interleaved_swiglu(self):
        """SwiGLU with block interleaved input format"""
        self.test_swiglu(
            out_shape=(32, 192),
            dtype=torch.float32,
            quantization=None,
            quantize_forward=False,
            quantize_backward=False,
            glu_interleave_size=32,
        )

    @pytest.mark.parametrize("dtype", _dtypes)
    @pytest.mark.parametrize("glu_interleave_size", (None, 32))
    @pytest.mark.parametrize("betas", ((4.0, 25.0), (3.0, 12.0)))
    def test_situglu(
        self,
        *,
        dtype: torch.dtype,
        glu_interleave_size: Optional[int],
        betas: tuple[float, float],
        device: torch.device = "cuda",
    ) -> None:
        """SiTU-GLU forward and backward."""
        in_shape = (17, 192)
        out_shape = (17, 96)
        beta1, beta2 = betas
        x_ref, x_test = make_reference_and_test_tensors(
            in_shape,
            test_dtype=dtype,
            test_device=device,
        )
        dy_ref, dy_test = make_reference_and_test_tensors(
            out_shape,
            test_dtype=dtype,
            test_device=device,
            requires_grad=False,
        )

        x = x_ref
        if glu_interleave_size is not None:
            x = x.reshape(-1, 3, 2, glu_interleave_size).transpose(1, 2).reshape(in_shape)
        gate, up = x.chunk(2, dim=-1)
        y_ref = (
            beta1 * torch.tanh(gate / beta1) * torch.sigmoid(gate) * beta2 * torch.tanh(up / beta2)
        )
        y_ref.backward(dy_ref)

        op = te_ops.SiTUGLU(
            beta1=beta1,
            beta2=beta2,
            glu_interleave_size=glu_interleave_size,
        )
        y_test = op(x_test)
        y_test.backward(dy_test)

        tols = dtype_tols(dtype)
        assert_close(y_test, y_ref, **tols)
        assert_close_grads(x_test, x_ref, **tols)

    @pytest.mark.parametrize("name,value", (("beta1", 0.0), ("beta2", float("inf"))))
    def test_situglu_invalid_beta(self, name: str, value: float) -> None:
        """SiTU-GLU soft-cap parameters must be finite and positive."""
        with pytest.raises(ValueError, match=name):
            te_ops.SiTUGLU(**{name: value})
        with pytest.raises(ValueError, match=name):
            te_ops.ScaledSiTUGLU(**{name: value})

    def test_situglu_mxfp8_quantization(self, device: torch.device = "cuda") -> None:
        """SiTU-GLU supports fused MXFP8 output and input-gradient quantization."""
        dtype = torch.bfloat16
        quantization = "mxfp8"
        in_shape = (256, 256)
        out_shape = (256, 128)
        maybe_skip_quantization(quantization, dims=in_shape, device=device, dtype=dtype)
        x_ref, x_test = make_reference_and_test_tensors(
            in_shape,
            test_dtype=dtype,
            test_device=device,
        )
        dy_ref, dy_test = make_reference_and_test_tensors(
            out_shape,
            test_dtype=dtype,
            test_device=device,
            requires_grad=False,
        )

        gate, up = x_ref.chunk(2, dim=-1)
        y_ref = 4.0 * torch.tanh(gate / 4.0) * torch.sigmoid(gate) * 25.0 * torch.tanh(up / 25.0)
        y_ref.backward(dy_ref)

        forward = te_ops.Sequential(
            te_ops.Quantize(forward=False, backward=True),
            te_ops.SiTUGLU(),
            te_ops.Quantize(forward=True, backward=False),
        )
        with te.autocast(enabled=True, recipe=make_recipe(quantization)):
            y_test = forward(x_test)
        y_test.backward(dy_test)

        tols = quantization_tols(quantization)
        assert_close(y_test, y_ref, **tols)
        assert_close_grads(x_test, x_ref, **tols)

    @pytest.mark.parametrize("dtype", _dtypes)
    @pytest.mark.parametrize("quantization", _quantization_list)
    @pytest.mark.parametrize("quantize_forward", (False, True))
    @pytest.mark.parametrize("quantize_backward", (False, True))
    @pytest.mark.parametrize("glu_linear_offset", (1.0, 0.0))
    def test_clamped_swiglu(
        self,
        *,
        out_shape: Iterable[int] = (32, 32),
        glu_interleave_size: Optional[int] = None,
        dtype: torch.dtype,
        device: torch.device = "cuda",
        quantization: Optional[str],
        quantize_forward: bool,
        quantize_backward: bool,
        glu_linear_offset: float,
        limit: float = 0.75,
        alpha: float = 1.702,
    ):
        """SwiGLU variant used in GPT-OSS"""
        # Tensor dimensions
        in_shape = list(out_shape)
        in_shape[-1] *= 2

        # Skip invalid configurations
        quantized_compute = quantization is not None
        if not quantized_compute and (quantize_forward or quantize_backward):
            pytest.skip("Quantization scheme has not been provided")
        maybe_skip_quantization(quantization, dims=in_shape, device=device, dtype=dtype)

        # Random data
        x_ref, x_test = make_reference_and_test_tensors(
            in_shape,
            test_dtype=dtype,
            test_device=device,
        )
        dy_ref, dy_test = make_reference_and_test_tensors(
            out_shape,
            test_dtype=dtype,
            test_device=device,
            requires_grad=False,
        )

        # Plain PyTorch implementation
        x = x_ref
        if glu_interleave_size is not None:
            x = x.reshape(
                *in_shape[:-1],
                in_shape[-1] // (2 * glu_interleave_size),
                2,
                glu_interleave_size,
            )
            x = x.transpose(-3, -2)
            x = x.reshape(in_shape)
        x_glu, x_linear = x.chunk(2, dim=-1)
        x_glu = torch.where(x_glu > limit, limit, x_glu)
        x_linear = torch.where(x_linear < -limit, -limit, x_linear)
        x_linear = torch.where(x_linear > limit, limit, x_linear)
        out_glu = x_glu * torch.sigmoid(alpha * x_glu)
        y_ref = out_glu * (x_linear + glu_linear_offset)
        y_ref.backward(dy_ref)

        # Implementation with fusible operation
        recipe = make_recipe(quantization)

        forward = te_ops.Sequential(
            te_ops.Quantize(forward=False, backward=quantize_backward),
            te_ops.ClampedSwiGLU(
                limit=limit,
                alpha=alpha,
                glu_linear_offset=glu_linear_offset,
                glu_interleave_size=glu_interleave_size,
            ),
            te_ops.Quantize(forward=quantize_forward, backward=False),
        )
        with te.autocast(enabled=quantized_compute, recipe=recipe):
            y_test = forward(x_test)

        y_test.backward(dy_test)

        # Expected numerical error
        tols = dtype_tols(dtype)
        if quantized_compute and quantization in nvfp4_variant_names:
            tols = dtype_tols(te.DType.kFloat4E2M1)
        elif quantized_compute:
            tols = dtype_tols(te.DType.kFloat8E4M3)

        # Check results
        assert_close(y_test, y_ref, **tols)
        assert_close_grads(x_test, x_ref, **tols)

    def test_interleaved_clamped_swiglu(self):
        """GPT-OSS SwiGLU with block interleaved input format"""
        self.test_clamped_swiglu(
            out_shape=(32, 192),
            dtype=torch.float32,
            quantization=None,
            quantize_forward=False,
            quantize_backward=False,
            glu_interleave_size=32,
            glu_linear_offset=1.0,
        )

    @pytest.mark.parametrize("scale", (1, 0, -2.5, 3.5))
    @pytest.mark.parametrize("shape", ((), (1, 13), (4, 4, 2)))
    @pytest.mark.parametrize("dtype", _dtypes)
    @pytest.mark.parametrize("device", _devices)
    def test_constant_scale(
        self,
        *,
        scale: float,
        shape: Iterable[int],
        dtype: torch.dtype,
        device: torch.device,
    ):

        # Random data
        x_ref, x_test = make_reference_and_test_tensors(
            shape,
            test_dtype=dtype,
            test_device=device,
        )
        dy_ref, dy_test = make_reference_and_test_tensors(
            shape,
            test_dtype=dtype,
            test_device=device,
            requires_grad=False,
        )

        # Plain PyTorch implementation
        y_ref = scale * x_ref
        y_ref.backward(dy_ref)

        # Implementation with fusible operation
        op = te_ops.ConstantScale(scale)
        y_test = op(x_test)
        y_test.backward(dy_test)

        # Check results
        tols = dtype_tols(dtype)
        y_test = y_test.to(dtype=torch.float64, device="cpu")
        dx_test = x_test.grad.to(dtype=torch.float64, device="cpu")
        torch.testing.assert_close(y_test, y_ref, **tols)
        torch.testing.assert_close(dx_test, x_ref.grad, **tols)

    @pytest.mark.parametrize("prob", (0.0625, 0.5, 0.75))
    @pytest.mark.parametrize("is_training", (True, False))
    @pytest.mark.parametrize("quantization", (None, "fp8_current_scaling"))
    @pytest.mark.parametrize("shape", ((101,), (2, 4, 16), (128, 128)))
    @pytest.mark.parametrize("dtype", _dtypes)
    def test_dropout(
        self,
        *,
        prob: float,
        is_training: bool,
        quantization: Optional[str],
        shape: Iterable[int],
        dtype: torch.dtype,
        device: torch.device = "cuda",
    ):

        # Skip invalid configurations
        quantized_input = quantization is not None
        maybe_skip_quantization(quantization, dims=shape, device=device, dtype=dtype)

        # Random data
        # Note: Shift values to make sure inputs are non-zero
        x_ref, x_test = make_reference_and_test_tensors(
            shape,
            quantization=quantization,
            test_dtype=dtype,
            test_device=device,
            test_is_quantized=quantized_input,
        )
        with torch.no_grad():
            x_test += 1
            x_ref.copy_(x_test.to(dtype=x_ref.dtype))
        dy_ref, dy_test = make_reference_and_test_tensors(
            shape,
            test_dtype=dtype,
            test_device=device,
            requires_grad=False,
        )

        # Apply dropout
        op = te_ops.Dropout(prob)
        if is_training:
            op.train()
        else:
            op.eval()
        y_test = op(x_test)
        y_test.backward(dy_test)

        # Check values
        y_test = y_test.to(dtype=torch.float64, device="cpu")
        dx_test = x_test.grad.to(dtype=torch.float64, device="cpu")
        if is_training:
            tols = dtype_tols(dtype)
            mask = ((y_test != 0) / (1 - prob)).to(dtype=dtype)
            torch.testing.assert_close(y_test, x_ref * mask, **tols)
            torch.testing.assert_close(dx_test, dy_ref * mask, **tols)
        else:
            torch.testing.assert_close(y_test, x_ref, rtol=0, atol=0)
            torch.testing.assert_close(dx_test, dy_ref, rtol=0, atol=0)

        # Hypothesis testing for number of zeros
        # Note: A Bernoulli random variable with probability p has
        # mean p and standard deviation sqrt(p*(1-p)). By the central
        # limit theorem, the mean of n iid Bernoulli variables
        # converges to a normal random variable with mean p and
        # standard deviation sqrt(p*(1-p)/n). If the observed mean is
        # below the 0.5th or above the 99.5th percentiles, then the
        # p-value is less than 1% and we assume that the dropout
        # distribution is incorrect.
        if is_training:
            prob_observed = 1 - torch.count_nonzero(y_test).item() / y_test.numel()
            z_score = (prob_observed - prob) / math.sqrt(prob * (1 - prob) / y_test.numel())
            assert (
                abs(z_score) < 2.5758
            ), f"Number of zeros is outside 99% confidence interval ({prob=}, {prob_observed=})"

    @pytest.mark.parametrize("bias", (False, True))
    @pytest.mark.parametrize("dtype", _dtypes)
    @pytest.mark.parametrize("quantization", _quantization_list)
    @pytest.mark.parametrize("quantized_compute", (False, True))
    @pytest.mark.parametrize("quantized_weight", (False, True))
    @pytest.mark.parametrize("input_requires_grad", (False, True))
    @pytest.mark.parametrize("weight_requires_grad", (False, True))
    def test_grouped_linear(
        self,
        *,
        group_size: int = 4,
        bias: bool,
        weight_shape: tuple[int, int] = (128, 128),
        split_alignment: int = 128,
        dtype: torch.dtype,
        device: torch.device = "cuda",
        quantization: Optional[str],
        quantized_compute: bool,
        quantized_weight: bool,
        input_requires_grad: bool,
        weight_requires_grad: bool,
    ) -> None:
        """Grouped GEMM"""

        # Split sizes
        split_sizes = [split_alignment * i for i in range(group_size)]
        random.shuffle(split_sizes)
        split_sizes = torch.tensor(split_sizes, dtype=torch.int, device=device)

        # Make input and weight shapes consistent
        out_features, in_features = weight_shape
        in_shape = (split_sizes.sum().item(), in_features)
        out_shape = (in_shape[0], out_features)

        # Skip invalid configurations
        maybe_skip_quantization(quantization, dims=in_shape, device=device, dtype=dtype)
        maybe_skip_quantization(quantization, dims=out_shape)
        if quantization is None and (quantized_compute or quantized_weight):
            pytest.skip("Quantization scheme is not specified")
        if quantization is not None and not (quantized_compute or quantized_weight):
            pytest.skip("Quantization scheme is not used")
        if quantization is not None and dtype not in (torch.bfloat16, torch.float16):
            pytest.skip("Quantized group GEMM is only supported with BF16/FP16")
        if quantization == "nvfp4_4over6":
            pytest.skip("NVFP4 4over6 grouped quantization is not supported")

        # Random data
        x_ref, x_test = make_reference_and_test_tensors(
            in_shape,
            quantization=quantization,
            test_dtype=dtype,
            test_device=device,
            quantizer_role=QuantizerRole(tensor_type="input"),
            requires_grad=input_requires_grad,
        )
        dy_ref, dy_test = make_reference_and_test_tensors(
            out_shape,
            quantization=quantization,
            test_dtype=dtype,
            test_device=device,
            quantizer_role=QuantizerRole(tensor_type="grad_output"),
            requires_grad=False,
        )
        ws_ref, ws_test = [], []
        bs_ref, bs_test = [], []
        for _ in range(group_size):
            w_ref, w_test = make_reference_and_test_tensors(
                (out_features, in_features),
                quantization=quantization,
                test_dtype=dtype,
                test_device=device,
                quantizer_role=QuantizerRole(tensor_type="weight"),
                requires_grad=weight_requires_grad,
            )
            b_ref, b_test = None, None
            if bias:
                b_ref, b_test = make_reference_and_test_tensors(
                    out_features,
                    test_dtype=dtype,
                    test_device=device,
                    requires_grad=weight_requires_grad,
                )
            ws_ref.append(w_ref)
            ws_test.append(w_test)
            bs_ref.append(b_ref)
            bs_test.append(b_test)

        # Plain PyTorch implementation
        xs_ref = torch.split(x_ref, split_sizes.tolist())
        ys_ref = []
        for x, w, b in zip(xs_ref, ws_ref, bs_ref):
            ys_ref.append(torch.nn.functional.linear(x, w, bias=b))
        y_ref = torch.cat(ys_ref)
        if input_requires_grad or weight_requires_grad:
            y_ref.backward(dy_ref)

        # Construct fusible operation
        recipe = make_recipe(quantization)
        with te.quantized_model_init(enabled=quantized_weight, recipe=recipe):
            op = te_ops.GroupedLinear(
                group_size,
                in_features,
                out_features,
                bias=bias,
                device=device,
                dtype=dtype,
            )
        with torch.no_grad():
            for group_idx in range(group_size):
                getattr(op, f"weight{group_idx}").copy_(ws_test[group_idx])
                if bias:
                    getattr(op, f"bias{group_idx}").copy_(bs_test[group_idx])
            del ws_test, bs_test
            for param in op.parameters():
                param.requires_grad_(requires_grad=weight_requires_grad)

        # Forward and backward pass with op
        with te.autocast(enabled=quantized_compute, recipe=recipe):
            y_test = op(x_test, split_sizes)
        if input_requires_grad or weight_requires_grad:
            y_test.backward(dy_test)

        # Expected numerical error
        tols = dtype_tols(dtype)
        if dtype == torch.float32:
            tols = dtype_tols(torch.float16)  # TF32 GEMM
        if quantized_compute:
            tols = quantization_tols(quantization)

        # Check results
        assert_close(y_test, y_ref, **tols)
        assert_close_grads(x_test, x_ref, **tols)
        for group_idx in range(group_size):
            assert_close_grads(getattr(op, f"weight{group_idx}"), ws_ref[group_idx], **tols)
            if bias:
                assert_close_grads(getattr(op, f"bias{group_idx}"), bs_ref[group_idx], **tols)

    @pytest.mark.parametrize("input_batch_dim", (0, -2))
    @pytest.mark.parametrize("bias", (False, True))
    @pytest.mark.parametrize("dtype", _dtypes)
    @pytest.mark.parametrize("quantization", _quantization_list)
    @pytest.mark.parametrize("quantized_weight", (False, True))
    @pytest.mark.parametrize("input_requires_grad", (False, True))
    @pytest.mark.parametrize("weight_requires_grad", (False, True))
    def test_batched_linear(
        self,
        *,
        batch_size: int = 3,
        input_batch_dim: int,
        bias: bool,
        weight_shape: tuple[int, int] = (128, 128),
        rows_shape: tuple[int, int] = (4, 32),
        dtype: torch.dtype,
        device: torch.device = "cuda",
        quantization: Optional[str],
        quantized_compute: Optional[bool] = None,
        quantized_weight: bool,
        input_requires_grad: bool,
        weight_requires_grad: bool,
    ) -> None:
        """Strided batched GEMM"""

        # Make input and weight shapes consistent
        out_features, in_features = weight_shape
        if input_batch_dim == 0:
            in_shape = (batch_size, *rows_shape, in_features)
        else:
            in_shape = (*rows_shape, batch_size, in_features)
        out_shape = in_shape[:-1] + (out_features,)

        # Skip invalid configurations
        if quantized_compute is None:
            quantized_compute = quantization is not None
        maybe_skip_quantization(quantization, dims=in_shape, device=device, dtype=dtype)
        maybe_skip_quantization(quantization, dims=out_shape)
        if quantization is None and quantized_weight:
            pytest.skip("Quantization scheme is not specified")
        if quantization is not None and dtype not in (torch.bfloat16, torch.float16):
            pytest.skip("Quantized batched GEMM is only supported with BF16/FP16")

        # Random data
        x_ref, x_test = make_reference_and_test_tensors(
            in_shape,
            quantization=quantization,
            test_dtype=dtype,
            test_device=device,
            requires_grad=input_requires_grad,
        )
        w_ref, w_test = make_reference_and_test_tensors(
            (batch_size, out_features, in_features),
            quantization=quantization,
            test_dtype=dtype,
            test_device=device,
            requires_grad=weight_requires_grad,
        )
        b_ref, b_test = None, None
        if bias:
            b_ref, b_test = make_reference_and_test_tensors(
                (batch_size, out_features),
                test_dtype=dtype,
                test_device=device,
                requires_grad=weight_requires_grad,
            )
        dy_ref, dy_test = make_reference_and_test_tensors(
            out_shape,
            quantization=quantization,
            test_dtype=dtype,
            test_device=device,
            requires_grad=False,
        )

        # Plain PyTorch implementation
        if input_batch_dim == 0:
            y_ref = torch.einsum("g...d,grd->g...r", x_ref, w_ref)
            if bias:
                y_ref = y_ref + b_ref.view(batch_size, *([1] * len(rows_shape)), out_features)
        else:
            y_ref = torch.einsum("...gd,grd->...gr", x_ref, w_ref)
            if bias:
                y_ref = y_ref + b_ref
        if input_requires_grad or weight_requires_grad:
            y_ref.backward(dy_ref)

        # Construct fusible operation
        recipe = make_recipe(quantization)
        with te.quantized_model_init(enabled=quantized_weight, recipe=recipe):
            op = te_ops.BatchedLinear(
                batch_size,
                in_features,
                out_features,
                input_batch_dim=input_batch_dim,
                bias=bias,
                device=device,
                dtype=dtype,
            )
        with torch.no_grad():
            op.weight.copy_(w_test)
            if bias:
                op.bias.copy_(b_test)
            del w_test, b_test
            for param in op.parameters():
                param.requires_grad_(requires_grad=weight_requires_grad)

        # Forward and backward pass with op
        with te.autocast(enabled=quantized_compute, recipe=recipe):
            y_test = op(x_test)
        if input_requires_grad or weight_requires_grad:
            y_test.backward(dy_test)

        # Expected numerical error
        tols = dtype_tols(dtype)
        if dtype == torch.float32:
            tols = dtype_tols(torch.float16)  # TF32 GEMM
        if quantized_compute:
            tols = quantization_tols(quantization)

        # Check results
        assert_close(y_test, y_ref, **tols)
        assert_close_grads(x_test, x_ref, **tols)
        assert_close_grads(op.weight, w_ref, **tols)
        if bias:
            assert_close_grads(op.bias, b_ref, **tols)

    @pytest.mark.parametrize("input_batch_dim", (0, -2))
    @pytest.mark.parametrize("dtype", (torch.bfloat16, torch.float16))
    @pytest.mark.parametrize("quantization", ("mxfp8",))
    def test_batched_linear_with_weight_dequantization(
        self,
        *,
        input_batch_dim: int,
        dtype: torch.dtype,
        quantization: str,
    ) -> None:
        """Strided batched GEMM with quantized weight and high-precision compute"""
        self.test_batched_linear(
            input_batch_dim=input_batch_dim,
            bias=True,
            dtype=dtype,
            quantization=quantization,
            quantized_compute=False,
            quantized_weight=True,
            input_requires_grad=True,
            weight_requires_grad=True,
        )

    def test_grouped_linear_caller_buffers(
        self,
        *,
        dtype: torch.dtype = torch.bfloat16,
        device: torch.device = "cuda",
    ) -> None:
        """Caller output/grad_input buffers routed to the last/first op of a Sequential.

        The chain has two GroupedLinears with distinct inner dims, so ``output``
        can only fit the last op's output and ``grad_input`` only the first op's
        dgrad -- a mis-route would fail the buffer's shape check.
        """
        group_size = 3
        in_features, hidden, out_features = 128, 256, 64
        split_sizes = torch.tensor([128, 256, 128], dtype=torch.int32, device=device)
        num_tokens = int(split_sizes.sum())

        torch.manual_seed(1234)
        x = (0.1 * torch.randn(num_tokens, in_features, device=device)).to(dtype)
        dy = (0.1 * torch.randn(num_tokens, out_features, device=device)).to(dtype)

        def build() -> te_ops.Sequential:
            fc1 = te_ops.GroupedLinear(
                group_size, in_features, hidden, bias=False, device=device, dtype=dtype
            )
            fc2 = te_ops.GroupedLinear(
                group_size, hidden, out_features, bias=False, device=device, dtype=dtype
            )
            return te_ops.Sequential(fc1, fc2)

        # Reference: internal allocation.
        model_ref = build()
        x_ref = x.detach().clone().requires_grad_(True)
        y_ref = model_ref(x_ref, split_sizes, split_sizes)
        y_ref.backward(dy)

        # Caller-provided buffers, same weights as the reference.
        model = build()
        with torch.no_grad():
            for op_idx in range(2):
                for i in range(group_size):
                    getattr(model[op_idx], f"weight{i}").copy_(
                        getattr(model_ref[op_idx], f"weight{i}")
                    )
        sentinel = 7.0
        out_buf = torch.full((num_tokens, out_features), sentinel, dtype=dtype, device=device)
        dgrad_buf = torch.full((num_tokens, in_features), sentinel, dtype=dtype, device=device)
        x_test = x.detach().clone().requires_grad_(True)
        y = model(
            x_test,
            split_sizes,
            split_sizes,
            op_kwargs={
                model[0]: {GRAD_INPUT_BUFFER_KEY: dgrad_buf},
                model[1]: {OUTPUT_BUFFER_KEY: out_buf},
            },
        )

        # Forward output aliases the last op's output buffer with no copy.
        assert y.data_ptr() == out_buf.data_ptr()
        torch.testing.assert_close(y, y_ref, rtol=0, atol=0)

        y.backward(dy)

        # grad_input written into the first op's dgrad buffer.
        assert not torch.all(dgrad_buf == sentinel)
        torch.testing.assert_close(dgrad_buf, x_ref.grad, rtol=0, atol=0)
        torch.testing.assert_close(x_test.grad, x_ref.grad, rtol=0, atol=0)

        # A buffer whose shape does not match the output is rejected.
        bad = torch.empty(num_tokens + 1, out_features, dtype=dtype, device=device)
        with pytest.raises(ValueError):
            model_bad = build()
            model_bad(
                x.detach(),
                split_sizes,
                split_sizes,
                op_kwargs={model_bad[1]: {OUTPUT_BUFFER_KEY: bad}},
            )

    @pytest.mark.parametrize("in_shape", ((71, 192), (5, 7, 128)))
    @pytest.mark.parametrize("input_requires_grad", (False, True))
    @pytest.mark.parametrize("scales_requires_grad", (False, True))
    def test_scaled_swiglu(
        self,
        *,
        in_shape: Iterable[int],
        glu_interleave_size: Optional[int] = None,
        dtype: torch.dtype = torch.float32,
        device: torch.device = "cuda",
        input_requires_grad: bool,
        scales_requires_grad: bool,
    ) -> None:
        """SwiGLU with post-scale"""

        # Tensor dims
        out_shape = list(in_shape)
        out_shape[-1] //= 2

        # Random data
        x_ref, x_test = make_reference_and_test_tensors(
            in_shape,
            test_dtype=dtype,
            test_device=device,
            requires_grad=input_requires_grad,
        )
        scales_ref, scales_test = make_reference_and_test_tensors(
            in_shape[:-1],
            test_dtype=dtype,
            test_device=device,
            requires_grad=scales_requires_grad,
        )
        dy_ref, dy_test = make_reference_and_test_tensors(
            out_shape,
            test_dtype=dtype,
            test_device=device,
            requires_grad=False,
        )

        # Plain PyTorch implementation
        x = x_ref
        if glu_interleave_size is not None:
            x = x.reshape(
                -1,
                in_shape[-1] // (2 * glu_interleave_size),
                2,
                glu_interleave_size,
            )
            x = x.transpose(1, 2)
            x = x.reshape(in_shape)
        x1, x2 = x.chunk(2, dim=-1)
        y = torch.nn.functional.silu(x1) * x2
        y_ref = scales_ref.unsqueeze(-1) * y
        if input_requires_grad or scales_requires_grad:
            y_ref.backward(dy_ref)

        # Implementation with fusible operation
        op = te_ops.ScaledSwiGLU(glu_interleave_size=glu_interleave_size)
        y_test = op(x_test, scales_test)
        if input_requires_grad or scales_requires_grad:
            y_test.backward(dy_test)

        # Check results
        tols = dtype_tols(dtype)
        y_test = y_test.to(dtype=torch.float64, device="cpu")
        assert_close(y_test, y_ref, **tols)
        assert_close_grads(x_test, x_ref, **tols)
        assert_close_grads(scales_test, scales_ref, **tols)

    @pytest.mark.parametrize("dtype", _dtypes)
    @pytest.mark.parametrize("glu_interleave_size", (None, 32))
    def test_scaled_situglu(
        self,
        *,
        dtype: torch.dtype,
        glu_interleave_size: Optional[int],
        device: torch.device = "cuda",
    ) -> None:
        """SiTU-GLU with a differentiable row-wise post-scale."""
        in_shape = (17, 192)
        out_shape = (17, 96)
        x_ref, x_test = make_reference_and_test_tensors(
            in_shape,
            test_dtype=dtype,
            test_device=device,
        )
        scales_ref, scales_test = make_reference_and_test_tensors(
            in_shape[:-1],
            test_dtype=dtype,
            test_device=device,
        )
        dy_ref, dy_test = make_reference_and_test_tensors(
            out_shape,
            test_dtype=dtype,
            test_device=device,
            requires_grad=False,
        )

        x = x_ref
        if glu_interleave_size is not None:
            x = x.reshape(-1, 3, 2, glu_interleave_size).transpose(1, 2).reshape(in_shape)
        gate, up = x.chunk(2, dim=-1)
        activation = (
            4.0 * torch.tanh(gate / 4.0) * torch.sigmoid(gate) * 25.0 * torch.tanh(up / 25.0)
        )
        y_ref = scales_ref.unsqueeze(-1) * activation
        y_ref.backward(dy_ref)

        op = te_ops.ScaledSiTUGLU(glu_interleave_size=glu_interleave_size)
        y_test = op(x_test, scales_test)
        y_test.backward(dy_test)

        tols = dtype_tols(dtype)
        assert_close(y_test, y_ref, **tols)
        assert_close_grads(x_test, x_ref, **tols)
        assert_close_grads(scales_test, scales_ref, **tols)

    @pytest.mark.parametrize("in_shape", ((71, 192), (5, 7, 128)))
    @pytest.mark.parametrize("input_requires_grad", (False, True))
    @pytest.mark.parametrize("scales_requires_grad", (False, True))
    def test_scaled_srelu(
        self,
        *,
        in_shape: Iterable[int],
        dtype: torch.dtype = torch.float32,
        device: torch.device = "cuda",
        input_requires_grad: bool,
        scales_requires_grad: bool,
    ) -> None:
        """SReLU with post-scale"""

        # Random data
        x_ref, x_test = make_reference_and_test_tensors(
            in_shape,
            test_dtype=dtype,
            test_device=device,
            requires_grad=input_requires_grad,
        )
        scales_ref, scales_test = make_reference_and_test_tensors(
            in_shape[:-1],
            test_dtype=dtype,
            test_device=device,
            requires_grad=scales_requires_grad,
        )
        dy_ref, dy_test = make_reference_and_test_tensors(
            in_shape,
            test_dtype=dtype,
            test_device=device,
            requires_grad=False,
        )

        # Plain PyTorch implementation
        y = torch.nn.functional.relu(x_ref).square()
        y_ref = scales_ref.unsqueeze(-1) * y
        if input_requires_grad or scales_requires_grad:
            y_ref.backward(dy_ref)

        # Implementation with fusible operation
        op = te_ops.ScaledSReLU()
        y_test = op(x_test, scales_test)
        if input_requires_grad or scales_requires_grad:
            y_test.backward(dy_test)

        # Check results
        tols = dtype_tols(dtype)
        y_test = y_test.to(dtype=torch.float64, device="cpu")
        assert_close(y_test, y_ref, **tols)
        assert_close_grads(x_test, x_ref, **tols)
        assert_close_grads(scales_test, scales_ref, **tols)

    @pytest.mark.parametrize("in_shape", ((71, 192), (5, 7, 128)))
    @pytest.mark.parametrize("input_requires_grad", (False, True))
    @pytest.mark.parametrize("scales_requires_grad", (False, True))
    @pytest.mark.parametrize("tanh_clamp_scale", (0.5, 2.0))
    def test_scaled_tanh_srelu(
        self,
        *,
        in_shape: Iterable[int],
        dtype: torch.dtype = torch.float32,
        device: torch.device = "cuda",
        input_requires_grad: bool,
        scales_requires_grad: bool,
        tanh_clamp_scale: float,
    ) -> None:
        """Tanh soft-clamped SReLU with post-scale"""

        # Random data
        x_ref, x_test = make_reference_and_test_tensors(
            in_shape,
            test_dtype=dtype,
            test_device=device,
            requires_grad=input_requires_grad,
        )
        scales_ref, scales_test = make_reference_and_test_tensors(
            in_shape[:-1],
            test_dtype=dtype,
            test_device=device,
            requires_grad=scales_requires_grad,
        )
        dy_ref, dy_test = make_reference_and_test_tensors(
            in_shape,
            test_dtype=dtype,
            test_device=device,
            requires_grad=False,
        )

        # Plain PyTorch implementation
        y = (
            tanh_clamp_scale * torch.tanh(torch.nn.functional.relu(x_ref) / tanh_clamp_scale)
        ).square()
        y_ref = scales_ref.unsqueeze(-1) * y
        if input_requires_grad or scales_requires_grad:
            y_ref.backward(dy_ref)

        # Implementation with fusible operation
        op = te_ops.ScaledTanhSReLU(tanh_clamp_scale=tanh_clamp_scale)
        y_test = op(x_test, scales_test)
        if input_requires_grad or scales_requires_grad:
            y_test.backward(dy_test)

        # Check results
        tols = dtype_tols(dtype)
        y_test = y_test.to(dtype=torch.float64, device="cpu")
        assert_close(y_test, y_ref, **tols)
        if input_requires_grad:
            assert_close_grads(x_test, x_ref, **tols)
        if scales_requires_grad:
            assert_close_grads(scales_test, scales_ref, **tols)

    @pytest.mark.parametrize("tanh_clamp_scale", (0.0, -1.0, float("inf"), float("nan")))
    def test_scaled_tanh_srelu_rejects_bad_clamp_scale(self, tanh_clamp_scale) -> None:
        """The clamp scale must be finite and positive."""
        with pytest.raises(ValueError, match="tanh_clamp_scale"):
            te_ops.ScaledTanhSReLU(tanh_clamp_scale=tanh_clamp_scale)

    def test_interleaved_scaled_swiglu(self):
        """SwiGLU with post-scale and block interleaved input format"""
        self.test_scaled_swiglu(
            in_shape=(32, 192),
            glu_interleave_size=32,
            input_requires_grad=True,
            scales_requires_grad=True,
        )

    @pytest.mark.parametrize(
        "op_cls",
        (
            te_ops.ScaledSwiGLU,
            te_ops.ScaledSiTUGLU,
            te_ops.ScaledClampedQGeGLU,
        ),
    )
    def test_scaled_glu_rejects_activation_recompute_in_mlp(self, op_cls) -> None:
        """Scaled GLUs reject unsupported activation recomputation."""
        assert op_cls().activation_recompute_in_mlp is False
        with pytest.raises(ValueError, match="does not support activation recomputation"):
            op_cls(activation_recompute_in_mlp=True)

    @pytest.mark.parametrize(
        "op_cls, op_kwargs",
        (
            (te_ops.ScaledSReLU, {}),
            (te_ops.ScaledTanhSReLU, {"tanh_clamp_scale": 2.0}),
        ),
    )
    def test_scaled_srelu_activation_recompute_in_mlp_config(self, op_cls, op_kwargs) -> None:
        """Scaled SReLU ops expose their supported activation recompute knob."""
        assert op_cls(**op_kwargs).activation_recompute_in_mlp is False
        assert op_cls(activation_recompute_in_mlp=True, **op_kwargs).activation_recompute_in_mlp

    @pytest.mark.parametrize("in_shape", ((71, 192), (5, 7, 128)))
    @pytest.mark.parametrize("input_requires_grad", (False, True))
    @pytest.mark.parametrize("scales_requires_grad", (False, True))
    @pytest.mark.parametrize("glu_linear_offset", (1.0, 0.0))
    def test_scaled_clamped_qgeglu(
        self,
        *,
        in_shape: Iterable[int],
        glu_interleave_size: Optional[int] = None,
        dtype: torch.dtype = torch.float32,
        device: torch.device = "cuda",
        input_requires_grad: bool,
        scales_requires_grad: bool,
        glu_linear_offset: float,
        limit: float = 7.0,
        alpha: float = 1.702,
    ) -> None:
        """ScaledClampedQGeGLU (clamped QGeGLU with post-scale)"""

        # Tensor dims
        out_shape = list(in_shape)
        out_shape[-1] //= 2

        # Random data
        x_ref, x_test = make_reference_and_test_tensors(
            in_shape,
            test_dtype=dtype,
            test_device=device,
            requires_grad=input_requires_grad,
        )
        scales_ref, scales_test = make_reference_and_test_tensors(
            in_shape[:-1],
            test_dtype=dtype,
            test_device=device,
            requires_grad=scales_requires_grad,
        )
        dy_ref, dy_test = make_reference_and_test_tensors(
            out_shape,
            test_dtype=dtype,
            test_device=device,
            requires_grad=False,
        )

        # Plain PyTorch reference (matches :class:`ClampedSwiGLU` numerics)
        x = x_ref
        if glu_interleave_size is not None:
            x = x.reshape(
                -1,
                in_shape[-1] // (2 * glu_interleave_size),
                2,
                glu_interleave_size,
            )
            x = x.transpose(1, 2)
            x = x.reshape(in_shape)
        x_glu, x_linear = x.chunk(2, dim=-1)
        x_glu = torch.where(x_glu > limit, limit, x_glu)
        x_linear = torch.where(x_linear < -limit, -limit, x_linear)
        x_linear = torch.where(x_linear > limit, limit, x_linear)
        out_glu = x_glu * torch.sigmoid(alpha * x_glu)
        y = out_glu * (x_linear + glu_linear_offset)
        y_ref = scales_ref.unsqueeze(-1) * y
        if input_requires_grad or scales_requires_grad:
            y_ref.backward(dy_ref)

        op = te_ops.ScaledClampedQGeGLU(
            glu_interleave_size=glu_interleave_size,
            limit=limit,
            alpha=alpha,
            glu_linear_offset=glu_linear_offset,
        )
        y_test = op(x_test, scales_test)
        if input_requires_grad or scales_requires_grad:
            y_test.backward(dy_test)

        tols = dtype_tols(dtype)
        y_test = y_test.to(dtype=torch.float64, device="cpu")
        assert_close(y_test, y_ref, **tols)
        assert_close_grads(x_test, x_ref, **tols)
        assert_close_grads(scales_test, scales_ref, **tols)

    def test_interleaved_scaled_clamped_qgeglu(self):
        """ScaledClampedQGeGLU with block interleaved input format"""
        self.test_scaled_clamped_qgeglu(
            in_shape=(32, 192),
            glu_interleave_size=32,
            input_requires_grad=True,
            scales_requires_grad=True,
            glu_linear_offset=1.0,
        )


class TestFusedOps:
    """Tests for fused operations"""

    @pytest.mark.parametrize("quantization", ("mxfp8", "nvfp4_rht"))
    @pytest.mark.parametrize("primary", (False, True))
    def test_linear_weight_cache_full_iteration(self, quantization, primary):
        """Record one preparation per graph, even on the same stream after a cache hit."""
        maybe_skip_quantization("mxfp8" if quantization == "mxfp8" else "nvfp4")
        recipe = (
            make_recipe(quantization, disable_2d_quantization=False)
            if quantization == "nvfp4_rht"
            else make_recipe(quantization)
        )
        options = dict(device="cuda", dtype=torch.bfloat16)
        with te.quantized_model_init(enabled=primary, recipe=recipe):
            linear = te_ops.BasicLinear(128, 128, **options)
        model = te_ops.Sequential(linear)
        x = torch.randn(128, 128, requires_grad=True, **options)
        dy = torch.randn_like(x)

        def forward(first):
            with te.autocast(recipe=recipe):
                return model(x, is_first_microbatch=first)

        def gradients(y):
            return torch.autograd.grad(y, (x, linear.weight), dy)

        check_weight_cache_graph(
            forward, gradients, [linear.weight], ["swizzle" if primary else "quantize"]
        )
        assert linear.get_quantizer("forward", 1).optimize_for_gemm is not primary

    @pytest.mark.parametrize("quantization", ("mxfp8", "nvfp4"))
    @pytest.mark.parametrize("grouped", (False, True))
    def test_cached_weight_recipe_switch(self, monkeypatch, quantization, grouped):
        """Returning to a cached fusion plan must restore its weight quantization too."""
        # The deprecated override forces split_alignment=256, even on an unfused op.
        monkeypatch.delenv("NVTE_CUTEDSL_FUSED_GROUPED_MLP", raising=False)
        maybe_skip_quantization(quantization)
        options = dict(device="cuda", dtype=torch.bfloat16)
        if grouped:
            op = te_ops.GroupedLinear(2, 128, 128, bias=False, split_alignment=32, **options)
            extra = (torch.tensor([128, 128], device="cuda"),)
        else:
            op = te_ops.BasicLinear(128, 128, **options)
            extra = ()
        model = te_ops.Sequential(op)
        x = torch.randn(256, 128, **options)
        first = None
        # The last two calls also exercise a second fuser sharing the same basic op.
        other = te_ops.Sequential(op)
        ordinary = te_ops.Sequential(op)
        reference = ordinary(x, *extra)
        for seq, two_dimensional in (
            (model, False),
            (model, True),
            (model, False),
            (other, True),
            (model, False),
        ):
            if quantization == "mxfp8":
                recipe = make_recipe(quantization, enable_2d_quantization=two_dimensional)
            else:
                recipe = make_recipe(quantization, disable_2d_quantization=not two_dimensional)
            with te.autocast(recipe=recipe):
                y = seq(x, *extra, is_first_microbatch=first is None)
                cached = op._weight_cache._value
                assert cached is not None
                assert op.get_quantizer("forward", 1).with_2d_quantization == two_dimensional
                seq(x, *extra, is_first_microbatch=False)
                assert op._weight_cache._value is cached
            if first is None:
                first = y
            elif not two_dimensional:
                torch.testing.assert_close(y, first, rtol=0, atol=0)
        torch.testing.assert_close(ordinary(x, *extra), reference, rtol=0, atol=0)
        assert op.get_quantizer("forward", 1) is None

    @pytest.mark.skipif(not nvfp4_available, reason=reason_for_no_nvfp4)
    def test_nvfp4_weight_cache_tracks_amax(self):
        """A cached NVFP4 view must follow independently rebound amax buffers."""
        recipe = make_recipe("nvfp4_rht", disable_2d_quantization=False)
        options = dict(device="cuda", dtype=torch.bfloat16)
        with te.quantized_model_init(recipe=recipe):
            linear = te_ops.BasicLinear(128, 128, **options)
        model = te_ops.Sequential(linear)
        x = torch.randn(128, 128, requires_grad=True, **options)
        dy = torch.randn_like(x)
        with te.autocast(recipe=recipe):
            initial = model(x, is_first_microbatch=True)
            for attr in ("_amax_rowwise", "_amax_columnwise"):
                old = linear._weight_cache._value
                previous = getattr(linear.weight, attr)
                setattr(linear.weight, attr, previous * 0.5)
                y = model(x, is_first_microbatch=False)
                new = linear._weight_cache._value
                assert new is not old
                assert getattr(old, attr) is previous
                assert getattr(new, attr) is getattr(linear.weight, attr)
        with te.autocast(recipe=recipe):
            expected = model(x)
        assert not torch.equal(initial, expected)
        torch.testing.assert_close(y, expected, rtol=0, atol=0)
        torch.testing.assert_close(
            torch.autograd.grad(y, x, dy), torch.autograd.grad(expected, x, dy), rtol=0, atol=0
        )

    @pytest.mark.parametrize("quantization", ("mxfp8", "nvfp4-2d", "nvfp4-1d"))
    @pytest.mark.parametrize("quantized_weight", (False, True))
    @pytest.mark.parametrize("fusion", ("basic", "bias", "bias_add", "scale_add"))
    def test_linear_weight_cache(self, monkeypatch, quantization, quantized_weight, fusion):
        """The same prepared weight serves consecutive forwards and their dgrads."""
        if quantization == "mxfp8":
            maybe_skip_quantization("mxfp8")
            recipe = make_recipe("mxfp8")
        else:
            maybe_skip_quantization("nvfp4")
            recipe = make_recipe("nvfp4_rht", disable_2d_quantization=quantization == "nvfp4-1d")
        options = dict(device="cuda", dtype=torch.bfloat16)
        with te.quantized_model_init(enabled=quantized_weight, recipe=recipe):
            linear = te_ops.BasicLinear(128, 128, **options)
        model = te_ops.Sequential(linear)
        if fusion.startswith("bias"):
            model.append(te_ops.Bias(128, **options))
        if fusion == "scale_add":
            model.append(te_ops.ConstantScale(2.0))
        if fusion.endswith("add"):
            model.append(te_ops.AddExtraInput(in_place=True))
        x = torch.randn(128, 128, requires_grad=True, **options)
        dy = torch.randn_like(x)
        weights = []
        gemm = basic_linear.general_gemm

        def record_weight(a, b, **kwargs):
            if not kwargs.get("grad", False):
                weights.append(a)
            return gemm(a, b, **kwargs)

        monkeypatch.setattr(basic_linear, "general_gemm", record_weight)

        def forward(first):
            extra = (torch.zeros_like(x),) if fusion.endswith("add") else ()
            with te.autocast(recipe=recipe):
                return model(x, *extra, is_first_microbatch=first)

        def gradients(y):
            return torch.autograd.grad(y, (x, linear.weight), dy)

        expected = forward(None)
        expected_grads = gradients(expected)
        expected_op = {
            "basic": te_ops.BasicLinear,
            "bias": ForwardLinearBiasActivation,
            "bias_add": ForwardLinearBiasAdd,
            "scale_add": ForwardLinearScaleAdd,
        }[fusion]
        assert isinstance(model._module_groups[0]._forward_ops[0][0], expected_op)
        preparation = "swizzle" if quantized_weight else "quantize"
        with record_weight_preparations([linear.weight]) as calls:
            first = forward(True)
            assert calls == [preparation]
            second = forward(False)
            assert calls == [preparation]
        assert weights[-1] is weights[-2]
        assert weights[-1]._with_gemm_swizzled_scales
        if quantized_weight:
            assert weights[-1]._rowwise_data is linear.weight._rowwise_data
            assert not linear.weight._with_gemm_swizzled_scales

        # Mutate the compact scales or the full-precision weight in place.
        # Both pending backwards still need the old GEMM scales.
        update_weight_values([linear.weight])
        updated = forward(False)
        assert weights[-1] is not weights[-2]
        with record_weight_preparations([linear.weight]) as calls:
            refreshed = forward(True)
            assert weights[-1] is not weights[-2]
            assert calls == [preparation]
            reused = forward(False)
            assert calls == [preparation]
        updated_expected = forward(None)
        assert not torch.equal(updated_expected, expected)
        updated_grads = gradients(updated_expected)
        for y in (reused, refreshed, updated):
            torch.testing.assert_close(y, updated_expected, rtol=0, atol=0)
            torch.testing.assert_close(gradients(y), updated_grads, rtol=0, atol=0)
        for y in (second, first):
            torch.testing.assert_close(y, expected, rtol=0, atol=0)
            torch.testing.assert_close(gradients(y), expected_grads, rtol=0, atol=0)

        forward(False)
        assert weights[-1] is not weights[-3]
        assert weights[-1]._with_gemm_swizzled_scales

    @pytest.mark.parametrize("weight_shape", ((32, 64), (3, 5)))
    @pytest.mark.parametrize("in_shape", ((-1,), (1, 7, -1), (8, 2, 10, -1)))
    @pytest.mark.parametrize("dtype", _dtypes)
    @pytest.mark.parametrize("quantization", _quantization_list)
    @pytest.mark.parametrize("quantized_weight", (False, True))
    def test_forward_linear_bias_activation(
        self,
        *,
        bias: bool = True,
        weight_shape: tuple[int, int],
        in_shape: Iterable[int],
        dtype: torch.dtype,
        device: torch.device = "cuda",
        quantization: Optional[str],
        quantized_weight: bool,
    ) -> None:
        """Forward GEMM + bias + activation"""

        # Make input and weight shapes consistent
        out_features, in_features = weight_shape
        in_shape = list(in_shape)[:-1] + [in_features]
        out_shape = in_shape[:-1] + [out_features]

        # Skip invalid configurations
        quantized_compute = quantization is not None
        maybe_skip_quantization(quantization, dims=in_shape, device=device, dtype=dtype)
        maybe_skip_quantization(quantization, dims=out_shape)
        if dtype not in (torch.float16, torch.bfloat16):
            pytest.skip(
                "FP8 fused linear-bias-activation is only supported with FP16 or BF16 output"
            )

        # Random data
        x_ref, x_test = make_reference_and_test_tensors(
            in_shape,
            quantization=quantization,
            test_dtype=dtype,
            test_device=device,
        )
        w_ref, w_test = make_reference_and_test_tensors(
            (out_features, in_features),
            quantization=quantization,
            test_dtype=dtype,
            test_device=device,
            quantizer_role=QuantizerRole(tensor_type="weight"),
        )
        b_ref, b_test = None, None
        if bias:
            b_ref, b_test = make_reference_and_test_tensors(
                out_features,
                test_dtype=dtype,
                test_device=device,
            )
        dy_ref, dy_test = make_reference_and_test_tensors(
            out_shape,
            quantization=quantization,
            test_dtype=dtype,
            test_device=device,
            requires_grad=False,
        )

        # Plain PyTorch implementation
        y_ref = torch.nn.functional.linear(x_ref, w_ref, bias=b_ref)
        y_ref.backward(dy_ref)

        # Implementation with fusible operations
        recipe = make_recipe(quantization)
        with te.quantized_model_init(enabled=quantized_compute, recipe=recipe):
            model = te_ops.Sequential(
                te_ops.Linear(
                    in_features,
                    out_features,
                    bias=bias,
                    device=device,
                    dtype=dtype,
                ),
            )
        with torch.no_grad():
            model[0].weight.copy_(w_test)
            if bias:
                model[0].bias.copy_(b_test)
            del w_test
            del b_test
        with te.autocast(enabled=quantized_compute, recipe=recipe):
            y_test = model(x_test)
        y_test.backward(dy_test)

        # Check that forward operations have been fused
        forward_ops = model._module_groups[0]._forward_ops
        assert len(forward_ops) == 1
        assert isinstance(forward_ops[0][0], ForwardLinearBiasActivation)

        # Expected numerical error
        tols = dtype_tols(dtype)
        if dtype == torch.float32:
            tols = dtype_tols(torch.float16)  # TF32 GEMM
        if quantized_compute:
            tols = quantization_tols(quantization)

        # Check results
        y_test = y_test.to(dtype=torch.float64, device="cpu")
        dx_test = x_test.grad.to(dtype=torch.float64, device="cpu")
        dw_test = model[0].weight.grad.to(dtype=torch.float64, device="cpu")
        torch.testing.assert_close(y_test, y_ref, **tols)
        torch.testing.assert_close(dx_test, x_ref.grad, **tols)
        torch.testing.assert_close(dw_test, w_ref.grad, **tols)
        if bias:
            db_test = model[0].bias.grad.to(dtype=torch.float64, device="cpu")
            torch.testing.assert_close(db_test, b_ref.grad, **tols)

    @pytest.mark.parametrize("bias", (False, True))
    @pytest.mark.parametrize("dtype", _dtypes)
    @pytest.mark.parametrize("quantization", _quantization_list)
    def test_forward_linear_bias_add(
        self,
        *,
        bias: bool,
        weight_shape: tuple[int, int] = (32, 32),
        in_shape: Iterable[int] = (32, -1),
        dtype: torch.dtype,
        device: torch.device = "cuda",
        quantization: Optional[str],
        quantized_weight: bool = False,
    ) -> None:
        """Forward GEMM + bias + add"""

        # Make input and weight shapes consistent
        out_features, in_features = weight_shape
        in_shape = list(in_shape)[:-1] + [in_features]
        out_shape = in_shape[:-1] + [out_features]

        # Skip invalid configurations
        quantized_compute = quantization is not None
        maybe_skip_quantization(quantization, dims=in_shape, device=device, dtype=dtype)
        maybe_skip_quantization(quantization, dims=out_shape)
        if quantized_compute and dtype not in (torch.float16, torch.bfloat16):
            pytest.skip("FP8 GEMM is only supported with FP8, FP16, or BF16 output")

        # Random data
        x1_ref, x1_test = make_reference_and_test_tensors(
            in_shape,
            quantization=quantization,
            test_dtype=dtype,
            test_device=device,
        )
        w_ref, w_test = make_reference_and_test_tensors(
            (out_features, in_features),
            quantization=quantization,
            test_dtype=dtype,
            test_device=device,
            quantizer_role=QuantizerRole(tensor_type="weight"),
        )
        b_ref, b_test = None, None
        if bias:
            b_ref, b_test = make_reference_and_test_tensors(
                out_features,
                test_dtype=dtype,
                test_device=device,
            )
        x2_ref, x2_test = make_reference_and_test_tensors(
            out_shape,
            test_dtype=dtype,
            test_device=device,
        )
        dy_ref, dy_test = make_reference_and_test_tensors(
            out_shape,
            quantization=quantization,
            test_dtype=dtype,
            test_device=device,
            requires_grad=False,
        )

        # Plain PyTorch implementation
        y_ref = torch.nn.functional.linear(x1_ref, w_ref, bias=b_ref) + x2_ref
        y_ref.backward(dy_ref)

        # Implementation with fusible operations
        recipe = make_recipe(quantization)
        with te.quantized_model_init(enabled=quantized_weight, recipe=recipe):
            model = te_ops.Sequential(
                te_ops.Linear(
                    in_features,
                    out_features,
                    bias=bias,
                    device=device,
                    dtype=dtype,
                ),
                te_ops.AddExtraInput(in_place=True),
            )
        with torch.no_grad():
            model[0].weight.copy_(w_test)
            if bias:
                model[0].bias.copy_(b_test)
            del w_test
            del b_test
        with te.autocast(enabled=quantized_compute, recipe=recipe):
            y_test = model(x1_test, x2_test)
        y_test.backward(dy_test)

        # Check that forward operations have been fused
        forward_ops = model._module_groups[0]._forward_ops
        assert len(forward_ops) == 1
        assert isinstance(forward_ops[0][0], ForwardLinearBiasAdd)

        # Expected numerical error
        tols = dtype_tols(dtype)
        if dtype == torch.float32:
            tols = dtype_tols(torch.float16)  # TF32 GEMM
        if quantized_compute:
            tols = quantization_tols(quantization)

        # Check results
        y_test = y_test.to(dtype=torch.float64, device="cpu")
        dx1_test = x1_test.grad.to(dtype=torch.float64, device="cpu")
        dx2_test = x2_test.grad.to(dtype=torch.float64, device="cpu")
        dw_test = model[0].weight.grad.to(dtype=torch.float64, device="cpu")
        torch.testing.assert_close(y_test, y_ref, **tols)
        torch.testing.assert_close(dx1_test, x1_ref.grad, **tols)
        torch.testing.assert_close(dx2_test, x2_ref.grad, **tols)
        torch.testing.assert_close(dw_test, w_ref.grad, **tols)
        if bias:
            db_test = model[0].bias.grad.to(dtype=torch.float64, device="cpu")
            torch.testing.assert_close(db_test, b_ref.grad, **tols)

    @pytest.mark.parametrize("scale", (1, 0, -2.5, 3.5))
    @pytest.mark.parametrize("dtype", _dtypes)
    @pytest.mark.parametrize("quantization", _quantization_list)
    def test_forward_linear_scale_add(
        self,
        *,
        scale: float,
        weight_shape: tuple[int, int] = (32, 32),
        in_shape: Iterable[int] = (32, -1),
        dtype: torch.dtype,
        device: torch.device = "cuda",
        quantization: Optional[str],
        quantized_weight: bool = False,
    ) -> None:
        """Forward GEMM + scale + add"""

        # Make input and weight shapes consistent
        out_features, in_features = weight_shape
        in_shape = list(in_shape)[:-1] + [in_features]
        out_shape = in_shape[:-1] + [out_features]

        # Skip invalid configurations
        quantized_compute = quantization is not None
        maybe_skip_quantization(quantization, dims=in_shape, device=device, dtype=dtype)
        maybe_skip_quantization(quantization, dims=out_shape)
        if quantized_compute and dtype not in (torch.float16, torch.bfloat16):
            pytest.skip("FP8 GEMM is only supported with FP8, FP16, or BF16 output")

        # Random data
        x1_ref, x1_test = make_reference_and_test_tensors(
            in_shape,
            quantization=quantization,
            test_dtype=dtype,
            test_device=device,
        )
        w_ref, w_test = make_reference_and_test_tensors(
            (out_features, in_features),
            quantization=quantization,
            test_dtype=dtype,
            test_device=device,
            quantizer_role=QuantizerRole(tensor_type="weight"),
        )
        x2_ref, x2_test = make_reference_and_test_tensors(
            out_shape,
            test_dtype=dtype,
            test_device=device,
        )
        dy_ref, dy_test = make_reference_and_test_tensors(
            out_shape,
            quantization=quantization,
            test_dtype=dtype,
            test_device=device,
            requires_grad=False,
        )

        # Plain PyTorch implementation
        y_ref = torch.nn.functional.linear(x1_ref, w_ref) * scale + x2_ref
        y_ref.backward(dy_ref)

        # Implementation with fusible operations
        recipe = make_recipe(quantization)
        with te.quantized_model_init(enabled=quantized_weight, recipe=recipe):
            model = te_ops.Sequential(
                te_ops.Linear(
                    in_features,
                    out_features,
                    bias=False,
                    device=device,
                    dtype=dtype,
                ),
                te_ops.ConstantScale(scale),
                te_ops.AddExtraInput(in_place=True),
                te_ops.Quantize(),
            )
        with torch.no_grad():
            model[0].weight.copy_(w_test)
            del w_test
        with te.autocast(enabled=quantized_compute, recipe=recipe):
            y_test = model(x1_test, x2_test)
        y_test.backward(dy_test)

        # Check that forward operations have been fused
        forward_ops = model._module_groups[0]._forward_ops
        assert len(forward_ops) == 2
        assert isinstance(forward_ops[0][0], ForwardLinearScaleAdd)
        assert isinstance(forward_ops[1][0], te_ops.Quantize)

        # Expected numerical error
        tols = dtype_tols(dtype)
        if dtype == torch.float32:
            tols = dtype_tols(torch.float16)  # TF32 GEMM
        if quantized_compute:
            tols = quantization_tols(quantization)

        # Check results
        y_test = y_test.to(dtype=torch.float64, device="cpu")
        dx1_test = x1_test.grad.to(dtype=torch.float64, device="cpu")
        dx2_test = x2_test.grad.to(dtype=torch.float64, device="cpu")
        dw_test = model[0].weight.grad.to(dtype=torch.float64, device="cpu")
        torch.testing.assert_close(y_test, y_ref, **tols)
        torch.testing.assert_close(dx1_test, x1_ref.grad, **tols)
        torch.testing.assert_close(dx2_test, x2_ref.grad, **tols)
        torch.testing.assert_close(dw_test, w_ref.grad, **tols)

    @pytest.mark.parametrize("activation", ("relu", "gelu"))
    @pytest.mark.parametrize("out_shape", ((32, 32), (32, 1, 32), (8, 2, 2, 32)))
    @pytest.mark.parametrize("dtype", _dtypes)
    @pytest.mark.parametrize("quantization", _quantization_list)
    def test_backward_activation_bias(
        self,
        *,
        activation: str,
        out_shape: Iterable[int],
        dtype: torch.dtype,
        device: torch.device = "cuda",
        quantization: Optional[str],
    ) -> None:
        """Backward dact + dbias + quantize"""

        # Tensor dimensions
        in_shape = list(out_shape)
        hidden_size = in_shape[-1]

        # Skip invalid configurations
        with_quantization = quantization is not None
        maybe_skip_quantization(quantization, device=device, dtype=dtype)
        if quantization == "mxfp8" and (len(in_shape) < 2 or in_shape[-1] % 32 != 0):
            pytest.skip("Unsupported tensor size for MXFP8")

        # Random data
        x_ref, x_test = make_reference_and_test_tensors(
            in_shape,
            test_dtype=dtype,
            test_device=device,
        )
        b_ref, b_test = make_reference_and_test_tensors(
            hidden_size,
            test_dtype=dtype,
            test_device=device,
        )
        dy_ref, dy_test = make_reference_and_test_tensors(
            in_shape,
            test_dtype=dtype,
            test_device=device,
            requires_grad=False,
        )

        # Plain PyTorch implementation
        y_ref = x_ref + b_ref.reshape([1] * (len(in_shape) - 1) + [hidden_size])
        if activation == "gelu":
            y_ref = torch.nn.functional.gelu(y_ref, approximate="tanh")
        elif activation == "relu":
            y_ref = torch.nn.functional.relu(y_ref)
        else:
            raise ValueError(f"Unexpected activation function ({activation})")
        y_ref.backward(dy_ref)

        # Implementation with fusible operations
        recipe = make_recipe(quantization)
        act_type = te_ops.GELU if activation == "gelu" else te_ops.ReLU
        model = te_ops.Sequential(
            te_ops.Quantize(forward=False, backward=True),
            te_ops.Bias(hidden_size, device=device, dtype=dtype),
            act_type(),
        )
        with torch.no_grad():
            model[1].bias.copy_(b_test)
            del b_test
        with te.autocast(enabled=with_quantization, recipe=recipe):
            y_test = model(x_test)
        y_test.backward(dy_test)

        # Check that backward operations have been fused
        backward_ops = model._module_groups[0]._backward_ops
        if with_quantization:
            assert len(backward_ops) == 2
            assert isinstance(backward_ops[0][0], te_ops.Quantize)
            assert isinstance(backward_ops[1][0], BackwardActivationBias)
        else:
            assert len(backward_ops) == 3
            assert isinstance(backward_ops[0][0], te_ops.Quantize)
            assert isinstance(backward_ops[1][0], te_ops.Bias)
            assert isinstance(backward_ops[2][0], act_type)

        # Expected numerical error
        tols = dtype_tols(dtype)
        if with_quantization:
            tols = quantization_tols(quantization)

        # Check results
        y_test = y_test.to(dtype=torch.float64, device="cpu")
        dx_test = x_test.grad.to(dtype=torch.float64, device="cpu")
        db_test = model[1].bias.grad.to(dtype=torch.float64, device="cpu")
        torch.testing.assert_close(y_test, y_ref, **tols)
        torch.testing.assert_close(dx_test, x_ref.grad, **tols)
        torch.testing.assert_close(db_test, b_ref.grad, **tols)

    @pytest.mark.parametrize("weight_shape", ((19,), (64,), (4, 16)))
    @pytest.mark.parametrize("in_shape", ((-1,), (6, 16, -1)))
    @pytest.mark.parametrize("dtype", _dtypes)
    @pytest.mark.parametrize("zero_centered_gamma", (False, True))
    @pytest.mark.parametrize("with_extra_grad", (True, False))
    def test_backward_add_rmsnorm(
        self,
        *,
        weight_shape: Iterable[int],
        in_shape: Iterable[int],
        dtype: torch.dtype,
        device: torch.device = "cuda",
        eps: float = 0.3,
        zero_centered_gamma: bool,
        with_extra_grad: bool,
    ) -> None:
        """Fused backward RMNorm + add"""

        # Make input and weight shapes consistent
        in_shape = list(in_shape)[:-1] + list(weight_shape)

        # Random data
        x_ref, x_test = make_reference_and_test_tensors(
            in_shape,
            test_dtype=dtype,
            test_device=device,
        )
        w_ref, w_test = make_reference_and_test_tensors(
            weight_shape,
            test_dtype=dtype,
            test_device=device,
        )
        dy1_ref, dy1_test = make_reference_and_test_tensors(
            in_shape,
            test_dtype=dtype,
            test_device=device,
            requires_grad=False,
        )
        dy2_ref, dy2_test = make_reference_and_test_tensors(
            in_shape,
            test_dtype=dtype,
            test_device=device,
            requires_grad=False,
        )

        # Plain PyTorch implementation
        inner_dims = tuple(range(len(in_shape) - len(weight_shape), len(in_shape)))
        var_ref = x_ref.square().sum(dim=inner_dims, keepdim=True) / math.prod(weight_shape)
        if zero_centered_gamma:
            y1_ref = x_ref / torch.sqrt(eps + var_ref) * (1 + w_ref)
        else:
            y1_ref = x_ref / torch.sqrt(eps + var_ref) * w_ref
        y2_ref = x_ref
        if with_extra_grad:
            (y1_ref * dy1_ref + y2_ref * dy2_ref).sum().backward()
        else:
            (y1_ref * dy1_ref).sum().backward()

        # Implementation with fusible operations
        model = te_ops.Sequential(
            te_ops.MakeExtraOutput(),
            te_ops.RMSNorm(
                weight_shape,
                eps=eps,
                device=device,
                dtype=dtype,
                zero_centered_gamma=zero_centered_gamma,
            ),
        )
        with torch.no_grad():
            model[1].weight.copy_(w_test)
            del w_test
        y1_test, y2_test = model(x_test)
        if with_extra_grad:
            (y1_test * dy1_test + y2_test * dy2_test).sum().backward()
        else:
            (y1_test * dy1_test).sum().backward()

        # Check that backward operations have been fused
        backward_ops = model._module_groups[0]._backward_ops
        assert len(backward_ops) == 1
        assert isinstance(backward_ops[0][0], BackwardAddRMSNorm)

        # Expected numerical error
        tols = dtype_tols(dtype)

        # Check results
        y1_test = y1_test.to(dtype=torch.float64, device="cpu")
        y2_test = y2_test.to(dtype=torch.float64, device="cpu")
        dx_test = x_test.grad.to(dtype=torch.float64, device="cpu")
        dw_test = model[1].weight.grad.to(dtype=torch.float64, device="cpu")
        torch.testing.assert_close(y1_test, y1_ref, **tols)
        torch.testing.assert_close(y2_test, y2_ref, **tols)
        torch.testing.assert_close(dx_test, x_ref.grad, **tols)
        torch.testing.assert_close(dw_test, w_ref.grad, **tols)

    @pytest.mark.parametrize("dtype", _dtypes)
    @pytest.mark.parametrize("quantization", _quantization_list)
    @pytest.mark.parametrize("with_extra_grad", (True, False))
    def test_backward_linear_add(
        self,
        *,
        weight_shape: tuple[int, int] = (32, 32),
        in_shape: Iterable[int] = (32, -1),
        dtype: torch.dtype,
        device: torch.device = "cuda",
        quantization: Optional[str],
        quantized_weight: bool = False,
        with_extra_grad: bool,
    ) -> None:
        """Backward dgrad GEMM + add"""

        # Make input and weight shapes consistent
        out_features, in_features = weight_shape
        in_shape = list(in_shape)[:-1] + [in_features]
        out_shape = in_shape[:-1] + [out_features]

        # Skip invalid configurations
        quantized_compute = quantization is not None
        maybe_skip_quantization(quantization, dims=in_shape, device=device, dtype=dtype)
        maybe_skip_quantization(quantization, dims=out_shape)
        if quantized_compute and dtype not in (torch.float16, torch.bfloat16):
            pytest.skip("FP8 GEMM is only supported with FP8, FP16, or BF16 output")

        # Random data
        x_ref, x_test = make_reference_and_test_tensors(
            in_shape,
            quantization=quantization,
            test_dtype=dtype,
            test_device=device,
        )
        w_ref, w_test = make_reference_and_test_tensors(
            (out_features, in_features),
            quantization=quantization,
            test_dtype=dtype,
            test_device=device,
            quantizer_role=QuantizerRole(tensor_type="weight"),
        )
        dy1_ref, dy1_test = make_reference_and_test_tensors(
            out_shape,
            quantization=quantization,
            test_dtype=dtype,
            test_device=device,
            requires_grad=False,
        )
        dy2_ref, dy2_test = make_reference_and_test_tensors(
            out_shape,
            quantization=quantization,
            test_dtype=dtype,
            test_device=device,
            requires_grad=False,
        )

        # Plain PyTorch implementation
        y1_ref = torch.nn.functional.linear(x_ref, w_ref)
        y2_ref = x_ref
        if with_extra_grad:
            (y1_ref * dy1_ref + y2_ref * dy2_ref).sum().backward()
        else:
            (y1_ref * dy1_ref).sum().backward()

        # Implementation with fusible operations
        recipe = make_recipe(quantization)
        with te.quantized_model_init(enabled=quantized_weight):
            model = te_ops.Sequential(
                te_ops.MakeExtraOutput(in_place=True),
                te_ops.Linear(
                    in_features,
                    out_features,
                    bias=False,
                    device=device,
                    dtype=dtype,
                ),
            )
        with torch.no_grad():
            model[1].weight.copy_(w_test)
            del w_test
        with te.autocast(enabled=quantized_compute, recipe=recipe):
            y1_test, y2_test = model(x_test)
        if with_extra_grad:
            (y1_test * dy1_test + y2_test * dy2_test).sum().backward()
        else:
            (y1_test * dy1_test).sum().backward()

        # Check that backward operations have been fused
        backward_ops = model._module_groups[0]._backward_ops
        assert len(backward_ops) == 1
        assert isinstance(backward_ops[0][0], BackwardLinearAdd)

        # Expected numerical error
        tols = dtype_tols(dtype)
        if dtype == torch.float32:
            tols = dtype_tols(torch.float16)  # TF32 GEMM
        if quantized_compute:
            tols = quantization_tols(quantization)

        # Check results
        y1_test = y1_test.to(dtype=torch.float64, device="cpu")
        y2_test = y2_test.to(dtype=torch.float64, device="cpu")
        dx_test = x_test.grad.to(dtype=torch.float64, device="cpu")
        dw_test = model[1].weight.grad.to(dtype=torch.float64, device="cpu")
        torch.testing.assert_close(y1_test, y1_ref, **tols)
        torch.testing.assert_close(y2_test, y2_ref, **tols)
        torch.testing.assert_close(dx_test, x_ref.grad, **tols)
        torch.testing.assert_close(dw_test, w_ref.grad, **tols)

    @pytest.mark.parametrize("scale", (1, 0, -2.5, 3.5))
    @pytest.mark.parametrize("dtype", _dtypes)
    @pytest.mark.parametrize("quantization", _quantization_list)
    def test_backward_linear_scale(
        self,
        *,
        scale: float,
        weight_shape: tuple[int, int] = (32, 32),
        in_shape: Iterable[int] = (32, -1),
        dtype: torch.dtype,
        device: torch.device = "cuda",
        quantization: Optional[str],
        quantized_weight: bool = False,
    ) -> None:
        """Backward dgrad GEMM + scale"""

        # Make input and weight shapes consistent
        out_features, in_features = weight_shape
        in_shape = list(in_shape)[:-1] + [in_features]
        out_shape = in_shape[:-1] + [out_features]

        # Skip invalid configurations
        quantized_compute = quantization is not None
        maybe_skip_quantization(quantization, dims=in_shape, device=device, dtype=dtype)
        maybe_skip_quantization(quantization, dims=out_shape)
        if quantized_compute and dtype not in (torch.float16, torch.bfloat16):
            pytest.skip("FP8 GEMM is only supported with FP8, FP16, or BF16 output")

        # Random data
        x_ref, x_test = make_reference_and_test_tensors(
            in_shape,
            quantization=quantization,
            test_dtype=dtype,
            test_device=device,
        )
        w_ref, w_test = make_reference_and_test_tensors(
            (out_features, in_features),
            quantization=quantization,
            test_dtype=dtype,
            test_device=device,
            quantizer_role=QuantizerRole(tensor_type="weight"),
        )
        dy_ref, dy_test = make_reference_and_test_tensors(
            out_shape,
            quantization=quantization,
            test_dtype=dtype,
            test_device=device,
            requires_grad=False,
        )

        # Plain PyTorch implementation
        y_ref = torch.nn.functional.linear(x_ref, w_ref) * scale
        y_ref.backward(dy_ref)

        # Implementation with fusible operations
        recipe = make_recipe(quantization)
        with te.quantized_model_init(enabled=quantized_weight):
            model = te_ops.Sequential(
                te_ops.Linear(
                    in_features,
                    out_features,
                    bias=False,
                    device=device,
                    dtype=dtype,
                ),
                te_ops.ConstantScale(scale),
            )
        with torch.no_grad():
            model[0].weight.copy_(w_test)
            del w_test
        with te.autocast(enabled=quantized_compute, recipe=recipe):
            y_test = model(x_test)
        (y_test * dy_test).sum().backward()

        # Check that backward operations have been fused
        backward_ops = model._module_groups[0]._backward_ops
        assert len(backward_ops) == 1
        assert isinstance(backward_ops[0][0], BackwardLinearScale)

        # Expected numerical error
        tols = dtype_tols(dtype)
        if dtype == torch.float32:
            tols = dtype_tols(torch.float16)  # TF32 GEMM
        if quantized_compute:
            tols = quantization_tols(quantization)

        # Check results
        y_test = y_test.to(dtype=torch.float64, device="cpu")
        dx_test = x_test.grad.to(dtype=torch.float64, device="cpu")
        dw_test = model[0].weight.grad.to(dtype=torch.float64, device="cpu")
        torch.testing.assert_close(y_test, y_ref, **tols)
        torch.testing.assert_close(dx_test, x_ref.grad, **tols)
        torch.testing.assert_close(dw_test, w_ref.grad, **tols)


class TestCheckpointing:
    """Tests for checkpointing"""

    @pytest.mark.parametrize("quantization", _quantization_list)
    @pytest.mark.parametrize("quantized_weight", (False, True))
    @pytest.mark.parametrize("bias", (False, True))
    def test_linear(
        self,
        *,
        pre_checkpoint_steps: int = 2,
        post_checkpoint_steps: int = 2,
        weight_shape: tuple[int, int] = (32, 32),
        in_shape: Iterable[int] = (32, -1),
        dtype: torch.dtype = torch.float32,
        device: torch.device = "cuda",
        quantization: Optional[str],
        quantized_weight: bool,
        bias: bool,
    ) -> None:
        """Check checkpointing with linear op"""

        # Make input and weight shapes consistent
        out_features, in_features = weight_shape
        in_shape = list(in_shape)[:-1] + [in_features]
        out_shape = in_shape[:-1] + [out_features]

        # Skip invalid configurations
        quantized_compute = quantization is not None
        maybe_skip_quantization(quantization, dims=in_shape, device=device, dtype=dtype)
        maybe_skip_quantization(quantization, dims=out_shape)

        # Construct model
        recipe = make_recipe(quantization)
        with te.quantized_model_init(enabled=quantized_weight, recipe=recipe):
            model_save = te_ops.Sequential(
                te_ops.Linear(in_features, out_features, bias=bias, device=device, dtype=dtype)
            )
        optim_save = torch.optim.SGD(model_save.parameters(), lr=0.25)

        # Warmup training steps
        for _ in range(pre_checkpoint_steps):
            x = torch.randn(in_shape, dtype=dtype, device=device, requires_grad=True)
            dy = torch.randn(out_shape, dtype=dtype, device=device)
            optim_save.zero_grad()
            with te.autocast(enabled=quantized_compute, recipe=recipe):
                y = model_save(x)
            y.backward(dy)
            optim_save.step()

        # Save checkpoint
        byte_stream = io.BytesIO()
        torch.save(
            {"model": model_save.state_dict(), "optim": optim_save.state_dict()},
            byte_stream,
        )
        checkpoint_bytes = byte_stream.getvalue()
        del byte_stream

        # Synthetic data for evaluation
        xs_save = [
            torch.randn(in_shape, dtype=dtype, device=device, requires_grad=True)
            for _ in range(post_checkpoint_steps)
        ]
        with torch.no_grad():
            xs_load = [x.clone().requires_grad_() for x in xs_save]
        dys = [
            torch.randn(out_shape, dtype=dtype, device=device) for _ in range(post_checkpoint_steps)
        ]

        # Training steps with original model
        ys_save = []
        for i in range(post_checkpoint_steps):
            optim_save.zero_grad()
            with te.autocast(enabled=quantized_compute, recipe=recipe):
                y = model_save(xs_save[i])
            y.backward(dys[i])
            optim_save.step()
            ys_save.append(y)

        # Load checkpoint
        with te.quantized_model_init(enabled=quantized_weight, recipe=recipe):
            model_load = te_ops.Sequential(
                te_ops.Linear(in_features, out_features, bias=bias, device=device, dtype=dtype)
            )
        optim_load = torch.optim.SGD(model_load.parameters(), lr=0.25)
        state_dict = torch.load(io.BytesIO(checkpoint_bytes), weights_only=False)
        old_unsafe_extra_state = os.environ.get(UNSAFE_PICKLE_EXTRA_STATE_ENV)
        if quantization in ("fp8", "fp8_delayed_scaling"):
            os.environ[UNSAFE_PICKLE_EXTRA_STATE_ENV] = "1"
        try:
            model_load.load_state_dict(state_dict["model"])
        finally:
            if old_unsafe_extra_state is None:
                os.environ.pop(UNSAFE_PICKLE_EXTRA_STATE_ENV, None)
            else:
                os.environ[UNSAFE_PICKLE_EXTRA_STATE_ENV] = old_unsafe_extra_state
        optim_load.load_state_dict(state_dict["optim"])

        # Training steps with loaded model
        ys_load = []
        for i in range(post_checkpoint_steps):
            optim_load.zero_grad()
            with te.autocast(enabled=quantized_compute, recipe=recipe):
                y = model_load(xs_load[i])
            y.backward(dys[i])
            optim_load.step()
            ys_load.append(y)

        # Check that original and loaded model match exactly
        tols = {"rtol": 0, "atol": 0}
        for param_load, param_save in zip(model_load.parameters(), model_save.parameters()):
            torch.testing.assert_close(  # Force dequantization by casting to FP64
                param_load.to(dtype=torch.float64, device="cpu"),
                param_save.to(dtype=torch.float64, device="cpu"),
                **tols,
            )
            torch.testing.assert_close(param_load.grad, param_save.grad, **tols)
        for y_load, y_save in zip(ys_load, ys_save):
            torch.testing.assert_close(y_load, y_save, **tols)
        for x_load, x_save in zip(xs_load, xs_save):
            torch.testing.assert_close(x_load.grad, x_save.grad, **tols)


class TestSequentialModules:
    """Test for larger Sequentials with modules commonly used together"""

    @pytest.mark.parametrize("requires_grad", (False, True))
    @pytest.mark.parametrize("bias", (False, True))
    @pytest.mark.parametrize("quantized_compute", (False, True))
    @pytest.mark.parametrize("quantized_weight", (False, True))
    @pytest.mark.parametrize("dtype", _dtypes)
    @pytest.mark.parametrize("quantization", _quantization_list)
    def test_layernorm_mlp(
        self,
        *,
        requires_grad: bool,
        bias: bool,
        quantized_compute: bool,
        quantized_weight: bool,
        dtype: torch.dtype,
        quantization: Optional[str],
        device: torch.device = "cuda",
        hidden_size: int = 256,
        sequence_length: int = 64,
        batch_size: int = 4,
        ffn_hidden_size: int = 384,
        layernorm_epsilon: float = 1e-5,
    ) -> None:
        """LayerNorm/RMSNorm + Linear + SwiGLU + Linear"""

        # Make input shape
        in_shape = (sequence_length, batch_size, hidden_size)
        ffn_shape = in_shape[:-1] + (ffn_hidden_size,)

        # Skip invalid configurations
        maybe_skip_quantization(quantization, dims=in_shape, device=device, dtype=dtype)
        maybe_skip_quantization(quantization, dims=ffn_shape, device=device)
        quantization_needed = quantized_compute or quantized_weight
        if quantization is None and quantization_needed:
            pytest.skip("Quantization scheme is not specified")
        if quantization is not None and not quantization_needed:
            pytest.skip("Quantization scheme is not used")

        # Random data
        x_ref, x_test = make_reference_and_test_tensors(
            in_shape,
            quantization=quantization,
            test_dtype=dtype,
            test_device=device,
            requires_grad=requires_grad,
        )
        norm_w_ref, norm_w_test = make_reference_and_test_tensors(
            hidden_size,
            min=-0.5,
            max=0.5,
            test_dtype=dtype,
            test_device=device,
        )
        norm_b_ref, norm_b_test = make_reference_and_test_tensors(
            hidden_size,
            min=-0.5,
            max=0.5,
            test_dtype=dtype,
            test_device=device,
        )
        w1_ref, w1_test = make_reference_and_test_tensors(
            (ffn_hidden_size, hidden_size),
            quantization=quantization,
            min=0,
            max=1 / 64,
            test_dtype=dtype,
            test_device=device,
            quantizer_role=QuantizerRole(tensor_type="weight"),
        )
        w2_ref, w2_test = make_reference_and_test_tensors(
            (hidden_size, ffn_hidden_size // 2),
            min=0,
            max=1 / 64,
            quantization=quantization,
            test_dtype=dtype,
            test_device=device,
            quantizer_role=QuantizerRole(tensor_type="weight"),
        )
        b1_ref, b1_test, b2_ref, b2_test = None, None, None, None
        if bias:
            b1_ref, b1_test = make_reference_and_test_tensors(
                ffn_hidden_size,
                min=-0.5,
                max=0.5,
                test_dtype=dtype,
                test_device=device,
            )
            b2_ref, b2_test = make_reference_and_test_tensors(
                hidden_size,
                min=-0.5,
                max=0.5,
                test_dtype=dtype,
                test_device=device,
            )
        dy_ref, dy_test = make_reference_and_test_tensors(
            in_shape,
            min=-0.5,
            max=0.5,
            quantization=quantization,
            test_dtype=dtype,
            test_device=device,
            quantizer_role=QuantizerRole(tensor_type="grad_output"),
            requires_grad=False,
        )

        # Reference implementation
        x = x_ref
        x = torch.nn.functional.layer_norm(
            x,
            (hidden_size,),
            weight=norm_w_ref,
            bias=norm_b_ref,
            eps=layernorm_epsilon,
        )
        x = torch.nn.functional.linear(x, w1_ref, bias=b1_ref)
        x1, x2 = x.chunk(2, dim=-1)
        x = torch.nn.functional.silu(x1) * x2
        x = torch.nn.functional.linear(x, w2_ref, bias=b2_ref)
        y_ref = x
        y_ref.backward(dy_ref)

        # Construct operations
        recipe = make_recipe(quantization)
        with te.quantized_model_init(enabled=quantized_weight, recipe=recipe):
            norm = te_ops.LayerNorm(
                hidden_size,
                eps=layernorm_epsilon,
                device=device,
                dtype=dtype,
            )
            ffn1 = te_ops.Linear(
                hidden_size,
                ffn_hidden_size,
                bias=bias,
                device=device,
                dtype=dtype,
            )
            act = te_ops.SwiGLU()
            ffn2 = te_ops.Linear(
                ffn_hidden_size // 2,
                hidden_size,
                bias=bias,
                device=device,
                dtype=dtype,
            )

        # Copy weights
        with torch.no_grad():
            norm.weight.copy_(norm_w_test)
            norm.bias.copy_(norm_b_test)
            ffn1.weight.copy_(w1_test)
            ffn2.weight.copy_(w2_test)
            if bias:
                ffn1.bias.copy_(b1_test)
                ffn2.bias.copy_(b2_test)
        del norm_w_test, norm_b_test, w1_test, b1_test, w2_test, b2_test

        # Fuse ops and perform forward and backward pass
        forward = te_ops.Sequential(norm, ffn1, act, ffn2)
        with te.autocast(enabled=quantized_compute, recipe=recipe):
            y_test = forward(x_test)
        y_test.backward(dy_test)

        # Check values
        tols = {"rtol": 0.25, "atol": 0.5}  # Loose tols for sanity checking
        assert_close(y_test, y_ref, **tols)
        assert_close(x_test.grad, x_ref.grad, **tols)
        assert_close_grads(norm.weight, norm_w_ref, **tols)
        assert_close_grads(norm.bias, norm_b_ref, **tols)
        assert_close_grads(ffn2.weight, w2_ref, **tols)
        assert_close_grads(ffn1.weight, w1_ref, **tols)
        if bias:
            assert_close_grads(ffn1.bias, b1_ref, **tols)
            assert_close_grads(ffn2.bias, b2_ref, **tols)

    @pytest.mark.parametrize("bias", (False, True))
    @pytest.mark.parametrize("dtype", _dtypes)
    @pytest.mark.parametrize("quantization", _quantization_list)
    def test_grouped_mlp(
        self,
        *,
        group_size: int = 4,
        bias: bool,
        hidden_size: int = 128,
        dtype: torch.dtype,
        quantization: Optional[str],
        device: torch.device = "cuda",
        split_alignment: int = 256,
        activation: str = "scaled_swiglu",
    ) -> None:
        """GroupedLinear + scaled activation + GroupedLinear"""

        # Split sizes
        split_sizes = [split_alignment * (i) for i in range(group_size)]
        random.shuffle(split_sizes)
        split_sizes = torch.tensor(split_sizes, dtype=torch.int, device=device)

        # Make input shape
        in_shape = (split_sizes.sum().item(), hidden_size)
        out_shape = in_shape
        if activation == "scaled_swiglu":
            fc1_out_features = 2 * hidden_size
        elif activation == "scaled_srelu":
            fc1_out_features = hidden_size
        else:
            raise ValueError(f"Unexpected grouped MLP activation ({activation})")

        # Skip invalid configurations
        with_quantization = quantization is not None
        maybe_skip_quantization(
            quantization,
            dims=in_shape,
            device=device,
            dtype=dtype,
        )
        if with_quantization and dtype not in (torch.bfloat16, torch.float16):
            pytest.skip("Quantized group GEMM is only supported with BF16/FP16")
        if activation == "scaled_srelu" and quantization == "nvfp4_rht" and bias:
            pytest.skip("NVFP4 RHT SReLU grouped MLP coverage is limited to no-bias")

        # Random data
        x_ref, x_test = make_reference_and_test_tensors(
            in_shape,
            min=-0.25,
            max=0.25,
            quantization=quantization,
            test_dtype=dtype,
            test_device=device,
            quantizer_role=QuantizerRole(tensor_type="input"),
        )
        dy_ref, dy_test = make_reference_and_test_tensors(
            out_shape,
            min=-0.25,
            max=0.25,
            quantization=quantization,
            test_dtype=dtype,
            test_device=device,
            quantizer_role=QuantizerRole(tensor_type="grad_output"),
            requires_grad=False,
        )
        probs_ref, probs_test = make_reference_and_test_tensors(
            (in_shape[0],),
            test_dtype=dtype,
            test_device=device,
        )
        fc1_ws_ref, fc1_ws_test = [], []
        fc1_bs_ref, fc1_bs_test = [], []
        fc2_ws_ref, fc2_ws_test = [], []
        fc2_bs_ref, fc2_bs_test = [], []
        for _ in range(group_size):
            fc1_w_ref, fc1_w_test = make_reference_and_test_tensors(
                (fc1_out_features, hidden_size),
                min=-0.25,
                max=0.25,
                quantization=quantization,
                test_dtype=dtype,
                test_device=device,
                quantizer_role=QuantizerRole(tensor_type="weight"),
            )
            fc2_w_ref, fc2_w_test = make_reference_and_test_tensors(
                (hidden_size, hidden_size),
                min=-0.25,
                max=0.25,
                quantization=quantization,
                test_dtype=dtype,
                test_device=device,
                quantizer_role=QuantizerRole(tensor_type="weight"),
            )
            fc1_b_ref, fc1_b_test = None, None
            fc2_b_ref, fc2_b_test = None, None
            if bias:
                fc1_b_ref, fc1_b_test = make_reference_and_test_tensors(
                    (fc1_out_features,),
                    min=-0.5,
                    max=0.5,
                    test_dtype=dtype,
                    test_device=device,
                )
                fc2_b_ref, fc2_b_test = make_reference_and_test_tensors(
                    (hidden_size,),
                    min=-0.5,
                    max=0.5,
                    test_dtype=dtype,
                    test_device=device,
                )
            fc1_ws_ref.append(fc1_w_ref)
            fc1_bs_ref.append(fc1_b_ref)
            fc1_ws_test.append(fc1_w_test)
            fc1_bs_test.append(fc1_b_test)
            fc2_ws_ref.append(fc2_w_ref)
            fc2_bs_ref.append(fc2_b_ref)
            fc2_ws_test.append(fc2_w_test)
            fc2_bs_test.append(fc2_b_test)

        # Reference implementation
        xs = torch.split(x_ref, split_sizes.tolist())
        probs = torch.split(probs_ref, split_sizes.tolist())
        ys = []
        for group_idx in range(group_size):
            x = xs[group_idx]
            fc1_out = torch.nn.functional.linear(
                x, fc1_ws_ref[group_idx], bias=fc1_bs_ref[group_idx]
            )
            if activation == "scaled_swiglu":
                act_in1, act_in2 = fc1_out.chunk(2, dim=-1)
                act_out = torch.nn.functional.silu(act_in1) * act_in2
            elif activation == "scaled_srelu":
                act_out = torch.nn.functional.relu(fc1_out).square()
            else:
                raise ValueError(f"Unexpected grouped MLP activation ({activation})")
            fc2_in = act_out * probs[group_idx].unsqueeze(-1)
            y = torch.nn.functional.linear(fc2_in, fc2_ws_ref[group_idx])
            if bias:
                y = y + fc2_bs_ref[group_idx] * probs[group_idx].unsqueeze(-1)
            ys.append(y)
        y_ref = torch.cat(ys)
        y_ref.backward(dy_ref)

        # Construct operations
        recipe = make_recipe(quantization)
        with te.quantized_model_init(enabled=with_quantization, recipe=recipe):
            fc1 = te_ops.GroupedLinear(
                group_size,
                hidden_size,
                fc1_out_features,
                bias=bias,
                device=device,
                dtype=dtype,
                split_alignment=split_alignment,
            )
            fc2 = te_ops.GroupedLinear(
                group_size,
                hidden_size,
                hidden_size,
                bias=bias,
                device=device,
                dtype=dtype,
                scale_bias=bias,
                split_alignment=split_alignment,
            )
            if activation == "scaled_swiglu":
                activation_op = te_ops.ScaledSwiGLU()
            elif activation == "scaled_srelu":
                activation_op = te_ops.ScaledSReLU()
            else:
                raise ValueError(f"Unexpected grouped MLP activation ({activation})")
            module = te.ops.Sequential(fc1, activation_op, fc2)

        # Copy weights
        with torch.no_grad():
            for group_idx in range(group_size):
                getattr(fc1, f"weight{group_idx}").copy_(fc1_ws_test[group_idx])
                getattr(fc2, f"weight{group_idx}").copy_(fc2_ws_test[group_idx])
                if bias:
                    getattr(fc1, f"bias{group_idx}").copy_(fc1_bs_test[group_idx])
                    getattr(fc2, f"bias{group_idx}").copy_(fc2_bs_test[group_idx])
        del fc1_ws_test, fc1_bs_test, fc2_ws_test, fc2_bs_test

        # Fuse ops and perform forward and backward pass
        with te.autocast(enabled=with_quantization, recipe=recipe):
            fc2_extra = (split_sizes, probs_test) if bias else (split_sizes,)
            y_test = module(x_test, split_sizes, probs_test, *fc2_extra)
        y_test.backward(dy_test)

        # Loose tols for sanity checking
        tols = {"rtol": 0.125, "atol": 0.25}

        # Check values
        assert_close(y_test, y_ref, **tols)
        assert_close_grads(x_test, x_ref, **tols)
        assert_close_grads(probs_test, probs_ref, **tols)
        for group_idx in range(group_size):
            assert_close_grads(getattr(fc2, f"weight{group_idx}"), fc2_ws_ref[group_idx], **tols)
            assert_close_grads(getattr(fc1, f"weight{group_idx}"), fc1_ws_ref[group_idx], **tols)
            if bias:
                assert_close_grads(getattr(fc2, f"bias{group_idx}"), fc2_bs_ref[group_idx], **tols)
                assert_close_grads(getattr(fc1, f"bias{group_idx}"), fc1_bs_ref[group_idx], **tols)

    def test_grouped_mlp_nvfp4_rht_srelu(
        self,
        *,
        device: torch.device = "cuda",
    ) -> None:
        """GroupedLinear + ScaledSReLU + GroupedLinear with NVFP4 RHT amax."""

        self.test_grouped_mlp(
            bias=False,
            dtype=torch.bfloat16,
            quantization="nvfp4_rht",
            device=device,
            activation="scaled_srelu",
        )


class TestCustomOps:
    """Test with ops that are defined externally"""

    def test_custom_basic_op(
        self,
        *,
        shape: Iterable[int] = (7, 5),
        dtype: torch.dtype = torch.float32,
        device: torch.device = "cuda",
    ) -> None:
        """Custom basic op"""

        class LearnableScale(te.ops.BasicOperation):
            """Custom op that applies a learnable scale

            This class is as an example in the op fuser guide at
            docs/examples/op_fuser/op_fuser.rst (see "Implementing a
            basic operation"). Any changes made to this class should
            also be made there.

            """

            def __init__(self) -> None:
                super().__init__()
                self.scale: torch.nn.Parameter
                scale = torch.ones((), dtype=dtype, device=device)
                scale = torch.nn.Parameter(scale)
                self.register_parameter("scale", scale)

            def op_forward(
                self,
                ctx: OperationContext,
                input_: torch.Tensor,
                **unused,
            ) -> torch.Tensor:
                out = self.scale * input_
                ctx.save_for_backward(self.scale, input_)
                return out

            def op_backward(
                self,
                ctx: OperationContext,
                grad_output: torch.Tensor,
            ) -> tuple[torch.Tensor, Iterable[Optional[torch.Tensor]]]:
                scale, input_ = ctx.saved_tensors
                grad_scale = torch.inner(input_.reshape(-1), grad_output.reshape(-1)).reshape(())
                grad_input = scale * grad_output
                return grad_input, (grad_scale,)

        # Random data
        x_ref, x_test = make_reference_and_test_tensors(
            shape,
            test_dtype=dtype,
            test_device=device,
        )
        w_ref, w_test = make_reference_and_test_tensors(
            (),
            test_dtype=dtype,
            test_device=device,
        )
        dy_ref, dy_test = make_reference_and_test_tensors(
            shape,
            test_dtype=dtype,
            test_device=device,
            requires_grad=False,
        )

        # Plain PyTorch implementation
        y_ref = w_ref * x_ref
        y_ref.backward(dy_ref)

        # Implementation with fusible operation
        op = LearnableScale()
        forward = te.ops.Sequential(te.ops.Identity(), op, te.ops.Identity())
        with torch.no_grad():
            op.scale.copy_(w_test)
            del w_test
        y_test = forward(x_test)
        y_test.backward(dy_test)

        # Check results
        tols = dtype_tols(dtype)
        y_test = y_test.to(dtype=torch.float64, device="cpu")
        dx_test = x_test.grad.to(dtype=torch.float64, device="cpu")
        dw_test = op.scale.grad.to(dtype=torch.float64, device="cpu")
        torch.testing.assert_close(y_test, y_ref, **tols)
        torch.testing.assert_close(dx_test, x_ref.grad, **tols)
        torch.testing.assert_close(dw_test, w_ref.grad, **tols)

    def test_custom_forward_fused_op1(
        self,
        *,
        shape: Iterable[int] = (5, 11),
        dtype: torch.dtype = torch.float32,
        device: torch.device = "cuda",
    ):
        """Custom fused op in forward pass"""

        class ForwardAxpy(te.ops.FusedOperation):
            """Custom op that computes BLAS SAXPY in forward pass

            This class is as an example in the op fuser guide at
            docs/examples/op_fuser/op_fuser.rst (see "Implementing a
            fused operation"). Any changes made to this class should
            also be made there.

            """

            _enabled = True

            def __init__(
                self,
                scale: te.ops.ConstantScale,
                add: te.ops.AddExtraInput,
            ) -> None:
                super().__init__((scale, add))

            def fuser_forward(
                self,
                basic_op_ctxs: list[OperationContext],
                input_: torch.Tensor,
                basic_op_extra_inputs: list[tuple[torch.Tensor, ...]],
                **unused,
            ) -> tuple[torch.Tensor, list[tuple[torch.Tensor, ...]]]:
                scale_op, add_op = self.basic_ops
                extra_input = basic_op_extra_inputs[1][0]  # Extra input to add op
                out = scale_op.scale * input_ + extra_input
                scale_ctx, add_ctx = basic_op_ctxs  # No state needed for backward
                return (
                    out,  # Output
                    [(), ()],  # Extra outputs for each basic op
                )

        def fuse_axpy_ops(
            ops: list[te.ops.FusibleOperation],
            **unused,
        ) -> list[te.ops.FusibleOperation]:
            """Apply fusion the first time this function is called"""
            if ForwardAxpy._enabled:
                ForwardAxpy._enabled = False
            else:
                return ops
            out = []
            window, ops = ops[:2], ops[2:]
            while len(window) == 2:
                if isinstance(window[0], te.ops.ConstantScale) and isinstance(
                    window[1], te.ops.AddExtraInput
                ):
                    window = [ForwardAxpy(*window)]
                else:
                    out.append(window[0])
                    window = window[1:]
                window, ops = window + ops[:1], ops[1:]
            out.extend(window + ops)
            return out

        # Random data
        scale = 0.5
        x1_ref, x1_test = make_reference_and_test_tensors(
            shape,
            test_dtype=dtype,
            test_device=device,
        )
        x2_ref, x2_test = make_reference_and_test_tensors(
            shape,
            test_dtype=dtype,
            test_device=device,
        )
        dy_ref, dy_test = make_reference_and_test_tensors(
            shape,
            test_dtype=dtype,
            test_device=device,
            requires_grad=False,
        )

        # Plain PyTorch implementation
        y_ref = scale * x1_ref + x2_ref
        y_ref.backward(dy_ref)

        # Implementation with fusible operation
        te.ops.register_forward_fusion(fuse_axpy_ops)
        model = te.ops.Sequential(
            te.ops.ConstantScale(scale=scale),
            te.ops.AddExtraInput(),
        )
        y_test = model(x1_test, x2_test)
        y_test.backward(dy_test)

        # Check values
        tols = dtype_tols(dtype)
        assert_close(y_test, y_ref, **tols)
        assert_close_grads(x1_test, x1_ref, **tols)
        assert_close_grads(x2_test, x2_ref, **tols)

    def test_custom_forward_fused_op2(
        self,
        *,
        shape: Iterable[int] = (7, 11),
        dtype: torch.dtype = torch.float32,
        device: torch.device = "cuda",
    ):
        """Custom fused op in forward pass"""

        class CustomForwardLinearSiLU(te.ops.FusedOperation):
            """Custom fused op for GEMM + SiLU"""

            _enabled = True

            def __init__(self, *, linear, silu) -> None:
                super().__init__((linear, silu))

            def fuser_forward(
                self,
                basic_op_ctxs: list[OperationContext],
                input_: torch.Tensor,
                **unused,
            ) -> torch.Tensor:
                weight = self.basic_ops[0].weight
                dtype = weight.dtype
                device = weight.device

                # Perform compute on CPU, because why not?
                x = input_.cpu()
                w = weight.cpu()
                y = torch.matmul(x, w.T)
                z = torch.nn.functional.silu(y)
                out = z.to(device=device)

                # Save state for linear backward
                linear_op_ctx = basic_op_ctxs[0]
                linear_op_ctx.save_for_backward(input_, weight)
                linear_op_ctx.with_quantized_compute = False
                linear_op_ctx.input_quantizer = None
                linear_op_ctx.weight_quantizer = None
                linear_op_ctx.grad_output_quantizer = None
                linear_op_ctx.grad_input_quantizer = None
                linear_op_ctx.dtype = dtype
                linear_op_ctx.input_requires_grad = True
                linear_op_ctx.weight_requires_grad = True

                # Save state for SiLU backward
                silu_op_ctx = basic_op_ctxs[1]
                silu_op_ctx.save_for_backward(y.to(device=device))
                silu_op_ctx.dtype = dtype
                silu_op_ctx.prev_op_grad_output_quantizer = None

                return out, [(), ()]

            @staticmethod
            def fuse_ops(
                ops: list[FusibleOperation],
                **unused,
            ) -> list[FusibleOperation]:
                """Apply fusion the first time this function is called"""
                if CustomForwardLinearSiLU._enabled:
                    CustomForwardLinearSiLU._enabled = False
                    op = CustomForwardLinearSiLU(linear=ops[0], silu=ops[1])
                    return [op] + ops[2:]
                return ops

        # Random data
        x_ref, x_test = make_reference_and_test_tensors(
            shape,
            test_dtype=dtype,
            test_device=device,
        )
        w_ref, w_test = make_reference_and_test_tensors(
            (shape[-1], shape[-1]),
            test_dtype=dtype,
            test_device=device,
        )
        dy_ref, dy_test = make_reference_and_test_tensors(
            shape,
            test_dtype=dtype,
            test_device=device,
            requires_grad=False,
        )

        # Plain PyTorch implementation
        y_ref = torch.nn.functional.linear(x_ref, w_ref)
        y_ref = torch.nn.functional.silu(y_ref)
        y_ref.backward(dy_ref)

        # Implementation with fusible operation
        te.ops.register_forward_fusion(CustomForwardLinearSiLU.fuse_ops)
        model = te.ops.Sequential(
            te.ops.Linear(shape[-1], shape[-1], bias=False),
            te.ops.SiLU(),
        )
        with torch.no_grad():
            model[0].weight.copy_(w_test)
            del w_test
        y_test = model(x_test)
        y_test.backward(dy_test)

        # Check that forward operations have been fused
        forward_ops = model._module_groups[0]._forward_ops
        assert len(forward_ops) == 1
        assert isinstance(forward_ops[0][0], CustomForwardLinearSiLU)

        # Expected numerical error
        tols = dtype_tols(dtype)
        if dtype == torch.float32:
            tols = dtype_tols(torch.float16)  # TF32 GEMM

        # Check results
        y_test = y_test.to(dtype=torch.float64, device="cpu")
        dx_test = x_test.grad.to(dtype=torch.float64, device="cpu")
        dw_test = model[0].weight.grad.to(dtype=torch.float64, device="cpu")
        torch.testing.assert_close(y_test, y_ref, **tols)
        torch.testing.assert_close(dx_test, x_ref.grad, **tols)
        torch.testing.assert_close(dw_test, w_ref.grad, **tols)

    def test_custom_backward_fused_op(
        self,
        *,
        shape: Iterable[int] = (13, 5),
        dtype: torch.dtype = torch.float32,
        device: torch.device = "cuda",
    ):
        """Custom fused op in backward pass"""

        class CustomBackwardLinearScale(te.ops.FusedOperation):
            """Custom fused op for backward linear + scale"""

            _enabled: bool = True

            def __init__(self, *, scale, linear) -> None:
                super().__init__((scale, linear))

            def fuser_backward(
                self,
                basic_op_ctxs: list[OperationContext],
                grad_output: torch.Tensor,
                **unused,
            ) -> torch.Tensor:

                # Load state from linear forward
                linear_op_ctx = basic_op_ctxs[1]
                x, w = linear_op_ctx.saved_tensors
                dtype = linear_op_ctx.dtype
                device = w.device

                # Perform compute in FP64 and apply scale before dgrad
                # GEMM instead of after
                scale = self.basic_ops[0].scale
                dy = grad_output.double()
                x = x.double()
                w = w.double()
                dx = torch.matmul(dy, scale * w)
                dw = torch.matmul(dy.T, x)
                dx = dx.to(dtype=dtype)
                dw = dw.to(dtype=dtype)

                return dx, [(), (dw,)], [(), ()]

            @staticmethod
            def fuse_ops(
                ops: list[FusibleOperation],
                **unused,
            ) -> list[FusibleOperation]:
                """Apply fusion the first time this function is called"""
                if CustomBackwardLinearScale._enabled:
                    CustomBackwardLinearScale._enabled = False
                    op = CustomBackwardLinearScale(scale=ops[0], linear=ops[1])
                    return [op] + ops[2:]
                return ops

        # Random data
        x_ref, x_test = make_reference_and_test_tensors(
            shape,
            test_dtype=dtype,
            test_device=device,
        )
        w_ref, w_test = make_reference_and_test_tensors(
            (shape[-1], shape[-1]),
            test_dtype=dtype,
            test_device=device,
        )
        dy_ref, dy_test = make_reference_and_test_tensors(
            shape,
            test_dtype=dtype,
            test_device=device,
            requires_grad=False,
        )
        scale = 1.234

        # Plain PyTorch implementation
        y_ref = torch.nn.functional.linear(scale * x_ref, w_ref)
        y_ref.backward(dy_ref)

        # Implementation with fusible operation
        te.ops.register_backward_fusion(CustomBackwardLinearScale.fuse_ops, prepend=True)
        model = te.ops.Sequential(
            te.ops.ConstantScale(scale),
            te.ops.Linear(shape[-1], shape[-1], bias=False),
        )
        with torch.no_grad():
            model[1].weight.copy_(w_test)
            del w_test
        y_test = model(x_test)
        y_test.backward(dy_test)

        # Check that forward operations have been fused
        backward_ops = model._module_groups[0]._backward_ops
        assert len(backward_ops) == 1
        assert isinstance(backward_ops[0][0], CustomBackwardLinearScale)

        # Expected numerical error
        tols = dtype_tols(dtype)
        if dtype == torch.float32:
            tols = dtype_tols(torch.float16)  # TF32 GEMM

        # Check results
        y_test = y_test.to(dtype=torch.float64, device="cpu")
        dx_test = x_test.grad.to(dtype=torch.float64, device="cpu")
        dw_test = model[1].weight.grad.to(dtype=torch.float64, device="cpu")
        torch.testing.assert_close(y_test, y_ref, **tols)
        torch.testing.assert_close(dx_test, x_ref.grad, **tols)
        torch.testing.assert_close(dw_test, w_ref.grad, **tols)

    def test_custom_forward_backward_fused_op(
        self,
        *,
        shape: Iterable[int] = (7, 11),
        dtype: torch.dtype = torch.float32,
        device: torch.device = "cuda",
    ):
        """Custom joint forward-backward fused op

        A single fused op implements both ``fuser_forward`` and
        ``fuser_backward``. Because the same op owns both passes, the
        forward saves reduced state (just the linear input and weight)
        and lets its own backward recompute the SiLU input rather than
        saving it.

        """

        class CustomLinearSiLU(te.ops.FusedOperation):
            """Custom joint fused op for GEMM + SiLU"""

            _enabled = True

            def __init__(self, *, linear, silu) -> None:
                super().__init__((linear, silu))

            def fuser_forward(
                self,
                basic_op_ctxs: list[OperationContext],
                input_: torch.Tensor,
                **unused,
            ) -> torch.Tensor:
                weight = self.basic_ops[0].weight
                dtype = weight.dtype

                # Forward compute
                y = torch.matmul(input_, weight.T)
                out = torch.nn.functional.silu(y)

                # Save reduced state for the joint backward. Note that we
                # do not save the SiLU input ``y``; the backward recomputes
                # it from the linear inputs.
                linear_op_ctx = basic_op_ctxs[0]
                linear_op_ctx.save_for_backward(input_, weight)
                linear_op_ctx.dtype = dtype

                return out, [(), ()]

            def fuser_backward(
                self,
                basic_op_ctxs: list[OperationContext],
                grad_output: torch.Tensor,
                **unused,
            ) -> torch.Tensor:

                # Load reduced state from the joint forward
                linear_op_ctx = basic_op_ctxs[0]
                x, w = linear_op_ctx.saved_tensors
                dtype = linear_op_ctx.dtype

                # Recompute SiLU input and its gradient in FP64
                x = x.double()
                w = w.double()
                dout = grad_output.double()
                y = torch.matmul(x, w.T)
                s = torch.sigmoid(y)
                dsilu = s * (1 + y * (1 - s))
                dy = dout * dsilu

                # Linear backward
                dx = torch.matmul(dy, w).to(dtype=dtype)
                dw = torch.matmul(dy.T, x).to(dtype=dtype)

                # grad_input, grad params per basic op, grad extra inputs per basic op
                return dx, [(dw,), ()], [(), ()]

            @staticmethod
            def fuse_ops(
                ops: list[FusibleOperation],
                **unused,
            ) -> list[FusibleOperation]:
                """Apply fusion the first time this function is called"""
                if CustomLinearSiLU._enabled:
                    CustomLinearSiLU._enabled = False
                    op = CustomLinearSiLU(linear=ops[0], silu=ops[1])
                    return [op] + ops[2:]
                return ops

        # Random data
        x_ref, x_test = make_reference_and_test_tensors(
            shape,
            test_dtype=dtype,
            test_device=device,
        )
        w_ref, w_test = make_reference_and_test_tensors(
            (shape[-1], shape[-1]),
            test_dtype=dtype,
            test_device=device,
        )
        dy_ref, dy_test = make_reference_and_test_tensors(
            shape,
            test_dtype=dtype,
            test_device=device,
            requires_grad=False,
        )

        # Plain PyTorch implementation
        y_ref = torch.nn.functional.linear(x_ref, w_ref)
        y_ref = torch.nn.functional.silu(y_ref)
        y_ref.backward(dy_ref)

        # Implementation with joint fusible operation
        te.ops.register_forward_backward_fusion(CustomLinearSiLU.fuse_ops)
        model = te.ops.Sequential(
            te.ops.Linear(shape[-1], shape[-1], bias=False),
            te.ops.SiLU(),
        )
        with torch.no_grad():
            model[0].weight.copy_(w_test)
            del w_test
        y_test = model(x_test)
        y_test.backward(dy_test)

        # Check that operations have been fused in both passes, using the
        # same fused op object
        forward_ops = model._module_groups[0]._forward_ops
        backward_ops = model._module_groups[0]._backward_ops
        assert len(forward_ops) == 1
        assert isinstance(forward_ops[0][0], CustomLinearSiLU)
        assert len(backward_ops) == 1
        assert isinstance(backward_ops[0][0], CustomLinearSiLU)
        assert forward_ops[0][0] is backward_ops[0][0]

        # Expected numerical error
        tols = dtype_tols(dtype)
        if dtype == torch.float32:
            tols = dtype_tols(torch.float16)  # TF32 GEMM

        # Check results
        y_test = y_test.to(dtype=torch.float64, device="cpu")
        dx_test = x_test.grad.to(dtype=torch.float64, device="cpu")
        dw_test = model[0].weight.grad.to(dtype=torch.float64, device="cpu")
        torch.testing.assert_close(y_test, y_ref, **tols)
        torch.testing.assert_close(dx_test, x_ref.grad, **tols)
        torch.testing.assert_close(dw_test, w_ref.grad, **tols)


class TestTrainingLoops:

    def _linear_train_stage(
        self,
        module: te.ops.Linear,
        *,
        steps: int = 3,
        in_shape: Sequence[int],
        out_shape: Sequence[int],
        dtype: torch.type,
        device: torch.device,
        quantization: Optional[str],
        recipe: Optional[transformer_engine.common.recipe.Recipe],
    ) -> None:
        """Perform training steps with linear op"""

        # Expected numerical error
        tols = dtype_tols(dtype)
        if dtype == torch.float32:
            tols = dtype_tols(torch.float16)  # TF32 GEMM
        if quantization is not None:
            tols = quantization_tols(quantization)

        for _ in range(steps):
            # Update parameters with random values to simulate
            # optimizer step or FSDP param all-gather
            with torch.no_grad():
                module.weight.copy_(torch.empty_like(module.weight).uniform_())
                module.bias.copy_(torch.empty_like(module.bias).uniform_())
                for param in module.parameters():
                    param.grad = None

            # Random data
            x_ref, x_test = make_reference_and_test_tensors(
                in_shape,
                quantization=quantization,
                test_dtype=dtype,
                test_device=device,
            )
            dy_ref, dy_test = make_reference_and_test_tensors(
                out_shape,
                quantization=quantization,
                test_dtype=dtype,
                test_device=device,
            )
            w_ref = to_cpu(module.weight)
            b_ref = to_cpu(module.bias)

            # Plain PyTorch implementation
            y_ref = torch.nn.functional.linear(x_ref, w_ref, bias=b_ref)
            y_ref.backward(dy_ref)

            # Implementation with linear op
            with te.autocast(enabled=quantization is not None, recipe=recipe):
                y_test = module(x_test)
            y_test.backward(dy_test)

            # Check results
            assert_close(y_test, y_ref, **tols)
            assert_close_grads(x_test, x_ref, **tols)
            assert_close_grads(module.weight, w_ref, **tols)
            assert_close_grads(module.bias, b_ref, **tols)

    @torch.inference_mode
    def _linear_infer_stage(
        self,
        module: te.ops.Linear,
        *,
        steps: int = 3,
        in_shape: Sequence[int],
        dtype: torch.type,
        device: torch.device,
        quantization: Optional[str],
        recipe: Optional[transformer_engine.common.recipe.Recipe],
    ) -> None:
        """Perform inference steps with linear op"""

        # Parameter reference values
        w_ref = to_cpu(module.weight)
        b_ref = to_cpu(module.bias)

        # Expected numerical error
        tols = dtype_tols(dtype)
        if dtype == torch.float32:
            tols = dtype_tols(torch.float16)  # TF32 GEMM
        if quantization is not None:
            tols = quantization_tols(quantization)

        for _ in range(steps):
            # Random data
            x_ref, x_test = make_reference_and_test_tensors(
                in_shape,
                quantization=quantization,
                test_dtype=dtype,
                test_device=device,
            )

            # Plain PyTorch implementation
            y_ref = torch.nn.functional.linear(x_ref, w_ref, bias=b_ref)

            # Implementation with linear op
            with te.autocast(enabled=quantization is not None, recipe=recipe):
                y_test = module(x_test)

            # Check results
            assert_close(y_test, y_ref, **tols)

    @pytest.mark.parametrize("stages", (["train", "infer"] * 2, ["infer", "train"] * 2))
    @pytest.mark.parametrize("quantization", _quantization_list)
    @pytest.mark.parametrize("quantized_weight", (False, True))
    def test_linear_training_loop(
        self,
        *,
        stages: Sequence[str],
        weight_shape: tuple[int, int] = (32, 32),
        in_shape: Sequence[int] = (32, -1),
        dtype: Optional[torch.dtype] = None,
        device: torch.device = "cuda",
        quantization: Optional[str],
        quantized_weight: bool,
    ) -> None:
        """Training loops with linear op"""
        if dtype is None:
            dtype = torch.bfloat16 if is_bf16_available() else torch.float32

        # Make input and weight shapes consistent
        out_features, in_features = weight_shape
        in_shape = list(in_shape)[:-1] + [in_features]
        out_shape = in_shape[:-1] + [out_features]

        # Skip invalid configurations
        maybe_skip_quantization(quantization, dims=in_shape, device=device, dtype=dtype)
        maybe_skip_quantization(quantization, dims=out_shape)
        if quantization is None and quantized_weight:
            pytest.skip("Quantization scheme is not specified")

        # Construct module with random weights
        recipe = make_recipe(quantization)
        with te.quantized_model_init(enabled=quantized_weight, recipe=recipe):
            module = te.ops.Linear(
                in_features,
                out_features,
                device=device,
                dtype=dtype,
            )
        with torch.no_grad():
            for param in module.parameters():
                param.copy_(torch.empty_like(param).uniform_())

        # Training loop stages
        for stage in stages:
            if stage == "train":
                self._linear_train_stage(
                    module,
                    in_shape=in_shape,
                    out_shape=out_shape,
                    dtype=dtype,
                    device=device,
                    quantization=quantization,
                    recipe=recipe,
                )
            elif stage == "infer":
                self._linear_infer_stage(
                    module,
                    in_shape=in_shape,
                    dtype=dtype,
                    device=device,
                    quantization=quantization,
                    recipe=recipe,
                )
            else:
                raise ValueError(f"Unrecognized stage ({stage})")

    @pytest.mark.parametrize("quantization", _quantization_list)
    @pytest.mark.parametrize("quantized_weight", (False, True))
    def test_linear_inference_loop(
        self,
        *,
        weight_shape: tuple[int, int] = (32, 32),
        in_shape: Sequence[int] = (32, -1),
        dtype: Optional[torch.dtype] = None,
        device: torch.device = "cuda",
        quantization: Optional[str],
        quantized_weight: bool,
    ) -> None:
        """Inference loop with linear op"""
        if dtype is None:
            dtype = torch.bfloat16 if is_bf16_available() else torch.float32

        # Make input and weight shapes consistent
        out_features, in_features = weight_shape
        in_shape = list(in_shape)[:-1] + [in_features]
        out_shape = in_shape[:-1] + [out_features]

        # Skip invalid configurations
        maybe_skip_quantization(quantization, dims=in_shape, device=device, dtype=dtype)
        maybe_skip_quantization(quantization, dims=out_shape)
        if quantization is None and quantized_weight:
            pytest.skip("Quantization scheme is not specified")

        # Construct module with random weights
        recipe = make_recipe(quantization)
        with (
            torch.inference_mode(),
            te.quantized_model_init(enabled=quantized_weight, recipe=recipe),
        ):
            module = te.ops.Linear(
                in_features,
                out_features,
                device=device,
                dtype=dtype,
            )
            for param in module.parameters():
                param.copy_(torch.empty_like(param).uniform_())

        # Inference loop
        self._linear_infer_stage(
            module,
            in_shape=in_shape,
            dtype=dtype,
            device=device,
            quantization=quantization,
            recipe=recipe,
        )

    @pytest.mark.parametrize("quantization", (None, "mxfp8", "fp8_current_scaling"))
    def test_grouped_linear_training_loop(
        self,
        *,
        stages: Sequence[str] = ("train", "infer", "train", "infer"),
        num_groups: int = 3,
        weight_shape: tuple[int, int] = (128, 128),
        dtype: Optional[torch.dtype] = None,
        device: torch.device = "cuda",
        quantization: Optional[str],
    ) -> None:
        """Training loops with grouped linear op."""
        if dtype is None:
            dtype = torch.bfloat16 if is_bf16_available() else torch.float32

        # Tensor shapes
        split_sizes = [128 * (1 + group_idx % 2) for group_idx in range(num_groups)]
        splits = torch.tensor(split_sizes, dtype=torch.int64, device=device)
        out_features, in_features = weight_shape
        in_shape = [sum(split_sizes), in_features]
        out_shape = in_shape[:-1] + [out_features]

        # Quantization recipe
        quantized_compute = quantization is not None
        recipe = make_recipe(quantization)
        maybe_skip_quantization(quantization, dims=in_shape, device=device, dtype=dtype)
        maybe_skip_quantization(quantization, dims=out_shape)

        # Initialize weights
        with te.quantized_model_init(enabled=quantized_compute, recipe=recipe):
            module = te_ops.GroupedLinear(
                num_groups,
                in_features,
                out_features,
                bias=False,
                dtype=dtype,
                device=device,
            )
        weights = list(module.parameters())
        assert len(weights) == len(split_sizes)

        # Expected numerical error
        tols = dtype_tols(dtype)
        if dtype == torch.float32:
            tols = dtype_tols(torch.float16)  # TF32 GEMM
        if quantization is not None:
            tols = quantization_tols(quantization)

        # Training loop stages
        for stage in stages:
            training = stage == "train"
            if training:
                with torch.no_grad():
                    # Update parameters with random values to simulate
                    # optimizer step or FSDP param all-gather
                    for weight in weights:
                        weight.copy_(torch.empty_like(weight).uniform_())
                        weight.grad = None

            # Forward reference implementation
            x_ref, x_test = make_reference_and_test_tensors(
                in_shape,
                quantization=quantization,
                test_dtype=dtype,
                test_device=device,
                requires_grad=training,
            )
            weights_ref = [to_cpu(weight) for weight in weights]
            outputs_ref = [
                torch.nn.functional.linear(x_part, weight_ref)
                for x_part, weight_ref in zip(torch.split(x_ref, split_sizes), weights_ref)
            ]
            y_ref = torch.cat(outputs_ref)

            # Grouped linear forward
            with (
                torch.inference_mode(not training),
                te.autocast(enabled=quantized_compute, recipe=recipe),
            ):
                y_test = module(x_test, splits)

            # Backward pass
            if training:
                dy_ref, dy_test = make_reference_and_test_tensors(
                    out_shape,
                    quantization=quantization,
                    test_dtype=dtype,
                    test_device=device,
                    requires_grad=False,
                )
                y_ref.backward(dy_ref)
                y_test.backward(dy_test)

            # Check results
            assert_close(y_test, y_ref, **tols)
            if training:
                assert_close_grads(x_test, x_ref, **tols)
                for weight, weight_ref in zip(weights, weights_ref):
                    assert_close_grads(weight, weight_ref, **tols)
