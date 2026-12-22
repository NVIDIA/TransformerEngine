# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

import pytest
import torch
import transformer_engine.pytorch as te
from transformer_engine.common import recipe
from transformer_engine.pytorch.custom_recipes import reference_nvfp4
from transformer_engine.pytorch.custom_recipes import reference_utils

from nvfp4_utils import dequantize_nvfp4_usage


recipe_available, reason_for_no_recipe = te.is_nvfp4_available(return_reason=True)


class GetRecipes:
    @staticmethod
    def nvfp4_vanilla():
        nvfp4_recipe = recipe.NVFP4BlockScaling()
        nvfp4_recipe.fp4_quant_fwd_inp = recipe.QParams()
        nvfp4_recipe.fp4_quant_fwd_weight = recipe.QParams()
        nvfp4_recipe.fp4_quant_bwd_grad = recipe.QParams()
        return nvfp4_recipe

    @staticmethod
    def nvfp4_rht_only():
        nvfp4_recipe = recipe.NVFP4BlockScaling()
        nvfp4_recipe.fp4_quant_fwd_inp = recipe.QParams(random_hadamard_transform=True)
        nvfp4_recipe.fp4_quant_fwd_weight = recipe.QParams(random_hadamard_transform=False)
        nvfp4_recipe.fp4_quant_bwd_grad = recipe.QParams(random_hadamard_transform=True)
        return nvfp4_recipe

    @staticmethod
    def nvfp4_2d_quantization_only():
        nvfp4_recipe = recipe.NVFP4BlockScaling()
        nvfp4_recipe.fp4_quant_fwd_inp = recipe.QParams(fp4_2d_quantization=False)
        nvfp4_recipe.fp4_quant_fwd_weight = recipe.QParams(fp4_2d_quantization=True)
        nvfp4_recipe.fp4_quant_bwd_grad = recipe.QParams(fp4_2d_quantization=False)
        return nvfp4_recipe

    @staticmethod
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

    @staticmethod
    def nvfp4_row_scaled(
        with_rht: bool = False,
        with_2d_quantization: bool = False,
        row_scaled_weight: bool = False,
    ):
        nvfp4_recipe = recipe.NVFP4BlockScaling()
        nvfp4_recipe.fp4_quant_fwd_inp = recipe.QParams(random_hadamard_transform=with_rht)
        nvfp4_recipe.fp4_quant_fwd_weight = recipe.QParams(fp4_2d_quantization=with_2d_quantization)
        nvfp4_recipe.fp4_quant_bwd_grad = recipe.QParams(random_hadamard_transform=with_rht)
        # Emit row-scaled (per-token) NVFP4 for the forward activation. In a
        # training Linear this also drives the row-scaled columnwise (transpose)
        # of the activation that the wgrad GEMM consumes in the backward pass.
        nvfp4_recipe.row_scaled_activation = True
        nvfp4_recipe.row_scaled_weight = row_scaled_weight
        return nvfp4_recipe

    @staticmethod
    def nvfp4_recipe_to_test(
        with_rht: bool = False,
        with_2d_quantization: bool = False,
        row_scaled: bool = False,
        row_scaled_weight: bool = False,
    ):
        if row_scaled:
            return GetRecipes.nvfp4_row_scaled(with_rht, with_2d_quantization, row_scaled_weight)
        if with_rht and with_2d_quantization:
            return GetRecipes.nvfp4_rht_and_2d_quantization()
        elif with_rht:
            return GetRecipes.nvfp4_rht_only()
        elif with_2d_quantization:
            return GetRecipes.nvfp4_2d_quantization_only()
        else:
            return GetRecipes.nvfp4_vanilla()


def get_nvfp4_quantizer_factory(
    with_rht: bool = False,
    with_2d_quantization: bool = False,
    row_scaled: bool = False,
    row_scaled_weight: bool = False,
):
    """
    Create a quantizer factory for NVFP4 reference implementation.

    This factory returns NVFP4QuantizerRef instances based on the role and configuration.
    Used with CustomRecipe to create reference quantizers.

    Args:
        with_rht: Whether to enable random Hadamard transform
        with_2d_quantization: Whether to use 2D quantization (16x16 tiles for weights)

    Returns:
        A factory function that takes a QuantizerRole (or None for boundary slots)
        and returns a quantizer instance.
    """

    # Boundary slots (output, grad_input) get role=None from Linear.get_quantizer_roles
    # when no consumer is configured. CustomRecipeState rejects None returns from
    # qfactory, so we return a valid quantizer for those slots; it is harmless because
    # the GEMM outputs in the high-precision activation dtype, not in NVFP4.
    def _default_quantizer():
        return reference_nvfp4.NVFP4QuantizerRef(
            dtype=reference_utils.Fp4Formats.E2M1,
            quant_tile_shape=(1, 16),
            pow_2_scales=False,
            with_rht=with_rht,
        )

    def factory(role):
        if role is None:
            return _default_quantizer()
        if role.tensor_type == "input":
            return reference_nvfp4.NVFP4QuantizerRef(
                dtype=reference_utils.Fp4Formats.E2M1,
                quant_tile_shape=(1, 16),
                pow_2_scales=False,
                with_rht=with_rht,
                row_scaled_nvfp4=row_scaled,
            )
        if role.tensor_type == "weight":
            return reference_nvfp4.NVFP4QuantizerRef(
                dtype=reference_utils.Fp4Formats.E2M1,
                quant_tile_shape=(16, 16) if with_2d_quantization else (1, 16),
                pow_2_scales=False,
                with_rht=False,
                row_scaled_nvfp4=row_scaled_weight,
            )
        if role.tensor_type == "grad_output":
            return reference_nvfp4.NVFP4QuantizerRef(
                dtype=reference_utils.Fp4Formats.E2M1,
                quant_tile_shape=(1, 16),
                pow_2_scales=False,
                with_rht=with_rht,
                row_scaled_nvfp4=row_scaled,
            )
        return _default_quantizer()

    return factory


def reset_rng_states():
    seed = 1234
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)


def assert_close_relative(name: str, native, ref, step: int, rel_tol: float) -> None:
    """Compare two tensors by relative Frobenius-norm error.

    Used for the row-scaled NVFP4 path, where native (cuBLAS + post-scale) and the
    dequantized reference (torch matmul) share the same 4-bit quantization error but
    differ at the kernel/impl level (accumulation order, post-scaling). The relative
    error therefore stays small even though the absolute NVFP4 error is large.
    """
    if native is None or ref is None:
        return
    ref_f = ref.detach().float()
    diff = (native.detach().float() - ref_f).norm().item()
    denom = ref_f.norm().item()
    rel = diff / denom if denom > 0 else diff
    assert rel <= rel_tol, f"{name} relative error {rel:.5f} > {rel_tol} at step {step}"


def check_nvfp4_module_versus_reference(
    module_class,
    in_features: int,
    out_features: int,
    bias: bool,
    x_dtype: torch.dtype,
    num_steps: int = 1,
    with_rht: bool = False,
    with_2d_quantization: bool = False,
    row_scaled: bool = False,
    row_scaled_weight: bool = False,
    rel_tol: float = None,
):
    """
    Compare native NVFP4 module against reference implementation.

    Args:
        module_class: te.Linear or te.LayerNormLinear
        in_features: Input feature dimension
        out_features: Output feature dimension
        bias: Whether to use bias
        x_dtype: Input tensor dtype
        num_steps: Number of forward/backward steps to test
        row_scaled: Enable row-scaled (per-token) NVFP4 activation quantization,
            exercising the row-scaled columnwise (transpose) path consumed by wgrad.
        row_scaled_weight: Enable row-scaled NVFP4 weight quantization (requires row_scaled).
        rel_tol: If set, compare tensors by relative Frobenius-norm error instead of
            the default bitwise-tight ``assert_close`` (used for the row-scaled path).
    """
    device = "cuda"
    batch_size = 32
    seq_len = 128

    # Create both modules with identical initialization
    reset_rng_states()

    # Create native module
    print("\nCreate native module")
    if module_class == te.Linear:
        native_module = te.Linear(
            in_features=in_features,
            out_features=out_features,
            bias=bias,
            device=device,
            params_dtype=x_dtype,
        )
    elif module_class == te.LayerNormLinear:
        native_module = te.LayerNormLinear(
            in_features=in_features,
            out_features=out_features,
            bias=bias,
            device=device,
            params_dtype=x_dtype,
        )
    else:
        raise ValueError(f"Unsupported module class: {module_class}")

    # Create reference module with same weights
    reset_rng_states()

    # Create reference module
    print("Create reference module")
    if module_class == te.Linear:
        ref_module = te.Linear(
            in_features=in_features,
            out_features=out_features,
            bias=bias,
            device=device,
            params_dtype=x_dtype,
        )
    elif module_class == te.LayerNormLinear:
        ref_module = te.LayerNormLinear(
            in_features=in_features,
            out_features=out_features,
            bias=bias,
            device=device,
            params_dtype=x_dtype,
        )

    # Sync weights between native and reference modules
    with torch.no_grad():
        # Copy main weight and bias parameters
        if hasattr(native_module, "weight") and hasattr(ref_module, "weight"):
            ref_module.weight.copy_(native_module.weight)
        if bias and hasattr(native_module, "bias") and hasattr(ref_module, "bias"):
            ref_module.bias.copy_(native_module.bias)

        # Copy layer norm parameters if they exist
        if hasattr(native_module, "layer_norm_weight") and hasattr(ref_module, "layer_norm_weight"):
            ref_module.layer_norm_weight.copy_(native_module.layer_norm_weight)
        if hasattr(native_module, "layer_norm_bias") and hasattr(ref_module, "layer_norm_bias"):
            ref_module.layer_norm_bias.copy_(native_module.layer_norm_bias)

    # Create recipes for native and reference implementations
    nvfp4_recipe = GetRecipes.nvfp4_recipe_to_test(
        with_rht, with_2d_quantization, row_scaled, row_scaled_weight
    )
    nvfp4_ref_factory = get_nvfp4_quantizer_factory(
        with_rht, with_2d_quantization, row_scaled, row_scaled_weight
    )
    nvfp4_ref_recipe = recipe.CustomRecipe(qfactory=nvfp4_ref_factory)

    # Training loop comparison
    native_outputs = []
    ref_outputs = []

    for step in range(num_steps):
        torch.manual_seed(1234 + step)
        torch.cuda.manual_seed(1234 + step)

        x_shape = (batch_size, seq_len, in_features)
        x_val = torch.normal(mean=0.0, std=1.0, size=x_shape, dtype=x_dtype, device=device)
        x_native = x_val.clone().detach().requires_grad_(True)
        x_ref = x_native.clone().detach().requires_grad_(True)

        grad_output_shape = (batch_size, seq_len, out_features)
        grad_output_val = torch.normal(
            mean=0.0, std=1.0, size=grad_output_shape, dtype=x_dtype, device=device
        )
        grad_output = grad_output_val.clone().detach()

        # Native forward/backward
        with te.autocast(enabled=True, recipe=nvfp4_recipe):
            # enable weight cache by giving is_first_microbatch
            y_native = native_module(x_native, is_first_microbatch=(step == 0))
        y_native.backward(grad_output)

        # Reference forward/backward
        with te.autocast(enabled=True, recipe=nvfp4_ref_recipe):
            y_ref = ref_module(x_ref)
        y_ref.backward(grad_output)

        # Store results
        native_outputs.append(
            {
                "output": y_native.detach().clone(),
                "input_grad": (
                    x_native.grad.detach().clone() if x_native.grad is not None else None
                ),
                "weight_grad": (
                    native_module.weight.grad.detach().clone()
                    if native_module.weight.grad is not None
                    else None
                ),
                "bias_grad": (
                    native_module.bias.grad.detach().clone()
                    if bias and native_module.bias.grad is not None
                    else None
                ),
            }
        )

        ref_outputs.append(
            {
                "output": y_ref.detach().clone(),
                "input_grad": (x_ref.grad.detach().clone() if x_ref.grad is not None else None),
                "weight_grad": (
                    ref_module.weight.grad.detach().clone()
                    if ref_module.weight.grad is not None
                    else None
                ),
                "bias_grad": (
                    ref_module.bias.grad.detach().clone()
                    if bias and ref_module.bias.grad is not None
                    else None
                ),
            }
        )

    # Compare results across all steps
    for step in range(num_steps):
        native_out = native_outputs[step]
        ref_out = ref_outputs[step]

        if rel_tol is not None:
            # Row-scaled path: native cuBLAS + post-scale vs dequantized torch
            # reference share the same 4-bit error, so compare by relative norm.
            assert_close_relative("Output", native_out["output"], ref_out["output"], step, rel_tol)
            assert_close_relative(
                "Input gradient", native_out["input_grad"], ref_out["input_grad"], step, rel_tol
            )
            assert_close_relative(
                "Weight gradient", native_out["weight_grad"], ref_out["weight_grad"], step, rel_tol
            )
            if bias:
                assert_close_relative(
                    "Bias gradient", native_out["bias_grad"], ref_out["bias_grad"], step, rel_tol
                )
            continue

        # Compare outputs
        torch.testing.assert_close(
            native_out["output"],
            ref_out["output"],
            atol=1e-6,
            rtol=1e-6,
            msg=f"Output mismatch at step {step}",
        )

        # Compare input gradients
        torch.testing.assert_close(
            native_out["input_grad"],
            ref_out["input_grad"],
            atol=1e-6,
            rtol=1e-6,
            msg=(
                f"Input gradient mismatch at step {step}. Native: {native_out['input_grad']}, Ref:"
                f" {ref_out['input_grad']}"
            ),
        )

        # Compare weight gradients
        torch.testing.assert_close(
            native_out["weight_grad"],
            ref_out["weight_grad"],
            atol=1e-6,
            rtol=1e-6,
            msg=(
                f"Weight gradient mismatch at step {step}. Native: {native_out['weight_grad']},"
                f" Ref: {ref_out['weight_grad']}"
            ),
        )

        # Compare bias gradients
        if bias and native_out["bias_grad"] is not None and ref_out["bias_grad"] is not None:
            torch.testing.assert_close(
                native_out["bias_grad"],
                ref_out["bias_grad"],
                atol=1e-6,
                rtol=1e-6,
                msg=f"Bias gradient mismatch at step {step}",
            )


@pytest.mark.skipif(not recipe_available, reason=reason_for_no_recipe)
@pytest.mark.parametrize(
    "in_features, out_features",
    [
        (128, 256),
        (256, 128),
        (512, 512),
        (768, 3072),
        (1024, 4096),
    ],
)
# @pytest.mark.parametrize("bias", [True, False], ids=["with_bias", "no_bias"])
@pytest.mark.parametrize("bias", [False], ids=["no_bias"])
@pytest.mark.parametrize("x_dtype", [torch.float32, torch.bfloat16], ids=str)
@pytest.mark.parametrize("num_steps", [1, 3], ids=["single_step", "multi_step"])
@pytest.mark.parametrize("with_rht", [True, False], ids=["with_rht", "no_rht"])
@pytest.mark.parametrize(
    "with_2d_quantization", [True, False], ids=["with_2d_quantization", "no_2d_quantization"]
)
def test_nvfp4_linear_versus_reference(
    in_features: int,
    out_features: int,
    bias: bool,
    x_dtype: torch.dtype,
    num_steps: int,
    with_rht: bool,
    with_2d_quantization: bool,
):
    """Test NVFP4 Linear module against reference implementation."""
    if with_rht and x_dtype != torch.bfloat16:
        pytest.skip("RHT is only supported for bfloat16 input")

    check_nvfp4_module_versus_reference(
        module_class=te.Linear,
        in_features=in_features,
        out_features=out_features,
        bias=bias,
        x_dtype=x_dtype,
        num_steps=num_steps,
        with_rht=with_rht,
        with_2d_quantization=with_2d_quantization,
    )


@pytest.mark.skipif(not recipe_available, reason=reason_for_no_recipe)
@pytest.mark.parametrize(
    "in_features, out_features",
    [
        (128, 256),
        (256, 128),
        (512, 512),
        (768, 3072),
    ],
)
@pytest.mark.parametrize("num_steps", [1, 3], ids=["single_step", "multi_step"])
@pytest.mark.parametrize("with_rht", [False, True], ids=["no_rht", "with_rht"])
@pytest.mark.parametrize(
    "weight_scaling", ["per_tensor_1d", "per_tensor_2d", "row_scaled_1d"], ids=lambda s: f"w_{s}"
)
@pytest.mark.parametrize(
    "module_class", [te.Linear, te.LayerNormLinear], ids=["Linear", "LayerNormLinear"]
)
def test_nvfp4_linear_row_scaled_versus_reference(
    in_features: int,
    out_features: int,
    num_steps: int,
    with_rht: bool,
    weight_scaling: str,
    module_class,
):
    """End-to-end row-scaled (per-token) NVFP4 Linear forward + backward.

    Exercises the row-scaled columnwise (transpose) activation quantization that
    this PR unblocks: the forward activation is quantized row-scaled with both
    rowwise (fprop) and columnwise (wgrad) directions, so ``backward()`` drives the
    new transpose path through the wgrad GEMM. Compared against the dequantized
    reference quantizer by relative norm (both share the same 4-bit error).
    """
    check_nvfp4_module_versus_reference(
        module_class=module_class,
        in_features=in_features,
        out_features=out_features,
        bias=False,
        x_dtype=torch.bfloat16,
        num_steps=num_steps,
        with_rht=with_rht,
        with_2d_quantization=weight_scaling == "per_tensor_2d",
        row_scaled=True,
        row_scaled_weight=weight_scaling == "row_scaled_1d",
        rel_tol=2e-2,
    )


@pytest.mark.skipif(not recipe_available, reason=reason_for_no_recipe)
@pytest.mark.parametrize("name", ["Linear", "GroupedLinear"])
def test_nvfp4_row_scaled_save_original_input(name: str):
    """Row-scaled NVFP4 falls back to saving the quantized input for wgrad."""
    reset_rng_states()
    kwargs = dict(params_dtype=torch.bfloat16, device="cuda")

    def make(save_original_input):
        if name == "Linear":
            return te.Linear(512, 1024, save_original_input=save_original_input, **kwargs)
        return te.GroupedLinear(4, 512, 1024, save_original_input=save_original_input, **kwargs)

    state = make(False).state_dict()
    x = torch.randn(2048, 512, device="cuda", dtype=torch.bfloat16)
    dy = torch.randn(2048, 1024, device="cuda", dtype=torch.bfloat16)
    args = ([512, 256, 0, 1280],) if name == "GroupedLinear" else ()
    nvfp4_recipe = recipe.NVFP4BlockScaling(
        row_scaled_activation=True, disable_stochastic_rounding=True
    )

    results = []
    for save_original_input in (False, True):
        module = make(save_original_input)
        module.load_state_dict(state)
        inp = x.clone().requires_grad_(True)
        with te.autocast(enabled=True, recipe=nvfp4_recipe):
            y = module(inp, *args)
        y.backward(dy)
        results.append([y, inp.grad] + [p.grad for p in module.parameters()])

    for native, ref in zip(*results):
        assert torch.isfinite(native).all()
        torch.testing.assert_close(native, ref, atol=0, rtol=0)


def check_nvfp4_layernorm_linear_versus_reference(
    in_features: int,
    out_features: int,
    bias: bool,
    normalization: str,
    x_dtype: torch.dtype,
    num_steps: int = 1,
    with_rht: bool = False,
    with_2d_quantization: bool = False,
):
    """
    Compare native NVFP4 LayerNormLinear module against reference implementation,
    including ln_out.
    """
    device = "cuda"
    batch_size = 32
    seq_len = 128

    # Create both modules with identical initialization
    reset_rng_states()

    # Native module
    native_module = te.LayerNormLinear(
        in_features=in_features,
        out_features=out_features,
        bias=bias,
        device=device,
        params_dtype=x_dtype,
        normalization=normalization,
        return_layernorm_output=True,
    )

    # Reference module
    reset_rng_states()
    ref_module = te.LayerNormLinear(
        in_features=in_features,
        out_features=out_features,
        bias=bias,
        device=device,
        params_dtype=x_dtype,
        normalization=normalization,
        return_layernorm_output=True,
    )

    # Sync weights and LN params
    with torch.no_grad():
        if hasattr(native_module, "weight") and hasattr(ref_module, "weight"):
            ref_module.weight.copy_(native_module.weight)
        if bias and hasattr(native_module, "bias") and hasattr(ref_module, "bias"):
            ref_module.bias.copy_(native_module.bias)
        if hasattr(native_module, "layer_norm_weight") and hasattr(ref_module, "layer_norm_weight"):
            if (
                native_module.layer_norm_weight is not None
                and ref_module.layer_norm_weight is not None
            ):
                ref_module.layer_norm_weight.copy_(native_module.layer_norm_weight)
        if hasattr(native_module, "layer_norm_bias") and hasattr(ref_module, "layer_norm_bias"):
            if native_module.layer_norm_bias is not None and ref_module.layer_norm_bias is not None:
                ref_module.layer_norm_bias.copy_(native_module.layer_norm_bias)

    # Create recipes for native and reference implementations
    nvfp4_recipe = GetRecipes.nvfp4_recipe_to_test(with_rht, with_2d_quantization)
    nvfp4_ref_factory = get_nvfp4_quantizer_factory(with_rht, with_2d_quantization)
    nvfp4_ref_recipe = recipe.CustomRecipe(qfactory=nvfp4_ref_factory)

    native_outputs = []
    ref_outputs = []

    for step in range(num_steps):
        torch.manual_seed(1234 + step)
        torch.cuda.manual_seed(1234 + step)

        x_shape = (batch_size, seq_len, in_features)
        x_val = torch.normal(mean=0.0, std=1.0, size=x_shape, dtype=x_dtype, device=device)
        x_native = x_val.clone().detach().requires_grad_(True)
        x_ref = x_native.clone().detach().requires_grad_(True)

        grad_output_shape = (batch_size, seq_len, out_features)
        grad_output_val = torch.normal(
            mean=0.0, std=1.0, size=grad_output_shape, dtype=x_dtype, device=device
        )
        grad_output = grad_output_val.clone().detach()

        # Native forward/backward
        with te.autocast(enabled=True, recipe=nvfp4_recipe):
            y_native, ln_out_native = native_module(x_native, is_first_microbatch=(step == 0))
        y_native.backward(grad_output)

        # Reference forward/backward
        with te.autocast(enabled=True, recipe=nvfp4_ref_recipe):
            y_ref, ln_out_ref = ref_module(x_ref)
        y_ref.backward(grad_output)

        native_outputs.append(
            {
                "output": y_native.detach().clone(),
                "ln_out": ln_out_native.detach().clone(),
                "input_grad": (
                    x_native.grad.detach().clone() if x_native.grad is not None else None
                ),
                "weight_grad": (
                    native_module.weight.grad.detach().clone()
                    if native_module.weight.grad is not None
                    else None
                ),
                "bias_grad": (
                    native_module.bias.grad.detach().clone()
                    if bias and native_module.bias.grad is not None
                    else None
                ),
            }
        )
        ref_outputs.append(
            {
                "output": y_ref.detach().clone(),
                "ln_out": ln_out_ref.detach().clone(),
                "input_grad": (x_ref.grad.detach().clone() if x_ref.grad is not None else None),
                "weight_grad": (
                    ref_module.weight.grad.detach().clone()
                    if ref_module.weight.grad is not None
                    else None
                ),
                "bias_grad": (
                    ref_module.bias.grad.detach().clone()
                    if bias and ref_module.bias.grad is not None
                    else None
                ),
            }
        )

    # Compare results
    for step in range(num_steps):
        n = native_outputs[step]
        r = ref_outputs[step]
        torch.testing.assert_close(
            n["output"],
            r["output"],
            atol=1e-6,
            rtol=1e-6,
            msg=f"Output mismatch at step {step}",
        )
        torch.testing.assert_close(
            n["ln_out"],
            r["ln_out"],
            atol=1e-6,
            rtol=1e-6,
            msg=f"LN output mismatch at step {step}",
        )
        torch.testing.assert_close(
            n["input_grad"],
            r["input_grad"],
            atol=1e-6,
            rtol=1e-6,
            msg=f"Input gradient mismatch at step {step}",
        )
        torch.testing.assert_close(
            n["weight_grad"],
            r["weight_grad"],
            atol=1e-6,
            rtol=1e-6,
            msg=f"Weight gradient mismatch at step {step}",
        )
        if bias and n["bias_grad"] is not None and r["bias_grad"] is not None:
            torch.testing.assert_close(
                n["bias_grad"],
                r["bias_grad"],
                atol=1e-6,
                rtol=1e-6,
                msg=f"Bias gradient mismatch at step {step}",
            )


@pytest.mark.skipif(not recipe_available, reason=reason_for_no_recipe)
@pytest.mark.parametrize(
    "in_features, out_features",
    [
        (128, 256),
        (256, 128),
    ],
)
@pytest.mark.parametrize("bias", [False], ids=["no_bias"])
@pytest.mark.parametrize("x_dtype", [torch.float32, torch.bfloat16], ids=str)
@pytest.mark.parametrize("num_steps", [1], ids=["single_step"])
@pytest.mark.parametrize("normalization", ["LayerNorm", "RMSNorm"], ids=["LayerNorm", "RMSNorm"])
@pytest.mark.parametrize("with_rht", [True, False], ids=["with_rht", "no_rht"])
@pytest.mark.parametrize(
    "with_2d_quantization", [True, False], ids=["with_2d_quantization", "no_2d_quantization"]
)
def test_nvfp4_layernorm_linear_versus_reference(
    in_features: int,
    out_features: int,
    bias: bool,
    normalization: str,
    x_dtype: torch.dtype,
    num_steps: int,
    with_rht: bool,
    with_2d_quantization: bool,
):
    if with_rht and x_dtype != torch.bfloat16:
        pytest.skip("RHT is only supported for bfloat16 input")

    check_nvfp4_layernorm_linear_versus_reference(
        in_features=in_features,
        out_features=out_features,
        bias=bias,
        normalization=normalization,
        x_dtype=x_dtype,
        num_steps=num_steps,
        with_rht=with_rht,
        with_2d_quantization=with_2d_quantization,
    )


ue5m3_available, reason_for_no_ue5m3 = te.is_fp8_ue5m3_available(return_reason=True)


# Amax for which the two-level NVFP4 encode scale with UE5M3 block scales is exactly
# one (UE5M3 max * FP4 max), so that two-level quantization equals single-level.
NVFP4_UE5M3_AMAX_FOR_UNIT_GLOBAL_SCALE = 114688.0 * 6.0


def _make_unit_global_scale_operand(rows: int, cols: int, *, with_rht: bool) -> torch.Tensor:
    """Random BF16 operand whose NVFP4 amaxes are exactly the unit-global-scale amax.

    One element sets the rowwise amax. With RHT, the columnwise amax is taken after
    the transform, so one 16-row block of a column is set to a column of the RHT
    matrix scaled by that amax: the orthogonal transform maps it to a single element
    of exactly that magnitude.
    """
    from transformer_engine.pytorch.tensor.nvfp4_tensor import get_rht_matrix

    amax = NVFP4_UE5M3_AMAX_FOR_UNIT_GLOBAL_SCALE
    tensor = torch.randn(rows, cols, dtype=torch.float32, device="cuda")
    tensor[0, 0] = amax
    if with_rht:
        rht_matrix = get_rht_matrix(True, torch.cuda.current_device()).float()
        tensor[16:32, 1] = amax * rht_matrix[:, 0]
    return tensor.to(torch.bfloat16)


def _nvfp4_gemm_reference(A, B, layout: str) -> torch.Tensor:
    """FP32 GEMM of the dequantized NVFP4 operands in TE's ``general_gemm`` convention.

    RHT is applied along the shared GEMM dimension of both columnwise operands, so
    it cancels in the product and the transformed values can be used directly.
    """
    a = dequantize_nvfp4_usage(A, columnwise=layout[0] == "N")
    b = dequantize_nvfp4_usage(B, columnwise=layout[1] == "T")
    return b @ a.t()


@pytest.mark.skipif(not recipe_available, reason=reason_for_no_recipe)
class TestNVFP4UE5M3TensorScaledGradFactory:
    """Zoo factory: UE5M3 block scales, single-level weights and activations,
    two-level gradients."""

    @staticmethod
    def _factory(role):
        from transformer_engine.pytorch.custom_recipes.quantizer_factory_zoo import (
            nvfp4_ue5m3_tensor_scaled_grad_factory,
        )

        return nvfp4_ue5m3_tensor_scaled_grad_factory(role)

    @staticmethod
    def _assert_matches_base_nvfp4_recipe(quantizer, role):
        from transformer_engine.pytorch.custom_recipes.quantizer_factories import (
            nvfp4_factory,
        )

        expected = nvfp4_factory(role)
        assert isinstance(quantizer, te.NVFP4Quantizer)
        assert quantizer.dtype == expected.dtype
        assert quantizer.rowwise_usage == expected.rowwise_usage
        assert quantizer.columnwise_usage == expected.columnwise_usage
        assert quantizer.with_rht == expected.with_rht
        assert quantizer.with_post_rht_amax == expected.with_post_rht_amax
        assert quantizer.with_2d_quantization == expected.with_2d_quantization
        assert quantizer.stochastic_rounding == expected.stochastic_rounding
        assert quantizer.rht_matrix_random_sign_mask_t == expected.rht_matrix_random_sign_mask_t
        assert quantizer.row_scaled_nvfp4 is False
        assert quantizer.nvfp4_use_4over6 is False
        assert quantizer.scale_dtype == te.DType.kFloat8UE5M3

    @pytest.mark.parametrize("module_type", ["linear", "grouped_linear"])
    @pytest.mark.parametrize("tensor_type", ["input", "weight"])
    def test_weight_and_input_roles_use_single_level_scaling(self, module_type, tensor_type):
        from transformer_engine.pytorch.quantization import QuantizerRole

        role = QuantizerRole(module_type=module_type, tensor_type=tensor_type)
        quantizer = self._factory(role)

        self._assert_matches_base_nvfp4_recipe(quantizer, role)
        assert quantizer.disable_second_level_scale is True

    @pytest.mark.parametrize(
        "role_kwargs",
        [
            dict(module_type="linear", tensor_type="grad_output"),
            dict(module_type="grouped_linear", tensor_type="grad_output"),
            dict(module_type="linear", tensor_type="grad_input"),
            dict(module_type="linear", tensor_type="output"),
            dict(module_type="dpa", tensor_type="qkv"),
            dict(),
        ],
        ids=["linear_grad", "grouped_linear_grad", "grad_input", "output", "dpa", "unknown"],
    )
    def test_other_roles_keep_second_level_scaling(self, role_kwargs):
        from transformer_engine.pytorch.quantization import QuantizerRole

        role = QuantizerRole(**role_kwargs)
        quantizer = self._factory(role)

        self._assert_matches_base_nvfp4_recipe(quantizer, role)
        assert quantizer.disable_second_level_scale is False

    def test_none_role_keeps_second_level_scaling(self):
        quantizer = self._factory(None)

        self._assert_matches_base_nvfp4_recipe(quantizer, None)
        assert quantizer.disable_second_level_scale is False

    @pytest.mark.skipif(not ue5m3_available, reason=reason_for_no_ue5m3)
    @pytest.mark.parametrize(
        "tensor_type,single_level",
        [("input", True), ("weight", True), ("grad_output", False)],
    )
    def test_quantized_tensors_use_ue5m3_scales(self, tensor_type, single_level):
        from transformer_engine.pytorch.quantization import QuantizerRole

        torch.manual_seed(2026)
        src = torch.randn(256, 512, dtype=torch.bfloat16, device="cuda")
        quantizer = self._factory(QuantizerRole(module_type="linear", tensor_type=tensor_type))

        out = quantizer(src)

        assert isinstance(out, te.NVFP4Tensor)
        assert out._scale_dtype == te.DType.kFloat8UE5M3
        assert (out._amax_rowwise is None) is single_level
        assert (out._amax_columnwise is None) is single_level

    @pytest.mark.skipif(not ue5m3_available, reason=reason_for_no_ue5m3)
    def test_single_level_ue5m3_preserves_small_activation_blocks(self):
        """UE5M3 reaches block scales that single-level E4M3 flushes to zero."""
        from transformer_engine.pytorch.quantization import QuantizerRole

        torch.manual_seed(2026)
        src = torch.randn(256, 256, dtype=torch.bfloat16, device="cuda")
        # Block scales of about 2^-16 lie below E4M3's smallest subnormal (2^-9)
        # but inside UE5M3's range (down to 2^-17).
        src[:, :128] *= 2.0**-14
        small = src[:, :128].float()
        quantizer = self._factory(QuantizerRole(module_type="linear", tensor_type="input"))
        quantizer.set_usage(rowwise=True, columnwise=False)
        single_level_e4m3 = te.NVFP4Quantizer(
            columnwise=False,
            disable_second_level_scale=True,
        )

        ue5m3 = quantizer(src).dequantize(dtype=torch.float32)[:, :128]
        e4m3 = single_level_e4m3(src).dequantize(dtype=torch.float32)[:, :128]

        assert torch.count_nonzero(e4m3) == 0
        # NVFP4's relative quantization error for Gaussian data is about 10%.
        assert (ue5m3 - small).norm() / small.norm() < 0.15

    @pytest.mark.skipif(not ue5m3_available, reason=reason_for_no_ue5m3)
    @pytest.mark.parametrize("module_type", ["linear", "grouped_linear"])
    def test_matches_two_level_ue5m3_recipe_at_unit_global_scale(self, module_type):
        """Bitwise match with built-in two-level UE5M3 NVFP4 where the two must agree.

        When every weight and input amax yields an encode scale of exactly one,
        dropping the second-level scale changes nothing, so forward, dgrad and wgrad
        must equal ``NVFP4BlockScaling(fp8_format=Format.UE5M3)`` bit for bit. This
        checks the UE5M3 encoding, the GEMM's handling of absent amaxes, and the RHT,
        stochastic rounding and 2D settings exactly; it cannot tell single- from
        two-level scaling, which the GEMM operand test above covers.
        """
        in_features, out_features = 256, 384
        m_splits = [128, 256] if module_type == "grouped_linear" else [256]
        # Each group is quantized separately, so each needs unit-global-scale amaxes.
        inp = torch.cat(
            [_make_unit_global_scale_operand(m, in_features, with_rht=True) for m in m_splits]
        )
        weights = [
            _make_unit_global_scale_operand(out_features, in_features, with_rht=False)
            for _ in m_splits
        ]
        grad_out = torch.randn(inp.size(0), out_features, dtype=torch.bfloat16, device="cuda")

        def run(quantization_recipe, inp):
            if module_type == "linear":
                module = te.Linear(
                    in_features, out_features, bias=False, params_dtype=torch.bfloat16
                )
            else:
                module = te.GroupedLinear(
                    len(m_splits),
                    in_features,
                    out_features,
                    bias=False,
                    params_dtype=torch.bfloat16,
                )
            module = module.cuda()
            with torch.no_grad():
                for i, weight in enumerate(weights):
                    getattr(module, "weight" if module_type == "linear" else f"weight{i}").copy_(
                        weight
                    )
            inp = inp.detach().clone().requires_grad_(True)
            # Same seed for both recipes: gradients use stochastic rounding.
            torch.manual_seed(2026)
            with te.autocast(enabled=True, recipe=quantization_recipe):
                out = module(inp, m_splits) if module_type == "grouped_linear" else module(inp)
            out.backward(grad_out)
            wgrads = [p.grad for p in module.parameters()]
            return [out, inp.grad, *wgrads]

        factory_recipe = recipe.CustomRecipe(qfactory=self._factory)
        two_level_recipe = recipe.NVFP4BlockScaling(fp8_format=recipe.Format.UE5M3)

        for actual, expected in zip(run(factory_recipe, inp), run(two_level_recipe, inp)):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)

        # Without unit global scales the recipes differ, so the match above is not vacuous.
        other_inp = torch.randn_like(inp)
        assert not torch.equal(
            run(factory_recipe, other_inp)[0], run(two_level_recipe, other_inp)[0]
        )

    @pytest.mark.skipif(not ue5m3_available, reason=reason_for_no_ue5m3)
    @pytest.mark.parametrize("module_type", ["linear", "grouped_linear"])
    def test_module_gemms_use_expected_operands(self, module_type, monkeypatch):
        """Each GEMM reads UE5M3 operands, single-level except for gradients.

        Every GEMM output also matches the FP32 GEMM of its dequantized operands,
        which holds only if cuBLAS decodes the block scales as UE5M3.
        """
        import transformer_engine.pytorch.module.grouped_linear as grouped_linear_module
        import transformer_engine.pytorch.module.linear as linear_module

        gemms = []

        def describe(tensor):
            assert isinstance(tensor, (te.NVFP4Tensor, te.NVFP4TensorStorage))
            assert tensor._scale_dtype == te.DType.kFloat8UE5M3
            return tensor._amax_rowwise is not None or tensor._amax_columnwise is not None

        def check_output(layout, actual, expected):
            # Both sides use identical quantized operands, so only accumulation order
            # and BF16 output rounding differ.
            rel_err = (actual.float() - expected).norm() / expected.norm()
            assert rel_err < 5e-3, f"{layout} GEMM: relative error {rel_err:.2e}"

        original_gemm = linear_module.general_gemm

        def gemm_spy(A, B, *args, layout="TN", **kwargs):
            outputs = original_gemm(A, B, *args, layout=layout, **kwargs)
            check_output(layout, outputs[0], _nvfp4_gemm_reference(A, B, layout))
            gemms.append((layout, describe(A), describe(B)))
            return outputs

        original_grouped_gemm = grouped_linear_module.general_grouped_gemm

        def grouped_gemm_spy(A, B, out, *args, layout="TN", single_output=False, **kwargs):
            outputs = original_grouped_gemm(
                A, B, out, *args, layout=layout, single_output=single_output, **kwargs
            )
            expected = [_nvfp4_gemm_reference(a, b, layout) for a, b in zip(A, B)]
            if single_output:
                actual, expected = out[0], torch.cat(expected)
            else:
                actual, expected = torch.stack(out), torch.stack(expected)
            check_output(layout, actual, expected)
            gemms.extend((layout, describe(a), describe(b)) for a, b in zip(A, B))
            return outputs

        monkeypatch.setattr(linear_module, "general_gemm", gemm_spy)
        monkeypatch.setattr(grouped_linear_module, "general_grouped_gemm", grouped_gemm_spy)

        torch.manual_seed(2026)
        in_features, out_features = 256, 384
        custom_recipe = recipe.CustomRecipe(qfactory=self._factory)
        if module_type == "linear":
            module = te.Linear(in_features, out_features, bias=False, params_dtype=torch.bfloat16)
            m_splits = []
        else:
            m_splits = [128, 256]
            module = te.GroupedLinear(
                len(m_splits), in_features, out_features, bias=False, params_dtype=torch.bfloat16
            )
        module = module.cuda()
        inp = torch.randn(
            sum(m_splits) or 256,
            in_features,
            dtype=torch.bfloat16,
            device="cuda",
            requires_grad=True,
        )
        grad_out = torch.randn(inp.size(0), out_features, dtype=torch.bfloat16, device="cuda")

        with te.autocast(enabled=True, recipe=custom_recipe):
            out = module(inp, m_splits) if m_splits else module(inp)
        out.backward(grad_out)

        # (layout, A has a second-level scale, B has a second-level scale)
        expected = {
            ("TN", False, False),  # fprop:  W x X
            ("NN", False, True),  # dgrad: W x dY
            ("NT", False, True),  # wgrad: X x dY
        }
        assert set(gemms) == expected
        assert len(gemms) == 3 * max(len(m_splits), 1)
