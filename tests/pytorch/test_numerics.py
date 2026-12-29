# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

import math
import os
from contextlib import contextmanager, nullcontext
from typing import Dict, List, Tuple, Optional
import pytest

import torch
import torch.nn as nn
from torch.nn import Parameter

from transformer_engine.pytorch.quantization import (
    FP8GlobalStateManager,
    RecipeState,
)
from transformer_engine.pytorch._extra_state import UNSAFE_PICKLE_EXTRA_STATE_ENV
from transformer_engine.pytorch.utils import (
    init_method_normal,
    scaled_init_method_normal,
    attention_mask_func,
)
from transformer_engine.pytorch import (
    autocast,
    quantized_model_init,
    DotProductAttention,
    GroupedLinear,
    LayerNormLinear,
    LayerNormMLP,
    Linear,
    MultiheadAttention,
    RMSNorm,
    TransformerLayer,
    LayerNorm,
    Float8Quantizer,
    Float8CurrentScalingQuantizer,
    MXFP8Quantizer,
    get_device_compute_capability,
    is_fp8_available,
    is_mxfp8_available,
    is_fp8_block_scaling_available,
    is_bf16_available,
    is_nvfp4_available,
)
from transformer_engine.pytorch import checkpoint as te_checkpoint
from transformer_engine.pytorch.distributed import (
    is_fp8_activation_recompute_enabled,
    in_fp8_activation_recompute_phase,
)
from transformer_engine.pytorch.cpp_extensions import general_gemm, general_grouped_gemm
from transformer_engine.pytorch.module import (
    layernorm_linear as layernorm_linear_impl,
    linear as linear_impl,
)
from transformer_engine.common import recipe
from transformer_engine.pytorch import DType
from utils import (
    ModelConfig,
    dtype_tols,
    recipe_id,
    reset_rng_states,
    skip_unsupported_backward_override,
)

# Only run FP8 tests on supported devices.
fp8_available, reason_for_no_fp8 = is_fp8_available(return_reason=True)
mxfp8_available, reason_for_no_mxfp8 = is_mxfp8_available(return_reason=True)
fp8_block_scaling_available = is_fp8_block_scaling_available()
nvfp4_available = is_nvfp4_available()

sm_80plus = get_device_compute_capability() >= (8, 0)

seed = 1234
# Reset RNG states.
reset_rng_states()

torch._dynamo.config.recompile_limit = 16


model_configs = {
    "small": ModelConfig(1, 128, 8, 16, num_layers=4),
    "126m": ModelConfig(1, 2048, 12, 64, num_layers=12),
}
model_configs_inference = {
    "126m": ModelConfig(1, 256, 12, 64, num_layers=12),
}
backends_inference = ["FlashAttention", "UnfusedAttention", "FusedAttention"]
module_inference = ["TransformerLayer", "MultiheadAttention"]
input_formats_inference = ["sbhd", "bshd"]

param_types = [torch.float32, torch.float16]
if is_bf16_available():  # bf16 requires sm_80 or higher
    param_types.append(torch.bfloat16)

batch_sizes = [1, 2]

all_boolean = [True, False]

# fp8_meta key written by FP8GlobalStateManager.copy_forward_fp8_meta_tensors_for_recompute
_FP8_RECOMPUTE_KEY = "global_fp8_buffer_pos_fwd_recompute"

all_activations = [
    "gelu",
    "geglu",
    "glu",
    "qgelu",
    "qgeglu",
    "relu",
    "reglu",
    "srelu",
    "sreglu",
    "silu",
    "swiglu",
]

all_normalizations = ["LayerNorm", "RMSNorm"]

mask_types = ["causal", "no_mask"]

NVTE_TEST_NVINSPECT_ENABLED = int(os.environ.get("NVTE_TEST_NVINSPECT_ENABLED", "0"))

if NVTE_TEST_NVINSPECT_ENABLED:
    # The numerics of all the layers should work the same,
    # when debug=True. I fed them with dummy feature
    # to prevent switching off debug, which can happen if
    # no feature is active.
    import nvdlfw_inspect.api as debug_api

    debug_api.initialize(
        os.environ["NVTE_TEST_NVINSPECT_CONFIG_FILE"],
        feature_dirs=os.environ["NVTE_TEST_NVINSPECT_FEATURE_DIRS"],
    )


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
    # if using RHT, we can only support bf16
    # check fp4_quant_fwd_inp, fp4_quant_fwd_weight, fp4_quant_bwd_grad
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
        # if not using RHT, we can add fp32 as well
    if not check_rht_usage(recipe):
        supported_input_dtypes.append(torch.float32)
    return supported_input_dtypes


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


def get_causal_attn_mask(sq: int) -> torch.Tensor:
    return torch.triu(torch.ones(sq, sq, device="cuda"), diagonal=1).bool()


def dtype_tols(dtype: torch.dtype) -> Dict[str, float]:
    """Estimated numerical error for a datatype

    Based on tolerances for torch.testing.assert_close.

    """
    if dtype == torch.float32:
        return dict(rtol=1.3e-6, atol=1e-5)
    if dtype == torch.float16:
        return dict(rtol=1e-3, atol=1e-5)
    if dtype == torch.bfloat16:
        return dict(rtol=1.6e-2, atol=1e-5)
    raise ValueError(f"Unsupported dtype ({dtype})")


def assert_allclose(
    l1: List[torch.Tensor], l2: List[torch.Tensor], atol: float = None, rtol: float = None
) -> bool:
    """Ensures two lists are equal."""
    assert len(l1) == len(l2), "Unequal number of outputs."
    for i, (t1, t2) in enumerate(zip(l1, l2)):
        tols = dtype_tols(t2.dtype)
        if rtol is not None:
            tols["rtol"] = rtol
        if atol is not None:
            tols["atol"] = atol
        result = torch.allclose(t1, t2, **tols)
        if not result:
            diff = torch.abs(t1 - t2)
            tol = tols["atol"] + (tols["rtol"] * torch.abs(t2))
            exceed_mask = diff > tol
            if exceed_mask.any():
                indices = torch.nonzero(exceed_mask, as_tuple=True)
                max_diff = diff[exceed_mask].max()
                max_idx = (diff[exceed_mask] == max_diff).nonzero(as_tuple=True)[0][0]
                max_location = [idx[max_idx].item() for idx in indices]
                msg = (
                    f"Outputs not close enough in tensor at idx={i}. "
                    f"Maximum difference at location {max_location} "
                    f"with {t1[exceed_mask][max_idx].item()} vs {t2[exceed_mask][max_idx].item()} "
                    f"(diff {max_diff.item()})."
                )
            raise AssertionError(msg)


@pytest.fixture(autouse=True)
def reset_global_fp8_state():
    yield
    FP8GlobalStateManager.reset()


@contextmanager
def _disable_bf16_reduced_precision_reduction():
    """TE disables cuBLASLt heuristics that store partial GEMM results in BF16.
    This is to ensure precision is kept. This affects older archs like L40.
    PyTorch does not do this by default, so we need to adjust PyTorch's
    settings here to match TE's increased precision here.
    """
    original_value = torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = original_value


@pytest.fixture(autouse=True)
def disable_bf16_reduced_precision_reduction():
    with _disable_bf16_reduced_precision_reduction():
        yield


@contextmanager
def _enable_tf32_matmul():
    original_value = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = True
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = original_value


@pytest.fixture(autouse=True)
def enable_tf32_matmul():
    with _enable_tf32_matmul():
        yield


class TorchScaledMaskedSoftmax(nn.Module):
    def __init__(self) -> None:
        super().__init__()

    def forward(
        self, inp: torch.Tensor, mask: torch.Tensor, scale: Optional[float] = None
    ) -> torch.Tensor:
        dtype = inp.dtype
        inp = inp.float()

        if scale is not None:
            inp = inp * scale
        mask_output = attention_mask_func(inp, mask) if mask is not None else inp

        probs = torch.nn.Softmax(dim=-1)(mask_output)
        probs = probs.to(dtype)
        return probs


class TorchDotProductAttention(torch.nn.Module):
    def __init__(
        self,
        kv_channels: int,
        attention_dropout: float = 0.0,
    ) -> None:
        super().__init__()

        self.norm_factor = math.sqrt(kv_channels)
        self.scale_mask_softmax = TorchScaledMaskedSoftmax()
        self.attention_dropout = torch.nn.Dropout(attention_dropout)

    def forward(
        self,
        query_layer: torch.Tensor,
        key_layer: torch.Tensor,
        value_layer: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        batch_size, seqlen = query_layer.shape[1], query_layer.shape[0]

        # [b, np, sq, sk]
        output_size = (
            query_layer.size(1),
            query_layer.size(2),
            query_layer.size(0),
            key_layer.size(0),
        )

        # [sq, b, np, hn] -> [sq, b * np, hn]
        query_layer = query_layer.reshape(output_size[2], output_size[0] * output_size[1], -1)
        # [sk, b, np, hn] -> [sk, b * np, hn]
        key_layer = key_layer.reshape(output_size[3], output_size[0] * output_size[1], -1)

        # preallocting result tensor: [b * np, sq, sk]
        matmul_result = torch.empty(
            output_size[0] * output_size[1],
            output_size[2],
            output_size[3],
            dtype=query_layer.dtype,
            device=torch.cuda.current_device(),
        )

        # Raw attention scores. [b * np, sq, sk]
        matmul_result = torch.baddbmm(
            matmul_result,
            query_layer.transpose(0, 1),  # [b * np, sq, hn]
            key_layer.transpose(0, 1).transpose(1, 2),  # [b * np, hn, sk]
            beta=0.0,
            alpha=(1.0 / self.norm_factor),
        )

        # change view to [b, np, sq, sk]
        attention_scores = matmul_result.view(*output_size)

        # attention scores and attention mask [b, np, sq, sk]
        attention_probs = self.scale_mask_softmax(attention_scores, attention_mask)
        attention_probs = self.attention_dropout(attention_probs)

        # value_layer -> context layer.
        # [sk, b, np, hn] --> [b, np, sq, hn]
        output_size = (
            value_layer.size(1),
            value_layer.size(2),
            query_layer.size(0),
            value_layer.size(3),
        )

        # change view [sk, b * np, hn]
        value_layer = value_layer.reshape(value_layer.size(0), output_size[0] * output_size[1], -1)

        # change view [b * np, sq, sk]
        attention_probs = attention_probs.view(output_size[0] * output_size[1], output_size[2], -1)

        # matmul: [b * np, sq, hn]
        context_layer = torch.bmm(attention_probs, value_layer.transpose(0, 1))

        # change view [b, np, sq, hn]
        context_layer = context_layer.view(*output_size)

        # [b, np, sq, hn] --> [sq, b, np, hn]
        context_layer = context_layer.permute(2, 0, 1, 3).contiguous()

        # [sq, b, np, hn] --> [sq, b, hp]
        context_layer = context_layer.view(seqlen, batch_size, -1)

        return context_layer


class TorchLayerNorm(nn.Module):
    def __init__(self, in_features: int, eps: float, zero_centered_gamma: bool):
        super().__init__()
        self.eps = eps
        self.in_features = in_features
        self.zero_centered_gamma = zero_centered_gamma

        initial_value = torch.ones(in_features) if zero_centered_gamma else torch.zeros(in_features)
        self.weight = nn.Parameter(initial_value)
        self.bias = nn.Parameter(torch.zeros(in_features))
        self.register_parameter("weight", self.weight)
        self.register_parameter("bias", self.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.weight if not self.zero_centered_gamma else 1 + self.weight
        w = w.to(torch.float32)
        b = self.bias.to(torch.float32)
        inp = x.to(torch.float32)
        out = torch.nn.functional.layer_norm(
            inp, (self.in_features,), weight=w, bias=b, eps=self.eps
        )
        return out.to(x.dtype)


# Adapted from https://github.com/bzhangGo/rmsnorm/blob/c6691f20ec0af4128c8159c903071f7575404295/rmsnorm_torch.py
class TorchRMSNorm(nn.Module):
    def __init__(self, in_features, zero_centered_gamma, eps=1e-5):
        super().__init__()

        self.eps = eps
        self.in_features = in_features
        self.zero_centered_gamma = zero_centered_gamma

        initial_value = torch.ones(in_features) if zero_centered_gamma else torch.zeros(in_features)
        self.weight = nn.Parameter(initial_value)
        self.register_parameter("weight", self.weight)

    def forward(self, x):
        norm_x2 = torch.sum(x.float() ** 2, dim=-1, keepdim=True)
        d_x = self.in_features

        rms_x2 = norm_x2 / d_x + self.eps
        r_rms_x = rms_x2 ** (-1.0 / 2)
        x_normed = x * r_rms_x

        w = self.weight.float()
        if self.zero_centered_gamma:
            w = 1 + w
        return (w * x_normed).to(x.dtype)


class TorchLayerNormLinear(nn.Module):
    def __init__(
        self,
        in_features: int,
        out_features: int,
        eps: float,
        normalization: str = "LayerNorm",
        zero_centered_gamma: bool = False,
        bias: bool = True,
    ):
        super().__init__()
        if normalization == "LayerNorm":
            self.layernorm = TorchLayerNorm(
                in_features, eps=eps, zero_centered_gamma=zero_centered_gamma
            )
        elif normalization == "RMSNorm":
            self.layernorm = TorchRMSNorm(
                in_features, eps=eps, zero_centered_gamma=zero_centered_gamma
            )
        else:
            raise RuntimeError("Unsupported normalization")

        self.linear = nn.Linear(in_features, out_features, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(self.layernorm(x))


class TorchMHA(nn.Module):
    def __init__(self, hidden_size: int, num_attention_heads: int):
        super().__init__()
        self.mhsa = nn.MultiheadAttention(
            embed_dim=hidden_size,
            num_heads=num_attention_heads,
            dropout=0.1,
            bias=True,
            batch_first=False,
        )

    def forward(self, x, attention_mask=None):
        output = self.mhsa(x, x, x, attn_mask=attention_mask, need_weights=False)
        if isinstance(output, tuple):
            output = output[0]
        return output


class TorchQuickGELU(nn.Module):
    def forward(self, input: torch.Tensor) -> torch.Tensor:
        return input * torch.sigmoid(1.702 * input)


class TorchSquaredRELU(nn.Module):
    def forward(self, input: torch.Tensor) -> torch.Tensor:
        return (input > 0) * input * input


_supported_act = {
    "gelu": nn.GELU(approximate="tanh"),
    "geglu": nn.GELU(approximate="tanh"),
    "glu": nn.Sigmoid(),
    "qgelu": TorchQuickGELU(),
    "qgeglu": TorchQuickGELU(),
    "relu": nn.ReLU(),
    "reglu": nn.ReLU(),
    "srelu": TorchSquaredRELU(),
    "sreglu": TorchSquaredRELU(),
    "silu": nn.SiLU(),
    "swiglu": nn.SiLU(),
}


class TorchGLU(nn.Module):
    def __init__(self, activation: str):
        super().__init__()
        self.act = _supported_act[activation]

    def forward(self, x):
        shape = x.size(-1)
        a = x[..., : shape // 2]
        b = x[..., (shape // 2) :]
        a = self.act(a)
        return a * b


class TorchLayerNormMLP(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        ffn_hidden_size: int,
        eps: float = 1e-5,
        activation="gelu",
        normalization: str = "LayerNorm",
        bias: bool = True,
    ):
        super().__init__()
        if normalization == "LayerNorm":
            self.ln = TorchLayerNorm(hidden_size, eps=eps, zero_centered_gamma=False)
        elif normalization == "RMSNorm":
            self.ln = TorchRMSNorm(hidden_size, eps=eps, zero_centered_gamma=False)
        else:
            raise RuntimeError("Unsupported normalization")
        if "glu" in activation:
            fc1_output_features = 2 * ffn_hidden_size
            self.gelu = TorchGLU(activation)
        else:
            fc1_output_features = ffn_hidden_size
            self.gelu = _supported_act[activation]

        self.fc1 = nn.Linear(hidden_size, fc1_output_features, bias=bias)
        self.fc2 = nn.Linear(ffn_hidden_size, hidden_size, bias=bias)

    def forward(self, x):
        t = self.gelu(self.fc1(self.ln(x)))
        return self.fc2(t)


class TorchGPT(nn.Module):
    def __init__(
        self, hidden_size: int, eps: float, num_attention_heads: int, parallel_attention_mlp: bool
    ):
        super().__init__()
        self.ln = nn.LayerNorm(hidden_size, eps=eps)
        self.causal_attn = TorchMHA(hidden_size, num_attention_heads)
        self.ln_mlp = TorchLayerNormMLP(hidden_size, 4 * hidden_size, eps)
        self.parallel_attention_mlp = parallel_attention_mlp

    def forward(
        self,
        x: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        a = self.ln(x)
        b = self.causal_attn(a, attention_mask)
        if self.parallel_attention_mlp:
            n = self.ln_mlp(x)
            x = x + nn.functional.dropout(b + n, p=0.1, training=self.training)
        else:
            x = x + nn.functional.dropout(b, p=0.1, training=self.training)
            n = self.ln_mlp(x)
            x = x + nn.functional.dropout(n, p=0.1, training=self.training)
        return x


def _test_e2e_selective_recompute(
    bs, dtype, config, fp8, recipe, fp8_model_params=False, recompute=False
):
    reset_rng_states()
    FP8GlobalStateManager.reset()

    sigma = 0.023
    init_method = init_method_normal(sigma)
    output_layer_init_method = scaled_init_method_normal(sigma, config.num_layers)

    with quantized_model_init(enabled=fp8 and fp8_model_params, recipe=recipe):
        block = TransformerLayer(
            config.hidden_size,
            4 * config.hidden_size,
            config.num_heads,
            layernorm_epsilon=config.eps,
            init_method=init_method,
            output_layer_init_method=output_layer_init_method,
            hidden_dropout=0.1,
            attention_dropout=0.1,
            kv_channels=config.kv_channels,
            apply_residual_connection_post_layernorm=False,
            output_layernorm=False,
            params_dtype=dtype,
            fuse_qkv_params=True,
            device="cuda",
        )

    te_inp_hidden_states = torch.randn(
        (config.max_seqlen_q, bs, config.hidden_size),
        dtype=dtype,
        device="cuda",
        requires_grad=True,
    )
    te_inp_hidden_states.retain_grad()
    te_inp_attn_mask = get_causal_attn_mask(config.max_seqlen_q)

    with autocast(enabled=fp8, recipe=recipe):
        te_out = block(
            te_inp_hidden_states,
            attention_mask=te_inp_attn_mask,
            checkpoint_core_attention=recompute,
        )
    loss = te_out.sum()
    loss.backward()
    torch.cuda.synchronize()

    outputs = [te_out, te_inp_hidden_states.grad]
    for p in block.parameters():
        if p.requires_grad:
            outputs.append(p.grad)
    return outputs


@pytest.mark.parametrize("dtype", param_types)
@pytest.mark.parametrize("bs", batch_sizes)
@pytest.mark.parametrize("model", ["126m"])
@pytest.mark.parametrize("fp8", all_boolean)
@pytest.mark.parametrize("recipe", fp8_recipes, ids=recipe_id)
@pytest.mark.parametrize("fp8_model_params", all_boolean)
def test_gpt_selective_activation_recompute(dtype, bs, model, fp8, recipe, fp8_model_params):
    if fp8_model_params and NVTE_TEST_NVINSPECT_ENABLED:
        pytest.skip("FP8 parameters are not supported in debug mode.")
    if fp8 or fp8_model_params:
        skip_unsupported_backward_override(
            "transformer_layer", recipe, getattr(recipe, "backward_override", None)
        )
    if fp8 and recipe.nvfp4():
        if dtype not in get_nvfp4_inp_supported_dtypes(recipe, dtype):
            pytest.skip(
                f"Input dtype {dtype} not supported for NVFP4 Recipe {recipe.__class__.__name__}"
            )

    config = model_configs[model]

    outputs = _test_e2e_selective_recompute(
        bs, dtype, config, fp8, recipe, fp8_model_params, recompute=False
    )
    outputs_recompute = _test_e2e_selective_recompute(
        bs, dtype, config, fp8, recipe, fp8_model_params, recompute=True
    )

    # Check that results match
    tols = dtype_tols(dtype)
    if dtype in (torch.float16, torch.bfloat16):
        tols["atol"] = 1e-4
    if fp8 or fp8_model_params:
        tols.update(dict(rtol=0.125, atol=0.0675))

    for i, (ref, test) in enumerate(zip(outputs, outputs_recompute)):
        torch.testing.assert_close(
            test,
            ref,
            msg=f"Mismatch in tensor {i}",
            **tols,
        )


def _test_e2e_full_recompute(
    bs,
    dtype,
    config,
    fp8,
    recipe,
    fp8_model_params=False,
    recompute=False,
    use_reentrant=True,
    inner_autocast=False,
):
    reset_rng_states()
    FP8GlobalStateManager.reset()

    sigma = 0.023
    init_method = init_method_normal(sigma)
    output_layer_init_method = scaled_init_method_normal(sigma, config.num_layers)

    with quantized_model_init(enabled=fp8 and fp8_model_params, recipe=recipe):
        block = TransformerLayer(
            config.hidden_size,
            4 * config.hidden_size,
            config.num_heads,
            layernorm_epsilon=config.eps,
            init_method=init_method,
            output_layer_init_method=output_layer_init_method,
            hidden_dropout=0.1,
            attention_dropout=0.1,
            kv_channels=config.kv_channels,
            apply_residual_connection_post_layernorm=False,
            output_layernorm=False,
            params_dtype=dtype,
            fuse_qkv_params=True,
            device="cuda",
        )

    te_inp_hidden_states = torch.randn(
        (config.max_seqlen_q, bs, config.hidden_size),
        dtype=dtype,
        device="cuda",
        requires_grad=use_reentrant,
    )
    if use_reentrant:
        te_inp_hidden_states.retain_grad()
    te_inp_attn_mask = get_causal_attn_mask(config.max_seqlen_q)

    forward = block
    if inner_autocast:

        def forward(*args, **kwargs):
            with autocast(enabled=fp8, recipe=recipe):
                return block(*args, **kwargs)

    with autocast(enabled=fp8 and not inner_autocast, recipe=recipe):
        if recompute:
            te_out = te_checkpoint(
                forward,
                te_inp_hidden_states,
                attention_mask=te_inp_attn_mask,
                checkpoint_core_attention=False,
                distribute_saved_activations=False,
                tp_group=None,
                use_reentrant=use_reentrant,
            )
        else:
            te_out = forward(
                te_inp_hidden_states,
                attention_mask=te_inp_attn_mask,
                checkpoint_core_attention=False,
            )
    loss = te_out.sum()
    loss.backward()
    torch.cuda.synchronize()

    outputs = [te_out]
    names = ["output"]
    if use_reentrant:
        outputs.append(te_inp_hidden_states.grad)
        names.append("input")
    for name, p in block.named_parameters():
        if p.requires_grad:
            outputs.append(p.grad)
            names.append(name)

    return outputs, names


@pytest.mark.parametrize("dtype", param_types)
@pytest.mark.parametrize("bs", batch_sizes)
@pytest.mark.parametrize("model", ["126m"])
@pytest.mark.parametrize("fp8", all_boolean)
@pytest.mark.parametrize("recipe", fp8_recipes, ids=recipe_id)
@pytest.mark.parametrize("fp8_model_params", all_boolean)
@pytest.mark.parametrize("use_reentrant", all_boolean)
def test_gpt_full_activation_recompute(
    dtype, bs, model, fp8, recipe, fp8_model_params, use_reentrant
):
    if fp8_model_params and NVTE_TEST_NVINSPECT_ENABLED:
        pytest.skip("FP8 parameters are not supported in debug mode.")
    if fp8 or fp8_model_params:
        skip_unsupported_backward_override(
            "transformer_layer", recipe, getattr(recipe, "backward_override", None)
        )
    if fp8 and recipe.nvfp4():
        if dtype not in get_nvfp4_inp_supported_dtypes(recipe, dtype):
            pytest.skip(
                f"Input dtype {dtype} not supported for NVFP4 Recipe {recipe.__class__.__name__}"
            )

    config = model_configs[model]

    if not use_reentrant:
        # Non-reentrant checkpoint becomes non-deterministic with bias+GELU fusion
        os.environ["NVTE_BIAS_GELU_NVFUSION"] = "0"

    outputs, names = _test_e2e_full_recompute(
        bs,
        dtype,
        config,
        fp8,
        recipe,
        fp8_model_params,
        recompute=False,
        use_reentrant=use_reentrant,
    )
    outputs_recompute, _ = _test_e2e_full_recompute(
        bs,
        dtype,
        config,
        fp8,
        recipe,
        fp8_model_params,
        recompute=True,
        use_reentrant=use_reentrant,
    )

    if not use_reentrant:
        # Reset bias+GELU fusion flag to avoid contaminating other tests
        del os.environ["NVTE_BIAS_GELU_NVFUSION"]

    # Check that results match
    tols = dtype_tols(dtype)
    if dtype in (torch.float16, torch.bfloat16):
        tols["atol"] = 1e-3
    if fp8 or fp8_model_params:
        tols.update(dict(rtol=0.125, atol=0.0675))
    for i, (ref, test) in enumerate(zip(outputs, outputs_recompute)):
        torch.testing.assert_close(
            test,
            ref,
            msg=f"Mismatch in tensor {i}",
            **tols,
        )


@pytest.mark.skipif(not fp8_available, reason=reason_for_no_fp8)
@pytest.mark.parametrize("use_reentrant", all_boolean)
def test_gpt_full_activation_recompute_with_inner_autocast(use_reentrant, monkeypatch):
    """Check recompute numerics when FP8 autocast starts inside the checkpointed callable."""
    if not use_reentrant:
        # Non-reentrant checkpoint becomes non-deterministic with bias+GELU fusion.
        monkeypatch.setenv("NVTE_BIAS_GELU_NVFUSION", "0")

    dtype = torch.bfloat16
    fp8_recipe = recipe.DelayedScaling(fp8_format=recipe.Format.HYBRID)
    config = model_configs["126m"]

    # Reference also opens the autocast inside the callable, so the only difference
    # between the two runs is activation recompute.
    outputs, names = _test_e2e_full_recompute(
        1,
        dtype,
        config,
        True,
        fp8_recipe,
        recompute=False,
        use_reentrant=use_reentrant,
        inner_autocast=True,
    )

    # Before the fix, phase 1 skipped the stash while the recompute still restored it, which
    # surfaced as a KeyError on the recompute buffer lookup. Count both sides to pin that down.
    stash_counts, restore_counts = {}, {}
    stash_fn = FP8GlobalStateManager.copy_forward_fp8_meta_tensors_for_recompute
    restore_fn = FP8GlobalStateManager.get_old_fp8_meta_tensors_for_recompute

    def record_stash(fp8_meta):
        stash_fn(fp8_meta)
        if _FP8_RECOMPUTE_KEY in fp8_meta:
            stash_counts[id(fp8_meta)] = stash_counts.get(id(fp8_meta), 0) + 1

    def record_restore(fp8_meta):
        # The restore site is not gated on delayed scaling, but only delayed scaling stashes.
        if not fp8_meta["recipe"].delayed():
            restore_fn(fp8_meta)
            return
        key = id(fp8_meta)
        assert key in stash_counts, "Recompute restored a scale that was never stashed"
        restore_counts[key] = restore_counts.get(key, 0) + 1
        restore_fn(fp8_meta)

    monkeypatch.setattr(
        FP8GlobalStateManager,
        "copy_forward_fp8_meta_tensors_for_recompute",
        staticmethod(record_stash),
    )
    monkeypatch.setattr(
        FP8GlobalStateManager,
        "get_old_fp8_meta_tensors_for_recompute",
        staticmethod(record_restore),
    )

    outputs_recompute, _ = _test_e2e_full_recompute(
        1,
        dtype,
        config,
        True,
        fp8_recipe,
        recompute=True,
        use_reentrant=use_reentrant,
        inner_autocast=True,
    )

    assert stash_counts, "No FP8 module stashed a forward scale for the recompute phase"
    assert restore_counts == stash_counts, "Stash and restore of forward scales are unbalanced"

    for name, ref, test in zip(names, outputs, outputs_recompute):
        torch.testing.assert_close(
            test,
            ref,
            msg=f"Mismatch in tensor {name}",
            rtol=0.125,
            atol=0.0675,
        )


def _checkpointed_linear_backward(body, use_reentrant, *layers):
    """Run a checkpointed callable end to end and check the gradients are finite."""
    inp = torch.randn(16, 16, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = te_checkpoint(body, inp, use_reentrant=use_reentrant)
        loss = out.float().sum()
    loss.backward()
    torch.cuda.synchronize()

    assert torch.isfinite(loss)
    assert inp.grad is not None and torch.isfinite(inp.grad).all()
    for layer in layers:
        assert layer.weight.grad is not None
        assert torch.isfinite(layer.weight.grad).all()


def _assert_fp8_recompute_state_drained(*layers):
    """Check that each module consumed its stash and restored its live scale."""
    recompute_buffer = FP8GlobalStateManager.quantization_state.fp8_tensors_recompute_buffer
    assert len(recompute_buffer) == len(layers)
    for layer in layers:
        assert _FP8_RECOMPUTE_KEY in layer.fp8_meta
        assert len(recompute_buffer[layer.fp8_meta[_FP8_RECOMPUTE_KEY]]) == 0
        assert "updated_scale_fwd" in layer.fp8_meta
        assert torch.equal(
            layer.fp8_meta["scaling_fwd"].scale,
            layer.fp8_meta["updated_scale_fwd"],
        )


@pytest.mark.skipif(not fp8_available, reason=reason_for_no_fp8)
@pytest.mark.parametrize("use_reentrant", all_boolean)
def test_checkpoint_inner_autocast_is_an_fp8_recompute_region(use_reentrant):
    """An FP8 autocast opened inside a checkpointed callable is an FP8 recompute region."""
    FP8GlobalStateManager.reset()
    fp8_recipe = recipe.DelayedScaling(fp8_format=recipe.Format.HYBRID)
    layer = Linear(16, 16, bias=False, params_dtype=torch.float32).cuda()

    observed = []

    def body(value):
        outside = is_fp8_activation_recompute_enabled()
        with autocast(enabled=True, recipe=fp8_recipe):
            observed.append(
                (
                    outside,
                    is_fp8_activation_recompute_enabled(),
                    in_fp8_activation_recompute_phase(),
                )
            )
            return layer(value)

    _checkpointed_linear_backward(body, use_reentrant, layer)

    # One entry for the checkpointed forward, one for the recompute during backward. The
    # query is only an FP8 recompute region inside the autocast, in both phases.
    assert observed == [(False, True, False), (False, True, True)]


@pytest.mark.skipif(not fp8_available, reason=reason_for_no_fp8)
@pytest.mark.parametrize("use_reentrant", all_boolean)
def test_checkpoint_with_mixed_fp8_regions_saves_only_fp8_recompute_state(use_reentrant):
    """Only the inner FP8 region of a mixed checkpoint saves recompute metadata."""
    FP8GlobalStateManager.reset()
    fp8_recipe = recipe.DelayedScaling(fp8_format=recipe.Format.HYBRID)
    non_fp8_layer = Linear(16, 16, bias=False, params_dtype=torch.float32).cuda()
    fp8_layer = Linear(16, 16, bias=False, params_dtype=torch.float32).cuda()

    def body(value):
        value = non_fp8_layer(value)
        with autocast(enabled=True, recipe=fp8_recipe):
            return fp8_layer(value)

    _checkpointed_linear_backward(body, use_reentrant, non_fp8_layer, fp8_layer)

    assert _FP8_RECOMPUTE_KEY not in non_fp8_layer.fp8_meta
    assert _FP8_RECOMPUTE_KEY in fp8_layer.fp8_meta


@pytest.mark.skipif(not fp8_available, reason=reason_for_no_fp8)
@pytest.mark.parametrize("use_reentrant", all_boolean)
@pytest.mark.parametrize("recompute_training", all_boolean)
def test_checkpoint_eval_module_balances_fp8_recompute_state(recompute_training, use_reentrant):
    """An eval module must stash metadata for the recompute forward."""
    FP8GlobalStateManager.reset()
    fp8_recipe = recipe.DelayedScaling(fp8_format=recipe.Format.HYBRID)
    layer = Linear(16, 16, bias=False, params_dtype=torch.float32).cuda().eval()

    def body(value):
        with autocast(enabled=True, recipe=fp8_recipe):
            # Exercise an intermediate input whose grad state differs between the
            # reentrant and non-reentrant checkpoint forward implementations.
            return layer(value * 2)

    inp = torch.randn(16, 16, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        loss = te_checkpoint(body, inp, use_reentrant=use_reentrant).float().sum()

    layer.train(recompute_training)
    loss.backward()
    torch.cuda.synchronize()

    assert inp.grad is not None and torch.isfinite(inp.grad).all()
    assert layer.weight.grad is not None and torch.isfinite(layer.weight.grad).all()
    _assert_fp8_recompute_state_drained(layer)


@pytest.mark.skipif(not fp8_available, reason=reason_for_no_fp8)
def test_checkpoint_without_autograd_does_not_accumulate_recompute_stashes():
    """Checkpoint calls without autograd must not leave unreachable metadata."""
    FP8GlobalStateManager.reset()
    fp8_recipe = recipe.DelayedScaling(fp8_format=recipe.Format.HYBRID)
    layer = Linear(16, 16, bias=False, params_dtype=torch.float32).cuda()
    inp = torch.randn(16, 16, device="cuda", dtype=torch.bfloat16)
    observed = []

    def body(value):
        with autocast(enabled=True, recipe=fp8_recipe):
            observed.append(
                (
                    is_fp8_activation_recompute_enabled(),
                    in_fp8_activation_recompute_phase(),
                )
            )
            return layer(value)

    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for _ in range(3):
            out = te_checkpoint(body, inp)
            assert torch.isfinite(out).all()

    recompute_buffer = FP8GlobalStateManager.quantization_state.fp8_tensors_recompute_buffer
    assert _FP8_RECOMPUTE_KEY not in layer.fp8_meta
    assert all(len(stashed) == 0 for stashed in recompute_buffer)
    assert observed == [(False, False)] * 3


@pytest.mark.skipif(not fp8_available, reason=reason_for_no_fp8)
def test_reentrant_checkpoint_without_grad_input_does_not_stash_fp8_metadata():
    """A reentrant checkpoint that cannot receive backward must not save recompute state."""
    FP8GlobalStateManager.reset()
    fp8_recipe = recipe.DelayedScaling(fp8_format=recipe.Format.HYBRID)
    layer = Linear(16, 16, bias=False, params_dtype=torch.float32).cuda()
    observed = []

    def body(value):
        with autocast(enabled=True, recipe=fp8_recipe):
            observed.append(
                (
                    is_fp8_activation_recompute_enabled(),
                    in_fp8_activation_recompute_phase(),
                )
            )
            return layer(value)

    inp = torch.randn(16, 16, device="cuda", dtype=torch.bfloat16)
    with torch.enable_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for _ in range(3):
            out = te_checkpoint(body, inp, use_reentrant=True)
            assert torch.isfinite(out).all()
            assert not out.requires_grad

    assert _FP8_RECOMPUTE_KEY not in layer.fp8_meta
    assert not FP8GlobalStateManager.quantization_state.fp8_tensors_recompute_buffer
    assert observed == [(False, False)] * 3

    valid_inp = torch.randn(
        16,
        16,
        device="cuda",
        dtype=torch.bfloat16,
        requires_grad=True,
    )
    with torch.autocast("cuda", dtype=torch.bfloat16):
        loss = te_checkpoint(body, valid_inp, use_reentrant=True).float().sum()
    loss.backward()
    torch.cuda.synchronize()

    assert valid_inp.grad is not None and torch.isfinite(valid_inp.grad).all()
    assert layer.weight.grad is not None and torch.isfinite(layer.weight.grad).all()
    assert observed[-2:] == [(True, False), (True, True)]
    _assert_fp8_recompute_state_drained(layer)


@pytest.mark.skipif(not fp8_available, reason=reason_for_no_fp8)
def test_ineligible_reentrant_checkpoint_preserves_outer_recompute_context():
    """An inner checkpoint without grad inputs must inherit its outer recompute phase."""
    FP8GlobalStateManager.reset()
    fp8_recipe = recipe.DelayedScaling(fp8_format=recipe.Format.HYBRID)
    inner = Linear(16, 16, bias=False, params_dtype=torch.float32).cuda()
    tail = Linear(16, 16, bias=False, params_dtype=torch.float32).cuda()
    observed = []

    def inner_body(value):
        observed.append(
            (
                is_fp8_activation_recompute_enabled(),
                in_fp8_activation_recompute_phase(),
            )
        )
        return inner(value)

    def outer_body(value):
        with autocast(enabled=True, recipe=fp8_recipe):
            inner_out = te_checkpoint(inner_body, value.detach(), use_reentrant=True)
            return tail(value + inner_out)

    inp = torch.randn(16, 16, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        loss = te_checkpoint(outer_body, inp, use_reentrant=False).float().sum()
    loss.backward()
    torch.cuda.synchronize()

    assert observed == [(True, False), (True, True)]
    assert inp.grad is not None and torch.isfinite(inp.grad).all()
    assert inner.weight.grad is None
    assert tail.weight.grad is not None and torch.isfinite(tail.weight.grad).all()
    _assert_fp8_recompute_state_drained(inner, tail)


@pytest.mark.skipif(not fp8_available, reason=reason_for_no_fp8)
def test_checkpoint_without_autograd_preserves_forward_context():
    """The direct path must preserve a context that explicitly enables gradients."""
    FP8GlobalStateManager.reset()
    fp8_recipe = recipe.DelayedScaling(fp8_format=recipe.Format.HYBRID)
    layer = Linear(16, 16, bias=False, params_dtype=torch.float32).cuda().eval()
    inp = torch.randn(16, 16, device="cuda", dtype=torch.bfloat16, requires_grad=True)

    def body(value):
        with autocast(enabled=True, recipe=fp8_recipe):
            return layer(value)

    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        out = te_checkpoint(
            body,
            inp,
            context_fn=lambda: (torch.enable_grad(), nullcontext()),
        )

    assert out.requires_grad
    out.float().sum().backward()
    torch.cuda.synchronize()
    assert inp.grad is not None and torch.isfinite(inp.grad).all()
    assert layer.weight.grad is not None and torch.isfinite(layer.weight.grad).all()
    recompute_buffer = FP8GlobalStateManager.quantization_state.fp8_tensors_recompute_buffer
    assert _FP8_RECOMPUTE_KEY not in layer.fp8_meta
    assert all(len(stashed) == 0 for stashed in recompute_buffer)


def _collect_bwd_fp8_scales(model: nn.Module) -> List[Tuple[str, torch.Tensor]]:
    """Return cloned CPU backward FP8 scale tensors for all delayed-scaling submodules."""
    scales = []
    for name, submodule in model.named_modules():
        fp8_meta = getattr(submodule, "fp8_meta", None)
        if fp8_meta is not None and "scaling_bwd" in fp8_meta:
            scales.append((name, fp8_meta["scaling_bwd"].scale.detach().clone().cpu()))
    return scales


def _run_multistep_delayed_scaling_recompute(
    model_builder,
    input_shape: Tuple[int, ...],
    dtype: torch.dtype,
    steps: int,
    forward_fn,
    backward_inside_autocast: bool = False,
) -> List[Dict[str, object]]:
    """Run multiple DelayedScaling forward/backward steps and record outputs, grads, and scales."""
    reset_rng_states()
    FP8GlobalStateManager.reset()

    fp8_recipe = recipe.DelayedScaling(fp8_format=recipe.Format.HYBRID)
    model = model_builder()
    records = []

    for _ in range(steps):
        model.zero_grad(set_to_none=True)
        inp = torch.randn(input_shape, dtype=dtype, device="cuda", requires_grad=True)
        grad_out = torch.randn_like(inp)

        with autocast(enabled=True, recipe=fp8_recipe):
            out = forward_fn(model, inp)
            if backward_inside_autocast:
                out.backward(grad_out)
        if not backward_inside_autocast:
            out.backward(grad_out)
        torch.cuda.synchronize()

        param_grads = {
            name: param.grad.detach().clone()
            for name, param in model.named_parameters()
            if param.requires_grad and param.grad is not None
        }
        records.append(
            {
                "out": out.detach().clone(),
                "x_grad": inp.grad.detach().clone(),
                "param_grads": param_grads,
                "bwd_scales": _collect_bwd_fp8_scales(model),
            }
        )

    return records


def _assert_multistep_recompute_bwd_scale_parity(
    ref_records: List[Dict[str, object]],
    ckpt_records: List[Dict[str, object]],
    dtype: torch.dtype,
) -> None:
    """Assert backward FP8 scales update and stay aligned with non-checkpointed execution."""
    assert len(ref_records) == len(ckpt_records) >= 2
    tols = dtype_tols(dtype)

    for step_idx, (ref, ckpt) in enumerate(zip(ref_records, ckpt_records)):
        ref_scales = ref["bwd_scales"]
        ckpt_scales = ckpt["bwd_scales"]
        assert ref_scales, f"No scaling_bwd metadata found at step {step_idx}"
        assert [name for name, _ in ckpt_scales] == [name for name, _ in ref_scales]

        updated_submodules = 0
        for (name, ref_scale), (_, ckpt_scale) in zip(ref_scales, ckpt_scales):
            ref_updated = not torch.equal(ref_scale, torch.ones_like(ref_scale))
            if ref_updated:
                updated_submodules += 1
                assert not torch.equal(ckpt_scale, torch.ones_like(ckpt_scale)), (
                    f"Step {step_idx}: scaling_bwd.scale for '{name}' stayed at initial 1.0 "
                    "under activation recompute"
                )
            torch.testing.assert_close(
                ckpt_scale,
                ref_scale,
                rtol=0,
                atol=0,
                msg=f"Step {step_idx}: scaling_bwd.scale mismatch for '{name}'",
            )
        assert (
            updated_submodules > 0
        ), f"Step {step_idx}: no submodule updated scaling_bwd.scale from initial 1.0"

        torch.testing.assert_close(
            ckpt["out"],
            ref["out"],
            msg=f"Step {step_idx}: output mismatch under activation recompute",
            **tols,
        )
        torch.testing.assert_close(
            ckpt["x_grad"],
            ref["x_grad"],
            msg=f"Step {step_idx}: input grad mismatch under activation recompute",
            **tols,
        )
        assert ckpt["param_grads"].keys() == ref["param_grads"].keys()
        for param_name, ref_grad in ref["param_grads"].items():
            torch.testing.assert_close(
                ckpt["param_grads"][param_name],
                ref_grad,
                msg=f"Step {step_idx}: param '{param_name}' grad mismatch under recompute",
                **tols,
            )


@pytest.mark.skipif(not fp8_available, reason=reason_for_no_fp8)
@pytest.mark.parametrize(
    "module_name", ["Linear", "LayerNormLinear", "LayerNormMLP", "TransformerLayer"]
)
@pytest.mark.parametrize(
    "dtype",
    [torch.float32, torch.bfloat16] if is_bf16_available() else [torch.float32],
    ids=lambda d: str(d).split(".")[-1],
)
@pytest.mark.parametrize("use_reentrant", all_boolean)
def test_activation_recompute_delayed_scaling_bwd_scale_update(
    module_name, dtype, use_reentrant, monkeypatch
):
    """Verify multi-step DelayedScaling updates scaling_bwd under te.checkpoint.

    A single iteration starts with scale=1.0 on both checkpointed and non-checkpointed
    paths; running multiple iterations checks that backward scale updates take effect
    and keep outputs and gradients aligned on subsequent steps.
    """
    if not use_reentrant:
        # Non-reentrant checkpoint becomes non-deterministic with bias+GELU fusion.
        monkeypatch.setenv("NVTE_BIAS_GELU_NVFUSION", "0")

    hidden_size = 128

    def build_model():
        if module_name == "Linear":
            return Linear(hidden_size, hidden_size, params_dtype=dtype).cuda()
        if module_name == "LayerNormLinear":
            return LayerNormLinear(hidden_size, hidden_size, params_dtype=dtype).cuda()
        if module_name == "LayerNormMLP":
            return LayerNormMLP(hidden_size, 4 * hidden_size, params_dtype=dtype).cuda()
        if module_name == "TransformerLayer":
            return TransformerLayer(
                hidden_size,
                4 * hidden_size,
                4,
                hidden_dropout=0.0,
                attention_dropout=0.0,
                fuse_qkv_params=True,
                params_dtype=dtype,
            ).cuda()
        raise ValueError(f"Unsupported module_name: {module_name}")

    input_shape = (16, 4, hidden_size) if module_name == "TransformerLayer" else (64, hidden_size)

    ref_records = _run_multistep_delayed_scaling_recompute(
        build_model,
        input_shape,
        dtype,
        steps=3,
        forward_fn=lambda model, inp: model(inp),
    )
    ckpt_records = _run_multistep_delayed_scaling_recompute(
        build_model,
        input_shape,
        dtype,
        steps=3,
        forward_fn=lambda model, inp: te_checkpoint(model, inp, use_reentrant=use_reentrant),
    )
    _assert_multistep_recompute_bwd_scale_parity(ref_records, ckpt_records, dtype)


@pytest.mark.skipif(not fp8_available, reason=reason_for_no_fp8)
@pytest.mark.parametrize("use_reentrant", all_boolean)
def test_multi_checkpoint_delayed_scaling_bwd_scale_update(use_reentrant, monkeypatch):
    """Verify multi-step DelayedScaling across multiple checkpointed layers in one autocast."""
    if not use_reentrant:
        monkeypatch.setenv("NVTE_BIAS_GELU_NVFUSION", "0")

    hidden_size = 128
    dtype = torch.bfloat16 if is_bf16_available() else torch.float32

    def build_model():
        return nn.ModuleList(
            [
                Linear(hidden_size, hidden_size, params_dtype=dtype),
                LayerNormLinear(hidden_size, hidden_size, params_dtype=dtype),
                LayerNormMLP(hidden_size, 4 * hidden_size, params_dtype=dtype),
            ]
        ).cuda()

    def run_ref(model, inp):
        out = inp
        for layer in model:
            out = layer(out)
        return out

    def run_ckpt(model, inp):
        out = inp
        for layer in model:
            out = te_checkpoint(layer, out, use_reentrant=use_reentrant)
        return out

    ref_records = _run_multistep_delayed_scaling_recompute(
        build_model,
        (64, hidden_size),
        dtype,
        steps=3,
        forward_fn=run_ref,
    )
    ckpt_records = _run_multistep_delayed_scaling_recompute(
        build_model,
        (64, hidden_size),
        dtype,
        steps=3,
        forward_fn=run_ckpt,
    )
    _assert_multistep_recompute_bwd_scale_parity(ref_records, ckpt_records, dtype)


@pytest.mark.skipif(not fp8_available, reason=reason_for_no_fp8)
@pytest.mark.parametrize("use_reentrant", all_boolean)
def test_activation_recompute_delayed_scaling_bwd_scale_inside_autocast(use_reentrant, monkeypatch):
    """Verify scaling_bwd updates when backward runs inside an active FP8 autocast.

    When backward executes while an outer autocast is active (autocast_depth >= 1),
    the recompute-phase autocast does not reset is_first_fp8_module, so the first
    checkpointed module relies on activation_recompute_forward preserving and
    restoring is_first_fp8_module across recomputation.
    """
    if not use_reentrant:
        monkeypatch.setenv("NVTE_BIAS_GELU_NVFUSION", "0")

    hidden_size = 128
    dtype = torch.bfloat16 if is_bf16_available() else torch.float32

    def build_model():
        return nn.ModuleList(
            [
                Linear(hidden_size, hidden_size, params_dtype=dtype),
                Linear(hidden_size, hidden_size, params_dtype=dtype),
            ]
        ).cuda()

    ref_records = _run_multistep_delayed_scaling_recompute(
        build_model,
        (64, hidden_size),
        dtype,
        steps=3,
        forward_fn=lambda model, inp: model[1](model[0](inp)),
        backward_inside_autocast=True,
    )
    ckpt_records = _run_multistep_delayed_scaling_recompute(
        build_model,
        (64, hidden_size),
        dtype,
        steps=3,
        forward_fn=lambda model, inp: model[1](
            te_checkpoint(model[0], inp, use_reentrant=use_reentrant)
        ),
        backward_inside_autocast=True,
    )
    _assert_multistep_recompute_bwd_scale_parity(ref_records, ckpt_records, dtype)


def _test_e2e_checkpointing_get_model(config, dtype):
    sigma = 0.023
    init_method = init_method_normal(sigma)
    output_layer_init_method = scaled_init_method_normal(sigma, config.num_layers)

    return TransformerLayer(
        config.hidden_size,
        4 * config.hidden_size,
        config.num_heads,
        layernorm_epsilon=config.eps,
        init_method=init_method,
        output_layer_init_method=output_layer_init_method,
        hidden_dropout=0.1,
        attention_dropout=0.1,
        kv_channels=config.kv_channels,
        apply_residual_connection_post_layernorm=False,
        output_layernorm=False,
        params_dtype=dtype,
        device="cuda",
    )


def _test_e2e_checkpointing(bs, dtype, config, checkpoint=False, steps=10, path="checkpoint.pt"):
    reset_rng_states()

    te_inp_hidden_states = torch.randn(
        (config.max_seqlen_q, bs, config.hidden_size),
        dtype=dtype,
        device="cuda",
        requires_grad=True,
    )
    te_inp_hidden_states.retain_grad()

    block = _test_e2e_checkpointing_get_model(config, dtype)

    for _ in range(steps // 2):
        te_out = block(
            te_inp_hidden_states,
            None,
        )
        loss = te_out.sum()
        loss.backward()

    if checkpoint:
        # This process is necessary so that we can start afresh with
        # a new model while erasing all internal state to ensure that
        # loading from a checkpoint gives bitwise identical results.
        # Since gradients are being accumulated, it is important to
        # restore them post loading the checkpoint.
        torch.save(block.state_dict(), path)

        param_grads = []
        for p in block.parameters():
            if p.requires_grad:
                param_grads.append(p.grad.clone())

        _cpu_rng_state = torch.get_rng_state()
        _cuda_rng_state = torch.cuda.get_rng_state()

        del block
        block = _test_e2e_checkpointing_get_model(config, dtype)
        loaded_state_dict = torch.load(path, weights_only=False)
        old_unsafe_extra_state = os.environ.get(UNSAFE_PICKLE_EXTRA_STATE_ENV)
        try:
            block.load_state_dict(loaded_state_dict)
        finally:
            if old_unsafe_extra_state is None:
                os.environ.pop(UNSAFE_PICKLE_EXTRA_STATE_ENV, None)
            else:
                os.environ[UNSAFE_PICKLE_EXTRA_STATE_ENV] = old_unsafe_extra_state
        torch.set_rng_state(_cpu_rng_state)
        torch.cuda.set_rng_state(_cuda_rng_state)

        for p in block.parameters():
            if p.requires_grad:
                p.grad = param_grads.pop(0)

        assert not param_grads, "Oops!"

    for _ in range(steps // 2):
        te_out = block(
            te_inp_hidden_states,
            None,
        )
        loss = te_out.sum()
        loss.backward()

    torch.cuda.synchronize()

    if os.path.exists(path):
        os.remove(path)

    outputs = [te_out, te_inp_hidden_states.grad]
    for p in block.parameters():
        if p.requires_grad:
            outputs.append(p.grad)
    return outputs


@pytest.mark.parametrize("dtype", param_types)
@pytest.mark.parametrize("bs", batch_sizes)
@pytest.mark.parametrize("model", ["126m"])
def test_gpt_checkpointing(dtype, bs, model):
    config = model_configs[model]
    outputs = _test_e2e_checkpointing(bs, dtype, config, checkpoint=False)
    outputs_checkpoint = _test_e2e_checkpointing(bs, dtype, config, checkpoint=True)

    # Check that results match
    tols = dtype_tols(dtype)
    if dtype in (torch.float16, torch.bfloat16):
        tols.update(dict(rtol=2e-2, atol=2e-3))
    for i, (ref, test) in enumerate(zip(outputs, outputs_checkpoint)):
        torch.testing.assert_close(
            test,
            ref,
            msg=f"Mismatch in tensor {i}",
            **tols,
        )


def _test_e2e_gpt_accuracy(block, bs, dtype, config):
    reset_rng_states()

    inp_hidden_states = torch.randn(
        (config.max_seqlen_q, bs, config.hidden_size),
        dtype=dtype,
        device="cuda",
        requires_grad=True,
    )
    inp_hidden_states.retain_grad()
    inp_attn_mask = get_causal_attn_mask(config.max_seqlen_q)

    out = block(inp_hidden_states, attention_mask=inp_attn_mask)
    loss = out.sum()
    loss.backward()

    torch.cuda.synchronize()
    outputs = [out, inp_hidden_states.grad]
    for p in block.parameters():
        if p.requires_grad:
            outputs.append(p.grad)
    return outputs


@pytest.mark.parametrize("dtype", param_types)
@pytest.mark.parametrize("bs", batch_sizes)
@pytest.mark.parametrize("model", ["small"])
@pytest.mark.parametrize("parallel_attention_mlp", all_boolean)
def test_gpt_accuracy(dtype, bs, model, parallel_attention_mlp):
    config = model_configs[model]

    te_gpt = TransformerLayer(
        hidden_size=config.hidden_size,
        ffn_hidden_size=4 * config.hidden_size,
        num_attention_heads=config.num_heads,
        layernorm_epsilon=config.eps,
        attention_dropout=0.1,
        hidden_dropout=0.1,
        params_dtype=dtype,
        fuse_qkv_params=True,
        qkv_weight_interleaved=False,
        parallel_attention_mlp=parallel_attention_mlp,
        device="cuda",
    ).eval()

    torch_gpt = (
        TorchGPT(
            config.hidden_size,
            config.eps,
            config.num_heads,
            parallel_attention_mlp=parallel_attention_mlp,
        )
        .to(dtype=dtype)
        .cuda()
        .eval()
    )

    # Share params
    with torch.no_grad():
        torch_gpt.ln.weight = Parameter(
            te_gpt.self_attention.layernorm_qkv.layer_norm_weight.clone()
        )
        torch_gpt.ln.bias = Parameter(te_gpt.self_attention.layernorm_qkv.layer_norm_bias.clone())
        torch_gpt.causal_attn.mhsa.in_proj_weight = Parameter(
            te_gpt.self_attention.layernorm_qkv.weight.clone()
        )
        torch_gpt.causal_attn.mhsa.in_proj_bias = Parameter(
            te_gpt.self_attention.layernorm_qkv.bias.clone()
        )
        torch_gpt.causal_attn.mhsa.out_proj.weight = Parameter(
            te_gpt.self_attention.proj.weight.clone()
        )
        torch_gpt.causal_attn.mhsa.out_proj.bias = Parameter(
            te_gpt.self_attention.proj.bias.clone()
        )
        torch_gpt.ln_mlp.ln.weight = Parameter(te_gpt.layernorm_mlp.layer_norm_weight.clone())
        torch_gpt.ln_mlp.ln.bias = Parameter(te_gpt.layernorm_mlp.layer_norm_bias.clone())
        torch_gpt.ln_mlp.fc1.weight = Parameter(te_gpt.layernorm_mlp.fc1_weight.clone())
        torch_gpt.ln_mlp.fc1.bias = Parameter(te_gpt.layernorm_mlp.fc1_bias.clone())
        torch_gpt.ln_mlp.fc2.weight = Parameter(te_gpt.layernorm_mlp.fc2_weight.clone())
        torch_gpt.ln_mlp.fc2.bias = Parameter(te_gpt.layernorm_mlp.fc2_bias.clone())

    te_outputs = _test_e2e_gpt_accuracy(te_gpt, bs, dtype, config)
    torch_outputs = _test_e2e_gpt_accuracy(torch_gpt, bs, dtype, config)

    atol = {
        torch.float32: 5e-3,
        torch.half: 5e-2,
        torch.bfloat16: 1e-1,
    }

    # Check output.
    assert_allclose(te_outputs[0], torch_outputs[0], atol[dtype])

    # Check gradients, only for small model
    if model == "small":
        atol[torch.float32] = 5e-2
        rtol = {
            torch.float32: 1e-2,
            torch.half: 1e-2,
            torch.bfloat16: 1e-2,
        }
        for te_output, torch_output in zip(te_outputs[1:], torch_outputs[1:]):
            assert_allclose(te_output, torch_output, atol[dtype], rtol[dtype])


def _test_mha_accuracy(block, bs, dtype, config, mask_type, te=True):
    reset_rng_states()

    inp_hidden_states = torch.randn(
        (config.max_seqlen_q, bs, config.hidden_size),
        dtype=dtype,
        device="cuda",
        requires_grad=True,
    )
    inp_hidden_states.retain_grad()
    inp_attn_mask = get_causal_attn_mask(config.max_seqlen_q) if mask_type == "causal" else None

    forward_kwargs = {}
    if te:
        forward_kwargs["attn_mask_type"] = mask_type
    forward_kwargs["attention_mask"] = inp_attn_mask

    out = block(inp_hidden_states, **forward_kwargs)
    loss = out.sum()
    loss.backward()

    torch.cuda.synchronize()
    outputs = [out, inp_hidden_states.grad]
    for p in block.parameters():
        if p.requires_grad:
            outputs.append(p.grad)
    return outputs


@pytest.mark.parametrize("dtype", param_types)
@pytest.mark.parametrize("bs", batch_sizes)
@pytest.mark.parametrize("model", ["small"])
@pytest.mark.parametrize("mask_type", mask_types)
def test_mha_accuracy(dtype, bs, model, mask_type):
    config = model_configs[model]

    te_mha = MultiheadAttention(
        config.hidden_size,
        config.num_heads,
        fuse_qkv_params=True,
        params_dtype=dtype,
        qkv_weight_interleaved=False,
        input_layernorm=False,
        device="cuda",
    ).eval()

    torch_mha = (
        TorchMHA(
            config.hidden_size,
            config.num_heads,
        )
        .to(dtype=dtype)
        .cuda()
        .eval()
    )

    # Share params
    with torch.no_grad():
        torch_mha.mhsa.in_proj_weight = Parameter(te_mha.qkv.weight.clone())
        torch_mha.mhsa.in_proj_bias = Parameter(te_mha.qkv.bias.clone())
        torch_mha.mhsa.out_proj.weight = Parameter(te_mha.proj.weight.clone())
        torch_mha.mhsa.out_proj.bias = Parameter(te_mha.proj.bias.clone())

    te_outputs = _test_mha_accuracy(te_mha, bs, dtype, config, mask_type, te=True)
    torch_outputs = _test_mha_accuracy(torch_mha, bs, dtype, config, mask_type, te=False)

    # Check output.
    if dtype == torch.float32:
        assert_allclose(te_outputs[0], torch_outputs[0], 5e-3)
    else:
        assert_allclose(te_outputs[0], torch_outputs[0], 5e-2)

    # Check gradients, only for small model
    if model == "small":
        atol = {
            torch.float32: 5e-2,
            torch.half: 5e-2,
            torch.bfloat16: 5e-2,
        }
        rtol = {
            torch.float32: 1e-2,
            torch.half: 1e-2,
            torch.bfloat16: 1e-2,
        }
        for te_output, torch_output in zip(te_outputs[1:], torch_outputs[1:]):
            assert_allclose(te_output, torch_output, atol[dtype], rtol[dtype])


def _test_granular_accuracy(block, bs, dtype, config, delay_wgrad_compute=False, recipe=None):
    reset_rng_states()
    fp8 = recipe is not None
    if fp8:
        FP8GlobalStateManager.reset()

    inp_hidden_states = torch.randn(
        (config.max_seqlen_q, bs, config.hidden_size),
        dtype=dtype,
        device="cuda",
        requires_grad=True,
    )
    inp_hidden_states.retain_grad()

    with autocast(enabled=fp8, recipe=recipe):
        out = block(inp_hidden_states)
        if isinstance(out, (List, Tuple)):
            out = out[0]
    loss = out.sum()
    loss.backward()
    if delay_wgrad_compute:
        block.backward_dw()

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


def _test_dpa_accuracy(block, bs, dtype, config):
    reset_rng_states()

    mask = torch.triu(
        torch.ones(config.max_seqlen_q, config.max_seqlen_kv, dtype=torch.bool, device="cuda"),
        diagonal=1,
    )
    query, key, value = [
        torch.randn(
            (config.max_seqlen_q, bs, config.num_heads, config.kv_channels),
            dtype=dtype,
            device="cuda",
            requires_grad=True,
        )
        for _ in range(3)
    ]

    query.retain_grad()
    key.retain_grad()
    value.retain_grad()

    out = block(query, key, value, attention_mask=mask)
    loss = out.sum()
    loss.backward()

    torch.cuda.synchronize()

    return [out, query.grad, key.grad, value.grad]


@pytest.mark.parametrize("dtype", param_types)
@pytest.mark.parametrize("bs", batch_sizes)
@pytest.mark.parametrize("model", ["126m"])
def test_dpa_accuracy(dtype, bs, model):
    config = model_configs[model]

    te_dpa = (
        DotProductAttention(
            config.num_heads,
            config.kv_channels,
            attention_dropout=0.0,  # disable dropout, FU uses rng differently
        )
        .to(dtype=dtype)
        .cuda()
    )

    torch_dpa = (
        TorchDotProductAttention(
            config.kv_channels,
            0.0,  # dropout
        )
        .to(dtype=dtype)
        .cuda()
    )

    te_outputs = _test_dpa_accuracy(te_dpa, bs, dtype, config)
    torch_outputs = _test_dpa_accuracy(torch_dpa, bs, dtype, config)

    # Check output.
    if dtype == torch.float32:
        assert_allclose(te_outputs[0], torch_outputs[0], 5e-3)
    else:
        assert_allclose(te_outputs[0], torch_outputs[0], 5e-2)

    for te_output, torch_output in zip(te_outputs[1:], torch_outputs[1:]):
        assert_allclose(te_output, torch_output, atol=5e-2, rtol=1e-2)


class TestReturnBiasModule(nn.Module):
    def __init__(self, mod, **kwargs):
        super().__init__()
        self.te_module = mod(**kwargs)
        self.return_bias = kwargs["return_bias"]
        self.bias = kwargs["bias"]

    def forward(self, x):
        if self.return_bias:
            out, bias = self.te_module(x)
            if self.bias:
                out = out + bias
            return out
        return self.te_module(x)


@pytest.mark.parametrize("dtype", param_types)
@pytest.mark.parametrize("bs", batch_sizes)
@pytest.mark.parametrize("model", ["small"])
@pytest.mark.parametrize("return_bias", all_boolean)
@pytest.mark.parametrize("bias", all_boolean)
def test_linear_accuracy(dtype, bs, model, return_bias, bias):
    config = model_configs[model]

    te_linear = TestReturnBiasModule(
        Linear,
        in_features=config.hidden_size,
        out_features=4 * config.hidden_size,
        params_dtype=dtype,
        return_bias=return_bias,
        bias=bias,
        device="cuda",
    )

    torch_linear = torch.nn.Linear(
        config.hidden_size,
        4 * config.hidden_size,
        bias=bias,
        device="cuda",
        dtype=dtype,
    )

    # Share params
    with torch.no_grad():
        torch_linear.weight = Parameter(te_linear.te_module.weight.clone())
        if bias:
            torch_linear.bias = Parameter(te_linear.te_module.bias.clone())

    te_outputs = _test_granular_accuracy(te_linear, bs, dtype, config)
    torch_outputs = _test_granular_accuracy(torch_linear, bs, dtype, config)

    # Check output.
    if model == "small":
        tolerance = 5e-3 if dtype == torch.float32 else 5e-2
        rtol = {
            torch.float32: 1.3e-6,
            torch.half: 1e-2,
            torch.bfloat16: 2e-2,
        }
        for te_output, torch_output in zip(te_outputs, torch_outputs):
            assert_allclose(te_output, torch_output, tolerance, rtol[dtype])


def _tight_linear_dims(recipe_obj) -> Tuple[int, int, int, int, int, int]:
    """Return tightest (M, N, K) for inference and training for a recipe.

    Constraints:
    - cuBLAS needs 16B-aligned leading dims: 16 elts for FP8, 32 for FP4.
    - Linear(K, N) fprop has lda=ldb=K, ldc=N (no M alignment needed).
    - Training adds wgrad/dgrad with lda/ldb/ldc spanning M, N, K -> all must be aligned.
    - Float8BlockScaling swizzle requires data_rows (first dim) % 4.
    - NVFP4 RHT requires input first dim % 16 (subsumed by 32-elt alignment for training).
    """
    if recipe_obj.delayed() or recipe_obj.float8_current_scaling():
        return (1, 16, 16, 16, 16, 16)
    if recipe_obj.mxfp8():
        # MXFP8 needs each scaling dim >= 32-element block size; K for fprop,
        # and M/N as well for wgrad/dgrad in training.
        return (1, 16, 32, 32, 32, 32)
    if recipe_obj.float8_block_scaling():
        # 1D block-scaled FP8 GEMM (native Hopper path) requires batch dim %8.
        return (8, 128, 128, 16, 128, 128)
    if recipe_obj.nvfp4():
        return (16, 32, 32, 32, 32, 32)
    raise ValueError(f"Unknown recipe: {recipe_obj.__class__.__name__}")


@pytest.mark.parametrize("recipe", fp8_recipes)
@pytest.mark.parametrize("inference", [True, False], ids=["inference", "training"])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32], ids=["bf16", "fp32"])
def test_linear_tight_dims(recipe, inference, dtype):
    """Compare te.Linear at each recipe's tightest supported dimensions with PyTorch.

    The reference uses quantize-dequantize versions of the input and weight to
    model the operands consumed by the low-precision GEMM.
    """
    if recipe.nvfp4():
        if dtype not in get_nvfp4_inp_supported_dtypes(recipe, dtype):
            pytest.skip(f"{dtype} not supported for this NVFP4 recipe")
        if not inference and recipe.fp4_quant_bwd_grad.random_hadamard_transform:
            # The reference baseline cannot express the Hadamard transform that
            # TE's wgrad GEMM applies to grad_output and input; their product is
            # grad^T · H^T · H · x which is only ≈ grad^T · x after quantization
            # noise averages out.
            pytest.skip("NVFP4 with RHT: backward comparison needs Hadamard-aware baseline")

    # Seed deterministically so outputs don't depend on pytest parametrization order.
    torch.manual_seed(0)

    m_inf, n_inf, k_inf, m_tr, n_tr, k_tr = _tight_linear_dims(recipe)
    M, N, K = (m_inf, n_inf, k_inf) if inference else (m_tr, n_tr, k_tr)

    device = "cuda"

    # For the fp32 path, the baseline must stay in full FP32 — the default TF32
    # tensor cores would drop 13 mantissa bits and diverge far beyond the FP32
    # tolerance we want to check.
    prev_tf32_matmul = torch.backends.cuda.matmul.allow_tf32
    prev_tf32_cudnn = torch.backends.cudnn.allow_tf32
    if dtype == torch.float32:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    try:
        te_linear = Linear(K, N, bias=False, params_dtype=dtype, device=device)
        torch_linear = torch.nn.Linear(K, N, bias=False, device=device, dtype=dtype)

        # Forward-path quantizers: [input, weight, output].
        fwd_state = RecipeState.create(recipe, mode="forward", num_quantizers=3)
        input_quantizer, weight_quantizer, _ = fwd_state.make_quantizers()

        # Match the usages configured by Linear. In particular, a high-precision
        # backward override does not need columnwise input/weight data.
        use_columnwise = not inference and recipe.backward_override is None
        input_quantizer.set_usage(rowwise=True, columnwise=use_columnwise)
        weight_quantizer.set_usage(rowwise=True, columnwise=use_columnwise)

        # TE quantizes W internally. Quantize W once for the reference to model
        # the effective GEMM operand without quantizing TE's weight twice.
        W = torch.randn(N, K, dtype=dtype, device=device)
        with torch.no_grad():
            te_linear.weight.copy_(W)
            torch_linear.weight.copy_(weight_quantizer(W).dequantize())

        # Quantize each TE operand exactly once. The reference sees the result of
        # that quantization, while Linear performs the equivalent cast internally.
        # Feeding x_qdq to Linear would quantize it a second time, which does not
        # always produce exactly the same outputs (e.g. the 4 over 6 recipe).
        x_raw = torch.randn(M, K, dtype=dtype, device=device)
        x_qdq = input_quantizer(x_raw).dequantize()

        requires_grad = not inference
        x_te = x_raw.clone().detach().requires_grad_(requires_grad)
        x_ref = x_qdq.clone().detach().requires_grad_(requires_grad)

        if inference:
            with autocast(enabled=True, recipe=recipe), torch.no_grad():
                te_out = te_linear(x_te)
        else:
            with autocast(enabled=True, recipe=recipe):
                te_out = te_linear(x_te)
        ref_out = torch_linear(x_ref)
        torch.cuda.synchronize()

        # Tolerance sized for tensor-core accumulation differences between the
        # FP8/FP4 path (TE) and the high-precision reference. Both sides
        # multiply the same dequantized values, but the FP8 tensor-core tiles
        # reduce in a different order than the bf16/fp32 tensor core. Empirical
        # values measured across Hopper (H100) and Blackwell (B200):
        #   - BF16 output: ~1 BF16 ULP per element (up to ~4 on cancelling sums).
        #   - FP32 output w/ full FP32 accumulator: ~1e-3 absolute on Hopper
        #     (fast-accumulator FP8 GEMM), ~1e-5 on Blackwell.
        #   - FP32 output, Float8BlockScaling on Hopper: effectively BF16
        #     precision — the native 1D block-scaled FP8 GEMM uses a
        #     lower-precision block accumulator.
        if recipe.nvfp4() and dtype == torch.bfloat16:
            # FP4 Tensor Core reduction can differ by several BF16 ULPs on
            # cancellation-heavy outputs even with identical dequantized inputs.
            tols = dict(rtol=2e-2, atol=5e-2)
        elif dtype == torch.bfloat16:
            tols = dict(rtol=1.6e-2, atol=3e-2)
        elif recipe.float8_block_scaling():
            tols = dict(rtol=1.6e-2, atol=3e-2)
        else:
            tols = dict(rtol=1e-3, atol=5e-3)
        torch.testing.assert_close(te_out, ref_out, **tols)

        if not inference:
            # Linear quantizes the raw gradient internally unless the recipe
            # overrides backward. Give the reference its quantize-dequantize
            # equivalent rather than requantizing it.
            grad_raw = torch.randn_like(te_out)
            if recipe.backward_override is None:
                bwd_state = RecipeState.create(recipe, mode="backward", num_quantizers=2)
                grad_output_quantizer = bwd_state.make_quantizers()[0]
                grad_output_quantizer.set_usage(rowwise=True, columnwise=True)
                grad_qdq = grad_output_quantizer(grad_raw).dequantize()
            else:
                grad_qdq = grad_raw

            te_out.backward(grad_raw)
            ref_out.backward(grad_qdq)
            torch.cuda.synchronize()

            if recipe.nvfp4():
                # The NVFP4 wgrad path consumes independently quantized
                # columnwise operands (and high-precision override deliberately
                # uses the original operands). A plain PyTorch autograd graph
                # over rowwise-dequantized operands is not an equivalent
                # numerical reference. Checking just that we reached this point
                # without getting a NOT_SUPPORTED error from cuBLAS during
                # backward.
                return
            if recipe.backward_override == "high_precision":
                # A high-precision override deliberately makes backward use the
                # original (unquantized) fprop operands, so it is not the
                # derivative of the quantized reference forward expression.
                ref_x_grad = grad_raw @ W
                ref_w_grad = grad_raw.T @ x_raw
            else:
                ref_x_grad = x_ref.grad
                ref_w_grad = torch_linear.weight.grad
            torch.testing.assert_close(x_te.grad, ref_x_grad, **tols)
            torch.testing.assert_close(te_linear.weight.grad, ref_w_grad, **tols)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32_matmul
        torch.backends.cudnn.allow_tf32 = prev_tf32_cudnn


@pytest.mark.parametrize("dtype", param_types)
@pytest.mark.parametrize("bs", batch_sizes)
@pytest.mark.parametrize("model", ["small"])
@pytest.mark.parametrize("bias", all_boolean)
@pytest.mark.parametrize("fuse_wgrad_accumulation", all_boolean)
def test_linear_accuracy_delay_wgrad_compute(dtype, bs, model, bias, fuse_wgrad_accumulation):
    if NVTE_TEST_NVINSPECT_ENABLED:
        pytest.skip("Delayed wgrad compute is not supported in debug mode.")

    config = model_configs[model]

    te_linear_ref = Linear(
        config.hidden_size,
        4 * config.hidden_size,
        bias=bias,
        params_dtype=dtype,
        device="cuda",
        delay_wgrad_compute=False,
        fuse_wgrad_accumulation=fuse_wgrad_accumulation,
    ).eval()

    te_linear = Linear(
        config.hidden_size,
        4 * config.hidden_size,
        bias=bias,
        params_dtype=dtype,
        device="cuda",
        delay_wgrad_compute=True,
        fuse_wgrad_accumulation=fuse_wgrad_accumulation,
    ).eval()

    # Share params
    with torch.no_grad():
        te_linear_ref.weight = Parameter(te_linear.weight.clone())
        if bias:
            te_linear_ref.bias = Parameter(te_linear.bias.clone())
        if fuse_wgrad_accumulation:
            weight = getattr(te_linear, f"weight")
            weight.main_grad = torch.rand_like(weight, dtype=torch.float32)
            te_linear_ref.weight.main_grad = weight.main_grad.clone()

    te_outputs = _test_granular_accuracy(te_linear, bs, dtype, config, delay_wgrad_compute=True)
    te_outputs_ref = _test_granular_accuracy(
        te_linear_ref, bs, dtype, config, delay_wgrad_compute=False
    )

    # Should be bit-wise match
    for _, (o, o_ref) in enumerate(zip(te_outputs, te_outputs_ref)):
        torch.testing.assert_close(o, o_ref, rtol=0, atol=0)


@pytest.mark.skipif(not fp8_available, reason=reason_for_no_fp8)
def test_linear_delay_wgrad_compute_with_consumed_fp8_bias_grad():
    if NVTE_TEST_NVINSPECT_ENABLED:
        pytest.skip("Delayed wgrad compute is not supported in debug mode.")

    FP8GlobalStateManager.reset()
    fp8_recipe = recipe.DelayedScaling(fp8_format=recipe.Format.HYBRID)
    linear = Linear(
        16,
        32,
        bias=True,
        params_dtype=torch.bfloat16,
        device="cuda",
        delay_wgrad_compute=True,
    )
    linear.bias.main_grad = torch.zeros_like(linear.bias, dtype=torch.float32)

    # Emulate a framework hook that preserves the eager bias grad in a master buffer.
    def consume_bias_grad(param):
        param.main_grad.add_(param.grad.float())
        param.grad = None

    bias_grad_hook = linear.bias.register_post_accumulate_grad_hook(consume_bias_grad)

    inp = torch.randn(16, 16, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    with autocast(enabled=True, recipe=fp8_recipe):
        out = linear(inp)
    out.sum().backward()
    bias_grad_hook.remove()

    expected_bias_grad = torch.full_like(linear.bias.main_grad, inp.shape[0])
    torch.testing.assert_close(linear.bias.main_grad, expected_bias_grad, rtol=0, atol=0)
    assert linear.bias.grad is None
    bias_main_grad = linear.bias.main_grad.clone()

    linear.backward_dw()
    torch.cuda.synchronize()

    assert linear.bias.grad is None
    torch.testing.assert_close(linear.bias.main_grad, bias_main_grad, rtol=0, atol=0)
    assert inp.grad is not None and torch.isfinite(inp.grad).all()
    assert linear.weight.grad is not None and torch.isfinite(linear.weight.grad).all()


@pytest.mark.parametrize("dtype", param_types)
@pytest.mark.parametrize("model", ["small"])
@pytest.mark.parametrize("recipe", fp8_recipes + [None], ids=recipe_id)
def test_linear_accuracy_save_original_input(dtype, model, recipe):
    bs = 1
    fuse_wgrad_accumulation = True
    fp8_model_params = False
    fp8 = recipe is not None

    if fp8 and recipe.delayed():
        pytest.skip("DelayedScaling recipe is not supported with save_original_input")
    skip_unsupported_backward_override("linear", recipe, getattr(recipe, "backward_override", None))

    config = model_configs[model]
    if config.max_seqlen_q % 16 != 0 and fp8:
        pytest.skip("FP8 requires sequence length to be divisible by 16.")

    if recipe is not None and recipe.nvfp4():
        if dtype not in get_nvfp4_inp_supported_dtypes(recipe, dtype):
            pytest.skip(
                f"Input dtype {dtype} not supported for NVFP4 Recipe {recipe.__class__.__name__}"
            )

    with quantized_model_init(enabled=fp8 and fp8_model_params, recipe=recipe):
        te_linear_ref = Linear(
            config.hidden_size,
            4 * config.hidden_size,
            bias=False,
            params_dtype=dtype,
            device="cuda",
            fuse_wgrad_accumulation=fuse_wgrad_accumulation,
            save_original_input=False,
        ).eval()

        te_linear = Linear(
            config.hidden_size,
            4 * config.hidden_size,
            bias=False,
            params_dtype=dtype,
            device="cuda",
            fuse_wgrad_accumulation=fuse_wgrad_accumulation,
            save_original_input=True,
        ).eval()

    # Share params
    with torch.no_grad():
        te_linear_ref.weight = Parameter(te_linear.weight.clone())
        if fuse_wgrad_accumulation:
            weight = getattr(te_linear, f"weight")
            weight.main_grad = torch.rand_like(weight, dtype=torch.float32)
            te_linear_ref.weight.main_grad = weight.main_grad.clone()

    te_outputs = _test_granular_accuracy(te_linear, bs, dtype, config, recipe=recipe)
    te_outputs_ref = _test_granular_accuracy(te_linear_ref, bs, dtype, config, recipe=recipe)

    # Should be bit-wise match
    for i, (o, o_ref) in enumerate(zip(te_outputs, te_outputs_ref)):
        torch.testing.assert_close(o, o_ref, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", param_types)
@pytest.mark.parametrize("bs", batch_sizes)
@pytest.mark.parametrize("model", ["126m"])
@pytest.mark.parametrize("eps", [1e-1, 1e-3, 1e-5, 1e-7])
@pytest.mark.parametrize("zero_centered_gamma", all_boolean)
def test_rmsnorm_accuracy(dtype, bs, model, eps, zero_centered_gamma):
    config = model_configs[model]

    te_rmsnorm = RMSNorm(
        config.hidden_size,
        eps=eps,
        params_dtype=dtype,
        zero_centered_gamma=zero_centered_gamma,
        device="cuda",
    ).eval()

    torch_rmsnorm = (
        TorchRMSNorm(config.hidden_size, eps=eps, zero_centered_gamma=zero_centered_gamma)
        .to(dtype=dtype)
        .cuda()
        .eval()
    )

    # Share params
    with torch.no_grad():
        torch_rmsnorm.weight = Parameter(te_rmsnorm.weight.clone())

    te_outputs = _test_granular_accuracy(te_rmsnorm, bs, dtype, config)
    torch_outputs = _test_granular_accuracy(torch_rmsnorm, bs, dtype, config)

    atol = {
        torch.float32: 1e-7,
        torch.half: 2e-3,
        torch.bfloat16: 2e-2,
    }

    # Check output.
    assert_allclose(te_outputs[0], torch_outputs[0], atol[dtype])

    atol[torch.float32] = 2e-3
    rtol = {
        torch.float32: 1.3e-6,
        torch.half: 1e-3,
        torch.bfloat16: 1.6e-2,
    }
    # Check gradients
    for te_output, torch_output in zip(te_outputs[1:], torch_outputs[1:]):
        assert_allclose(te_output, torch_output, atol[dtype], rtol[dtype])


@pytest.mark.parametrize("dtype", param_types)
@pytest.mark.parametrize("bs", batch_sizes)
@pytest.mark.parametrize("model", ["126m"])
@pytest.mark.parametrize("eps", [1e-1, 1e-3, 1e-5, 1e-7])
@pytest.mark.parametrize("zero_centered_gamma", all_boolean)
def test_layernorm_accuracy(dtype, bs, model, eps, zero_centered_gamma):
    config = model_configs[model]

    te_layernorm = LayerNorm(
        config.hidden_size,
        eps=eps,
        params_dtype=dtype,
        zero_centered_gamma=zero_centered_gamma,
        device="cuda",
    ).eval()

    torch_layernorm = (
        TorchLayerNorm(config.hidden_size, eps=eps, zero_centered_gamma=zero_centered_gamma)
        .to(dtype=dtype)
        .cuda()
        .eval()
    )

    # Share params
    with torch.no_grad():
        torch_layernorm.weight = Parameter(te_layernorm.weight.clone())
        torch_layernorm.bias = Parameter(te_layernorm.bias.clone())

    te_outputs = _test_granular_accuracy(te_layernorm, bs, dtype, config)
    torch_outputs = _test_granular_accuracy(torch_layernorm, bs, dtype, config)

    atol = {
        torch.float32: 1e-7,
        torch.half: 2e-3,
        torch.bfloat16: 2e-2,
    }

    # Check output.
    assert_allclose(te_outputs[0], torch_outputs[0], atol[dtype])

    rtol = {
        torch.float32: 1.3e-6,
        torch.half: 1e-3,
        torch.bfloat16: 1.6e-2,
    }
    atol[torch.float32] = 1e-4
    # Check gradients
    for te_output, torch_output in zip(te_outputs[1:], torch_outputs[1:]):
        assert_allclose(te_output, torch_output, atol[dtype], rtol[dtype])


@pytest.mark.parametrize("dtype", param_types)
@pytest.mark.parametrize("bs", batch_sizes)
@pytest.mark.parametrize("model", ["small"])
@pytest.mark.parametrize("normalization", all_normalizations)
@pytest.mark.parametrize("zero_centered_gamma", all_boolean)
@pytest.mark.parametrize("return_bias", all_boolean)
@pytest.mark.parametrize("bias", all_boolean)
def test_layernorm_linear_accuracy(
    dtype, bs, model, normalization, zero_centered_gamma, return_bias, bias
):
    config = model_configs[model]

    te_ln_linear = TestReturnBiasModule(
        LayerNormLinear,
        in_features=config.hidden_size,
        out_features=4 * config.hidden_size,
        eps=config.eps,
        normalization=normalization,
        params_dtype=dtype,
        zero_centered_gamma=zero_centered_gamma,
        return_bias=return_bias,
        bias=bias,
        device="cuda",
    )

    torch_ln_linear = (
        TorchLayerNormLinear(
            config.hidden_size,
            4 * config.hidden_size,
            config.eps,
            normalization=normalization,
            zero_centered_gamma=zero_centered_gamma,
            bias=bias,
        )
        .to(dtype=dtype)
        .cuda()
    )

    # Share params
    with torch.no_grad():
        torch_ln_linear.layernorm.weight = Parameter(
            te_ln_linear.te_module.layer_norm_weight.clone()
        )
        if normalization != "RMSNorm":
            torch_ln_linear.layernorm.bias = Parameter(
                te_ln_linear.te_module.layer_norm_bias.clone()
            )
        torch_ln_linear.linear.weight = Parameter(te_ln_linear.te_module.weight.clone())
        if bias:
            torch_ln_linear.linear.bias = Parameter(te_ln_linear.te_module.bias.clone())

    te_outputs = _test_granular_accuracy(te_ln_linear, bs, dtype, config)
    torch_outputs = _test_granular_accuracy(torch_ln_linear, bs, dtype, config)

    atol = {
        torch.float32: 2.5e-4,
        torch.half: 2e-3,
        torch.bfloat16: 2e-2,
    }
    rtol = {
        torch.float32: 1e-3,
        torch.half: 4e-2,
        torch.bfloat16: 4e-2,
    }

    # Check output.
    assert_allclose(te_outputs[0], torch_outputs[0], atol[dtype], rtol[dtype])

    if model == "small":
        atol = {
            torch.float32: 1e-3,
            torch.half: 5e-2,
            torch.bfloat16: 5e-2,
        }
        rtol = {
            torch.float32: 1e-3,
            torch.half: 4e-2,
            torch.bfloat16: 4e-2,
        }
        # Check gradients
        for te_output, torch_output in zip(te_outputs[1:], torch_outputs[1:]):
            assert_allclose(te_output, torch_output, atol[dtype], rtol[dtype])


@pytest.mark.parametrize("dtype", param_types)
@pytest.mark.parametrize("bs", batch_sizes)
@pytest.mark.parametrize("model", ["small"])
@pytest.mark.parametrize("normalization", all_normalizations)
@pytest.mark.parametrize("zero_centered_gamma", all_boolean)
@pytest.mark.parametrize("bias", all_boolean)
@pytest.mark.parametrize("fuse_wgrad_accumulation", all_boolean)
def test_layernorm_linear_accuracy_delay_wgrad_compute(
    dtype, bs, model, normalization, zero_centered_gamma, bias, fuse_wgrad_accumulation
):
    if NVTE_TEST_NVINSPECT_ENABLED:
        pytest.skip("Delayed wgrad compute is not supported in debug mode.")

    config = model_configs[model]

    ln_linear_ref = LayerNormLinear(
        config.hidden_size,
        4 * config.hidden_size,
        config.eps,
        bias=bias,
        normalization=normalization,
        params_dtype=dtype,
        zero_centered_gamma=zero_centered_gamma,
        device="cuda",
        delay_wgrad_compute=False,
        fuse_wgrad_accumulation=fuse_wgrad_accumulation,
    ).eval()

    ln_linear = LayerNormLinear(
        config.hidden_size,
        4 * config.hidden_size,
        config.eps,
        bias=bias,
        normalization=normalization,
        params_dtype=dtype,
        zero_centered_gamma=zero_centered_gamma,
        device="cuda",
        delay_wgrad_compute=True,
        fuse_wgrad_accumulation=fuse_wgrad_accumulation,
    ).eval()

    # Share params
    with torch.no_grad():
        ln_linear_ref.layer_norm_weight = Parameter(ln_linear.layer_norm_weight.clone())
        if normalization != "RMSNorm":
            ln_linear_ref.layer_norm_bias = Parameter(ln_linear.layer_norm_bias.clone())
        ln_linear_ref.weight = Parameter(ln_linear.weight.clone())
        if bias:
            ln_linear_ref.bias = Parameter(ln_linear.bias.clone())
        if fuse_wgrad_accumulation:
            weight = getattr(ln_linear, f"weight")
            weight.main_grad = torch.rand_like(weight, dtype=torch.float32)
            ln_linear_ref.weight.main_grad = weight.main_grad.clone()

    te_outputs = _test_granular_accuracy(ln_linear, bs, dtype, config, delay_wgrad_compute=True)
    te_outputs_ref = _test_granular_accuracy(
        ln_linear_ref, bs, dtype, config, delay_wgrad_compute=False
    )

    # Shoule be bit-wise match
    for i, (o, o_ref) in enumerate(zip(te_outputs, te_outputs_ref)):
        torch.testing.assert_close(o, o_ref, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", param_types)
@pytest.mark.parametrize("recipe", fp8_recipes + [None], ids=recipe_id)
@pytest.mark.parametrize(
    "module_type,normalization,zero_centered_gamma",
    [
        ("Linear", None, False),
        ("LayerNormLinear", "LayerNorm", False),
        ("LayerNormLinear", "RMSNorm", False),
        ("LayerNormLinear", "RMSNorm", True),
    ],
    ids=["Linear", "LayerNorm", "RMSNorm", "RMSNorm-zero_centered_gamma"],
)
def test_return_input_accuracy(
    dtype, recipe, module_type, normalization, zero_centered_gamma, monkeypatch
):
    """Using the returned input instead of the input gives the same gradients"""
    config = model_configs["small"]
    fp8 = recipe is not None
    if fp8 and recipe.nvfp4() and dtype not in get_nvfp4_inp_supported_dtypes(recipe, dtype):
        pytest.skip(
            f"Input dtype {dtype} not supported for NVFP4 Recipe {recipe.__class__.__name__}"
        )
    skip_unsupported_backward_override(
        "linear" if module_type == "Linear" else "layernorm_linear",
        recipe,
        getattr(recipe, "backward_override", None),
    )

    def make_module(return_input):
        if module_type == "Linear":
            return Linear(
                config.hidden_size,
                4 * config.hidden_size,
                params_dtype=dtype,
                device="cuda",
                return_input=return_input,
            )
        return LayerNormLinear(
            config.hidden_size,
            4 * config.hidden_size,
            config.eps,
            normalization=normalization,
            zero_centered_gamma=zero_centered_gamma,
            params_dtype=dtype,
            device="cuda",
            return_input=return_input,
        )

    module_ref = make_module(return_input=False)
    module = make_module(return_input=True)
    with torch.no_grad():
        for param, param_ref in zip(module.parameters(), module_ref.parameters()):
            param.copy_(param_ref)

    # Record the kernel calls that add the returned input's gradient
    fused_calls = []
    if module_type == "Linear":
        general_gemm_ = linear_impl.general_gemm

        def checked_gemm(*args, **kwargs):
            if kwargs.get("C") is not None:
                fused_calls.append("dgrad GEMM")
            return general_gemm_(*args, **kwargs)

        monkeypatch.setattr(linear_impl, "general_gemm", checked_gemm)
    elif normalization == "RMSNorm":
        rmsnorm_bwd_add_ = layernorm_linear_impl.tex.rmsnorm_bwd_add

        def checked_rmsnorm_bwd_add(*args, **kwargs):
            fused_calls.append("rmsnorm_bwd_add")
            return rmsnorm_bwd_add_(*args, **kwargs)

        monkeypatch.setattr(layernorm_linear_impl.tex, "rmsnorm_bwd_add", checked_rmsnorm_bwd_add)

    reset_rng_states()
    shape = (config.max_seqlen_q, 2, config.hidden_size)
    x_ref = torch.randn(shape, dtype=dtype, device="cuda", requires_grad=True)
    x = x_ref.detach().clone().requires_grad_()
    dy = torch.randn((*shape[:-1], 4 * config.hidden_size), dtype=dtype, device="cuda")
    dx_other = torch.randn(shape, dtype=dtype, device="cuda")

    # The input has a second consumer whose gradient is dx_other
    FP8GlobalStateManager.reset()
    with autocast(enabled=fp8, recipe=recipe):
        y_ref = module_ref(x_ref)
    ((y_ref * dy).sum() + (x_ref * dx_other).sum()).backward()

    FP8GlobalStateManager.reset()
    with autocast(enabled=fp8, recipe=recipe):
        y, x_returned = module(x)
    ((y * dy).sum() + (x_returned * dx_other).sum()).backward()

    if not NVTE_TEST_NVINSPECT_ENABLED and (module_type == "Linear" or normalization == "RMSNorm"):
        assert fused_calls, "The returned input's gradient was not added by a fused kernel"
    torch.testing.assert_close(x_returned, x, rtol=0, atol=0)
    torch.testing.assert_close(y, y_ref, rtol=0, atol=0)
    for param, param_ref in zip(module.parameters(), module_ref.parameters()):
        torch.testing.assert_close(param.grad, param_ref.grad, **dtype_tols(dtype))

    # A fused kernel rounds the sum once, while autograd first rounds the
    # module's own input gradient, so allow rounding errors at its magnitude
    dgrad_magnitude = (x_ref.grad.float() - dx_other.float()).abs().max().item()
    tols = dtype_tols(dtype)
    tols["atol"] = max(tols["atol"], 2 * torch.finfo(dtype).eps * dgrad_magnitude)
    torch.testing.assert_close(x.grad, x_ref.grad, **tols)


@pytest.mark.parametrize("dtype", param_types)
@pytest.mark.parametrize("bs", batch_sizes)
@pytest.mark.parametrize("model", ["small"])
@pytest.mark.parametrize("activation", all_activations)
@pytest.mark.parametrize("normalization", all_normalizations)
@pytest.mark.parametrize("return_bias", all_boolean)
@pytest.mark.parametrize("bias", all_boolean)
def test_layernorm_mlp_accuracy(dtype, bs, model, activation, normalization, return_bias, bias):
    config = model_configs[model]

    te_ln_mlp = TestReturnBiasModule(
        LayerNormMLP,
        hidden_size=config.hidden_size,
        ffn_hidden_size=4 * config.hidden_size,
        activation=activation,
        normalization=normalization,
        params_dtype=dtype,
        return_bias=return_bias,
        bias=bias,
        device="cuda",
    )

    torch_ln_mlp = (
        TorchLayerNormMLP(
            config.hidden_size,
            4 * config.hidden_size,
            activation=activation,
            normalization=normalization,
            bias=bias,
        )
        .to(dtype=dtype)
        .cuda()
    )

    # Share params
    with torch.no_grad():
        torch_ln_mlp.ln.weight = Parameter(te_ln_mlp.te_module.layer_norm_weight.clone())
        if normalization != "RMSNorm":
            torch_ln_mlp.ln.bias = Parameter(te_ln_mlp.te_module.layer_norm_bias.clone())
        torch_ln_mlp.fc1.weight = Parameter(te_ln_mlp.te_module.fc1_weight.clone())
        torch_ln_mlp.fc2.weight = Parameter(te_ln_mlp.te_module.fc2_weight.clone())
        if bias:
            torch_ln_mlp.fc1.bias = Parameter(te_ln_mlp.te_module.fc1_bias.clone())
            torch_ln_mlp.fc2.bias = Parameter(te_ln_mlp.te_module.fc2_bias.clone())

    te_outputs = _test_granular_accuracy(te_ln_mlp, bs, dtype, config)
    torch_outputs = _test_granular_accuracy(torch_ln_mlp, bs, dtype, config)

    atol = {
        torch.float32: 2e-2,
        torch.half: 5e-2,
        torch.bfloat16: 5e-2,
    }

    rtol = {
        torch.float32: 1e-3,
        torch.half: 4e-2,
        torch.bfloat16: 4e-2,
    }

    # Check output.
    assert_allclose(te_outputs[0], torch_outputs[0], atol[dtype], rtol[dtype])

    # Check gradients, only for small model
    rtol = {
        torch.float32: 1e-3,
        torch.half: 1e-2,
        torch.bfloat16: 4e-2,
    }
    atol[torch.half] = 2e-1
    atol[torch.bfloat16] = 2e-1
    if model == "small":
        for te_output, torch_output in zip(te_outputs[1:], torch_outputs[1:]):
            assert_allclose(te_output, torch_output, atol[dtype], rtol[dtype])


@pytest.mark.parametrize("dtype", param_types)
@pytest.mark.parametrize("bs", [2])
@pytest.mark.parametrize("model", ["small"])
@pytest.mark.parametrize("bias", all_boolean)
@pytest.mark.parametrize("fuse_wgrad_accumulation", all_boolean)
def test_layernorm_mlp_accuracy_delay_wgrad_compute(
    dtype,
    bs,
    model,
    bias,
    fuse_wgrad_accumulation,
):
    if NVTE_TEST_NVINSPECT_ENABLED:
        pytest.skip("Delayed wgrad compute is not supported in debug mode.")

    config = model_configs[model]

    ln_mlp = LayerNormMLP(
        hidden_size=config.hidden_size,
        ffn_hidden_size=4 * config.hidden_size,
        eps=config.eps,
        bias=bias,
        params_dtype=dtype,
        device="cuda",
        delay_wgrad_compute=True,
        fuse_wgrad_accumulation=fuse_wgrad_accumulation,
    ).eval()

    ln_mlp_ref = LayerNormMLP(
        hidden_size=config.hidden_size,
        ffn_hidden_size=4 * config.hidden_size,
        eps=config.eps,
        bias=bias,
        params_dtype=dtype,
        device="cuda",
        delay_wgrad_compute=False,
        fuse_wgrad_accumulation=fuse_wgrad_accumulation,
    ).eval()

    # Share params
    with torch.no_grad():
        ln_mlp_ref.layer_norm_weight = Parameter(ln_mlp.layer_norm_weight.clone())
        ln_mlp_ref.layer_norm_bias = Parameter(ln_mlp.layer_norm_bias.clone())
        ln_mlp_ref.fc1_weight = Parameter(ln_mlp.fc1_weight.clone())
        ln_mlp_ref.fc2_weight = Parameter(ln_mlp.fc2_weight.clone())
        if bias:
            ln_mlp_ref.fc1_bias = Parameter(ln_mlp.fc1_bias.clone())
            ln_mlp_ref.fc2_bias = Parameter(ln_mlp.fc2_bias.clone())
        if fuse_wgrad_accumulation:
            ln_mlp.fc1_weight.main_grad = torch.rand_like(ln_mlp.fc1_weight, dtype=torch.float32)
            ln_mlp_ref.fc1_weight.main_grad = ln_mlp.fc1_weight.main_grad.clone()
            ln_mlp.fc2_weight.main_grad = torch.rand_like(ln_mlp.fc2_weight, dtype=torch.float32)
            ln_mlp_ref.fc2_weight.main_grad = ln_mlp.fc2_weight.main_grad.clone()

    te_outputs = _test_granular_accuracy(ln_mlp, bs, dtype, config, delay_wgrad_compute=True)
    te_outputs_ref = _test_granular_accuracy(
        ln_mlp_ref, bs, dtype, config, delay_wgrad_compute=False
    )

    # Shoule be bit-wise match
    for i, (o, o_ref) in enumerate(zip(te_outputs, te_outputs_ref)):
        torch.testing.assert_close(o, o_ref, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", param_types)
@pytest.mark.parametrize("bs", [2])
@pytest.mark.parametrize("model", ["small"])
@pytest.mark.parametrize("bias", all_boolean)
def test_layernorm_mlp_accuracy_checkpoint(
    dtype,
    bs,
    model,
    bias,
):
    config = model_configs[model]

    ln_mlp = LayerNormMLP(
        hidden_size=config.hidden_size,
        ffn_hidden_size=4 * config.hidden_size,
        eps=config.eps,
        bias=bias,
        params_dtype=dtype,
        device="cuda",
        checkpoint=True,
    ).eval()

    ln_mlp_ref = LayerNormMLP(
        hidden_size=config.hidden_size,
        ffn_hidden_size=4 * config.hidden_size,
        eps=config.eps,
        bias=bias,
        params_dtype=dtype,
        device="cuda",
        checkpoint=False,
    ).eval()

    # Share params
    with torch.no_grad():
        ln_mlp_ref.layer_norm_weight = Parameter(ln_mlp.layer_norm_weight.clone())
        ln_mlp_ref.layer_norm_bias = Parameter(ln_mlp.layer_norm_bias.clone())
        ln_mlp_ref.fc1_weight = Parameter(ln_mlp.fc1_weight.clone())
        ln_mlp_ref.fc2_weight = Parameter(ln_mlp.fc2_weight.clone())
        if bias:
            ln_mlp_ref.fc1_bias = Parameter(ln_mlp.fc1_bias.clone())
            ln_mlp_ref.fc2_bias = Parameter(ln_mlp.fc2_bias.clone())

    te_outputs = _test_granular_accuracy(ln_mlp, bs, dtype, config, delay_wgrad_compute=False)
    te_outputs_ref = _test_granular_accuracy(
        ln_mlp_ref, bs, dtype, config, delay_wgrad_compute=False
    )

    # Shoule be bit-wise match
    for i, (o, o_ref) in enumerate(zip(te_outputs, te_outputs_ref)):
        torch.testing.assert_close(o, o_ref, rtol=0, atol=0)


def _test_gpt_e2e_cuda_graph(block, bs, dtype, config, graph):
    reset_rng_states()

    # Initialize loss function and optimizer.
    loss_fn = torch.nn.MSELoss()
    optimizer = torch.optim.SGD(block.parameters(), lr=0.1)

    # Placeholders used for graph capture.
    static_input = torch.randn(
        config.max_seqlen_q, bs, config.hidden_size, device="cuda", dtype=dtype, requires_grad=True
    )
    static_target = torch.randn(
        config.max_seqlen_q, bs, config.hidden_size, device="cuda", dtype=dtype
    )

    real_input = torch.rand_like(static_input)
    real_target = torch.rand_like(static_target)

    # Basic training loop.
    def train_step():
        optimizer.zero_grad(set_to_none=False)
        out = block(static_input)
        loss = loss_fn(out, static_target)
        loss.backward()
        optimizer.step()
        return out

    # Warmup steps in a separate stream.
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            train_step()
    torch.cuda.current_stream().wait_stream(s)

    # Capture graph.
    g = None
    static_output = None
    if graph:
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            static_output = train_step()

    # Run with new data.
    with torch.no_grad():
        static_input.copy_(real_input)
        static_target.copy_(real_target)
    if graph:
        g.replay()
    else:
        static_output = train_step()

    grads = [static_input.grad]
    for p in block.parameters():
        if p.requires_grad:
            grads.append(p.grad)

    with torch.no_grad():
        output = static_output.clone()
    return output, grads


@pytest.mark.parametrize("dtype", param_types)
@pytest.mark.parametrize("bs", batch_sizes)
@pytest.mark.parametrize("model", ["126m"])
def test_gpt_cuda_graph(dtype, bs, model):
    if NVTE_TEST_NVINSPECT_ENABLED:
        pytest.skip("Cuda Graphs are not supported in debug mode.")
    config = model_configs[model]

    sigma = 0.023
    init_method = init_method_normal(sigma)
    output_layer_init_method = scaled_init_method_normal(sigma, config.num_layers)

    block_args = (
        config.hidden_size,
        4 * config.hidden_size,
        config.num_heads,
    )
    block_kwargs = dict(
        layernorm_epsilon=config.eps,
        init_method=init_method,
        output_layer_init_method=output_layer_init_method,
        hidden_dropout=0.1,
        attention_dropout=0.1,
        kv_channels=config.kv_channels,
        params_dtype=dtype,
        apply_residual_connection_post_layernorm=False,
        output_layernorm=False,
        device="cuda",
    )
    block = TransformerLayer(*block_args, **block_kwargs)
    graphed_block = TransformerLayer(*block_args, **block_kwargs)
    with torch.no_grad():
        for param1, param2 in zip(block.parameters(), graphed_block.parameters()):
            param2.copy_(param1)

    out, grads = _test_gpt_e2e_cuda_graph(block, bs, dtype, config, False)
    graphed_out, graphed_grads = _test_gpt_e2e_cuda_graph(graphed_block, bs, dtype, config, True)
    params = list(block.parameters())
    graphed_params = list(graphed_block.parameters())

    # Check that results match
    assert_allclose(out, graphed_out, 1e-3)
    assert_allclose(params, graphed_params, 1e-3)
    assert_allclose(grads, graphed_grads, 1e-3)


def _test_gpt_fp8_parameters(bs, dtype, config, fp8_model_params, recipe):
    reset_rng_states()
    FP8GlobalStateManager.reset()

    sigma = 0.023
    init_method = init_method_normal(sigma)
    output_layer_init_method = scaled_init_method_normal(sigma, config.num_layers)

    with quantized_model_init(enabled=fp8_model_params, recipe=recipe):
        block = TransformerLayer(
            config.hidden_size,
            4 * config.hidden_size,
            config.num_heads,
            layernorm_epsilon=config.eps,
            init_method=init_method,
            output_layer_init_method=output_layer_init_method,
            hidden_dropout=0.1,
            attention_dropout=0.1,
            kv_channels=config.kv_channels,
            apply_residual_connection_post_layernorm=False,
            output_layernorm=False,
            params_dtype=dtype,
            fuse_qkv_params=True,
            device="cuda",
        )

    te_inp_hidden_states = torch.randn(
        (config.max_seqlen_q, bs, config.hidden_size),
        dtype=dtype,
        device="cuda",
        requires_grad=True,
    )
    te_inp_hidden_states.retain_grad()
    te_inp_attn_mask = get_causal_attn_mask(config.max_seqlen_q)

    with autocast(enabled=True, recipe=recipe):
        te_out = block(te_inp_hidden_states, attention_mask=te_inp_attn_mask)
    loss = te_out.sum()
    loss.backward()
    torch.cuda.synchronize()

    outputs = [te_out, te_inp_hidden_states.grad]
    for p in block.parameters():
        if p.requires_grad:
            outputs.append(p.grad)
    return outputs


@pytest.mark.parametrize("dtype", param_types)
@pytest.mark.parametrize("bs", batch_sizes)
@pytest.mark.parametrize("model", ["126m"])
@pytest.mark.parametrize("recipe", fp8_recipes, ids=recipe_id)
def test_gpt_fp8_parameters(dtype, bs, model, recipe):
    if NVTE_TEST_NVINSPECT_ENABLED:
        pytest.skip("FP8 parameters are not supported in debug mode.")
    skip_unsupported_backward_override(
        "transformer_layer", recipe, getattr(recipe, "backward_override", None)
    )

    if recipe.nvfp4():
        if dtype not in get_nvfp4_inp_supported_dtypes(recipe, dtype):
            pytest.skip(
                f"Input dtype {dtype} not supported for NVFP4 Recipe {recipe.__class__.__name__}"
            )

    config = model_configs[model]

    outputs = _test_gpt_fp8_parameters(bs, dtype, config, False, recipe)
    outputs_fp8_params = _test_gpt_fp8_parameters(bs, dtype, config, True, recipe)

    # Check that results match
    tols = dict(rtol=0.125, atol=0.0675)
    for i, (ref, test) in enumerate(zip(outputs, outputs_fp8_params)):
        torch.testing.assert_close(
            test,
            ref,
            msg=f"Mismatch in tensor {i}",
            rtol=0.125,
            atol=0.0675,
        )


@pytest.mark.parametrize("dtype", param_types)
@pytest.mark.parametrize("bs", batch_sizes)
@pytest.mark.parametrize("model", ["126m"])
def test_transformer_layer_hidden_states_format(dtype, bs, model):
    config = model_configs[model]

    sigma = 0.023
    init_method = init_method_normal(sigma)
    output_layer_init_method = scaled_init_method_normal(sigma, config.num_layers)

    # Set `torch.manual_seed` to make sure the weights are identical to the
    # other layer. Set `*dropout` values to 0 to make sure the forward pass
    # is identical to the other layer.
    torch.manual_seed(0)
    block_sbhd = TransformerLayer(
        config.hidden_size,
        4 * config.hidden_size,
        config.num_heads,
        layernorm_epsilon=config.eps,
        init_method=init_method,
        output_layer_init_method=output_layer_init_method,
        hidden_dropout=0,
        attention_dropout=0,
        kv_channels=config.kv_channels,
        params_dtype=dtype,
        apply_residual_connection_post_layernorm=False,
        output_layernorm=False,
        device="cuda",
        attn_input_format="sbhd",
    )

    # Set `torch.manual_seed` to make sure the weights are identical to the
    # other layer. Set `*dropout` values to 0 to make sure the forward pass
    # is identical to the other layer.
    torch.manual_seed(0)
    block_bshd = TransformerLayer(
        config.hidden_size,
        4 * config.hidden_size,
        config.num_heads,
        layernorm_epsilon=config.eps,
        init_method=init_method,
        output_layer_init_method=output_layer_init_method,
        hidden_dropout=0,
        attention_dropout=0,
        kv_channels=config.kv_channels,
        params_dtype=dtype,
        apply_residual_connection_post_layernorm=False,
        output_layernorm=False,
        device="cuda",
        attn_input_format="bshd",
    )

    torch.manual_seed(0)
    block_thd = TransformerLayer(
        config.hidden_size,
        4 * config.hidden_size,
        config.num_heads,
        layernorm_epsilon=config.eps,
        init_method=init_method,
        output_layer_init_method=output_layer_init_method,
        hidden_dropout=0,
        attention_dropout=0,
        kv_channels=config.kv_channels,
        params_dtype=dtype,
        apply_residual_connection_post_layernorm=False,
        output_layernorm=False,
        device="cuda",
        attn_input_format="thd",
        self_attn_mask_type="padding_causal",
    )

    for (n1, p1), (n2, p2), (n3, p3) in zip(
        block_bshd.named_parameters(), block_sbhd.named_parameters(), block_thd.named_parameters()
    ):
        assert torch.all(torch.eq(p1, p2) & torch.eq(p1, p3)), f"{n1}, {n2} and {n3} not identical"

    x_sbhd = torch.randn(
        (config.max_seqlen_q, bs, config.hidden_size),
        dtype=dtype,
        device="cuda",
        requires_grad=True,
    )

    x_bshd = x_sbhd.transpose(0, 1).contiguous()
    x_thd = x_bshd.reshape(bs * config.max_seqlen_q, config.hidden_size).contiguous()
    x_thd_cumsum = torch.arange(bs + 1, device="cuda", dtype=torch.int32) * config.max_seqlen_q

    # To make sure forward is also identical (just in case some module decides
    # to act fancy)
    torch.manual_seed(0)
    y_sbhd = block_sbhd(x_sbhd)

    # To make sure forward is also identical (just in case some module decides
    # to act fancy)
    torch.manual_seed(0)
    y_bshd = block_bshd(x_bshd)

    # Check that results match
    torch.testing.assert_close(
        y_bshd,
        y_sbhd.transpose(0, 1).contiguous(),
    )

    # THD is not supported in float32 and on GPUs older than Ampere, skip the test here
    if dtype != torch.float32 and sm_80plus:
        # To make sure forward is also identical (just in case some module decides
        # to act fancy)
        torch.manual_seed(0)
        y_thd = block_thd(
            x_thd,
            cu_seqlens_q=x_thd_cumsum,
            cu_seqlens_kv=x_thd_cumsum,
            max_seqlen_q=config.max_seqlen_q,
            max_seqlen_kv=config.max_seqlen_kv,
        )

        torch.testing.assert_close(
            y_bshd,
            y_thd.reshape(bs, config.max_seqlen_q, config.hidden_size).contiguous(),
        )


@pytest.mark.parametrize("N", [32])
@pytest.mark.parametrize("datatype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize(
    "input_quantizer",
    [
        Float8CurrentScalingQuantizer(fp8_dtype=DType.kFloat8E4M3, device="cuda"),
        MXFP8Quantizer(fp8_dtype=DType.kFloat8E4M3),
    ],
)
@pytest.mark.parametrize(
    "out_quantizer",
    [
        Float8CurrentScalingQuantizer(fp8_dtype=DType.kFloat8E4M3, device="cuda"),
        MXFP8Quantizer(fp8_dtype=DType.kFloat8E4M3),
        Float8Quantizer(
            torch.ones(1).cuda().squeeze(),
            torch.ones(1).cuda().squeeze(),
            DType.kFloat8E4M3,
            columnwise=False,
        ),
    ],
)
def test_fp8gemm_with_unfused_quantization(N, datatype, input_quantizer, out_quantizer):
    # For MXFP8 and CurrentScaling, below unfused quantization should happen
    # FP8 input --> cublas GEMM --> BF16 output --> Quantize to FP8 --> fp8 Output
    # Skip invalid configurations
    is_mxfp8_needed = isinstance(input_quantizer, MXFP8Quantizer) or isinstance(
        out_quantizer, MXFP8Quantizer
    )
    if not fp8_available:
        pytest.skip(reason_for_no_fp8)
    if is_mxfp8_needed and not mxfp8_available:
        pytest.skip(reason_for_no_mxfp8)
    inp_fp8 = input_quantizer(torch.randn(N, N, device="cuda", dtype=datatype))
    weight_fp8 = input_quantizer(torch.randn(N, N, device="cuda", dtype=datatype))
    outp_type = torch.float32
    quantized_out, *_ = general_gemm(
        weight_fp8,
        inp_fp8,
        outp_type,
        quantization_params=out_quantizer,
        bias=None,
    )

    out, *_ = general_gemm(
        weight_fp8,
        inp_fp8,
        outp_type,
        quantization_params=None,
        bias=None,
    )
    expected_quantized_out = out_quantizer(out)

    # Match results again Pytorch GEMM and allow for quantization tolerance
    pytorch_out = torch.matmul(
        inp_fp8.dequantize().to(torch.float64),
        torch.transpose(weight_fp8.dequantize().to(torch.float64), 0, 1),
    )
    fp8_tols = dict(rtol=0.125, atol=0.0675)
    torch.testing.assert_close(
        pytorch_out.to(outp_type), expected_quantized_out.dequantize(), **fp8_tols
    )
    # Match results between quantization happening inside vs outside general_gemm
    torch.testing.assert_close(expected_quantized_out.dequantize(), quantized_out.dequantize())


def test_noncontiguous():
    def _create2modules(m, params):
        mod1 = m(*params)
        mod2 = m(*params)
        for p1, p2 in zip(mod1.parameters(), mod2.parameters()):
            p2.data = p1.data.clone()

        return mod1, mod2

    def _run_module(m, inp):
        out = m(inp)
        out.sum().backward()
        ret = [out]
        if inp.grad is not None:
            ret.append(inp.grad)

        for p in m.parameters():
            if p.requires_grad:
                ret.append(p.grad)
        return ret

    a = torch.randn((128, 256), device="cuda", requires_grad=True)
    a = a.T
    assert not a.is_contiguous(), "The test is supposed to test noncontiguous input."

    b = a.contiguous()

    # LayerNorm
    ln1, ln2 = _create2modules(LayerNorm, [128])
    outT = _run_module(ln1, a)
    out = _run_module(ln2, b)

    assert_allclose(out, outT, 1e-7)

    # RMSNorm
    ln1, ln2 = _create2modules(RMSNorm, [128])
    outT = _run_module(ln1, a)
    out = _run_module(ln2, b)

    assert_allclose(out, outT, 1e-7)

    # GEMM
    g1, g2 = _create2modules(Linear, [128, 128])
    outT = _run_module(g1, a)
    out = _run_module(g2, b)

    assert_allclose(out, outT, 1e-7)


# ---------------------------------------------------------------------------
# Fused wgrad accumulation always adds into main_grad.
# ---------------------------------------------------------------------------

_MG_HIDDEN = 64
_MG_TOKENS = 32
_MG_DTYPE = torch.bfloat16


def _mg_make(kind):
    """Build one module; return it, the names of its weights and a forward function."""
    torch.manual_seed(1234)
    common = dict(params_dtype=_MG_DTYPE, device="cuda", fuse_wgrad_accumulation=True, bias=False)
    if kind == "Linear":
        module, names = Linear(_MG_HIDDEN, _MG_HIDDEN, **common), ["weight"]
    elif kind == "LayerNormLinear":
        module, names = LayerNormLinear(_MG_HIDDEN, _MG_HIDDEN, **common), ["weight"]
    elif kind == "LayerNormMLP":
        module = LayerNormMLP(_MG_HIDDEN, 2 * _MG_HIDDEN, **common)
        names = ["fc1_weight", "fc2_weight"]
    elif kind == "GroupedLinear":
        module = GroupedLinear(2, _MG_HIDDEN, _MG_HIDDEN, **common)
        names = ["weight0", "weight1"]
        splits = [_MG_TOKENS // 2, _MG_TOKENS - _MG_TOKENS // 2]
        return module, names, lambda x, first: module(x, splits, is_first_microbatch=first)
    else:
        raise ValueError(kind)
    return module, names, lambda x, first: module(x, is_first_microbatch=first)


@pytest.mark.parametrize("kind", ["Linear", "LayerNormLinear", "LayerNormMLP", "GroupedLinear"])
def test_fused_wgrad_shared_weight_accumulates(kind):
    """Two modules on the same weights, three microbatches with is_first_microbatch True, False
    and None.

    In each microbatch, module A runs forward and backward, then module B. main_grad starts at a
    non-zero value. After each microbatch it must hold that value plus all wgrads so far, so no
    backward may write over main_grad, also with is_first_microbatch=True.
    """
    mod_a, names, fwd_a = _mg_make(kind)
    mod_b, _, fwd_b = _mg_make(kind)
    for name in names:
        setattr(mod_b, name, getattr(mod_a, name))
    params = [getattr(mod_a, name) for name in names]

    def set_main_grad(value):
        for param in params:
            param.main_grad = torch.full(param.shape, value, dtype=torch.float32, device="cuda")
            param.grad_added_to_main_grad = False

    def run(fwd, x, dy, first):
        fwd(x.clone().requires_grad_(True), first).backward(dy)

    torch.manual_seed(0)
    calls = [
        (fwd, first, torch.randn(_MG_TOKENS, _MG_HIDDEN, dtype=_MG_DTYPE, device="cuda"))
        for first in (True, False, None)
        for fwd in (fwd_a, fwd_b)
    ]
    dys = [torch.randn(_MG_TOKENS, _MG_HIDDEN, dtype=_MG_DTYPE, device="cuda") for _ in calls]

    # Reference wgrad of each call, each written into a zero main_grad.
    wgrads = []
    for (fwd, _, x), dy in zip(calls, dys):
        set_main_grad(0.0)
        run(fwd, x, dy, None)
        wgrads.append([param.main_grad.clone() for param in params])
        assert all(g.abs().max() > 0 for g in wgrads[-1])

    start = 0.5
    set_main_grad(start)
    expected = [torch.full_like(param.main_grad, start) for param in params]
    for i, ((fwd, first, x), dy) in enumerate(zip(calls, dys)):
        run(fwd, x, dy, first)
        expected = [e + g for e, g in zip(expected, wgrads[i])]
        if i % 2 == 1:
            for name, param, e in zip(names, params, expected):
                atol = max(1e-3, 64 * torch.finfo(torch.float32).eps * e.abs().max().item())
                torch.testing.assert_close(
                    param.main_grad,
                    e,
                    rtol=1e-5,
                    atol=atol,
                    msg=f"{name}, microbatch {i // 2 + 1} (is_first_microbatch={first})",
                )


@pytest.mark.parametrize("capture", [False, True])
@pytest.mark.parametrize("layout", ["NT", "NN"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_concurrent_gemms(capture, layout, dtype):
    """Check independent caller streams, including two graphs captured on one stream."""
    hidden, experts = 4096, 128
    tokens = 16384 if layout == "NT" else 8192
    input_shape = (tokens, hidden) if layout == "NT" else (experts, hidden)
    output_shape = (experts, hidden) if layout == "NT" else (tokens, hidden)
    reduction = tokens if layout == "NT" else experts
    inputs = [torch.full(input_shape, v, device="cuda", dtype=dtype) for v in (1, 2)]
    grads = [torch.full((tokens, experts), v, device="cuda", dtype=dtype) for v in (1, 3)]
    outputs = [torch.empty(output_shape, device="cuda", dtype=dtype) for _ in inputs]

    def run(i):
        general_gemm(inputs[i], grads[i], dtype, layout=layout, grad=True, out=outputs[i])

    streams = [torch.cuda.Stream() for _ in inputs]
    for stream in streams:
        stream.wait_stream(torch.cuda.current_stream())

    graphs = []
    if capture:
        capture_stream = torch.cuda.Stream()
        capture_stream.wait_stream(torch.cuda.current_stream())
        for i in range(len(inputs)):
            with torch.cuda.stream(capture_stream):
                run(i)
            capture_stream.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=capture_stream):
                run(i)
            graphs.append(graph)

    for stream, output in zip(streams, outputs):
        with torch.cuda.stream(stream):
            output.zero_()

    for _ in range(4):
        for i, stream in enumerate(streams):
            with torch.cuda.stream(stream):
                if capture:
                    graphs[i].replay()
                else:
                    run(i)

    for stream, output, value in zip(streams, outputs, (reduction, 6 * reduction)):
        torch.cuda.current_stream().wait_stream(stream)
        torch.testing.assert_close(output, torch.full_like(output, value), atol=0, rtol=0)


@pytest.mark.parametrize("capture", [False, True])
def test_grouped_gemm_partial_submission(capture, monkeypatch):
    """The first GEMM must complete when a later GEMM throws."""
    monkeypatch.setenv("NVTE_USE_CUTLASS_GROUPED_GEMM", "0")
    dtype = torch.bfloat16
    reduction, hidden, experts = 8192, 512, 64
    inputs = [torch.ones((reduction, hidden), device="cuda", dtype=dtype) for _ in range(2)]
    grads = [torch.ones((reduction, experts), device="cuda", dtype=dtype) for _ in inputs]
    outputs = [torch.empty((experts, hidden), device="cuda", dtype=dtype) for _ in inputs]
    no_bias = torch.empty(0, device="cuda", dtype=dtype)
    valid_bias = torch.zeros(hidden, device="cuda", dtype=dtype)
    invalid_bias = torch.zeros_like(valid_bias, dtype=torch.float32)

    def run(second_bias):
        general_grouped_gemm(
            inputs,
            grads,
            outputs,
            [None, None],
            dtype,
            layout="NT",
            m_splits=[experts, experts],
            bias=[no_bias, second_bias],
            use_bias=True,
        )

    def reject_second_gemm():
        for out in outputs:
            out.fill_(-1)
        # Native bias validation rejects the second call after the first was enqueued.
        with pytest.raises(
            RuntimeError, match="Non-FP8/FP4 GEMM bias dtype must match output dtype"
        ):
            run(invalid_bias)
        return [out.clone() for out in outputs]

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        run(valid_bias)
    stream.synchronize()
    for out in outputs:
        torch.testing.assert_close(out, torch.full_like(out, reduction), atol=0, rtol=0)

    with torch.cuda.stream(stream):
        if capture:
            graph = torch.cuda.CUDAGraph()
            # Capture must end successfully even though a helper-stream GEMM threw.
            with torch.cuda.graph(graph, stream=stream):
                observed = reject_second_gemm()
            inputs[0].fill_(2)
            graph.replay()
        else:
            inputs[0].fill_(2)
            observed = reject_second_gemm()
    stream.synchronize()
    for out, value in zip(observed, (2 * reduction, -1)):
        torch.testing.assert_close(out, torch.full_like(out, value), atol=0, rtol=0)
