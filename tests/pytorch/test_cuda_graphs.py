# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

from typing import Callable, Dict, Iterable, List, Tuple, Union
import pytest
import copy
import gc
import weakref

import torch
from transformer_engine.pytorch import (
    DotProductAttention,
    GroupedLinear,
    LayerNormLinear,
    LayerNormMLP,
    Linear,
    MultiheadAttention,
    TransformerLayer,
    autocast,
    quantized_model_init,
    make_graphed_callables,
    is_fp8_available,
    is_fp8_block_scaling_available,
    is_mxfp8_available,
    is_nvfp4_available,
    is_bf16_available,
)
from transformer_engine.pytorch.quantization import FP8GlobalStateManager
from transformer_engine.pytorch.module.grouped_linear import (
    is_module_grouped_tensor_path_supported,
)
import transformer_engine.pytorch.cpp_extensions.gemm as gemm_module
import transformer_engine.pytorch.ops as te_ops
from transformer_engine.common import recipe
from utils import ModelConfig, recipe_id, reset_rng_states, skip_unsupported_backward_override

# Check if FP8 is supported.
fp8_available = is_fp8_available()
fp8_block_scaling_available = is_fp8_block_scaling_available()
mxfp8_available = is_mxfp8_available()
nvfp4_available = is_nvfp4_available()

# Reset RNG states.
reset_rng_states()

model_configs = {
    "small": ModelConfig(2, 32, 2, 32),
}


def nvfp4_vanilla():
    nvfp4_recipe = recipe.NVFP4BlockScaling()
    nvfp4_recipe.fp4_quant_fwd_inp = recipe.QParams()
    nvfp4_recipe.fp4_quant_fwd_weight = recipe.QParams()
    nvfp4_recipe.fp4_quant_bwd_grad = recipe.QParams()
    return nvfp4_recipe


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
if nvfp4_available:
    fp8_recipes.append(nvfp4_rht_and_2d_quantization())
    fp8_recipes.append(nvfp4_row_scaled())
    fp8_recipes.append(nvfp4_4over6())
if fp8_block_scaling_available:
    fp8_recipes.append(recipe.Float8BlockScaling())
if fp8_available:
    fp8_recipes.append(recipe.Float8CurrentScaling())
    fp8_recipes.append(recipe.DelayedScaling())

# Supported data types
dtypes: List[torch.dtype] = [torch.float32, torch.float16]
if is_bf16_available():  # bf16 requires sm_80 or higher
    dtypes.append(torch.bfloat16)


@pytest.fixture(autouse=True)
def reset_global_fp8_state():
    yield
    FP8GlobalStateManager.reset()


def test_capture_preserves_eager_calibration_for_subclass():
    """Capturing a base and derived layer must preserve later eager calibration."""

    class DerivedLinear(Linear):
        pass

    kwargs = dict(params_dtype=torch.bfloat16, device="cuda")
    modules = (Linear(32, 32, **kwargs), DerivedLinear(32, 32, **kwargs))
    inp = torch.randn(8, 32, device="cuda", dtype=torch.bfloat16)
    graphs = make_graphed_callables(modules, ((inp,), (inp,)), num_warmup_iters=1)
    try:
        for graph in graphs:
            graph(inp).sum().backward()
    finally:
        for graph in graphs:
            graph.reset()

    eager = DerivedLinear(32, 32, **kwargs)
    with autocast(enabled=False, calibrating=True, recipe=recipe.DelayedScaling()):
        eager(inp)
    assert eager.fp8_calibration


def assert_all_equal(l1: List[torch.Tensor], l2: List[torch.Tensor], names=None) -> bool:
    """Check that two lists of tensors match exactly."""
    assert len(l1) == len(l2), "Unequal number of outputs."
    failure_message = "Output mismatches in:"
    failed_tensors = []
    for i, (t1, t2) in enumerate(zip(l1, l2)):
        if not torch.equal(t1, t2):
            failure_message += "\n    "
            if names is None:
                failure_message += f"tensor at idx={i}"
            else:
                failure_message += names[i]
            failed_tensors.append((t1, t2))
    if failed_tensors:
        print(failure_message)
        t1, t2 = failed_tensors[0]
        torch.testing.assert_close(t1, t2, rtol=0, atol=0)


def generate_data(
    model_config: ModelConfig,
    dtype: torch.dtype,
    warmup: bool = False,
    requires_grad: bool = True,
) -> torch.Tensor:
    """Generate synthetic data."""
    gen_func = torch.ones if warmup else torch.randn
    return gen_func(
        model_config.max_seqlen_q,
        model_config.batch_size,
        model_config.hidden_size,
        device="cuda",
        requires_grad=requires_grad,
        dtype=dtype,
    )


def get_outputs(
    model: torch.nn.Module,
    output: Union[torch.Tensor, Iterable[torch.Tensor]],
) -> List[torch.Tensor]:
    """Return grads and params for comparsion."""
    values = []
    for param in model.parameters():
        values.append(param)
        if param.grad is not None:
            values.append(param.grad)
    if isinstance(output, torch.Tensor):
        values.append(output)
    else:
        values.extend(output)
    return values


def reset_graphs(
    graphed_callables: Union[Callable, Tuple[Callable, ...], Dict[Tuple[int, int], Callable]],
) -> None:
    """Reset CUDA graphs."""
    if isinstance(graphed_callables, tuple) or isinstance(graphed_callables, list):
        for callable in graphed_callables:
            callable.reset()
    elif isinstance(graphed_callables, dict):
        for callable in graphed_callables.values():
            callable.reset()
    else:
        graphed_callables.reset()


class _Sequential(torch.nn.Sequential):
    """Sequential model that forwards keyword arguments to modules"""

    def forward(self, input_: torch.Tensor, **kwargs) -> torch.Tensor:
        x = input_
        for module in self:
            x = module(x, **kwargs)
        return x


class _GroupedLinearWrapper(torch.nn.Module):
    """Adapt GroupedLinear to the [seqlen, batch, hidden] data used in this test.

    GroupedLinear expects a 2D `[total_tokens, hidden]` input plus an `m_splits`
    list, so this wrapper flattens the leading dims, splits the tokens evenly
    across the GEMMs, and restores the original shape. It also forwards
    `is_first_microbatch` so the FP8 weight-caching path is exercised under CUDA
    graphs.
    """

    def __init__(
        self,
        hidden_size: int,
        num_gemms: int,
        params_dtype: torch.dtype,
        single_grouped_weight: bool = False,
    ) -> None:
        super().__init__()
        self.num_gemms = num_gemms
        self.grouped_linear = GroupedLinear(
            num_gemms,
            hidden_size,
            hidden_size,
            device="cuda",
            params_dtype=params_dtype,
            single_grouped_weight=single_grouped_weight,
            use_grouped_tensor=True if single_grouped_weight else None,
            bias=not single_grouped_weight,
        )

    def forward(self, input_: torch.Tensor, **kwargs) -> torch.Tensor:
        seqlen, batch, hidden = input_.shape
        x = input_.reshape(seqlen * batch, hidden)
        total_tokens = x.shape[0]
        assert total_tokens % self.num_gemms == 0, "tokens must split evenly across GEMMs"
        split = total_tokens // self.num_gemms
        m_splits = [split] * self.num_gemms
        if self.grouped_linear.single_grouped_weight:
            m_splits = torch.full((self.num_gemms,), split, dtype=torch.int64, device=input_.device)
        out = self.grouped_linear(x, m_splits, **kwargs)
        return out.reshape(seqlen, batch, hidden)


def _primary_weight_cache_scales(model):
    for module in model.modules():
        for name, workspace in getattr(module, "_fp8_workspaces", {}).items():
            weight = getattr(module, name)
            scale_names = (
                ("scale_inv", "columnwise_scale_inv")
                if hasattr(weight, "scale_inv")
                else ("_rowwise_scale_inv", "_columnwise_scale_inv")
            )
            for attribute in scale_names:
                source = getattr(weight, attribute, None)
                if source is not None:
                    yield source.view(torch.uint8), getattr(workspace, attribute).view(torch.uint8)


# Supported modules
_test_cuda_graphs_modules: List[str] = [
    # Put linear first to test the case where the cuda context might not be set in
    # creating TMA descriptor for MXFP8 quantization.
    "linear",
    "transformer",
    "layernorm_mlp_nocheckpoint",
    "layernorm_mlp_checkpoint",
    "layernorm_linear",
    "mha",
    "linear_op",
]


def _test_cuda_graphs(
    *,
    graph_mode: str,
    module: str,
    model_config: ModelConfig,
    num_layers: int,
    dtype: torch.dtype,
    fp8: bool,
    fp8_params: bool,
    fp8_weight_caching: bool,
    fp8_recipe: recipe.Recipe,
    check_weight_cache_skip: bool = False,
) -> List[torch.Tensor]:
    """Helper function for CUDA graph test."""
    reset_rng_states()
    FP8GlobalStateManager.reset()

    # Operation-based API does not support FP8 weight caching.
    if module == "linear_op":
        fp8_weight_caching = False

    # Create modules.
    with quantized_model_init(enabled=fp8_params, recipe=fp8_recipe):
        if module == "transformer":
            modules = [
                TransformerLayer(
                    model_config.hidden_size,
                    model_config.hidden_size,
                    model_config.num_heads,
                    hidden_dropout=0.0,
                    attention_dropout=0.0,
                    fuse_qkv_params=True,
                    params_dtype=dtype,
                )
                for _ in range(num_layers)
            ]
        elif module == "layernorm_mlp_nocheckpoint":
            modules = [
                LayerNormMLP(
                    model_config.hidden_size,
                    model_config.hidden_size,
                    params_dtype=dtype,
                    checkpoint=False,
                )
                for _ in range(num_layers)
            ]
        elif module == "layernorm_mlp_checkpoint":
            modules = [
                LayerNormMLP(
                    model_config.hidden_size,
                    model_config.hidden_size,
                    params_dtype=dtype,
                    checkpoint=True,
                )
                for _ in range(num_layers)
            ]
        elif module == "layernorm_linear":
            modules = [
                LayerNormLinear(
                    model_config.hidden_size,
                    model_config.hidden_size,
                    params_dtype=dtype,
                )
                for _ in range(num_layers)
            ]
        elif module == "mha":
            modules = [
                MultiheadAttention(
                    model_config.hidden_size,
                    model_config.num_heads,
                    attention_dropout=0.0,
                    params_dtype=dtype,
                    fuse_qkv_params=True,
                )
                for _ in range(num_layers)
            ]
        elif module == "linear":
            modules = [
                Linear(
                    model_config.hidden_size,
                    model_config.hidden_size,
                    device="cuda",
                    params_dtype=dtype,
                )
                for _ in range(num_layers)
            ]
        elif module in ("grouped_linear", "grouped_linear_packed"):
            modules = [
                _GroupedLinearWrapper(
                    model_config.hidden_size,
                    num_gemms=2,
                    params_dtype=dtype,
                    single_grouped_weight=module == "grouped_linear_packed",
                )
                for _ in range(num_layers)
            ]
        elif module == "linear_op":
            modules = [
                te_ops.Sequential(
                    te_ops.Linear(
                        model_config.hidden_size,
                        model_config.hidden_size,
                        dtype=dtype,
                    ),
                )
                for _ in range(num_layers)
            ]
        else:
            raise ValueError(f"Unknown module type ({module})")

        # Initialize gradient buffers.
        for module in modules:
            for param in module.parameters():
                param.grad = torch.empty_like(param)

        # Generate model and wrap API to return graphed version.
        if graph_mode == "full":
            # Graph entire model at once.
            model = torch.nn.Sequential(*modules)
            model = make_graphed_callables(
                model,
                (generate_data(model_config, dtype, warmup=True),),
                num_warmup_iters=10,
                enabled=fp8,
                cache_quantized_params=fp8_weight_caching,
                recipe=fp8_recipe,
            )
        elif graph_mode == "individual":
            # Graph individual modules.
            modules = [
                make_graphed_callables(
                    module,
                    (generate_data(model_config, dtype, warmup=True),),
                    num_warmup_iters=10,
                    enabled=fp8,
                    cache_quantized_params=fp8_weight_caching,
                    recipe=fp8_recipe,
                )
                for module in modules
            ]
            model = _Sequential(*modules)
        else:
            model = _Sequential(*modules)

    # Optimizer.
    optimizer = torch.optim.SGD(model.parameters(), lr=0.001)

    try:
        # Training steps.
        for _ in range(3):
            optimizer.zero_grad(set_to_none=False)
            for grad_accumulation_step in range(2):
                input_ = generate_data(model_config, dtype)
                grad_output = generate_data(model_config, dtype, requires_grad=False)
                saved_scales = []
                if check_weight_cache_skip and graph_mode != "none" and grad_accumulation_step:
                    saved_scales = [
                        (source, source.clone(), cached, cached.clone())
                        for source, cached in _primary_weight_cache_scales(model)
                    ]
                    assert saved_scales
                try:
                    for source, _, _, _ in saved_scales:
                        source.bitwise_xor_(0x40)
                    with autocast(enabled=fp8, recipe=fp8_recipe):
                        kwargs = {}
                        if fp8_weight_caching:
                            kwargs["is_first_microbatch"] = grad_accumulation_step == 0
                        output = model(input_, **kwargs)
                    output.backward(grad_output)
                    for _, _, cached, saved in saved_scales:
                        torch.testing.assert_close(cached, saved, rtol=0, atol=0)
                finally:
                    for source, saved, _, _ in saved_scales:
                        source.copy_(saved)
            optimizer.step()

        return get_outputs(model, output)
    finally:
        if graph_mode == "full":
            reset_graphs(model)
        elif graph_mode == "individual":
            reset_graphs(modules)


@pytest.mark.parametrize("module", _test_cuda_graphs_modules)
@pytest.mark.parametrize("dtype", dtypes)
@pytest.mark.parametrize("fp8_params", (False, True))
@pytest.mark.parametrize("fp8_recipe", fp8_recipes + [None], ids=recipe_id)
@pytest.mark.parametrize("backward_override", (None, "high_precision", "dequantized"))
def test_make_graphed_callables(
    *,
    module: str,
    model_config: str = "small",
    num_layers: int = 3,
    dtype: torch.dtype,
    fp8_params: bool,
    fp8_recipe: recipe.Recipe,
    backward_override: str,
    fp8_weight_caching: bool = False,
) -> None:

    fp8 = fp8_recipe is not None

    skip_unsupported_backward_override(module, fp8_recipe, backward_override)
    if fp8:
        fp8_recipe = copy.deepcopy(fp8_recipe)
        fp8_recipe.backward_override = backward_override

    if fp8_params and not fp8:
        pytest.skip("FP8 needed for FP8 parameters.")
    if fp8_weight_caching and not fp8:
        pytest.skip("FP8 needed for FP8 parameters.")
    if fp8 and (fp8_recipe.float8_block_scaling() or fp8_recipe.nvfp4()) and module == "linear_op":
        pytest.skip(
            f"Module not yet supported for {fp8_recipe.__class__.__name__} with CUDA graphs"
        )
    if fp8 and fp8_recipe.nvfp4():
        if getattr(fp8_recipe, "row_scaled_activation", False) and module == "mha":
            pytest.skip("Row-scaled NVFP4 CUDA graph coverage applies to GEMM modules.")
        if dtype not in get_nvfp4_inp_supported_dtypes(fp8_recipe, dtype):
            pytest.skip(
                f"Input dtype {dtype} not supported for NVFP4 Recipe"
                f" {fp8_recipe.__class__.__name__}"
            )
        if fp8_params:
            pytest.skip("NVFP4 params not supported")
    if (
        fp8
        and fp8_recipe.delayed()
        and torch.cuda.get_device_capability() >= (10, 0)
        and module == "layernorm_mlp_checkpoint"
    ):
        pytest.skip(
            "CUDA graphs not supported for LayerNormMLP "
            "with checkpoint=True, SM>=10, "
            "and DelayedScaling recipe"
        )

    # Run model with different CUDA graph settings.
    model_config = model_configs[model_config]
    kwargs = dict(
        module=module,
        model_config=model_config,
        num_layers=num_layers,
        dtype=dtype,
        fp8=fp8,
        fp8_params=fp8_params,
        fp8_weight_caching=fp8_weight_caching,
        fp8_recipe=fp8_recipe,
        check_weight_cache_skip=(
            fp8_weight_caching
            and fp8_params
            and fp8_recipe.mxfp8()
            and module == "linear"
            and dtype == torch.bfloat16
            and backward_override is None
        ),
    )
    # Put graphed callables first to test the case where the cuda context might not be set in
    # creating TMA descriptor for MXFP8 quantization.
    graph_outputs_mode1 = _test_cuda_graphs(graph_mode="full", **kwargs)
    graph_outputs_mode2 = _test_cuda_graphs(graph_mode="individual", **kwargs)
    outputs = _test_cuda_graphs(graph_mode="none", **kwargs)

    # Check that results match.
    assert_all_equal(outputs, graph_outputs_mode1)
    assert_all_equal(outputs, graph_outputs_mode2)


_test_make_graphed_callables_with_fp8_weight_caching_modules = [
    "transformer",
    "layernorm_mlp_nocheckpoint",
    "layernorm_mlp_checkpoint",
    "layernorm_linear",
    "linear",
    "mha",
]


@pytest.mark.parametrize(
    "module",
    _test_make_graphed_callables_with_fp8_weight_caching_modules,
)
@pytest.mark.parametrize("dtype", dtypes)
@pytest.mark.parametrize("fp8_params", (False, True))
@pytest.mark.parametrize("fp8_recipe", fp8_recipes, ids=recipe_id)
@pytest.mark.parametrize("backward_override", (None, "high_precision", "dequantized"))
def test_make_graphed_callables_with_fp8_weight_caching(
    *,
    module: str,
    dtype: torch.dtype,
    fp8_params: bool,
    fp8_recipe: recipe.Recipe,
    backward_override: str,
) -> None:
    test_make_graphed_callables(
        module=module,
        dtype=dtype,
        fp8_params=fp8_params,
        fp8_recipe=fp8_recipe,
        backward_override=backward_override,
        fp8_weight_caching=True,
    )


# Per-tensor FP8 recipes that support GroupedLinear FP8 weight caching.
_grouped_linear_fp8_weight_caching_recipes = []
if fp8_available:
    _grouped_linear_fp8_weight_caching_recipes.append(recipe.DelayedScaling())
    _grouped_linear_fp8_weight_caching_recipes.append(recipe.Float8CurrentScaling())


@pytest.mark.skipif(not fp8_available, reason="FP8 is not supported")
@pytest.mark.parametrize(
    "dtype,fp8_params,fp8_recipe,single_grouped_weight",
    [
        pytest.param(
            dtype,
            fp8_params,
            fp8_recipe,
            False,
            id=f"{recipe_id(fp8_recipe)}-{fp8_params}-dtype{dtype_index}",
        )
        for fp8_recipe in _grouped_linear_fp8_weight_caching_recipes
        for fp8_params in (False, True)
        for dtype_index, dtype in enumerate(dtypes)
    ]
    + [
        pytest.param(
            torch.bfloat16,
            True,
            recipe.NVFP4BlockScaling(disable_stochastic_rounding=True),
            True,
            marks=pytest.mark.skipif(not nvfp4_available, reason="NVFP4 is not supported"),
            id="packed-nvfp4-primary",
        ),
    ],
)
def test_make_graphed_callables_grouped_linear_with_fp8_weight_caching(
    *,
    dtype: torch.dtype,
    fp8_params: bool,
    fp8_recipe: recipe.Recipe,
    single_grouped_weight: bool,
    model_config: str = "small",
    num_layers: int = 3,
) -> None:
    """GroupedLinear must thread `is_first_microbatch` into the FP8 weight-update
    skip tensor under CUDA graphs.

    With `fp8_weight_caching` enabled, the graphed and non-graphed runs only match
    when `skip_fp8_weight_update` is propagated for every microbatch. Before the
    fix, GroupedLinear hardcoded it to `None`, so the cached FP8 weights diverged
    from the eager reference. This regresses if that propagation is dropped again.
    """
    if single_grouped_weight and not is_module_grouped_tensor_path_supported(fp8_recipe, dtype):
        pytest.skip("GroupedTensor GEMM is unavailable for this recipe")
    config = ModelConfig(2, 128, 2, 64) if single_grouped_weight else model_configs[model_config]
    kwargs = dict(
        module="grouped_linear_packed" if single_grouped_weight else "grouped_linear",
        model_config=config,
        num_layers=1 if single_grouped_weight else num_layers,
        dtype=dtype,
        fp8=True,
        fp8_params=fp8_params,
        fp8_weight_caching=True,
        fp8_recipe=fp8_recipe,
        check_weight_cache_skip=single_grouped_weight,
    )
    graph_outputs_full = _test_cuda_graphs(graph_mode="full", **kwargs)
    graph_outputs_individual = _test_cuda_graphs(graph_mode="individual", **kwargs)
    kwargs["fp8_weight_caching"] = not single_grouped_weight
    outputs = _test_cuda_graphs(graph_mode="none", **kwargs)

    assert_all_equal(outputs, graph_outputs_full)
    assert_all_equal(outputs, graph_outputs_individual)


@pytest.mark.skipif(not nvfp4_available, reason="NVFP4 is not supported")
@pytest.mark.parametrize("backward_override", (None, "dequantized"))
def test_make_graphed_callables_grouped_linear_row_scaled_nvfp4(
    *,
    backward_override: str,
    monkeypatch,
    model_config: str = "small",
    num_layers: int = 3,
) -> None:
    """Row-scaled NVFP4 grouped GEMM with host m_splits must be capturable in CUDA graphs."""
    gemm_calls = []
    row_scaled_grouped_gemm = gemm_module._general_grouped_gemm_row_scaled_nvfp4

    def counting_row_scaled_grouped_gemm(*args, **kwargs):
        gemm_calls.append(1)
        return row_scaled_grouped_gemm(*args, **kwargs)

    monkeypatch.setattr(
        gemm_module, "_general_grouped_gemm_row_scaled_nvfp4", counting_row_scaled_grouped_gemm
    )

    fp8_recipe = nvfp4_row_scaled()
    fp8_recipe.backward_override = backward_override
    kwargs = dict(
        module="grouped_linear",
        model_config=model_configs[model_config],
        num_layers=num_layers,
        dtype=torch.bfloat16,
        fp8=True,
        fp8_params=False,
        fp8_weight_caching=False,
        fp8_recipe=fp8_recipe,
    )
    graph_outputs_full = _test_cuda_graphs(graph_mode="full", **kwargs)
    graph_outputs_individual = _test_cuda_graphs(graph_mode="individual", **kwargs)
    outputs = _test_cuda_graphs(graph_mode="none", **kwargs)

    assert gemm_calls
    assert_all_equal(outputs, graph_outputs_full)
    assert_all_equal(outputs, graph_outputs_individual)


def generate_data_for_dot_product_attention(
    model_config: ModelConfig,
    dtype: torch.dtype,
    warmup: bool = False,
) -> List[torch.Tensor]:
    """Generate synthetic data for dot product attention."""
    gen_func = torch.ones if warmup else torch.randn
    return [
        gen_func(
            model_config.max_seqlen_q,
            model_config.batch_size,
            model_config.num_heads,
            model_config.kv_channels,
            device="cuda",
            requires_grad=True,
            dtype=dtype,
        )
        for _ in range(3)
    ]


def _test_cuda_graphs_with_dot_product_attention(
    *,
    with_graph: bool,
    model_config: ModelConfig,
    dtype: torch.dtype,
) -> List[torch.Tensor]:
    """Helper function for CUDA graph test."""
    reset_rng_states()
    FP8GlobalStateManager.reset()

    # Create dot product attention module.
    assert model_config.hidden_size % model_config.num_heads == 0
    model = DotProductAttention(
        model_config.num_heads,
        model_config.kv_channels,
        attention_dropout=0.0,
    )

    # Graph model if needed.
    if with_graph:
        model = make_graphed_callables(
            model,
            generate_data_for_dot_product_attention(model_config, dtype, warmup=True),
            num_warmup_iters=10,
            enabled=False,
        )

    # Forward and backward passes.
    for _ in range(3):
        inputs = generate_data_for_dot_product_attention(model_config, dtype)
        grad_output = generate_data(model_config, dtype, requires_grad=False)
        output = model(*inputs)
        output.backward(grad_output)

    outputs = get_outputs(model, output)
    if with_graph:
        reset_graphs(model)
    return outputs


@pytest.mark.parametrize("dtype", dtypes)
def test_make_graphed_callables_with_dot_product_attention(
    *,
    model_config: str = "small",
    dtype: torch.dtype,
) -> None:
    """Test CUDA graphs with dot product attention."""
    model_config = model_configs[model_config]
    kwargs = dict(model_config=model_config, dtype=dtype)
    outputs = _test_cuda_graphs_with_dot_product_attention(with_graph=False, **kwargs)
    graph_outputs = _test_cuda_graphs_with_dot_product_attention(with_graph=True, **kwargs)
    assert_all_equal(outputs, graph_outputs)


def _test_cuda_graphs_with_kwargs(
    *,
    with_graph: bool,
    model_config: ModelConfig,
    dtype: torch.dtype,
) -> List[torch.Tensor]:
    """Helper function for CUDA graph test with keyword arguments."""
    reset_rng_states()

    # Initialize model.
    model = TransformerLayer(
        model_config.hidden_size,
        model_config.hidden_size,
        model_config.num_heads,
        hidden_dropout=0.0,
        attention_dropout=0.0,
        self_attn_mask_type="arbitrary",
        fuse_qkv_params=True,
        params_dtype=dtype,
    )

    # Initialize gradient buffers.
    for param in model.parameters():
        param.grad = torch.empty_like(param)

    # Make graphed version of model if needed.
    if with_graph:
        attn_mask = torch.zeros(
            (
                model_config.batch_size,
                1,
                model_config.max_seqlen_q,
                model_config.max_seqlen_kv,
            ),
            dtype=torch.bool,
            device="cuda",
        )
        model = make_graphed_callables(
            model,
            (generate_data(model_config, dtype, warmup=True),),
            sample_kwargs=dict(attention_mask=attn_mask),
            allow_unused_input=True,
        )

    # Optimizer.
    optimizer = torch.optim.SGD(model.parameters(), lr=0.001)

    # Training loop.
    for _ in range(3):
        optimizer.zero_grad(set_to_none=False)
        for grad_accumulation_step in range(2):
            input_ = generate_data(model_config, dtype)
            grad_output = generate_data(model_config, dtype, requires_grad=False)
            attn_mask = torch.randint(
                2,
                (
                    model_config.batch_size,
                    1,
                    model_config.max_seqlen_q,
                    model_config.max_seqlen_kv,
                ),
                dtype=torch.bool,
                device="cuda",
            )
            output = model(input_, attention_mask=attn_mask)
            output.backward(grad_output)
        optimizer.step()

    outputs = get_outputs(model, output)
    if with_graph:
        reset_graphs(model)
    return outputs


def test_make_graphed_callables_with_kwargs(
    *,
    model_config: str = "small",
    dtype: torch.dtype = torch.float32,
) -> None:
    """Test CUDA graphs with keyword arguments."""
    model_config = model_configs[model_config]
    kwargs = dict(model_config=model_config, dtype=dtype)
    outputs = _test_cuda_graphs_with_kwargs(with_graph=False, **kwargs)
    graph_outputs = _test_cuda_graphs_with_kwargs(with_graph=True, **kwargs)
    assert_all_equal(outputs, graph_outputs)


@pytest.mark.parametrize("fused", (False, True))
@pytest.mark.parametrize("with_order", (False, True))
@pytest.mark.parametrize("requires_grad", (False, True))
@pytest.mark.parametrize("repeated", (False, True))
def test_make_graphed_callables_preserves_used_parameter_edges(
    fused: bool, with_order: bool, requires_grad: bool, repeated: bool
) -> None:
    """Fused None gradients retain their hooks without connecting unused parameters."""
    reset_rng_states()
    linear = Linear(64, 64, bias=False, params_dtype=torch.float32, fuse_wgrad_accumulation=fused)
    with torch.no_grad():
        linear.weight.fill_(0.125)
    linear.weight.main_grad = torch.zeros_like(linear.weight)
    linear.weight.grad_added_to_main_grad = False
    num_uses = 2 if repeated else 1
    model = torch.nn.Sequential(*([linear] * num_uses))
    unused = torch.nn.Parameter(torch.ones_like(linear.weight))
    unused.grad_added_to_main_grad = True
    model.register_parameter("unused", unused)
    model.register_parameter(
        "frozen", torch.nn.Parameter(torch.ones_like(linear.weight), requires_grad=False)
    )
    sample = torch.ones(32, 64, device="cuda", requires_grad=requires_grad)
    if with_order:
        graphs = make_graphed_callables(
            (model,),
            ((sample,), (sample.detach().clone().requires_grad_(requires_grad),)),
            num_warmup_iters=2,
            _order=[1, -1, 1, -1],
            _num_layers_per_chunk=[1],
            _reuse_graph_input_output_buffers=True,
        )
    else:
        graphs = (make_graphed_callables(model, (sample,), num_warmup_iters=2),)

    seen = {parameter: [] for parameter in model.parameters() if parameter.requires_grad}
    handles = []
    for parameter in seen:
        assert not parameter._backward_hooks
        handles.append(
            parameter.register_hook(
                lambda grad, parameter=parameter: seen[parameter].append(grad is None)
            )
        )
    reference_weight = linear.weight.detach().clone().requires_grad_(True)
    try:
        for step in range(3):
            model.zero_grad(set_to_none=True)
            linear.weight.main_grad.zero_()
            reference_weight.grad = None
            for observations in seen.values():
                observations.clear()
            for microbatch, graph in enumerate(graphs):
                inputs = torch.full_like(sample, step + microbatch + 1).requires_grad_(
                    requires_grad
                )
                reference_inputs = inputs.detach().clone().requires_grad_(requires_grad)
                expected = reference_inputs
                for _ in range(num_uses):
                    expected = torch.nn.functional.linear(expected, reference_weight)
                expected.sum().backward()
                output = graph(inputs)
                torch.testing.assert_close(output, expected, rtol=0, atol=0)
                assert output.requires_grad
                output.sum().backward()
                assert seen[linear.weight] == [fused] * (microbatch + 1)
                assert not seen[unused]
                assert unused.grad is None
                assert model.frozen.grad is None
                if requires_grad:
                    torch.testing.assert_close(inputs.grad, reference_inputs.grad, rtol=0, atol=0)
                if fused:
                    assert linear.weight.grad is None
                    actual_grad = linear.weight.main_grad
                else:
                    actual_grad = linear.weight.grad
                torch.testing.assert_close(actual_grad, reference_weight.grad, rtol=0, atol=0)
    finally:
        for handle in handles:
            handle.remove()
        reset_graphs(graphs)


@pytest.mark.parametrize("with_order", (False, True))
@pytest.mark.parametrize("set_to_none", (False, True))
@pytest.mark.parametrize("bias", (False, True))
@pytest.mark.parametrize("dtype", (torch.float32, torch.bfloat16))
def test_make_graphed_callables_with_delayed_wgrad(with_order, set_to_none, bias, dtype):
    """Delayed replay survives zero_grad and matches independent optimizer steps."""
    reset_rng_states()
    hidden_size, batch_size = 16, 8
    module = Linear(
        hidden_size,
        hidden_size,
        bias=bias,
        params_dtype=dtype,
        delay_wgrad_compute=True,
        fuse_wgrad_accumulation=False,
    )
    reference = torch.nn.Linear(hidden_size, hidden_size, bias=bias, device="cuda", dtype=dtype)
    with torch.no_grad():
        module.weight.fill_(0.25)
        reference.weight.copy_(module.weight)
        if bias:
            module.bias.fill_(0.125)
            reference.bias.copy_(module.bias)
    graph_options = {}
    if with_order:
        graph_options = {"_order": [1, -1, -1.5], "_num_layers_per_chunk": [1]}
    graphed = make_graphed_callables(
        module,
        (torch.ones(batch_size, hidden_size, device="cuda", dtype=dtype, requires_grad=True),),
        **graph_options,
    )
    optimizers = [torch.optim.SGD(model.parameters(), lr=1 / 64) for model in (module, reference)]
    saved_grads = []
    try:
        for _ in range(3):
            for optimizer in optimizers:
                optimizer.zero_grad(set_to_none=set_to_none)
            # Bound the ordinary-allocator reuse pressure and check every buffer.
            guards = [torch.full_like(module.weight, 17 + index) for index in range(32)]
            input_ = torch.randint(-2, 3, (batch_size, hidden_size), device="cuda").to(dtype) / 4
            graph_input = input_.detach().requires_grad_(True)
            reference_input = input_.detach().clone().requires_grad_(True)
            grad_output = (
                torch.randint(-2, 3, (batch_size, hidden_size), device="cuda").to(dtype) / 8
            )
            output, expected = graphed(graph_input), reference(reference_input)
            torch.testing.assert_close(output, expected, rtol=0, atol=0)
            output.backward(grad_output)
            expected.backward(grad_output)
            graphed.backward_dw()
            for index, guard in enumerate(guards):
                torch.testing.assert_close(
                    guard, torch.full_like(guard, 17 + index), rtol=0, atol=0
                )
            torch.testing.assert_close(graph_input.grad, reference_input.grad, rtol=0, atol=0)
            for param, reference_param in zip(module.parameters(), reference.parameters()):
                assert param.grad is not None
                torch.testing.assert_close(param.grad, reference_param.grad, rtol=0, atol=0)
            if set_to_none:
                for grad, snapshot in saved_grads:
                    torch.testing.assert_close(grad, snapshot, rtol=0, atol=0)
                saved_grads.extend(
                    (param.grad, param.grad.clone()) for param in module.parameters()
                )
            for optimizer in optimizers:
                optimizer.step()
            for param, reference_param in zip(module.parameters(), reference.parameters()):
                torch.testing.assert_close(param, reference_param, rtol=0, atol=0)
    finally:
        graphed.reset()


@pytest.mark.parametrize("with_order", (False, True))
@pytest.mark.parametrize("set_to_none", (False, True))
@pytest.mark.parametrize("tied", (False, True))
def test_graphed_delayed_wgrad_accumulates_microbatches(with_order, set_to_none, tied):
    """Separate delayed graphs contribute to shared weights across microbatches.

    Graph replay must match the same TE modules run eagerly bitwise. The independent PyTorch
    FP32 reference gets a TF32 tolerance: TE computes FP32 GEMMs in TF32, so once SGD moves
    the weights off TF32-representable values the two no longer agree bitwise.
    """
    reset_rng_states()
    modules = tuple(
        Linear(16, 16, bias=False, params_dtype=torch.float32, delay_wgrad_compute=True)
        for _ in range(2)
    )
    reference = torch.nn.Sequential(
        *(
            Linear(16, 16, bias=False, params_dtype=torch.float32, delay_wgrad_compute=True)
            for _ in range(2)
        )
    )
    torch_reference = torch.nn.Sequential(
        torch.nn.Linear(16, 16, bias=False, device="cuda"),
        torch.nn.Linear(16, 16, bias=False, device="cuda"),
    )
    if tied:
        modules[1].weight = modules[0].weight
        reference[1].weight = reference[0].weight
        torch_reference[1].weight = torch_reference[0].weight
    with torch.no_grad():
        for module, reference_module, torch_module in zip(modules, reference, torch_reference):
            module.weight.fill_(0.25)
            reference_module.weight.copy_(module.weight)
            torch_module.weight.copy_(module.weight)
    tf32_tols = {"rtol": 1e-2, "atol": 1e-2}
    graph_options = {}
    if with_order:
        graph_options = {"_order": [1, 2, -2, -2.5, -1, -1.5], "_num_layers_per_chunk": [1, 1]}
    graphed = make_graphed_callables(
        modules,
        tuple((torch.ones(8, 16, device="cuda", requires_grad=True),) for _ in modules),
        **graph_options,
    )
    optimizer = torch.optim.SGD(reference.parameters(), lr=1 / 64)
    torch_optimizer = torch.optim.SGD(torch_reference.parameters(), lr=1 / 64)
    parameters = tuple(dict.fromkeys(param for module in modules for param in module.parameters()))
    graph_optimizer = torch.optim.SGD(parameters, lr=1 / 64)
    try:
        for _ in range(3):
            optimizer.zero_grad(set_to_none=set_to_none)
            graph_optimizer.zero_grad(set_to_none=set_to_none)
            torch_optimizer.zero_grad(set_to_none=set_to_none)
            for _ in range(2):
                input_ = torch.randint(-2, 3, (8, 16), device="cuda").float() / 4
                graph_input = input_.detach().requires_grad_(True)
                reference_input = input_.detach().clone().requires_grad_(True)
                torch_input = input_.detach().clone().requires_grad_(True)
                output = graphed[1](graphed[0](graph_input))
                expected = reference(reference_input)
                torch_expected = torch_reference(torch_input)
                torch.testing.assert_close(output, expected, rtol=0, atol=0)
                torch.testing.assert_close(output, torch_expected, **tf32_tols)
                output.sum().backward()
                expected.sum().backward()
                torch_expected.sum().backward()
                for callable_ in reversed(graphed):
                    callable_.backward_dw()
                for reference_module in reversed(reference):
                    reference_module.backward_dw()
                torch.testing.assert_close(graph_input.grad, reference_input.grad, rtol=0, atol=0)
                torch.testing.assert_close(graph_input.grad, torch_input.grad, **tf32_tols)
            for module, reference_module, torch_module in zip(modules, reference, torch_reference):
                assert module.weight.grad is not None
                torch.testing.assert_close(
                    module.weight.grad, reference_module.weight.grad, rtol=0, atol=0
                )
                torch.testing.assert_close(
                    module.weight.grad, torch_module.weight.grad, **tf32_tols
                )
            graph_optimizer.step()
            optimizer.step()
            torch_optimizer.step()
            for module, reference_module, torch_module in zip(modules, reference, torch_reference):
                torch.testing.assert_close(module.weight, reference_module.weight, rtol=0, atol=0)
                torch.testing.assert_close(module.weight, torch_module.weight, **tf32_tols)
    finally:
        reset_graphs(graphed)


@pytest.mark.parametrize(
    "module_cls,size,recipe_factory",
    (
        (LayerNormLinear, 64, None),
        (Linear, 64, recipe.Float8CurrentScaling),
        (LayerNormMLP, 128, recipe.Float8BlockScaling),
    ),
)
@pytest.mark.parametrize(
    "replay_mode",
    ("whole_reverse_dw", "whole_forward_dw", "split_interleaved_dw"),
)
def test_graphed_delayed_wgrad_multi_module_replay_orders(
    module_cls, size, recipe_factory, replay_mode
):
    """Multi-module delayed-wgrad graphs without _order match eager across replay orders."""
    if recipe_factory is recipe.Float8CurrentScaling and not fp8_available:
        pytest.skip("FP8 is not supported on this GPU.")
    if recipe_factory is recipe.Float8BlockScaling and not fp8_block_scaling_available:
        pytest.skip("FP8 block scaling is not supported on this GPU.")

    reset_rng_states()
    torch.manual_seed(0)
    fp8_recipe = recipe_factory() if recipe_factory is not None else None
    graph_layers = [
        module_cls(size, size, bias=False, params_dtype=torch.float32, delay_wgrad_compute=True)
        for _ in range(2)
    ]
    eager_layers = [
        module_cls(size, size, bias=False, params_dtype=torch.float32, delay_wgrad_compute=True)
        for _ in range(2)
    ]
    for graph_layer, eager_layer in zip(graph_layers, eager_layers):
        eager_layer.load_state_dict(graph_layer.state_dict())

    graphed = make_graphed_callables(
        tuple(graph_layers),
        tuple((torch.ones(128, size, device="cuda", requires_grad=True),) for _ in range(2)),
        enabled=fp8_recipe is not None,
        recipe=fp8_recipe,
    )
    try:
        for layer in graph_layers + eager_layers:
            layer.zero_grad(set_to_none=True)

        x = torch.randint(-2, 3, (128, size), device="cuda").float() / 4
        dy = torch.randint(-2, 3, (128, size), device="cuda").float() / 4

        x_eager = x.clone().requires_grad_()
        with autocast(enabled=fp8_recipe is not None, recipe=fp8_recipe):
            y_eager = eager_layers[1](eager_layers[0](x_eager))
        y_eager.backward(dy)
        eager_layers[1].backward_dw()
        eager_layers[0].backward_dw()

        x_graph = x.clone().requires_grad_()
        if replay_mode == "split_interleaved_dw":
            with autocast(enabled=fp8_recipe is not None, recipe=fp8_recipe):
                y0 = graphed[0](x_graph)
                y0_detached = y0.detach().requires_grad_()
                y1 = graphed[1](y0_detached)
            y1.backward(dy)
            graphed[1].backward_dw()
            y0.backward(y0_detached.grad)
            graphed[0].backward_dw()
        else:
            with autocast(enabled=fp8_recipe is not None, recipe=fp8_recipe):
                y_graph = graphed[1](graphed[0](x_graph))
            y_graph.backward(dy)
            dw_order = (1, 0) if replay_mode == "whole_reverse_dw" else (0, 1)
            for idx in dw_order:
                graphed[idx].backward_dw()

        torch.testing.assert_close(x_graph.grad, x_eager.grad, rtol=0, atol=0)
        for graph_layer, eager_layer in zip(graph_layers, eager_layers):
            for graph_param, eager_param in zip(graph_layer.parameters(), eager_layer.parameters()):
                torch.testing.assert_close(graph_param.grad, eager_param.grad, rtol=0, atol=0)
    finally:
        reset_graphs(graphed)


@pytest.mark.parametrize("with_order", (False, True))
def test_graphed_delayed_wgrad_preserves_main_grad(with_order):
    """Fused accumulation continues to write main_grad across optimizer boundaries."""
    reset_rng_states()
    module = Linear(
        16,
        16,
        bias=False,
        params_dtype=torch.float32,
        delay_wgrad_compute=True,
        fuse_wgrad_accumulation=True,
    )
    module.weight.main_grad = torch.zeros_like(module.weight)
    reference = torch.nn.Linear(16, 16, bias=False, device="cuda")
    with torch.no_grad():
        module.weight.fill_(0.25)
        reference.weight.copy_(module.weight)
    graph_options = {}
    if with_order:
        graph_options = {"_order": [1, -1, -1.5], "_num_layers_per_chunk": [1]}
    graphed = make_graphed_callables(
        module, (torch.ones(8, 16, device="cuda", requires_grad=True),), **graph_options
    )
    try:
        for _ in range(2):
            module.zero_grad()
            module.weight.main_grad.zero_()
            reference.zero_grad()
            for _ in range(2):
                input_ = torch.randint(-2, 3, (8, 16), device="cuda").float() / 4
                graphed(input_.detach().requires_grad_(True)).sum().backward()
                reference(input_.detach().clone().requires_grad_(True)).sum().backward()
                graphed.backward_dw()
            assert module.weight.grad is None
            torch.testing.assert_close(
                module.weight.main_grad, reference.weight.grad, rtol=0, atol=0
            )
    finally:
        graphed.reset()


def test_make_graphed_callables_returns_owned_parameter_grads() -> None:
    """Parameter grads returned from graph replay must not alias static graph buffers."""
    reset_rng_states()
    model_config = model_configs["small"]
    dtype = torch.float32
    model = torch.nn.Linear(
        model_config.hidden_size,
        model_config.hidden_size,
        bias=False,
        device="cuda",
        dtype=dtype,
    )
    model = make_graphed_callables(
        model,
        (generate_data(model_config, dtype, warmup=True, requires_grad=False),),
    )

    seen_grads = []

    def save_grad(grad):
        seen_grads.append(grad)
        return grad

    hook = model.weight.register_hook(save_grad)
    try:
        output = model(generate_data(model_config, dtype, requires_grad=False))
        output.backward(generate_data(model_config, dtype, requires_grad=False))

        assert len(seen_grads) == 1
        first_grad = seen_grads[0]
        first_grad_ptr = first_grad.data_ptr()
        first_grad_snapshot = first_grad.clone()

        model.zero_grad(set_to_none=True)

        output = model(generate_data(model_config, dtype, requires_grad=False))
        output.backward(generate_data(model_config, dtype, requires_grad=False))

        assert len(seen_grads) == 2
        assert first_grad.data_ptr() == first_grad_ptr
        assert seen_grads[1].data_ptr() != first_grad_ptr
        torch.testing.assert_close(first_grad, first_grad_snapshot, rtol=0, atol=0)
    finally:
        hook.remove()
        reset_graphs(model)


def test_make_graphed_callables_accumulates_owned_parameter_grads() -> None:
    """Parameter grad accumulation must not reuse overwritten static graph buffers."""
    reset_rng_states()
    model_config = model_configs["small"]
    dtype = torch.float32
    model = torch.nn.Linear(
        model_config.hidden_size,
        model_config.hidden_size,
        bias=False,
        device="cuda",
        dtype=dtype,
    )
    model = make_graphed_callables(
        model,
        (generate_data(model_config, dtype, warmup=True, requires_grad=False),),
    )

    input_1 = generate_data(model_config, dtype, requires_grad=False)
    grad_1 = generate_data(model_config, dtype, requires_grad=False)
    input_2 = generate_data(model_config, dtype, requires_grad=False)
    grad_2 = generate_data(model_config, dtype, requires_grad=False)
    expected_grad = torch.einsum("...o,...i->oi", grad_1, input_1) + torch.einsum(
        "...o,...i->oi", grad_2, input_2
    )

    try:
        model.zero_grad(set_to_none=True)
        model(input_1).backward(grad_1)
        model(input_2).backward(grad_2)
        torch.testing.assert_close(model.weight.grad, expected_grad, rtol=0, atol=0)
    finally:
        reset_graphs(model)


def test_make_graphed_callables_preserves_skipped_parameter_grad_alias() -> None:
    """Delayed-wgrad parameters are excluded from returned-grad clone handling."""
    reset_rng_states()
    model_config = model_configs["small"]
    dtype = torch.float32
    model = torch.nn.Linear(
        model_config.hidden_size,
        model_config.hidden_size,
        bias=False,
        device="cuda",
        dtype=dtype,
    )
    model.weight.skip_backward_post_hook = True
    model = make_graphed_callables(
        model,
        (generate_data(model_config, dtype, warmup=True, requires_grad=False),),
    )

    seen_grads = []

    def save_grad(grad):
        seen_grads.append(grad)
        return grad

    hook = model.weight.register_hook(save_grad)
    try:
        output = model(generate_data(model_config, dtype, requires_grad=False))
        output.backward(generate_data(model_config, dtype, requires_grad=False))

        assert len(seen_grads) == 1
        first_grad_ptr = seen_grads[0].data_ptr()

        model.zero_grad(set_to_none=True)

        output = model(generate_data(model_config, dtype, requires_grad=False))
        output.backward(generate_data(model_config, dtype, requires_grad=False))

        assert len(seen_grads) == 2
        assert seen_grads[1].data_ptr() == first_grad_ptr
    finally:
        hook.remove()
        reset_graphs(model)


def test_make_graphed_callables_can_skip_returned_parameter_grad_clone() -> None:
    """Parameter grad clone handling can be disabled for callers that manage lifetimes."""
    reset_rng_states()
    model_config = model_configs["small"]
    dtype = torch.float32
    model = torch.nn.Linear(
        model_config.hidden_size,
        model_config.hidden_size,
        bias=False,
        device="cuda",
        dtype=dtype,
    )
    model = make_graphed_callables(
        model,
        (generate_data(model_config, dtype, warmup=True, requires_grad=False),),
        clone_param_grads_on_return=False,
    )

    seen_grads = []

    def save_grad(grad):
        seen_grads.append(grad)
        return grad

    hook = model.weight.register_hook(save_grad)
    try:
        output = model(generate_data(model_config, dtype, requires_grad=False))
        output.backward(generate_data(model_config, dtype, requires_grad=False))

        assert len(seen_grads) == 1
        first_grad_ptr = seen_grads[0].data_ptr()

        model.zero_grad(set_to_none=True)

        output = model(generate_data(model_config, dtype, requires_grad=False))
        output.backward(generate_data(model_config, dtype, requires_grad=False))

        assert len(seen_grads) == 2
        assert seen_grads[1].data_ptr() == first_grad_ptr
    finally:
        hook.remove()
        reset_graphs(model)


def test_make_graphed_callables_snapshots_parameter_grad_clone_policy() -> None:
    """Parameter grad clone policy is fixed at capture time."""
    reset_rng_states()
    model_config = model_configs["small"]
    dtype = torch.float32
    model = torch.nn.Linear(
        model_config.hidden_size,
        model_config.hidden_size,
        bias=False,
        device="cuda",
        dtype=dtype,
    )
    model = make_graphed_callables(
        model,
        (generate_data(model_config, dtype, warmup=True, requires_grad=False),),
    )
    model.weight.skip_backward_post_hook = True

    seen_grads = []

    def save_grad(grad):
        seen_grads.append(grad)
        return grad

    hook = model.weight.register_hook(save_grad)
    try:
        output = model(generate_data(model_config, dtype, requires_grad=False))
        output.backward(generate_data(model_config, dtype, requires_grad=False))

        assert len(seen_grads) == 1
        first_grad = seen_grads[0]
        first_grad_ptr = first_grad.data_ptr()
        first_grad_snapshot = first_grad.clone()

        model.zero_grad(set_to_none=True)

        output = model(generate_data(model_config, dtype, requires_grad=False))
        output.backward(generate_data(model_config, dtype, requires_grad=False))

        assert len(seen_grads) == 2
        assert seen_grads[1].data_ptr() != first_grad_ptr
        torch.testing.assert_close(first_grad, first_grad_snapshot, rtol=0, atol=0)
    finally:
        hook.remove()
        reset_graphs(model)


def _make_capture_time_hooks(
    modules: Tuple[torch.nn.Module, ...],
    records: List[Tuple[int, str]],
) -> List[Dict[str, Dict[int, Callable]]]:
    """Make capture-time hooks that record call order."""

    def make_hook(module_idx: int, hook_name: str) -> Callable:
        expected_module = modules[module_idx]

        def hook(module: torch.nn.Module) -> None:
            assert module is expected_module
            assert not torch.cuda.is_current_stream_capturing()
            records.append((module_idx, hook_name))

        return hook

    return [
        {
            "forward_pre_hooks": {0: make_hook(module_idx, "forward_pre_hooks")},
            "forward_hooks": {0: make_hook(module_idx, "forward_hooks")},
            "backward_pre_hooks": {0: make_hook(module_idx, "backward_pre_hooks")},
            "backward_hooks": {0: make_hook(module_idx, "backward_hooks")},
        }
        for module_idx in range(len(modules))
    ]


def test_ordered_warmup_releases_consumed_outputs() -> None:
    """Ordered warmup should only retain outputs until their corresponding backward."""

    class OutputLifetimeModule(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.previous_output = None

        def forward(self, input_: torch.Tensor) -> torch.Tensor:
            is_warmup = not torch.cuda.is_current_stream_capturing()
            if is_warmup and self.previous_output is not None:
                assert self.previous_output() is None
            output = input_ * 2
            if is_warmup:
                self.previous_output = weakref.ref(output)
            return output

    module = OutputLifetimeModule()
    sample_args = tuple((torch.ones(4, 8, device="cuda", requires_grad=True),) for _ in range(2))
    graphed_callables = make_graphed_callables(
        (module,),
        sample_args,
        num_warmup_iters=2,
        _order=[1, -1, 1, -1],
        _num_layers_per_chunk=[1],
    )
    assert module.previous_output is not None
    assert module.previous_output() is None
    reset_graphs(graphed_callables)


def test_unordered_warmup_releases_consumed_outputs() -> None:
    """Unordered warmup should release each output after its corresponding backward."""

    class OutputLifetimeModule(torch.nn.Module):
        def __init__(self, output_refs: list, module_idx: int) -> None:
            super().__init__()
            self.output_refs = output_refs
            self.module_idx = module_idx
            self.capture_started = False

        def forward(self, input_: torch.Tensor) -> torch.Tensor:
            output = input_ * 2
            if torch.cuda.is_current_stream_capturing():
                self.capture_started = True
            else:
                self.output_refs[self.module_idx] = weakref.ref(output)
            return output

    output_refs = [None, None]
    modules = tuple(OutputLifetimeModule(output_refs, module_idx) for module_idx in range(2))

    def first_module_backward_pre_hook(_module: torch.nn.Module) -> None:
        if not modules[0].capture_started:
            assert output_refs[1] is not None
            assert output_refs[1]() is None

    graphed_callables = make_graphed_callables(
        modules,
        tuple((torch.ones(4, 8, device="cuda", requires_grad=True),) for _ in modules),
        num_warmup_iters=2,
        capture_time_hooks=[
            {"backward_pre_hooks": {0: first_module_backward_pre_hook}},
            None,
        ],
    )
    assert all(output_ref is not None and output_ref() is None for output_ref in output_refs)
    reset_graphs(graphed_callables)


def test_inference_warmup_does_not_retain_outputs() -> None:
    """Inference warmup should release outputs as soon as each forward returns."""

    class OutputLifetimeModule(torch.nn.Module):
        def __init__(self, previous_output: list) -> None:
            super().__init__()
            self.previous_output = previous_output

        def forward(self, input_: torch.Tensor) -> torch.Tensor:
            is_warmup = not torch.cuda.is_current_stream_capturing()
            if is_warmup and self.previous_output[0] is not None:
                assert self.previous_output[0]() is None
            output = input_ * 2
            if is_warmup:
                self.previous_output[0] = weakref.ref(output)
            return output

    previous_output = [None]
    modules = tuple(OutputLifetimeModule(previous_output).eval() for _ in range(2))
    graphed_callables = make_graphed_callables(
        modules,
        tuple((torch.ones(4, 8, device="cuda"),) for _ in modules),
        num_warmup_iters=2,
    )
    assert previous_output[0] is not None
    assert previous_output[0]() is None
    reset_graphs(graphed_callables)


def test_reused_capture_buffers_release_outputs_after_backward() -> None:
    """Capture locals must not keep weak-refed output buffers alive."""

    class OutputLifetimeModule(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.previous_capture_output = None

        def forward(self, input_: torch.Tensor) -> torch.Tensor:
            if (
                torch.cuda.is_current_stream_capturing()
                and self.previous_capture_output is not None
            ):
                assert self.previous_capture_output() is None
            output = input_ * 2
            if torch.cuda.is_current_stream_capturing():
                self.previous_capture_output = weakref.ref(output)
            return output

    module = OutputLifetimeModule()
    sample_args = tuple((torch.ones(4, 8, device="cuda", requires_grad=True),) for _ in range(2))
    graphed_callables = make_graphed_callables(
        (module,),
        sample_args,
        _order=[1, -1, 1, -1],
        _num_layers_per_chunk=[1],
        _reuse_graph_input_output_buffers=True,
    )
    assert module.previous_capture_output is not None
    assert module.previous_capture_output() is None
    reset_graphs(graphed_callables)


def test_reset_releases_only_the_selected_callable() -> None:
    """Reset releases one callable's graph state without retaining its peers."""

    class CaptureOutputModule(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.capture_output = None

        def forward(self, input_: torch.Tensor) -> torch.Tensor:
            output = input_ * 2
            if torch.cuda.is_current_stream_capturing():
                self.capture_output = weakref.ref(output)
            return output

    modules = tuple(CaptureOutputModule().cuda() for _ in range(2))
    graphed_callables = make_graphed_callables(
        modules,
        tuple((torch.ones(4, device="cuda", requires_grad=True),) for _ in modules),
    )
    capture_outputs = tuple(module.capture_output for module in modules)
    assert all(output is not None and output() is not None for output in capture_outputs)

    graphed_callables[0].reset()
    graphed_callables[0].reset()
    gc.collect()
    assert capture_outputs[0]() is None
    assert capture_outputs[1]() is not None

    output = graphed_callables[1](torch.randn(4, device="cuda", requires_grad=True))
    output.sum().backward()
    del output
    graphed_callables[1].reset()
    gc.collect()
    assert capture_outputs[1]() is None


@pytest.mark.parametrize("with_order", (False, True))
def test_reset_rejects_all_replay_entry_points(with_order: bool) -> None:
    """Reset is idempotent and terminal for forward and backward replay."""

    class TestModule(torch.nn.Module):
        def forward(self, input_: torch.Tensor) -> torch.Tensor:
            return input_ * 2

    module = TestModule().cuda()
    sample_input = torch.ones(4, device="cuda", requires_grad=True)
    graph_options = {}
    if with_order:
        graph_options = {"_order": [1, -1], "_num_layers_per_chunk": [1]}
    graphed_callable = make_graphed_callables(module, (sample_input,), **graph_options)
    output = graphed_callable(torch.randn_like(sample_input, requires_grad=True))
    torch.cuda.synchronize()

    graphed_callable.reset()
    graphed_callable.reset()
    if not with_order:
        # The eager fallback for a different training state is invalid after reset too.
        graphed_callable.eval()

    error = "has been reset and can no longer be used"
    with pytest.raises(RuntimeError, match=error):
        graphed_callable(torch.randn_like(sample_input, requires_grad=True))
    with pytest.raises(RuntimeError, match=error):
        graphed_callable.backward_dw()
    with pytest.raises(RuntimeError, match=error):
        output.sum().backward()


@pytest.mark.parametrize("with_order", (False, True))
def test_make_graphed_callables_with_capture_time_hooks(with_order: bool) -> None:
    """Test capture-time hooks around warmup and graph capture."""
    num_warmup_iters = 2
    modules = (
        torch.nn.Linear(8, 8, device="cuda"),
        torch.nn.Linear(8, 8, device="cuda"),
    )
    sample_args = tuple((torch.ones(4, 8, device="cuda", requires_grad=True),) for _ in modules)
    records = []
    hook_order = [
        (0, "forward_pre_hooks"),
        (0, "forward_hooks"),
        (1, "forward_pre_hooks"),
        (1, "forward_hooks"),
        (1, "backward_pre_hooks"),
        (1, "backward_hooks"),
        (0, "backward_pre_hooks"),
        (0, "backward_hooks"),
    ]

    graphed_callables = make_graphed_callables(
        modules,
        sample_args,
        num_warmup_iters=num_warmup_iters,
        _order=[1, 2, -2, -1] if with_order else None,
        capture_time_hooks=_make_capture_time_hooks(modules, records),
    )

    assert records == hook_order * (num_warmup_iters + 1)

    for graphed in graphed_callables:
        x = torch.randn(4, 8, device="cuda", requires_grad=True)
        y = graphed(x)
        y.backward(torch.ones_like(y))
    assert records == hook_order * (num_warmup_iters + 1)
    reset_graphs(graphed_callables)


def _test_cuda_graphs_with_interleaved_pipeline_parallelism(
    *,
    with_graph: bool,
    model_config: ModelConfig,
    dtype: torch.dtype,
    reuse_graph_input_output_buffers: bool = False,
    clone_param_grads_on_return: bool = True,
) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
    """Simulate Megatron-LM interleaved pipeline parallelism."""
    reset_rng_states()

    # Pipeline parallel configuration.
    num_layers = 2
    num_microbatches = 3
    layer_order = [1, 2, 1, 2, -2, -1, 1, 2, -2, -1, -2, -1]

    # Initialize model.
    model = torch.nn.ModuleList(
        [
            Linear(
                model_config.hidden_size,
                model_config.hidden_size,
                params_dtype=dtype,
            )
            for _ in range(num_layers)
        ]
    )

    # Initialize gradient buffers.
    for param in model.parameters():
        param.grad = torch.empty_like(param)

    # Make graphed version of model if needed.
    layer_forwards = {
        (i % num_layers, i // num_layers): model[i % num_layers]
        for i in range(num_layers * num_microbatches)
    }
    if with_graph:
        sample_args = tuple(
            (generate_data(model_config, dtype, warmup=True),)
            for _ in range(num_layers * num_microbatches)
        )
        layer_forwards = make_graphed_callables(
            tuple(model),
            sample_args,
            allow_unused_input=True,
            _order=layer_order,
            _reuse_graph_input_output_buffers=reuse_graph_input_output_buffers,
            clone_param_grads_on_return=clone_param_grads_on_return,
        )
        layer_forwards = {
            (i // num_microbatches, i % num_microbatches): forward
            for i, forward in enumerate(layer_forwards)
        }

    # Optimizer.
    optimizer = torch.optim.SGD(model.parameters(), lr=0.001)

    # Training loop.
    for _ in range(3):
        optimizer.zero_grad(set_to_none=False)

        # Generate data.
        inputs = {}
        grad_outputs = {}
        for layer_idx in range(num_layers):
            for microbatch_idx in range(num_microbatches):
                x = generate_data(model_config, dtype)
                dy = generate_data(model_config, dtype, requires_grad=False)
                idxs = (layer_idx, microbatch_idx)
                inputs[idxs] = x
                grad_outputs[idxs] = dy

        # Cache for layer outputs.
        outputs = {}
        output_snapshots = {} if reuse_graph_input_output_buffers else None

        def forward(layer_idx: int, microbatch_idx: int):
            """Helper function for forward steps"""
            idxs = (layer_idx, microbatch_idx)
            outputs[idxs] = layer_forwards[idxs](inputs[idxs])
            if output_snapshots is not None:
                # Reused graph output buffers are only valid until their corresponding backward.
                output_snapshots[idxs] = outputs[idxs].detach().clone()

        def backward(layer_idx: int, microbatch_idx: int):
            """Helper function for backward steps"""
            outputs[layer_idx, microbatch_idx].backward(grad_outputs[layer_idx, microbatch_idx])

        # Forward and backward steps.
        forward(0, 0)
        forward(1, 0)
        forward(0, 1)
        forward(1, 1)
        backward(1, 0)
        backward(0, 0)
        forward(0, 2)
        forward(1, 2)
        backward(1, 1)
        backward(0, 1)
        backward(1, 2)
        backward(0, 2)

        # Optimizer step.
        optimizer.step()

    output_values = output_snapshots if output_snapshots is not None else outputs
    output_values = [y for _, y in sorted(output_values.items())]
    outputs = get_outputs(model, output_values)
    final_weights = [param.detach().clone() for param in model.parameters()]
    if with_graph:
        reset_graphs(layer_forwards)
    return outputs, final_weights


def test_make_graphed_callables_with_interleaved_pipeline_parallelism(
    *,
    model_config: str = "small",
    dtype: torch.dtype = torch.float16,
) -> None:
    """Test CUDA graphs with Megatron-LM interleaved pipeline parallelism."""
    model_config = model_configs[model_config]
    kwargs = dict(model_config=model_config, dtype=dtype)
    outputs, weights = _test_cuda_graphs_with_interleaved_pipeline_parallelism(
        with_graph=False,
        **kwargs,
    )
    graph_outputs, graph_weights = _test_cuda_graphs_with_interleaved_pipeline_parallelism(
        with_graph=True,
        **kwargs,
    )
    assert_all_equal(outputs, graph_outputs)
    assert_all_equal(weights, graph_weights)


def test_make_graphed_callables_with_interleaved_pipeline_parallelism_reused_buffers(
    *,
    model_config: str = "small",
    dtype: torch.dtype = torch.float16,
) -> None:
    """Test CUDA graphs with reused input/output buffers."""
    model_config = model_configs[model_config]
    kwargs = dict(model_config=model_config, dtype=dtype)
    outputs, weights = _test_cuda_graphs_with_interleaved_pipeline_parallelism(
        with_graph=False,
        **kwargs,
    )
    graph_outputs, graph_weights = _test_cuda_graphs_with_interleaved_pipeline_parallelism(
        with_graph=True,
        reuse_graph_input_output_buffers=True,
        **kwargs,
    )
    assert_all_equal(outputs, graph_outputs)
    assert_all_equal(weights, graph_weights)


def test_make_graphed_callables_with_interleaved_pipeline_parallelism_reused_buffers_no_param_grad_clone(
    *,
    model_config: str = "small",
    dtype: torch.dtype = torch.float16,
) -> None:
    """Test reused input/output buffers when returned parameter grad clones are disabled."""
    model_config = model_configs[model_config]
    kwargs = dict(model_config=model_config, dtype=dtype)
    outputs, weights = _test_cuda_graphs_with_interleaved_pipeline_parallelism(
        with_graph=False,
        **kwargs,
    )
    graph_outputs, graph_weights = _test_cuda_graphs_with_interleaved_pipeline_parallelism(
        with_graph=True,
        reuse_graph_input_output_buffers=True,
        clone_param_grads_on_return=False,
        **kwargs,
    )
    assert_all_equal(outputs, graph_outputs)
    assert_all_equal(weights, graph_weights)
