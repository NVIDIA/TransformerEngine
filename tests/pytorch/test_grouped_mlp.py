# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

from __future__ import annotations

from collections.abc import Iterable
from contextlib import nullcontext
import functools
import os
import math
import random
import sys
import types
from typing import Optional
from unittest.mock import Mock

import pytest

import torch

import transformer_engine.pytorch as te
from transformer_engine.pytorch.constants import TE_DType
import transformer_engine.pytorch.ops.fused.grouped_mlp as grouped_mlp_module
from transformer_engine.pytorch.ops.fuser import OperationFuser
from transformer_engine.pytorch.ops._common import is_quantized_tensor
from transformer_engine.pytorch.ops.fused.grouped_mlp import (
    GroupedMLP_CuTeGEMMGLU,
    _cudnn_frontend_version_supported,
    is_glu_activation,
)
from transformer_engine.pytorch.ops.basic.grouped_linear import (
    OUTPUT_BUFFER_KEY,
    GRAD_INPUT_BUFFER_KEY,
    is_op_fuser_grouped_tensor_path_supported,
)
from transformer_engine.pytorch import (
    QuantizedTensor,
    Float8CurrentScalingQuantizer,
    Float8Quantizer,
    MXFP8Quantizer,
    MXFP8Tensor,
    NVFP4Quantizer,
    QuantizerRole,
    is_bf16_available,
)
from transformer_engine.pytorch.tensor.grouped_tensor import GroupedTensor
from transformer_engine.pytorch.triton.nvfp4_dglu_amax import NVFP4_RHT_AMAX_BOUND
from transformer_engine.pytorch.utils import get_device_compute_capability
import transformer_engine_torch as tex

# Import utility functions
from utils import (
    assert_close,
    assert_close_grads,
    assert_close_rms,
    dtype_tols,
    make_recipe,
    MegatronTrainingHelper,
    nvfp4_variant_names,
    quantization_tols,
    reset_rng_states,
)

# Check for supported quantization schemes
fp8_available, reason_for_no_fp8 = te.is_fp8_available(return_reason=True)
mxfp8_available, reason_for_no_mxfp8 = te.is_mxfp8_available(return_reason=True)
nvfp4_available, reason_for_no_nvfp4 = te.is_nvfp4_available(return_reason=True)
fp8_ue5m3_available, reason_for_no_fp8_ue5m3 = te.is_fp8_ue5m3_available(return_reason=True)

# Device arch
device_arch = get_device_compute_capability()
device_is_blackwell = device_arch[0] == 10 and device_arch[1] < 7
device_is_rubin = device_arch[0] == 10 and device_arch[1] == 7

# Small enough that tanh saturates on the FC1 outputs these tests produce.
_TANH_SRELU_CLAMP_SCALE: float = 2.0


def _make_scaled_activation(
    activation: str,
    *,
    glu_interleave_size: Optional[int] = None,
    situ_betas: tuple[float, float] = (4.0, 25.0),
    geglu_limit: float = 7.0,
    geglu_alpha: float = 1.702,
    geglu_offset: float = 1.0,
    **kwargs,
) -> te.ops.BasicOperation:
    """Construct the scaled activation op between the two GEMMs of a grouped MLP."""
    if activation == "scaled_swiglu":
        return te.ops.ScaledSwiGLU(glu_interleave_size=glu_interleave_size, **kwargs)
    if activation == "scaled_situglu":
        return te.ops.ScaledSiTUGLU(
            glu_interleave_size=glu_interleave_size,
            beta1=situ_betas[0],
            beta2=situ_betas[1],
            **kwargs,
        )
    if activation == "scaled_clamped_qgeglu_custom":
        return te.ops.ScaledClampedQGeGLU(
            glu_interleave_size=glu_interleave_size,
            limit=geglu_limit,
            alpha=geglu_alpha,
            glu_linear_offset=geglu_offset,
            **kwargs,
        )
    if activation.startswith("scaled_clamped_qgeglu"):
        return te.ops.ScaledClampedQGeGLU(glu_interleave_size=glu_interleave_size, **kwargs)
    if activation == "scaled_srelu":
        return te.ops.ScaledSReLU(**kwargs)
    if activation == "scaled_tanh_srelu":
        return te.ops.ScaledTanhSReLU(tanh_clamp_scale=_TANH_SRELU_CLAMP_SCALE, **kwargs)
    raise ValueError(f"Unexpected grouped MLP activation ({activation})")


# Supported data types
_dtypes: list[torch.dtype] = [torch.float32, torch.float16]
if is_bf16_available():  # bf16 requires sm_80 or higher
    _dtypes.append(torch.bfloat16)

# Supported quantization recipes
_quantization_list: list[Optional[str]] = [None]
if fp8_available:
    _quantization_list.extend(("fp8_delayed_scaling", "fp8_current_scaling"))
if mxfp8_available:
    _quantization_list.append("mxfp8")
if nvfp4_available:
    _quantization_list.append("nvfp4")
    _quantization_list.append("nvfp4_row_scaled")
    _quantization_list.append("nvfp4_4over6")

# Quantization recipes supported by grouped MLP fused op
_grouped_mlp_quantization_list: list[Optional[str]] = [None]
if mxfp8_available:
    _grouped_mlp_quantization_list.append("mxfp8")
if nvfp4_available:
    _grouped_mlp_quantization_list.append("nvfp4_rht")
    if fp8_ue5m3_available:
        _grouped_mlp_quantization_list.append("nvfp4_rht_ue5m3")


@pytest.fixture(autouse=True, scope="function")
def _reset_rng_states_per_test():
    """Restore torch, CUDA, and Python ``random`` before each test in this module."""
    reset_rng_states()
    yield


def _clear_grouped_glu_kernel_caches() -> None:
    """Clear cached cuDNN wrapper lookups after tests monkeypatch them."""
    fused_cls = te.ops.fused.GroupedMLP_CuTeGEMMGLU
    fused_cls.is_supported.cache_clear()
    fused_cls.grouped_gemm_activation_kernel.cache_clear()
    fused_cls.grouped_gemm_act_hadamard_kernel.cache_clear()
    fused_cls.grouped_gemm_act_hadamard_quant_kernel.cache_clear()
    fused_cls.grouped_gemm_dactivation_kernel.cache_clear()
    bf16_cls = te.ops.fused.GroupedMLP_CuTeGEMMGLUBf16
    bf16_cls.is_supported.cache_clear()
    bf16_cls.grouped_gemm_activation_kernel.cache_clear()
    bf16_cls.grouped_gemm_dactivation_kernel.cache_clear()


@pytest.mark.parametrize(
    "missing", ("forward", "backward", "forward_tensor", "backward_tensor", None)
)
@pytest.mark.parametrize("precision", ("bf16", "mxfp8", "nvfp4"))
def test_uninterleaved_glu_feature_detection(monkeypatch, missing, precision) -> None:
    """Gate/up fusion needs both natural tensor ranks and channel-order support."""
    fake_cudnn = types.ModuleType("cudnn")
    for direction, name in (
        ("forward", "grouped_gemm_glu_wrapper_sm100"),
        ("backward", "grouped_gemm_dglu_wrapper_sm100"),
    ):
        wrapper = types.SimpleNamespace(
            supports_canonical_layouts=missing != f"{direction}_tensor",
            supports_bf16_canonical_layouts=missing != f"{direction}_tensor",
        )
        if direction != missing:
            wrapper.supports_glu_layouts = ("interleaved_32", "gate_then_up")
            wrapper.supports_gate_then_up_precisions = (precision,)
        setattr(fake_cudnn, name, wrapper)
    monkeypatch.setitem(sys.modules, "cudnn", fake_cudnn)
    monkeypatch.setattr(grouped_mlp_module, "get_device_compute_capability", lambda: (10, 0))
    assert grouped_mlp_module._cudnn_frontend_supports_gate_then_up(precision) == (missing is None)
    assert not grouped_mlp_module._cudnn_frontend_supports_gate_then_up("unsupported")
    monkeypatch.setattr(grouped_mlp_module, "get_device_compute_capability", lambda: (10, 7))
    assert not grouped_mlp_module._cudnn_frontend_supports_gate_then_up(precision)
    # An old FE must still fall back on Rubin, even if Blackwell is supported.
    for name in ("grouped_gemm_glu_wrapper_sm100", "grouped_gemm_dglu_wrapper_sm100"):
        getattr(fake_cudnn, name).supports_gate_then_up_archs = ((10, 0), (10, 3), (10, 7))
    assert grouped_mlp_module._cudnn_frontend_supports_gate_then_up(precision) == (missing is None)


@pytest.mark.parametrize("missing", (None, "forward", "backward"))
def test_uninterleaved_glu_ue5m3_feature_detection(monkeypatch, missing):
    """Uninterleaved NVFP4 capability alone does not qualify UE5M3."""
    fake_cudnn = types.ModuleType("cudnn")
    for direction, name in (
        ("forward", "grouped_gemm_glu_wrapper_sm100"),
        ("backward", "grouped_gemm_dglu_wrapper_sm100"),
    ):
        wrapper = types.SimpleNamespace(
            supports_canonical_layouts=True,
            supports_glu_layouts=("interleaved_32", "gate_then_up"),
            supports_gate_then_up_precisions=("nvfp4",),
            supports_gate_then_up_archs=((10, 0), (10, 3), (10, 7)),
        )
        if direction != missing:
            wrapper.supports_gate_then_up_sf_fp8_dtype_overrides = ("e5m3",)
        setattr(fake_cudnn, name, wrapper)
    monkeypatch.setitem(sys.modules, "cudnn", fake_cudnn)
    monkeypatch.setattr(grouped_mlp_module, "get_device_compute_capability", lambda: (10, 7))
    assert grouped_mlp_module._cudnn_frontend_supports_gate_then_up("nvfp4")
    assert grouped_mlp_module._cudnn_frontend_supports_gate_then_up("nvfp4", "e5m3") == (
        missing is None
    )
    monkeypatch.setattr(grouped_mlp_module, "get_device_compute_capability", lambda: (10, 0))
    assert not grouped_mlp_module._cudnn_frontend_supports_gate_then_up("nvfp4", "e5m3")


@pytest.fixture
def traced_cudnn_grouped_glu_wrappers(monkeypatch):
    """Trace real cuDNN grouped GLU wrappers while preserving their execution."""
    try:
        import cudnn
    except ImportError:
        pytest.skip("cuDNN frontend is not installed")

    original_fwd = cudnn.grouped_gemm_glu_wrapper_sm100
    original_bwd = cudnn.grouped_gemm_dglu_wrapper_sm100
    original_hadamard = getattr(cudnn, "grouped_gemm_glu_hadamard_wrapper_sm100", None)
    original_hadamard_quant = getattr(cudnn, "grouped_gemm_glu_hadamard_quant_wrapper_sm100", None)
    calls = []

    def _weight_dtype(kwargs):
        b_tensor = kwargs.get("b_tensor")
        return b_tensor.dtype if b_tensor is not None else kwargs.get("b_dtype")

    def _call_with_layout_check(function, *args, **kwargs):
        if kwargs.get("glu_layout") == "gate_then_up":
            # Launch geometry belongs to cuDNN frontend.
            assert "mma_tiler_mn" not in kwargs
            assert "cluster_shape_mn" not in kwargs
            assert kwargs["a_tensor"].ndim == 2
            b_tensor = kwargs.get("b_tensor")
            if b_tensor is not None:
                assert b_tensor.ndim == 3
                assert b_tensor.shape[0] == kwargs["padded_offsets"].numel()
            for name in ("sfa_tensor", "sfb_tensor"):
                tensor = kwargs.get(name)
                if tensor is not None:
                    assert tensor.is_contiguous(), name
            for name, rank in (("c_tensor", 2), ("prob_tensor", 1), ("dprob_tensor", 1)):
                tensor = kwargs.get(name)
                if tensor is not None:
                    assert tensor.ndim == rank, name
        return function(*args, **kwargs)

    @functools.wraps(original_fwd)
    def traced_fwd(*args, **kwargs):
        calls.append(
            {
                "kind": "fwd",
                "sf_fp8_dtype_override": kwargs.get("sf_fp8_dtype_override"),
                "weight_mode": "dense" if kwargs.get("b_tensor") is not None else "discrete",
                "a_dtype": kwargs["a_tensor"].dtype,
                "b_dtype": _weight_dtype(kwargs),
                "alpha_dtype": kwargs["alpha_tensor"].dtype,
                "prob_dtype": (
                    None if kwargs.get("prob_tensor") is None else kwargs["prob_tensor"].dtype
                ),
                "c_dtype": kwargs["c_dtype"],
                "d_dtype": kwargs["d_dtype"],
                "act_func": kwargs["act_func"],
                **({"glu_layout": kwargs["glu_layout"]} if "glu_layout" in kwargs else {}),
                "situ_betas": (kwargs.get("situ_beta1"), kwargs.get("situ_beta2")),
                "with_bias": kwargs.get("bias_tensor") is not None,
            }
        )
        return _call_with_layout_check(original_fwd, *args, **kwargs)

    @functools.wraps(original_bwd)
    def traced_bwd(*args, **kwargs):
        calls.append(
            {
                "kind": "bwd",
                "sf_fp8_dtype_override": kwargs.get("sf_fp8_dtype_override"),
                "weight_mode": "dense" if kwargs.get("b_tensor") is not None else "discrete",
                "a_dtype": kwargs["a_tensor"].dtype,
                "b_dtype": _weight_dtype(kwargs),
                "c_dtype": kwargs["c_tensor"].dtype,
                "alpha_dtype": kwargs["alpha_tensor"].dtype,
                "beta_dtype": kwargs["beta_tensor"].dtype,
                "prob_dtype": (
                    None if kwargs.get("prob_tensor") is None else kwargs["prob_tensor"].dtype
                ),
                "dprob_dtype": (
                    None if kwargs.get("dprob_tensor") is None else kwargs["dprob_tensor"].dtype
                ),
                "d_dtype": kwargs["d_dtype"],
                "act_func": kwargs["act_func"],
                **({"glu_layout": kwargs["glu_layout"]} if "glu_layout" in kwargs else {}),
                "situ_betas": (kwargs.get("situ_beta1"), kwargs.get("situ_beta2")),
                "generate_dbias": kwargs.get("generate_dbias", False),
            }
        )
        return _call_with_layout_check(original_bwd, *args, **kwargs)

    if original_hadamard is not None:

        @functools.wraps(original_hadamard)
        def traced_hadamard(*args, **kwargs):
            calls.append(
                {
                    "kind": "fwd_hadamard",
                    "sf_fp8_dtype_override": kwargs.get("sf_fp8_dtype_override"),
                    "weight_mode": "dense" if kwargs.get("b_tensor") is not None else "discrete",
                    "a_dtype": kwargs["a_tensor"].dtype,
                    "b_dtype": _weight_dtype(kwargs),
                    "alpha_dtype": kwargs["alpha_tensor"].dtype,
                    "prob_dtype": kwargs["prob_tensor"].dtype,
                    "c_dtype": kwargs["c_dtype"],
                    "d_dtype": kwargs["d_dtype"],
                    "act_func": kwargs["act_func"],
                    **({"glu_layout": kwargs["glu_layout"]} if "glu_layout" in kwargs else {}),
                    "situ_betas": (kwargs.get("situ_beta1"), kwargs.get("situ_beta2")),
                    "with_bias": kwargs.get("bias_tensor") is not None,
                }
            )
            return _call_with_layout_check(original_hadamard, *args, **kwargs)

    if original_hadamard_quant is not None:

        @functools.wraps(original_hadamard_quant)
        def traced_hadamard_quant(*args, **kwargs):
            calls.append(
                {
                    "kind": "fwd_hadamard_quant",
                    "sf_fp8_dtype_override": kwargs.get("sf_fp8_dtype_override"),
                    "act_func": kwargs["act_func"],
                    **({"glu_layout": kwargs["glu_layout"]} if "glu_layout" in kwargs else {}),
                }
            )
            return _call_with_layout_check(original_hadamard_quant, *args, **kwargs)

    _clear_grouped_glu_kernel_caches()
    monkeypatch.setattr(cudnn, "grouped_gemm_glu_wrapper_sm100", traced_fwd)
    monkeypatch.setattr(cudnn, "grouped_gemm_dglu_wrapper_sm100", traced_bwd)
    if original_hadamard is not None:
        monkeypatch.setattr(cudnn, "grouped_gemm_glu_hadamard_wrapper_sm100", traced_hadamard)
    if original_hadamard_quant is not None:
        monkeypatch.setattr(
            cudnn, "grouped_gemm_glu_hadamard_quant_wrapper_sm100", traced_hadamard_quant
        )
    try:
        yield calls
    finally:
        _clear_grouped_glu_kernel_caches()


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
        elif quantization in nvfp4_variant_names:
            if math.prod(dims[:-1]) % 16 != 0 or dims[-1] % 16 != 0:
                pytest.skip("NVFP4 GEMMs require dims that are divisible by 16")

    # Check dtype
    if dtype is not None:
        if quantization in nvfp4_variant_names and dtype != torch.bfloat16:
            pytest.skip("NVFP4 quantization is only supported with BF16 data")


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
    elif quantization == "nvfp4_rht_e4m3_input_unit_scale":
        role = quantizer_role or QuantizerRole(tensor_type="input")
        test = make_recipe(quantization).qfactory(role)(test)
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


class _InjectGrad(torch.autograd.Function):
    """Replace the gradient flowing into ``x`` with ``grad``.

    Mirrors how an FP8 token dispatch delivers a pre-quantized ``GroupedTensor``
    grad output: the downstream op simply returns one as its grad input.
    """

    @staticmethod
    def forward(ctx, x, grad):  # pylint: disable=arguments-differ
        ctx.injected_grad = grad
        return x

    @staticmethod
    def backward(ctx, grad_output):  # pylint: disable=arguments-differ
        return ctx.injected_grad, None


class TestGroupedLinearOp:
    """Tests for advanced features with grouped linear basic op"""

    def test_meta_single_grouped_weight_with_delayed_wgrad(self) -> None:
        """A deferred op shell must not access its grouped parent before it is attached."""
        op = te.ops.GroupedLinear(
            2,
            16,
            16,
            device="meta",
            dtype=torch.bfloat16,
            single_grouped_weight=True,
            delay_wgrad_compute=True,
        )

        assert op._parameters.get("weight") is None
        assert op.weight0.device.type == "meta"

        # Mirror an external caller attaching the grouped parent after constructing
        # the parameterless shell, then verify delayed-wgrad metadata is applied.
        grouped_weight = torch.nn.Parameter(torch.empty(2, 16, 16, device="meta"))
        assert not hasattr(grouped_weight, "skip_backward_post_hook")
        op.register_parameter("weight", grouped_weight)
        for group_idx in range(op.num_groups):
            op.register_parameter(f"weight{group_idx}", None)

        assert grouped_weight.skip_backward_post_hook

    @pytest.mark.parametrize("num_groups", [1, 8])
    @pytest.mark.parametrize("accumulate_into_main_grad", [False, True])
    @pytest.mark.parametrize("delay_wgrad_compute", [False, True])
    def test_wgrad_storage_and_hooks(
        self,
        monkeypatch: pytest.MonkeyPatch,
        num_groups: int,
        accumulate_into_main_grad: bool,
        delay_wgrad_compute: bool,
    ) -> None:
        """Check independent wgrad storage, external main_grad views, and delayed hooks."""
        from transformer_engine.pytorch.ops.basic import grouped_linear as gl

        if not is_op_fuser_grouped_tensor_path_supported(None, torch.bfloat16):
            pytest.skip("Native grouped GEMM is unavailable.")
        op = te.ops.GroupedLinear(
            num_groups,
            128,
            128,
            bias=False,
            device="cuda",
            dtype=torch.bfloat16,
            accumulate_into_main_grad=accumulate_into_main_grad,
            delay_wgrad_compute=delay_wgrad_compute,
        )
        model = te.ops.Sequential(op)
        flat = torch.full((num_groups, 128, 128), 0.25, device="cuda", dtype=torch.float32)
        weights = [getattr(op, f"weight{i}") for i in range(num_groups)]
        for i, weight in enumerate(weights):
            with torch.no_grad():
                weight.fill_(1)
            if accumulate_into_main_grad:
                # Use views of an external flat buffer to check that GEMM preserves aliases.
                weight.main_grad = flat[i]
                weight.overwrite_main_grad = False
                weight.grad_added_to_main_grad = False
        x = torch.full(
            (num_groups * 128, 128), 0.125, device="cuda", dtype=torch.bfloat16, requires_grad=True
        )
        splits = torch.full((num_groups,), 128, device="cuda", dtype=torch.int64)
        seen = []
        original = gl.general_grouped_gemm_for_grouped_tensor

        def gemm(a, b, out, **kwargs):
            if kwargs.get("layout") == "NT":
                assert len(out) == num_groups
                num_storages = len({g.untyped_storage().data_ptr() for g in out})
                assert num_storages == (1 if accumulate_into_main_grad else num_groups)
                assert len({g.data_ptr() for g in out}) == num_groups
                if accumulate_into_main_grad:
                    assert out[0].data_ptr() == flat.data_ptr()
                else:
                    assert all(g._base is None for g in out)
                seen.append(out)
            return original(a, b, out, **kwargs)

        monkeypatch.setattr(gl, "general_grouped_gemm_for_grouped_tensor", gemm)
        hook = Mock()
        op.register_wgrad_accumulation_and_reduce_hooks(hook)
        y = model(x, splits)
        torch.testing.assert_close(y, torch.full_like(y, 16), rtol=0, atol=0)
        y.backward(torch.full_like(y, 0.5))
        if delay_wgrad_compute:
            assert not seen
            hook.assert_not_called()
            op.backward_dw()
            hook.assert_called_once()
        assert len(seen) == 1
        if accumulate_into_main_grad:
            MegatronTrainingHelper.verify_main_grad_accumulation(
                weights,
                expected_main_grads=[torch.full_like(flat[i], 8.25) for i in range(num_groups)],
            )
            for i, weight in enumerate(weights):
                assert weight.main_grad.data_ptr() == flat[i].data_ptr()
        else:
            for weight in weights:
                torch.testing.assert_close(
                    weight.grad, torch.full_like(weight.grad, 8), rtol=0, atol=0
                )

    def test_single_grouped_bias_uses_registered_packed_storage(self) -> None:
        """The grouped bias compute view must alias the registered trainable parent."""
        op = te.ops.GroupedLinear(
            2,
            128,
            128,
            bias=True,
            device="cuda",
            dtype=torch.bfloat16,
            single_grouped_bias=True,
        )

        bias_packed = op._get_packed_bias_tensor(torch.bfloat16)

        assert bias_packed.shape == (op.num_groups, op.out_features)
        assert bias_packed.untyped_storage().data_ptr() == op.bias.rowwise_data.data_ptr()
        assert op.bias.requires_grad
        assert dict(op.named_parameters())["bias"] is op.bias

    @pytest.mark.parametrize("bias", (False, True))
    @pytest.mark.parametrize("dtype", _dtypes)
    @pytest.mark.parametrize("quantization", _quantization_list)
    @pytest.mark.parametrize("quantized_compute", (False, True))
    @pytest.mark.parametrize("quantized_weight", (False, True))
    @pytest.mark.parametrize("input_requires_grad", (False, True))
    @pytest.mark.parametrize("weight_requires_grad", (False, True))
    @pytest.mark.parametrize("delay_wgrad_compute", (False, True))
    @pytest.mark.parametrize("single_grouped_weight", (False, True))
    @pytest.mark.parametrize("single_grouped_bias", (False, True))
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
        delay_wgrad_compute: bool,
        single_grouped_weight: bool,
        single_grouped_bias: bool,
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

        if single_grouped_bias and not bias:
            pytest.skip("single_grouped_bias requires bias=True")
        recipe = make_recipe(quantization)
        compute_recipe = recipe if quantized_compute else None
        if (
            single_grouped_weight or single_grouped_bias
        ) and not is_op_fuser_grouped_tensor_path_supported(
            compute_recipe,
            dtype,
        ):
            # Single grouped parameters intentionally have no split-quantize fallback.
            pytest.skip("Single grouped parameters require the native grouped-tensor path")
        if single_grouped_weight and quantized_weight and quantization in ("fp8_delayed_scaling"):
            pytest.skip(
                "single_grouped_weight does not support FP8 delayed scaling "
                "with quantized_model_init"
            )

        # Random data
        x_ref, x_test = make_reference_and_test_tensors(
            in_shape,
            quantization=quantization,
            test_dtype=dtype,
            test_device=device,
            requires_grad=input_requires_grad,
        )
        dy_ref, dy_test = make_reference_and_test_tensors(
            out_shape,
            quantization=quantization,
            test_dtype=dtype,
            test_device=device,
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
        with te.quantized_model_init(enabled=quantized_weight, recipe=recipe):
            op = te.ops.GroupedLinear(
                group_size,
                in_features,
                out_features,
                bias=bias,
                device=device,
                dtype=dtype,
                delay_wgrad_compute=delay_wgrad_compute,
                single_grouped_weight=single_grouped_weight,
                single_grouped_bias=single_grouped_bias,
                split_alignment=split_alignment,
            )
        with torch.no_grad():
            if single_grouped_weight:
                op_weights = op.weight.quantized_tensors
                if op_weights is None:
                    op_weights = op.weight.split_into_quantized_tensors()
            if single_grouped_bias:
                op_bias_parts = op.bias.split_into_quantized_tensors()
            for group_idx in range(group_size):
                if single_grouped_weight:
                    op_weights[group_idx].copy_(ws_test[group_idx])
                else:
                    getattr(op, f"weight{group_idx}").copy_(ws_test[group_idx])
                if bias:
                    if single_grouped_bias:
                        op_bias_parts[group_idx].reshape(-1).copy_(bs_test[group_idx])
                    else:
                        getattr(op, f"bias{group_idx}").copy_(bs_test[group_idx])
            del ws_test, bs_test
            for param in op.parameters():
                param.requires_grad_(requires_grad=weight_requires_grad)

        # Forward and backward pass with op
        with te.autocast(enabled=quantized_compute, recipe=recipe):
            y_test = op(x_test, split_sizes)
        if input_requires_grad or weight_requires_grad:
            y_test.backward(dy_test)
            if delay_wgrad_compute and weight_requires_grad:
                op.backward_dw()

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
        else:
            assert x_test.grad is None
        if single_grouped_weight:
            if weight_requires_grad:
                dw_test_all = op.weight.grad.to(dtype=torch.float64, device="cpu")
                w_ref_grad = torch.stack([w.grad for w in ws_ref], dim=0)
                torch.testing.assert_close(dw_test_all, w_ref_grad, **tols)
            else:
                assert op.weight.grad is None
        else:
            for group_idx in range(group_size):
                w_test = getattr(op, f"weight{group_idx}")
                if weight_requires_grad:
                    dw_test = w_test.grad.to(dtype=torch.float64, device="cpu")
                    torch.testing.assert_close(dw_test, ws_ref[group_idx].grad, **tols)
                else:
                    assert w_test.grad is None
        if bias:
            if single_grouped_bias:
                if weight_requires_grad:
                    db_test_all = op.bias.grad.to(dtype=torch.float64, device="cpu")
                    b_ref_grad = torch.stack([b.grad for b in bs_ref], dim=0)
                    torch.testing.assert_close(db_test_all, b_ref_grad, **tols)
                else:
                    assert op.bias.grad is None
            else:
                for group_idx in range(group_size):
                    b_test = getattr(op, f"bias{group_idx}")
                    if weight_requires_grad:
                        db_test = b_test.grad.to(dtype=torch.float64, device="cpu")
                        torch.testing.assert_close(db_test, bs_ref[group_idx].grad, **tols)
                    else:
                        assert b_test.grad is None

    @pytest.mark.skipif(not nvfp4_available, reason=reason_for_no_nvfp4)
    @pytest.mark.parametrize("bias", (False, True))
    @pytest.mark.parametrize("input_requires_grad", (False, True))
    def test_grouped_linear_row_scaled_nvfp4_split_quantize_path(
        self,
        monkeypatch,
        *,
        bias: bool,
        input_requires_grad: bool,
        group_size: int = 4,
        in_features: int = 128,
        out_features: int = 256,
        dtype: torch.dtype = torch.bfloat16,
        device: torch.device = "cuda",
    ) -> None:
        """Row-scaled NVFP4 split-quantize fallback matches the grouped-tensor path"""
        recipe = make_recipe("nvfp4_row_scaled")
        if not is_op_fuser_grouped_tensor_path_supported(recipe, dtype):
            pytest.skip("Row-scaled NVFP4 requires the native grouped-tensor path as reference")

        split_quantize_calls = []
        split_quantize_forward = te.ops.GroupedLinear._fuser_forward_split_quantize

        def track_split_quantize(op, *args, **kwargs):
            split_quantize_calls.append(op)
            return split_quantize_forward(op, *args, **kwargs)

        monkeypatch.setattr(
            te.ops.GroupedLinear, "_fuser_forward_split_quantize", track_split_quantize
        )

        split_sizes = torch.tensor([256, 0, 128, 384], dtype=torch.int64, device=device)
        num_tokens = int(split_sizes.sum().item())
        x = torch.randn((num_tokens, in_features), dtype=dtype, device=device)
        dy = torch.randn((num_tokens, out_features), dtype=dtype, device=device)

        ops, results = [], []
        for split_alignment in (128, 64):
            op = te.ops.GroupedLinear(
                group_size,
                in_features,
                out_features,
                bias=bias,
                device=device,
                dtype=dtype,
                split_alignment=split_alignment,
            )
            if ops:
                with torch.no_grad():
                    for param, ref_param in zip(op.parameters(), ops[0].parameters()):
                        param.copy_(ref_param)
            x_test = x.clone().requires_grad_(input_requires_grad)
            with te.autocast(enabled=True, recipe=recipe):
                y = op(x_test, split_sizes)
            y.backward(dy)
            ops.append(op)
            results.append([y, x_test.grad, *(param.grad for param in op.parameters())])

        assert split_quantize_calls == [ops[1]]
        tols = dict(rtol=0.05, atol=0.05)
        for grouped_tensor_result, split_quantize_result in zip(*results):
            if grouped_tensor_result is None:
                assert split_quantize_result is None
                continue
            torch.testing.assert_close(split_quantize_result, grouped_tensor_result, **tols)

    @staticmethod
    def _make_rowwise_mxfp8_wire_input(
        x_hp: torch.Tensor,
        group_size: int,
        split_sizes: torch.Tensor,
    ) -> "GroupedTensor":
        """Rowwise-only MXFP8 GroupedTensor with compact scales (FP8 dispatch wire format)."""
        wire_quantizer = MXFP8Quantizer(
            fp8_dtype=TE_DType[torch.float8_e4m3fn], rowwise=True, columnwise=False
        )
        x_wire = tex.group_quantize(
            x_hp, wire_quantizer, group_size, split_sizes.to(dtype=torch.int64)
        )
        # Sanity: the wire tensor is rowwise-only with unswizzled scales.
        assert x_wire.columnwise_data is None
        assert not x_wire._with_gemm_swizzled_scales
        return x_wire

    @pytest.mark.parametrize("weight_requires_grad", (False, True))
    def test_grouped_linear_prequantized_mxfp8_input(
        self,
        *,
        group_size: int = 4,
        weight_shape: tuple[int, int] = (256, 256),
        split_alignment: int = 128,
        dtype: torch.dtype = torch.bfloat16,
        device: torch.device = "cuda",
        weight_requires_grad: bool,
    ) -> None:
        """Rowwise-only MXFP8 GroupedTensor input (FP8 token dispatch wire format).

        The input arrives already rowwise-quantized with compact scales. The op
        must feed the rowwise data to the forward GEMM as-is and manufacture the
        columnwise copy for the wgrad GEMM. The reference run consumes the
        *dequantized* wire tensor (the only data a layer can see after FP8
        dispatch) on the normal quantize-from-BF16 path; because MXFP8 requant
        is idempotent along the rowwise axis and both paths derive the
        columnwise copy from the same dequantized data, the two runs must match
        bit-for-bit.
        """
        if not mxfp8_available:
            pytest.skip(reason_for_no_mxfp8)
        maybe_skip_quantization("mxfp8", dims=weight_shape, device=device, dtype=dtype)

        # Split sizes (including an empty group)
        split_sizes = [split_alignment * i for i in range(group_size)]
        random.shuffle(split_sizes)
        split_sizes = torch.tensor(split_sizes, dtype=torch.int, device=device)

        out_features, in_features = weight_shape
        total_tokens = int(split_sizes.sum().item())
        in_shape = (total_tokens, in_features)

        # Wire-format input and its exact dequantization (the reference input).
        x_hp = torch.rand(in_shape, dtype=dtype, device=device) - 0.5
        x_wire = self._make_rowwise_mxfp8_wire_input(x_hp, group_size, split_sizes)
        x_ref = tex.group_dequantize(x_wire, TE_DType[dtype]).rowwise_data.view(in_shape)

        dy = torch.rand((total_tokens, out_features), dtype=dtype, device=device) - 0.5
        recipe = make_recipe("mxfp8")
        op = te.ops.GroupedLinear(
            group_size, in_features, out_features, bias=False, device=device, dtype=dtype
        )
        with torch.no_grad():
            for param in op.parameters():
                param.requires_grad_(requires_grad=weight_requires_grad)

        def _run(x):
            with te.autocast(enabled=True, recipe=recipe):
                y = op(x, split_sizes)
            wgrads = []
            if weight_requires_grad:
                y.backward(dy)
                for group_idx in range(group_size):
                    weight = getattr(op, f"weight{group_idx}")
                    wgrads.append(weight.grad.detach().clone())
                    weight.grad = None
            return y.detach(), wgrads

        y_ref, wgrads_ref = _run(x_ref)
        y_test, wgrads_test = _run(x_wire)

        # Bit-exact match expected (identical quantized inputs and kernels).
        torch.testing.assert_close(y_test, y_ref, rtol=0, atol=0)
        for wgrad_test, wgrad_ref in zip(wgrads_test, wgrads_ref):
            torch.testing.assert_close(wgrad_test, wgrad_ref, rtol=0, atol=0)

    @pytest.mark.parametrize("bias_mode", ("none", "plain", "scaled"))
    @pytest.mark.parametrize("weight_requires_grad", (False, True))
    def test_grouped_linear_prequantized_mxfp8_grad(
        self,
        *,
        group_size: int = 4,
        weight_shape: tuple[int, int] = (256, 256),
        split_alignment: int = 128,
        dtype: torch.dtype = torch.bfloat16,
        device: torch.device = "cuda",
        bias_mode: str,
        weight_requires_grad: bool,
    ) -> None:
        """Rowwise-only MXFP8 GroupedTensor grad output (FP8 token dispatch, backward).

        Mirrors ``test_grouped_linear_prequantized_mxfp8_input`` on the backward
        side: the rowwise data feeds the dgrad GEMM and the columnwise copy is
        manufactured for wgrad. Covers all three bias gradient sources: none,
        ``plain`` (fused into the columnwise stage of the quantize kernel, or
        reduced from the dequantized grad when frozen weights leave no columnwise
        stage), and ``scaled`` (``scale_bias``, whose dbias/dscales need the
        dequantized grad because they depend on the routing probabilities).

        With frozen weights TE also requires frozen biases, so bias gradients are
        not observable there; ``dscales`` still is, since the probabilities are an
        input rather than a parameter.
        """
        if not mxfp8_available:
            pytest.skip(reason_for_no_mxfp8)
        maybe_skip_quantization("mxfp8", dims=weight_shape, device=device, dtype=dtype)

        has_bias = bias_mode != "none"
        use_scale_bias = bias_mode == "scaled"

        # Split sizes (including an empty group)
        split_sizes = [split_alignment * i for i in range(group_size)]
        random.shuffle(split_sizes)
        split_sizes = torch.tensor(split_sizes, dtype=torch.int, device=device)

        out_features, in_features = weight_shape
        total_tokens = int(split_sizes.sum().item())

        x = torch.rand((total_tokens, in_features), dtype=dtype, device=device) - 0.5
        dy_hp = torch.rand((total_tokens, out_features), dtype=dtype, device=device) - 0.5
        probs = torch.rand((total_tokens,), dtype=dtype, device=device)

        # Wire-format grad output and its exact dequantization (the reference grad).
        dy_wire = self._make_rowwise_mxfp8_wire_input(dy_hp, group_size, split_sizes)
        dy_ref = tex.group_dequantize(dy_wire, TE_DType[dtype]).rowwise_data.view(
            total_tokens, out_features
        )

        recipe = make_recipe("mxfp8")
        op = te.ops.GroupedLinear(
            group_size,
            in_features,
            out_features,
            bias=has_bias,
            device=device,
            dtype=dtype,
            scale_bias=use_scale_bias,
        )
        if not weight_requires_grad:
            # TE requires bias.requires_grad to match weight.requires_grad.
            for param in op.parameters():
                param.requires_grad_(False)

        def _run(grad):
            x_in = x.detach().clone().requires_grad_()
            probs_in = probs.detach().clone().requires_grad_(use_scale_bias)
            extra_inputs = (split_sizes, probs_in) if use_scale_bias else (split_sizes,)
            with te.autocast(enabled=True, recipe=recipe):
                y = op(x_in, *extra_inputs)
            # Deliver ``grad`` as the op's grad output, as FP8 dispatch would.
            _InjectGrad.apply(y, grad).backward(torch.ones_like(y))
            grads = [("dx", x_in.grad)]
            if use_scale_bias:
                grads.append(("dprobs", probs_in.grad))
            if weight_requires_grad:
                for group_idx in range(group_size):
                    weight = getattr(op, f"weight{group_idx}")
                    grads.append((f"w{group_idx}", weight.grad.detach().clone()))
                    weight.grad = None
                    if has_bias:
                        bias_param = getattr(op, f"bias{group_idx}")
                        grads.append((f"b{group_idx}", bias_param.grad.detach().clone()))
                        bias_param.grad = None
            return grads

        grads_ref = _run(dy_ref)
        grads_test = _run(dy_wire)

        # Bit-exact match expected (identical quantized grads and kernels).
        for (_, grad_test), (_, grad_ref) in zip(grads_test, grads_ref):
            torch.testing.assert_close(grad_test, grad_ref, rtol=0, atol=0)

    @pytest.mark.parametrize("dtype", (torch.bfloat16, torch.float16))
    @pytest.mark.parametrize(
        "quantization",
        [None]
        + (["fp8_current_scaling"] if fp8_available else [])
        + (["mxfp8"] if mxfp8_available else [])
        + (["nvfp4_rht", "nvfp4_row_scaled"] if nvfp4_available else []),
    )
    @pytest.mark.parametrize("quantized_weight", (False, True))
    @pytest.mark.parametrize("bias", (False, True))
    @pytest.mark.parametrize("single_grouped_weight", (False, True))
    @pytest.mark.parametrize("accumulate_into_main_grad", (False, True))
    def test_grouped_linear_cuda_graph_safe(
        self,
        *,
        dtype: torch.dtype,
        quantization: Optional[str],
        quantized_weight: bool,
        bias: bool,
        single_grouped_weight: bool,
        accumulate_into_main_grad: bool,
        device: torch.device = "cuda",
        group_size: int = 4,
        in_features: int = 128,
        out_features: int = 128,
        split_alignment: int = 128,
        token_padding: int = 256,
    ) -> None:
        """GroupedLinear forward+backward should be CUDA graph capturable.

        Exercises the grouped-tensor / cublas-grouped-gemm path which uses
        GPU-resident split offsets and is the only flow safe to capture.
        """

        # Skip invalid configurations
        if quantization is None and quantized_weight:
            pytest.skip("quantized_weight requires a quantization recipe")
        if quantization in nvfp4_variant_names and dtype != torch.bfloat16:
            pytest.skip("NVFP4 grouped GEMM only supports BF16 output")
        recipe = make_recipe(quantization)
        if (
            single_grouped_weight
            and recipe is not None
            and recipe.nvfp4()
            and not recipe.row_scaled_weight
        ):
            pytest.skip(
                "Graph-safe grouped NVFP4 quantization of tensor-scaled weights is not "
                "implemented; single_grouped_weight needs it."
            )
        if not is_op_fuser_grouped_tensor_path_supported(
            recipe,
            dtype,
        ):
            pytest.skip("Configuration falls back to the non-CUDA-graph-safe path")

        single_grouped_bias = bias and single_grouped_weight

        # Split sizes (statically pinned for graph capture)
        split_sizes = [split_alignment * (i + 1) for i in range(group_size)]
        random.shuffle(split_sizes)
        split_sizes = torch.tensor(split_sizes, dtype=torch.int, device=device)

        # Pad input tokens to validate the sync-free flow
        num_active_tokens = split_sizes.sum().item()
        in_shape = (num_active_tokens + token_padding, in_features)
        out_shape = (in_shape[0], out_features)

        with te.quantized_model_init(enabled=quantized_weight, recipe=recipe):
            op = te.ops.GroupedLinear(
                group_size,
                in_features,
                out_features,
                bias=bias,
                device=device,
                dtype=dtype,
                accumulate_into_main_grad=accumulate_into_main_grad,
                single_grouped_weight=single_grouped_weight,
                single_grouped_bias=single_grouped_bias,
            )
            reference_op = te.ops.GroupedLinear(
                group_size,
                in_features,
                out_features,
                bias=bias,
                device=device,
                dtype=dtype,
                accumulate_into_main_grad=accumulate_into_main_grad,
                single_grouped_weight=single_grouped_weight,
                single_grouped_bias=single_grouped_bias,
            )
        reference_op.load_state_dict(op.state_dict())
        if quantized_weight and single_grouped_weight:
            # Copying into a quantized GroupedTensor requantizes from the dequantized
            # row-wise values, which is not exact for 1D column-wise quantization.
            with torch.no_grad():
                for dst, src in zip(
                    reference_op.weight.get_data_tensors(), op.weight.get_data_tensors()
                ):
                    if dst is not None:
                        dst.copy_(src)

        def _weight_params(module: torch.nn.Module) -> list[torch.nn.Parameter]:
            if single_grouped_weight:
                return [module.weight]
            return [getattr(module, f"weight{i}") for i in range(group_size)]

        def _bias_params(module: torch.nn.Module) -> list[torch.nn.Parameter]:
            if not bias:
                return []
            if single_grouped_bias:
                return [module.bias]
            return [getattr(module, f"bias{i}") for i in range(group_size)]

        def _init_main_grads(module: torch.nn.Module, value: float = 0.0) -> None:
            if not accumulate_into_main_grad:
                return
            with torch.no_grad():
                for w in _weight_params(module):
                    if getattr(w, "main_grad", None) is None:
                        w.main_grad = torch.empty(w.size(), device=device, dtype=torch.float32)
                    w.main_grad.fill_(value)

        def _collect_main_grads(module: torch.nn.Module) -> list[torch.Tensor]:
            return [w.main_grad.detach().clone() for w in _weight_params(module)]

        def _zero_param_grads(module: torch.nn.Module) -> None:
            for param in module.parameters():
                if param.grad is None:
                    param.grad = torch.zeros_like(param)
                else:
                    param.grad.zero_()

        static_split_sizes = split_sizes.clone()

        def train_step(
            x: torch.Tensor,
            dy: torch.Tensor,
            out_buf: torch.Tensor,
            *,
            use_graphed: bool,
        ) -> torch.Tensor:
            with te.autocast(enabled=quantization is not None, recipe=recipe):
                out = (
                    graphed_module(x, static_split_sizes)
                    if use_graphed
                    else op(x, static_split_sizes)
                )
            out.backward(dy)
            out_buf.copy_(out)
            return out_buf

        _init_main_grads(op, 0.0)

        static_x = torch.randn(in_shape, device=device, dtype=dtype, requires_grad=True)
        static_dy = torch.randn(out_shape, device=device, dtype=dtype)
        static_out_buf = torch.empty(out_shape, device=device, dtype=dtype)

        graphed_module = te.make_graphed_callables(
            op,
            (static_x, static_split_sizes),
            num_warmup_iters=3,
            enabled=quantization is not None,
            recipe=recipe,
        )

        # Replace static buffers with fresh data (graph captures must replay
        # against new inputs without re-recording).
        fresh_x = torch.randn_like(static_x)
        fresh_dy = torch.randn_like(static_dy)
        with torch.no_grad():
            static_x.copy_(fresh_x)
            static_dy.copy_(fresh_dy)

        # Reset grads & main_grads so the captured iteration starts fresh.
        _zero_param_grads(op)
        _init_main_grads(op, 0.5)
        if static_x.grad is not None:
            static_x.grad.zero_()

        # Replay the graph
        graph_out = (
            train_step(static_x, static_dy, static_out_buf, use_graphed=True).detach().clone()
        )
        torch.cuda.synchronize()
        graph_dx = static_x.grad.detach().clone()
        if accumulate_into_main_grad:
            graph_main_grads = _collect_main_grads(op)
            graph_param_grads: list[torch.Tensor] = []
        else:
            graph_main_grads = []
            graph_param_grads = [param.grad.detach().clone() for param in op.parameters()]

        # Reference: an independent op invoked eagerly with the same fresh
        # inputs and starting grad/main_grad state.
        _zero_param_grads(reference_op)
        _init_main_grads(reference_op, 0.5)

        expected_x = fresh_x.detach().clone().requires_grad_(True)
        expected_dy = fresh_dy.detach().clone()
        with te.autocast(enabled=quantization is not None, recipe=recipe):
            expected_out = reference_op(expected_x, static_split_sizes)
        expected_out.backward(expected_dy)

        tols = dtype_tols(dtype)
        if quantization is not None:
            tols = quantization_tols(quantization)

        # Grouped GEMM only defines rows covered by split_sizes. The padded tail
        # is intentionally outside every group and remains uninitialized.
        assert_close(graph_out[:num_active_tokens], expected_out[:num_active_tokens], **tols)
        assert_close(graph_dx[:num_active_tokens], expected_x.grad[:num_active_tokens], **tols)
        if accumulate_into_main_grad:
            for g, w in zip(graph_main_grads, _weight_params(reference_op)):
                assert_close(g, w.main_grad, **tols)
        else:
            for g, param in zip(graph_param_grads, reference_op.parameters()):
                assert_close(g, param.grad, **tols)


class TestGroupedMLPFusedOp:
    """Tests for grouped MLP fused op"""

    @pytest.mark.parametrize("capability", (False, True))
    @pytest.mark.parametrize("interleave_size", (None, 32, 64))
    def test_uninterleaved_glu_fusion_selection(self, monkeypatch, capability, interleave_size):
        """Recipe matching respects backend support without inspecting custom quantizers."""
        from transformer_engine.common.recipe import (
            CustomRecipe,
            Format,
            MXFP8BlockScaling,
            NVFP4BlockScaling,
        )

        fused_cls = grouped_mlp_module.GroupedMLP_CuTeGEMMGLU
        monkeypatch.setattr(fused_cls, "is_supported", classmethod(lambda cls: True))
        monkeypatch.setattr(grouped_mlp_module, "get_device_compute_capability", lambda: (10, 7))
        supports = Mock(return_value=capability)
        monkeypatch.setattr(grouped_mlp_module, "_cudnn_frontend_supports_gate_then_up", supports)
        fc1 = te.ops.GroupedLinear(1, 128, 256, device="cuda", split_alignment=256)
        fc2 = te.ops.GroupedLinear(1, 128, 128, device="cuda", split_alignment=256)
        activation = te.ops.ScaledSwiGLU(glu_interleave_size=interleave_size)
        ops = [fc1, activation, fc2]
        for recipe, precision, sf_override in (
            (MXFP8BlockScaling(), "mxfp8", None),
            (NVFP4BlockScaling(), "nvfp4", None),
            (NVFP4BlockScaling(fp8_format=Format.UE5M3), "nvfp4", "e5m3"),
        ):
            supports.reset_mock()
            fused = grouped_mlp_module.fuse_glu_ops(ops, recipe=recipe)
            expected = interleave_size == 32 or (interleave_size is None and capability)
            assert (len(fused) == 1 and isinstance(fused[0], fused_cls)) == expected
            if not expected:
                assert fused == ops
            if interleave_size is None:
                if precision == "mxfp8":
                    supports.assert_any_call(precision)
                else:
                    supports.assert_any_call(precision, sf_override)
            else:
                supports.assert_not_called()

        # Matching an opted-in custom recipe must not inspect its quantizers.
        factory = Mock(side_effect=AssertionError("Fusion matching must not call the quantizer"))
        custom = CustomRecipe(qfactory=factory)
        assert grouped_mlp_module.fuse_glu_ops(ops, recipe=custom) == ops
        custom.enable_cutedsl_fused_grouped_mlp = True
        supports.reset_mock()
        fused = grouped_mlp_module.fuse_glu_ops(ops, recipe=custom)
        expected = interleave_size == 32 or (interleave_size is None and capability)
        if expected:
            assert len(fused) == 1 and isinstance(fused[0], fused_cls)
            assert all(actual is original for actual, original in zip(fused[0].basic_ops, ops))
        else:
            assert fused == ops
        factory.assert_not_called()
        if interleave_size is None:
            supports.assert_any_call("mxfp8")
        else:
            supports.assert_not_called()
        if interleave_size is None:
            fc1.out_features = 128
            fc2.in_features = 64
            assert grouped_mlp_module.fuse_glu_ops(ops, recipe=custom) == ops

    @pytest.mark.parametrize(
        "quantization,quantized_weights,single_grouped_weight",
        (
            (None, False, False),
            (None, False, True),
            ("mxfp8", False, False),
            ("mxfp8", False, True),
            ("mxfp8", True, False),
            ("mxfp8", True, True),
            ("nvfp4_rht", False, False),
            ("nvfp4_rht", True, False),
            ("nvfp4_rht_ue5m3", False, False),
            ("nvfp4_rht_ue5m3", True, False),
        ),
    )
    def test_uninterleaved_swiglu(
        self,
        single_grouped_weight,
        quantized_weights,
        quantization,
        traced_cudnn_grouped_glu_wrappers,
    ):
        """Uninterleaved SwiGLU uses fused forward and backward kernels."""
        precision = (
            "bf16"
            if quantization is None
            else "nvfp4" if quantization.startswith("nvfp4") else quantization
        )
        sf_override = "e5m3" if quantization == "nvfp4_rht_ue5m3" else None
        maybe_skip_quantization(quantization)
        fused_cls = (
            grouped_mlp_module.GroupedMLP_CuTeGEMMGLUBf16
            if quantization is None
            else grouped_mlp_module.GroupedMLP_CuTeGEMMGLU
        )
        if not fused_cls.is_supported():
            pytest.skip("The requested fused grouped GLU precision is unavailable")
        if not (grouped_mlp_module._cudnn_frontend_supports_gate_then_up(precision, sf_override)):
            pytest.skip("Uninterleaved fused GLU requires device-specific cuDNN GLU layout support")
        self.test_grouped_mlp(
            enable_fusion=True,
            bias=precision != "nvfp4",
            hidden_size=128,
            group_size=4,
            quantization=quantization,
            single_grouped_weight=single_grouped_weight,
            activation="scaled_swiglu",
            strict_fusion=True,
            glu_interleave_size=None,
            quantized_weights=quantized_weights,
        )
        calls = traced_cudnn_grouped_glu_wrappers
        assert any(call["kind"].startswith("fwd") for call in calls)
        assert any(call["kind"] == "bwd" for call in calls)
        if sf_override is not None:
            assert all(call["sf_fp8_dtype_override"] == sf_override for call in calls)
        assert all(call["glu_layout"] == "gate_then_up" for call in calls)

    @pytest.mark.parametrize(
        "quantization,second_level_scale",
        (
            ("nvfp4_rht", True),
            ("nvfp4_rht_e4m3_input_unit_scale", False),
            ("nvfp4_rht_ue5m3", False),
        ),
    )
    def test_uninterleaved_swiglu_rht(
        self, quantization, second_level_scale, traced_cudnn_grouped_glu_wrappers
    ):
        """Check the actual RHT fusion selected without changing recipe scaling."""
        import cudnn

        maybe_skip_quantization(quantization)
        if not GroupedMLP_CuTeGEMMGLU.is_supported():
            pytest.skip("Fused grouped GLU is unavailable")
        ue5m3 = quantization == "nvfp4_rht_ue5m3"
        sf_override = "e5m3" if ue5m3 else None
        if not grouped_mlp_module._cudnn_frontend_supports_gate_then_up("nvfp4", sf_override):
            pytest.skip("Uninterleaved NVFP4 GLU is unavailable for this scale format")
        expected_kind = "fwd_hadamard" if second_level_scale else "fwd_hadamard_quant"
        wrapper = getattr(
            cudnn,
            {
                "fwd_hadamard": "grouped_gemm_glu_hadamard_wrapper_sm100",
                "fwd_hadamard_quant": "grouped_gemm_glu_hadamard_quant_wrapper_sm100",
            }[expected_kind],
            None,
        )
        if not grouped_mlp_module._cudnn_kernel_supports_gate_then_up(
            wrapper, "nvfp4", sf_override
        ):
            pytest.skip("The requested RHT fusion is unavailable")
        if expected_kind == "fwd_hadamard_quant" and not (
            grouped_mlp_module._cudnn_frontend_version_at_least("1.33.0")
        ):
            pytest.skip("RHT+quant requires FE >= 1.33.0 for correct column-scale packing")
        self.test_grouped_mlp(
            enable_fusion=True,
            bias=False,
            hidden_size=128,
            group_size=4,
            quantization=quantization,
            single_grouped_weight=False,
            activation="scaled_swiglu",
            strict_fusion=True,
            glu_interleave_size=None,
        )
        calls = traced_cudnn_grouped_glu_wrappers
        forwards = [call for call in calls if call["kind"].startswith("fwd")]
        assert forwards and all(call["kind"] == expected_kind for call in forwards)
        assert any(call["kind"] == "bwd" for call in calls)
        assert all(call["glu_layout"] == "gate_then_up" for call in calls)
        if ue5m3:
            assert all(call["sf_fp8_dtype_override"] == "e5m3" for call in calls)

    @pytest.mark.parametrize("glu_interleave_size", (None, 32))
    def test_unit_scale_nvfp4_training(
        self, glu_interleave_size, traced_cudnn_grouped_glu_wrappers
    ):
        """Shared-expert unit scaling preserves NVFP4 forward/backward on both GLU layouts."""
        if not grouped_mlp_module._cudnn_frontend_supports_gate_then_up("nvfp4"):
            pytest.skip("Uninterleaved NVFP4 GLU is unavailable")
        torch.manual_seed(789)
        recipe = make_recipe("nvfp4_rht")
        module, _, _ = _make_dist_grouped_mlp(
            1, 256, 256, glu_interleave_size, torch.bfloat16, "cuda"
        )
        reference, _, _ = _make_dist_grouped_mlp(
            1, 256, 256, glu_interleave_size, torch.bfloat16, "cuda"
        )
        reference.load_state_dict(module.state_dict())
        module[1]._grouped_mlp_unit_activation_scale = True
        splits = torch.tensor([512], device="cuda", dtype=torch.int32)
        x0 = torch.randn(512, 256, device="cuda", dtype=torch.bfloat16)
        dy = torch.randn_like(x0)
        results = []
        for mod, num_scales in ((module, 1), (reference, 512)):
            x = x0.clone().requires_grad_()
            scales = torch.ones(num_scales, device="cuda", dtype=torch.bfloat16)
            with te.autocast(enabled=True, recipe=recipe):
                y = mod(x, splits, scales, splits)
            y.backward(dy)
            _assert_fused(mod)
            results.append((y, x.grad))
        for actual, expected in zip(*results):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        for param, ref_param in zip(module.parameters(), reference.parameters()):
            torch.testing.assert_close(param.grad, ref_param.grad, rtol=0, atol=0)
        calls = traced_cudnn_grouped_glu_wrappers
        expected_forward = "fwd_hadamard"
        assert any(call["kind"] == expected_forward for call in calls)
        assert any(call["kind"] == "bwd" for call in calls)

    @pytest.mark.parametrize("activation_type", (te.ops.ScaledClampedQGeGLU, te.ops.ScaledSiTUGLU))
    def test_uninterleaved_glu_declines_other_activations(self, monkeypatch, activation_type):
        """A SwiGLU layout capability does not silently enable GeGLU or SiTU-GLU."""
        from transformer_engine.common.recipe import MXFP8BlockScaling

        fused_cls = grouped_mlp_module.GroupedMLP_CuTeGEMMGLU
        monkeypatch.setattr(fused_cls, "is_supported", classmethod(lambda cls: True))
        monkeypatch.setattr(
            grouped_mlp_module, "_cudnn_frontend_supports_gate_then_up", lambda *_: True
        )
        fc1 = te.ops.GroupedLinear(1, 128, 256, device="cuda", split_alignment=256)
        fc2 = te.ops.GroupedLinear(1, 128, 128, device="cuda", split_alignment=256)
        activation = activation_type(glu_interleave_size=None)
        ops = [fc1, activation, fc2]
        result = grouped_mlp_module.fuse_grouped_mlp_ops(
            ops,
            recipe=MXFP8BlockScaling(),
            fused_op_cls=fused_cls,
            activation_op_types=(activation_type,),
        )
        assert result == ops

    def test_fusion_requires_supported_grad_output_format(self, monkeypatch) -> None:
        """Fuse E4M3 MXFP8 and NVFP4, but decline MXFP8 with an E5M2 backward."""
        from transformer_engine.common.recipe import Format, MXFP8BlockScaling, NVFP4BlockScaling

        # Skip invalid configurations
        maybe_skip_quantization("mxfp8")
        maybe_skip_quantization("nvfp4")

        fused_op_cls = grouped_mlp_module.GroupedMLP_CuTeGEMMGLU
        monkeypatch.setattr(fused_op_cls, "is_supported", classmethod(lambda cls: True))

        fc1 = te.ops.GroupedLinear(1, 64, 128, bias=False, device="cuda", split_alignment=256)
        activation = te.ops.ScaledSwiGLU(glu_interleave_size=32)
        fc2 = te.ops.GroupedLinear(1, 64, 64, bias=False, device="cuda", split_alignment=256)
        ops = [fc1, activation, fc2]

        def fuse(recipe):
            return grouped_mlp_module.fuse_glu_ops(ops, recipe=recipe)

        def assert_fused(recipe):
            fused_ops = fuse(recipe)
            assert len(fused_ops) == 1
            fused_op = fused_ops[0]
            assert isinstance(fused_op, fused_op_cls)
            assert list(fused_op.basic_ops) == ops

        hybrid = MXFP8BlockScaling(fp8_format=Format.HYBRID)
        assert fuse(hybrid) is ops

        e4m3 = MXFP8BlockScaling(fp8_format=Format.E4M3)
        assert_fused(e4m3)

        fc1.split_alignment = 128
        with pytest.warns(UserWarning, match="split_alignment.*divisible by 256"):
            assert fuse(e4m3) == ops
        fc1.split_alignment = 256

        # NVFP4 quantizes gradients to FP4, so the FP8 format must not gate it. Forcing the
        # lookup to E5M2 is what an NVFP4 recipe would hit if the check were not MXFP8-only.
        monkeypatch.setattr(
            grouped_mlp_module, "get_fp8_torch_dtype", lambda *_, **__: torch.float8_e5m2
        )
        nvfp4 = NVFP4BlockScaling(disable_rht=False)
        assert_fused(nvfp4)

    @pytest.mark.parametrize("bias", (False, True))
    @pytest.mark.parametrize("quantization", _grouped_mlp_quantization_list)
    @pytest.mark.parametrize("single_grouped_weight", (False, True))
    @pytest.mark.parametrize("hidden_size", (128, 256))
    @pytest.mark.parametrize(
        "activation",
        (
            "scaled_swiglu",
            "scaled_clamped_qgeglu",
            "scaled_clamped_qgeglu_custom",
            "scaled_srelu",
            "scaled_tanh_srelu",
        ),
    )
    @pytest.mark.parametrize("enable_fusion", (True, False), ids=("fusion_on", "fusion_off"))
    def test_grouped_mlp(
        self,
        *,
        enable_fusion: bool,
        group_size: int = 4,
        bias: bool,
        hidden_size: int,
        dtype: torch.dtype = torch.bfloat16,
        quantization: Optional[str],
        single_grouped_weight: bool,
        accumulate_into_main_grad: bool = False,
        device: torch.device = "cuda",
        split_alignment: int = 256,
        delay_wgrad_compute: bool = False,
        activation: str,
        situ_betas: tuple[float, float] = (4.0, 25.0),
        strict_fusion: Optional[bool] = None,
        glu_interleave_size: Optional[int] = 32,
        quantized_weights: bool = True,
    ) -> None:
        """GroupedLinear + scaled activation + GroupedLinear"""

        # Split sizes
        if group_size == 1:
            split_sizes = [split_alignment]
        else:
            split_sizes = [split_alignment * i for i in range(group_size)]
        random.shuffle(split_sizes)
        split_sizes = torch.tensor(split_sizes, dtype=torch.int, device=device)

        # Make input shape
        in_shape = (split_sizes.sum().item(), hidden_size)
        out_shape = in_shape

        with_quantization = quantization is not None

        activation_is_glu = activation in (
            "scaled_swiglu",
            "scaled_situglu",
            "scaled_clamped_qgeglu",
            "scaled_clamped_qgeglu_custom",
        )
        if not activation_is_glu:
            glu_interleave_size = None

        single_grouped_bias = bias and single_grouped_weight

        # Skip invalid configurations
        maybe_skip_quantization(
            quantization,
            dims=in_shape,
            device=device,
            dtype=dtype,
        )
        if dtype == torch.bfloat16 and not is_bf16_available():
            pytest.skip("BF16 requires SM 8.0+")
        # Unquantized packed weights run through the BF16 fused grouped MLP.
        if single_grouped_weight and quantization not in ("mxfp8", None):
            pytest.skip("single_grouped_weight is only supported for MXFP8 or BF16")
        if (
            single_grouped_weight
            and quantization is None
            and not is_op_fuser_grouped_tensor_path_supported(None, dtype)
        ):
            # Single grouped parameters have no split-quantize fallback.
            pytest.skip("Single grouped parameters require the native grouped-tensor path")
        if single_grouped_bias and not bias:
            pytest.skip("single_grouped_bias requires bias=True")
        if with_quantization and dtype not in (torch.bfloat16, torch.float16):
            pytest.skip("Quantized group GEMM is only supported with BF16/FP16")
        if not activation_is_glu and quantization not in ["mxfp8"] + list(nvfp4_variant_names):
            pytest.skip("Scaled unary grouped MLP is only supported with MXFP8 or NVFP4")
        if not activation_is_glu and glu_interleave_size is not None:
            pytest.skip("Unary activations do not use GLU interleaving")
        if quantization == "nvfp4_4over6":
            pytest.skip("NVFP4 4over6 grouped quantization is not supported")
        if (
            activation in ("scaled_srelu", "scaled_tanh_srelu")
            and quantization in nvfp4_variant_names
            and bias
        ):
            pytest.skip("NVFP4 SReLU grouped MLP coverage is limited to no-bias")
        if quantization in (
            "nvfp4_rht",
            "nvfp4_rht_e4m3_input_unit_scale",
            "nvfp4_rht_ue5m3",
        ):
            if activation == "scaled_swiglu" and (bias or glu_interleave_size not in (None, 32)):
                pytest.skip("NVFP4 RHT SwiGLU grouped MLP coverage is limited to no-bias")
        if quantization in ("nvfp4_ue5m3", "nvfp4_rht_ue5m3") and activation in (
            "scaled_srelu",
            "scaled_tanh_srelu",
        ):
            pytest.skip(f"NVFP4 RHT grouped MLP with {activation} does not support UE5M3")
        if (
            with_quantization
            and quantization in nvfp4_variant_names
            and activation.startswith("scaled_clamped_qgeglu")
            and bias
        ):
            # TODO: ksivaman: Need to debug numerics for this case.
            pytest.skip("Bias/dbias not yet supported in NVFP4 fused grouped MLP with GeGLU")
        fc1_out_features = 2 * hidden_size if activation_is_glu else hidden_size
        # Activation parameters for clamped QGeGLU variants
        if activation == "scaled_clamped_qgeglu_custom":
            geglu_limit = 5.0
            geglu_alpha = 1.5
            geglu_offset = 0.5
        else:
            geglu_limit = 7.0
            geglu_alpha = 1.702
            geglu_offset = 1.0

        # Random data
        x_ref, x_test = make_reference_and_test_tensors(
            in_shape,
            min=-0.25,
            max=0.25,
            quantization=quantization,
            test_dtype=dtype,
            test_device=device,
        )
        dy_ref, dy_test = make_reference_and_test_tensors(
            out_shape,
            min=-0.25,
            max=0.25,
            quantization=quantization,
            test_dtype=dtype,
            test_device=device,
            requires_grad=False,
            quantizer_role=QuantizerRole(tensor_type="grad_output"),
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

        def _apply_activation(x: torch.Tensor) -> torch.Tensor:
            if activation_is_glu and glu_interleave_size is not None:
                x = x.reshape(
                    -1,
                    2 * hidden_size // (2 * glu_interleave_size),
                    2,
                    glu_interleave_size,
                )
                x = x.transpose(1, 2)
                x = x.reshape(-1, 2 * hidden_size)
            if activation == "scaled_swiglu":
                x1, x2 = x.chunk(2, dim=-1)
                return torch.nn.functional.silu(x1) * x2
            if activation == "scaled_situglu":
                x1, x2 = x.chunk(2, dim=-1)
                beta1, beta2 = situ_betas
                return (
                    beta1
                    * torch.tanh(x1 / beta1)
                    * torch.sigmoid(x1)
                    * beta2
                    * torch.tanh(x2 / beta2)
                )
            if activation.startswith("scaled_clamped_qgeglu"):
                x1, x2 = x.chunk(2, dim=-1)
                lim = torch.tensor(geglu_limit, device=x1.device, dtype=x1.dtype)
                x1c = torch.minimum(x1, lim)
                x2c = torch.clamp(x2, -lim, lim)
                return (x2c + geglu_offset) * (x1c * torch.sigmoid(geglu_alpha * x1c))
            if activation == "scaled_srelu":
                return torch.nn.functional.relu(x).square()
            if activation == "scaled_tanh_srelu":
                s = _TANH_SRELU_CLAMP_SCALE
                return (
                    (s * torch.tanh(torch.nn.functional.relu(x.float()) / s)).square().to(x.dtype)
                )
            raise ValueError(f"Unexpected grouped MLP activation ({activation})")

        # Reference implementation
        xs = torch.split(x_ref, split_sizes.tolist())
        probs = torch.split(probs_ref, split_sizes.tolist())
        ys = []
        for group_idx in range(group_size):
            x = xs[group_idx]
            fc1_out = torch.nn.functional.linear(
                x, fc1_ws_ref[group_idx], bias=fc1_bs_ref[group_idx]
            )
            fc2_in = _apply_activation(fc1_out)
            fc2_in = fc2_in * probs[group_idx].unsqueeze(-1)
            y = torch.nn.functional.linear(fc2_in, fc2_ws_ref[group_idx])
            if bias:
                y = y + fc2_bs_ref[group_idx] * probs[group_idx].unsqueeze(-1)
            ys.append(y)
        y_ref = torch.cat(ys)
        y_ref.backward(dy_ref)

        # Construct operations
        recipe = make_recipe(quantization)

        def _make_scaled_act():
            return _make_scaled_activation(
                activation,
                glu_interleave_size=glu_interleave_size,
                situ_betas=situ_betas,
                geglu_limit=geglu_limit,
                geglu_alpha=geglu_alpha,
                geglu_offset=geglu_offset,
            )

        def _make_module():
            with te.quantized_model_init(
                enabled=with_quantization and quantized_weights, recipe=recipe
            ):
                fc1_op = te.ops.GroupedLinear(
                    group_size,
                    hidden_size,
                    fc1_out_features,
                    bias=bias,
                    device=device,
                    dtype=dtype,
                    single_grouped_weight=single_grouped_weight,
                    single_grouped_bias=single_grouped_bias,
                    accumulate_into_main_grad=accumulate_into_main_grad,
                    delay_wgrad_compute=delay_wgrad_compute,
                    split_alignment=split_alignment,
                )

                fc2_op = te.ops.GroupedLinear(
                    group_size,
                    hidden_size,
                    hidden_size,
                    bias=bias,
                    device=device,
                    dtype=dtype,
                    single_grouped_weight=single_grouped_weight,
                    single_grouped_bias=single_grouped_bias,
                    accumulate_into_main_grad=accumulate_into_main_grad,
                    delay_wgrad_compute=delay_wgrad_compute,
                    scale_bias=bias,
                    split_alignment=split_alignment,
                )
                return te.ops.Sequential(fc1_op, _make_scaled_act(), fc2_op), fc1_op, fc2_op

        module, fc1, fc2 = _make_module()

        # Copy weights
        with torch.no_grad():
            if single_grouped_weight:
                fc1_weights = fc1.weight.quantized_tensors
                if fc1_weights is None:
                    fc1_weights = fc1.weight.split_into_quantized_tensors()
                fc2_weights = fc2.weight.quantized_tensors
                if fc2_weights is None:
                    fc2_weights = fc2.weight.split_into_quantized_tensors()
            for group_idx in range(group_size):
                if single_grouped_weight:
                    fc1_weights[group_idx].copy_(fc1_ws_test[group_idx])
                    fc2_weights[group_idx].copy_(fc2_ws_test[group_idx])
                else:
                    getattr(fc1, f"weight{group_idx}").copy_(fc1_ws_test[group_idx])
                    getattr(fc2, f"weight{group_idx}").copy_(fc2_ws_test[group_idx])
                if bias:
                    if single_grouped_bias:
                        fc1_bparts = fc1.bias.split_into_quantized_tensors()
                        fc2_bparts = fc2.bias.split_into_quantized_tensors()
                        fc1_bparts[group_idx].reshape(-1).copy_(fc1_bs_test[group_idx])
                        fc2_bparts[group_idx].reshape(-1).copy_(fc2_bs_test[group_idx])
                    else:
                        getattr(fc1, f"bias{group_idx}").copy_(fc1_bs_test[group_idx])
                        getattr(fc2, f"bias{group_idx}").copy_(fc2_bs_test[group_idx])
            if accumulate_into_main_grad:
                # 0.5 sentinel lets us reconstruct ``expected = ref_grad + 0.5``
                # below and detect a missed accumulation.
                main_grad_sentinel = 0.5
                if single_grouped_weight:
                    weight_params_for_main_grad = [fc1.weight, fc2.weight]
                else:
                    weight_params_for_main_grad = [
                        getattr(fc, f"weight{i}") for fc in (fc1, fc2) for i in range(group_size)
                    ]
                MegatronTrainingHelper.init_main_grad_buffers(
                    weight_params_for_main_grad,
                    fill_value=main_grad_sentinel,
                    overwrite_main_grad=False,
                )
        del fc1_ws_test, fc1_bs_test, fc2_ws_test, fc2_bs_test

        # Keep the same basic ops and quantizer wiring in both execution paths.
        with pytest.MonkeyPatch.context() as fusion_patch:
            if not enable_fusion:
                grouped_mlp_callbacks = {
                    grouped_mlp_module.fuse_glu_ops,
                    grouped_mlp_module.fuse_unary_activation_ops,
                    grouped_mlp_module.fuse_bf16_ops,
                }
                fusion_patch.setattr(
                    OperationFuser,
                    "forward_backward_fusion_functions",
                    [
                        callback
                        for callback in OperationFuser.forward_backward_fusion_functions
                        if callback not in grouped_mlp_callbacks
                    ],
                )
            with te.autocast(enabled=with_quantization, recipe=recipe):
                fc2_extra = (split_sizes, probs_test) if bias else (split_sizes,)
                y_test = module(x_test, split_sizes, probs_test, *fc2_extra)
            y_test.backward(dy_test)
            if delay_wgrad_compute:
                fc1.backward_dw()
                fc2.backward_dw()

        # Check for expected fusions
        if activation in (
            "scaled_swiglu",
            "scaled_clamped_qgeglu",
            "scaled_clamped_qgeglu_custom",
            "scaled_srelu",
            "scaled_tanh_srelu",
        ):
            cudnn_frontend_supports_grouped_mlp = _cudnn_frontend_version_supported() and (
                device_is_blackwell or device_is_rubin
            )
        elif activation == "scaled_situglu":
            cudnn_frontend_supports_grouped_mlp = (
                _cudnn_frontend_version_supported() and device_is_blackwell
            )
        else:
            raise ValueError(f"Unexpected grouped MLP activation ({activation})")

        expected_grouped_mlp_fusion = cudnn_frontend_supports_grouped_mlp and (
            (
                quantization == "mxfp8"
                and dtype in (torch.bfloat16, torch.float16)
                and (
                    (not activation_is_glu and glu_interleave_size is None)
                    or (
                        activation_is_glu
                        and (
                            glu_interleave_size == 32
                            or (
                                glu_interleave_size is None
                                and fc2.in_features % 128 == 0
                                and activation == "scaled_swiglu"
                                and grouped_mlp_module._cudnn_frontend_supports_gate_then_up(
                                    "mxfp8"
                                )
                            )
                        )
                    )
                )
            )
            or (
                quantization
                in (
                    "nvfp4_rht",
                    "nvfp4_rht_e4m3_input_unit_scale",
                    "nvfp4_rht_ue5m3",
                )
                and dtype == torch.bfloat16
                and (
                    (not activation_is_glu and glu_interleave_size is None)
                    or (
                        activation_is_glu
                        and (
                            glu_interleave_size == 32
                            or (
                                glu_interleave_size is None
                                and fc2.in_features % 128 == 0
                                and activation == "scaled_swiglu"
                                and quantization
                                in (
                                    "nvfp4_rht",
                                    "nvfp4_rht_e4m3_input_unit_scale",
                                    "nvfp4_rht_ue5m3",
                                )
                                and grouped_mlp_module._cudnn_frontend_supports_gate_then_up(
                                    "nvfp4", "e5m3" if quantization == "nvfp4_rht_ue5m3" else None
                                )
                            )
                        )
                    )
                )
            )
        )
        if not enable_fusion:
            expected_ops = [(fc1, [0]), (module[1], [1]), (fc2, [2])]
            fuser = module._module_groups[0]
            for ops in (fuser._forward_ops, fuser._backward_ops):
                assert ops == expected_ops
        elif expected_grouped_mlp_fusion:
            if activation_is_glu:
                fused_cls = te.ops.fused.GroupedMLP_CuTeGEMMGLU
            else:
                fused_cls = te.ops.fused.GroupedMLP_CuTeGEMMUnary
            if strict_fusion is True:
                assert fused_cls.is_supported()
            if fused_cls.is_supported():
                forward_ops = module._module_groups[0]._forward_ops
                backward_ops = module._module_groups[0]._backward_ops
                assert len(forward_ops) == 1
                assert len(backward_ops) == 1
                assert isinstance(
                    forward_ops[0][0],
                    fused_cls,
                )
                assert backward_ops[0][0] is forward_ops[0][0]
        # Unquantized BF16 must fuse on supported devices (including FC1 bias and FC2
        # scale_bias), so these cases cannot pass on the unfused path. Custom GeGLU
        # constants have no BF16 kernel and decline.
        bf16_fused_cls = te.ops.fused.GroupedMLP_CuTeGEMMGLUBf16
        if (
            enable_fusion
            and quantization is None
            and split_alignment % 256 == 0
            and dtype == torch.bfloat16
            and activation in ("scaled_swiglu", "scaled_clamped_qgeglu")
            and bf16_fused_cls.is_supported()
        ):
            forward_ops = module._module_groups[0]._forward_ops
            backward_ops = module._module_groups[0]._backward_ops
            assert len(forward_ops) == 1
            assert isinstance(forward_ops[0][0], bf16_fused_cls)
            assert backward_ops[0][0] is forward_ops[0][0]
        if strict_fusion is False:
            forward_ops = module._module_groups[0]._forward_ops
            backward_ops = module._module_groups[0]._backward_ops
            fused_cls = te.ops.fused.GroupedMLP_CuTeGEMMGLU
            assert not any(isinstance(op, fused_cls) for op, _ in forward_ops)
            assert not any(isinstance(op, fused_cls) for op, _ in backward_ops)
            assert any(isinstance(op, te.ops.ScaledSiTUGLU) for op, _ in forward_ops)
            assert any(isinstance(op, te.ops.ScaledSiTUGLU) for op, _ in backward_ops)

        # Loose tols for sanity checking
        tols = {"rtol": 0.125, "atol": 0.25}
        if quantization in nvfp4_variant_names:
            tols = {"rtol": 0.25, "atol": 0.5}

        # Check values
        assert_close(y_test, y_ref, **tols)
        assert_close_grads(x_test, x_ref, **tols)
        assert_close_grads(probs_test, probs_ref, **tols)
        for group_idx in range(group_size):
            if bias:
                if single_grouped_bias:
                    assert_close(
                        fc2.bias.grad[group_idx],
                        fc2_bs_ref[group_idx].grad,
                        **tols,
                    )
                    assert_close(
                        fc1.bias.grad[group_idx],
                        fc1_bs_ref[group_idx].grad,
                        **tols,
                    )
                else:
                    assert_close_grads(
                        getattr(fc2, f"bias{group_idx}"), fc2_bs_ref[group_idx], **tols
                    )
                    assert_close_grads(
                        getattr(fc1, f"bias{group_idx}"), fc1_bs_ref[group_idx], **tols
                    )
            if not single_grouped_weight and not accumulate_into_main_grad:
                assert_close_grads(
                    getattr(fc2, f"weight{group_idx}"), fc2_ws_ref[group_idx], **tols
                )
                assert_close_grads(
                    getattr(fc1, f"weight{group_idx}"), fc1_ws_ref[group_idx], **tols
                )
        fc1_w_ref_grad = torch.stack([w.grad for w in fc1_ws_ref], dim=0)
        fc2_w_ref_grad = torch.stack([w.grad for w in fc2_ws_ref], dim=0)
        if accumulate_into_main_grad:
            # main_grad should accumulate the ref wgrad onto the 0.5 sentinel.
            # Per-param expected views must line up with
            # ``weight_params_for_main_grad`` registered above.
            fc1_expected = (
                [fc1_w_ref_grad + main_grad_sentinel]
                if single_grouped_weight
                else [g + main_grad_sentinel for g in fc1_w_ref_grad]
            )
            fc2_expected = (
                [fc2_w_ref_grad + main_grad_sentinel]
                if single_grouped_weight
                else [g + main_grad_sentinel for g in fc2_w_ref_grad]
            )
            MegatronTrainingHelper.verify_main_grad_accumulation(
                weight_params_for_main_grad,
                expected_main_grads=fc1_expected + fc2_expected,
                **tols,
            )
        elif single_grouped_weight:
            assert_close(fc1.weight.grad, fc1_w_ref_grad, **tols)
            assert_close(fc2.weight.grad, fc2_w_ref_grad, **tols)

        # Check relative RMS as well as elementwise error for every activation.
        tolerance = quantization_tols(quantization)["rtol"] if with_quantization else 0.02
        assert_close_rms(y_test.detach().cpu(), y_ref.detach().cpu(), rtol=tolerance)
        assert_close_rms(x_test.grad.cpu(), x_ref.grad.cpu(), rtol=tolerance)
        assert_close_rms(probs_test.grad.cpu(), probs_ref.grad.cpu(), rtol=tolerance)
        for fc, weights_ref, biases_ref in (
            (fc1, fc1_ws_ref, fc1_bs_ref),
            (fc2, fc2_ws_ref, fc2_bs_ref),
        ):
            for idx in range(group_size):
                param = fc.weight if single_grouped_weight else getattr(fc, f"weight{idx}")
                grad = param.main_grad if accumulate_into_main_grad else param.grad
                if single_grouped_weight:
                    grad = grad[idx]
                if accumulate_into_main_grad:
                    grad = grad - main_grad_sentinel
                assert_close_rms(grad.cpu(), weights_ref[idx].grad.cpu(), rtol=tolerance)
                if bias:
                    grad = (
                        fc.bias.grad[idx] if single_grouped_bias else getattr(fc, f"bias{idx}").grad
                    )
                    assert_close_rms(grad.cpu(), biases_ref[idx].grad.cpu(), rtol=tolerance)

    @pytest.mark.skipif(not nvfp4_available, reason=reason_for_no_nvfp4)
    @pytest.mark.parametrize("bias", (False, True))
    @pytest.mark.parametrize(
        "activation", ("scaled_swiglu", "scaled_clamped_qgeglu", "scaled_srelu")
    )
    @pytest.mark.parametrize("accumulate_into_main_grad", (False, True))
    def test_grouped_mlp_row_scaled_nvfp4(
        self,
        *,
        bias: bool,
        activation: str,
        accumulate_into_main_grad: bool,
    ) -> None:
        """GroupedLinear + scaled activation + GroupedLinear with row-scaled NVFP4"""
        self.test_grouped_mlp(
            enable_fusion=True,
            bias=bias,
            hidden_size=256,
            quantization="nvfp4_row_scaled",
            single_grouped_weight=False,
            activation=activation,
            accumulate_into_main_grad=accumulate_into_main_grad,
        )

    @pytest.mark.skipif(not mxfp8_available, reason=reason_for_no_mxfp8)
    @pytest.mark.parametrize("situ_betas", ((4.0, 25.0), (2.0, 8.0)))
    def test_grouped_mlp_situglu_mxfp8_fallback(
        self, monkeypatch, situ_betas: tuple[float, float]
    ) -> None:
        """A cuDNN frontend below the minimum version executes the native activation."""
        native_calls = []
        original_native_fwd = tex.scaled_situglu
        original_native_bwd = tex.scaled_dsituglu

        def traced_native_fwd(*args, **kwargs):
            native_calls.append("fwd")
            return original_native_fwd(*args, **kwargs)

        def traced_native_bwd(*args, **kwargs):
            native_calls.append("bwd")
            return original_native_bwd(*args, **kwargs)

        monkeypatch.setattr(tex, "scaled_situglu", traced_native_fwd)
        monkeypatch.setattr(tex, "scaled_dsituglu", traced_native_bwd)
        monkeypatch.setattr(
            grouped_mlp_module,
            "_cudnn_frontend_version_supported",
            lambda: False,
        )
        # The unfused GroupedLinear bias-gradient path uses an atomic Triton
        # reduction. This test intentionally exercises that fallback even when
        # the surrounding test job requests deterministic algorithms.
        monkeypatch.setenv("NVTE_ALLOW_NONDETERMINISTIC_ALGO", "1")
        _clear_grouped_glu_kernel_caches()
        try:
            self.test_grouped_mlp(
                enable_fusion=True,
                group_size=4,
                bias=True,
                hidden_size=128,
                quantization="mxfp8",
                single_grouped_weight=False,
                activation="scaled_situglu",
                situ_betas=situ_betas,
                strict_fusion=False,
            )
            torch.cuda.synchronize()
            assert native_calls == ["fwd", "bwd"]
        finally:
            _clear_grouped_glu_kernel_caches()

    @pytest.mark.skipif(not mxfp8_available, reason=reason_for_no_mxfp8)
    @pytest.mark.parametrize("single_grouped_weight", (False, True), ids=("discrete", "dense"))
    @pytest.mark.parametrize(
        "activation,situ_betas,act_func,dact_func",
        (
            ("scaled_situglu", (4.0, 25.0), "situglu", "dsituglu"),
            ("scaled_situglu", (2.0, 8.0), "situglu", "dsituglu"),
            ("scaled_swiglu", (4.0, 25.0), "swiglu", "dswiglu"),
        ),
        ids=("situ-k3", "situ-generic", "swiglu"),
    )
    def test_grouped_mlp_glu_mxfp8_real_cudnn_fusion(
        self,
        monkeypatch,
        traced_cudnn_grouped_glu_wrappers,
        single_grouped_weight: bool,
        activation: str,
        situ_betas: tuple[float, float],
        act_func: str,
        dact_func: str,
    ) -> None:
        """Real cuDNN MXFP8 GLU wrappers execute with TE's generated argument dtypes."""
        if not _cudnn_frontend_version_supported():
            pytest.skip("Requires cuDNN frontend >= 1.31.0")
        if not device_is_blackwell:
            pytest.skip("cuDNN frontend only supports SiTU-GLU on Blackwell")
        fused_cls = te.ops.fused.GroupedMLP_CuTeGEMMGLU
        assert fused_cls.is_supported()
        # FC2 bias-gradient accumulation uses an atomic Triton reduction.
        monkeypatch.setenv("NVTE_ALLOW_NONDETERMINISTIC_ALGO", "1")

        self.test_grouped_mlp(
            enable_fusion=True,
            group_size=4,
            bias=True,
            hidden_size=128,
            dtype=torch.bfloat16,
            quantization="mxfp8",
            single_grouped_weight=single_grouped_weight,
            activation=activation,
            situ_betas=situ_betas,
            strict_fusion=True,
        )
        torch.cuda.synchronize()

        expected_mode = "dense" if single_grouped_weight else "discrete"
        expected_situ_betas = situ_betas if activation == "scaled_situglu" else (None, None)
        expected_calls = [
            {
                "kind": "fwd",
                "sf_fp8_dtype_override": None,
                "weight_mode": expected_mode,
                "a_dtype": torch.float8_e4m3fn,
                "b_dtype": torch.float8_e4m3fn,
                "alpha_dtype": torch.bfloat16,
                "prob_dtype": torch.bfloat16,
                "c_dtype": torch.bfloat16,
                "d_dtype": torch.float8_e4m3fn,
                "act_func": act_func,
                "situ_betas": expected_situ_betas,
                "with_bias": True,
            },
            {
                "kind": "bwd",
                "sf_fp8_dtype_override": None,
                "weight_mode": expected_mode,
                "a_dtype": torch.float8_e4m3fn,
                "b_dtype": torch.float8_e4m3fn,
                "c_dtype": torch.bfloat16,
                "alpha_dtype": torch.bfloat16,
                "beta_dtype": torch.bfloat16,
                "prob_dtype": torch.float32,
                "dprob_dtype": torch.float32,
                "d_dtype": torch.float8_e4m3fn,
                "act_func": dact_func,
                "situ_betas": expected_situ_betas,
                "generate_dbias": True,
            },
        ]
        assert traced_cudnn_grouped_glu_wrappers == expected_calls

    @pytest.mark.skipif(not nvfp4_available, reason=reason_for_no_nvfp4)
    @pytest.mark.parametrize("situ_betas", ((4.0, 25.0), (2.0, 8.0)))
    def test_grouped_mlp_situglu_nvfp4_real_cudnn_hadamard_fusion(
        self,
        monkeypatch,
        traced_cudnn_grouped_glu_wrappers,
        situ_betas: tuple[float, float],
    ) -> None:
        """NVFP4 SiTU uses cuDNN's fused GLU-Hadamard forward when available."""
        if not _cudnn_frontend_version_supported():
            pytest.skip("Requires cuDNN frontend >= 1.31.0")
        if not device_is_blackwell:
            pytest.skip("cuDNN frontend only supports SiTU-GLU on Blackwell")
        assert te.ops.fused.GroupedMLP_CuTeGEMMGLU.is_supported()
        # FC2 bias-gradient accumulation uses an atomic Triton reduction.
        monkeypatch.setenv("NVTE_ALLOW_NONDETERMINISTIC_ALGO", "1")

        self.test_grouped_mlp(
            enable_fusion=True,
            group_size=4,
            bias=True,
            hidden_size=128,
            dtype=torch.bfloat16,
            quantization="nvfp4_rht",
            single_grouped_weight=False,
            activation="scaled_situglu",
            situ_betas=situ_betas,
            strict_fusion=True,
        )
        torch.cuda.synchronize()

        # The recipe randomizes the Hadamard transform, so the fused GLU-Hadamard kernel
        # is only used when the cuDNN frontend applies the sign mask.
        uses_hadamard_kernel = (
            grouped_mlp_module._cudnn_frontend_supports_grouped_gemm_hadamard_sign_mask()
        )
        assert traced_cudnn_grouped_glu_wrappers == [
            {
                "kind": "fwd_hadamard" if uses_hadamard_kernel else "fwd",
                "sf_fp8_dtype_override": None,
                "weight_mode": "discrete",
                "a_dtype": torch.float4_e2m1fn_x2,
                "b_dtype": torch.float4_e2m1fn_x2,
                "alpha_dtype": torch.float32,
                "prob_dtype": torch.float32,
                "c_dtype": torch.bfloat16,
                "d_dtype": torch.bfloat16,
                "act_func": "situglu",
                "situ_betas": situ_betas,
                "with_bias": True,
            },
            {
                "kind": "bwd",
                "sf_fp8_dtype_override": None,
                "weight_mode": "discrete",
                "a_dtype": torch.float4_e2m1fn_x2,
                "b_dtype": torch.float4_e2m1fn_x2,
                "c_dtype": torch.bfloat16,
                "alpha_dtype": torch.float32,
                "beta_dtype": torch.float32,
                "prob_dtype": torch.float32,
                "dprob_dtype": torch.float32,
                "d_dtype": torch.bfloat16,
                "act_func": "dsituglu",
                "situ_betas": situ_betas,
                "generate_dbias": True,
            },
        ]

    @pytest.mark.parametrize("activation", ("scaled_swiglu", "scaled_srelu", "scaled_tanh_srelu"))
    @pytest.mark.parametrize("disable_cudnn", (None, "1"), ids=("cutedsl", "cublas"))
    @pytest.mark.parametrize("group_size", (4, 1), ids=("grouped", "single_group"))
    @pytest.mark.parametrize(
        "quantization,single_grouped_weight",
        (("nvfp4_rht", False), ("mxfp8", False), ("mxfp8", True)),
        ids=("nvfp4", "mxfp8", "mxfp8_single_grouped_weight"),
    )
    def test_grouped_mlp_unfused_gemm_backend(
        self,
        monkeypatch,
        activation: str,
        disable_cudnn: Optional[str],
        group_size: int,
        quantization: str,
        single_grouped_weight: bool,
    ) -> None:
        """FC2 fprop, FC1 dgrad and wgrad run on CuTe DSL unless the cuDNN unfused GEMMs are disabled.

        The NVFP4 FC2 fprop and FC1 dgrad also need a cuDNN frontend with canonical
        layouts, and fall back to cuBLAS without one.

        A single group on the dense single-group path (every activation but the SReLU ones)
        keeps its dense GEMMs and calls no grouped GEMM at all, whatever the setting.
        """
        fused_cls = (
            te.ops.fused.GroupedMLP_CuTeGEMMGLU
            if activation == "scaled_swiglu"
            else te.ops.fused.GroupedMLP_CuTeGEMMUnary
        )
        if not fused_cls.is_supported():
            pytest.skip("Fused grouped MLP is not supported on this system")
        import cudnn

        gemm_calls = []

        def _traced(fn, label):
            @functools.wraps(fn)
            def traced(*args, **kwargs):
                gemm_calls.append(kwargs["layout"] if label is None else label)
                return fn(*args, **kwargs)

            return traced

        monkeypatch.setattr(
            cudnn,
            "grouped_gemm_quant_wrapper_sm100",
            _traced(cudnn.grouped_gemm_quant_wrapper_sm100, "cutedsl"),
        )
        monkeypatch.setattr(
            cudnn,
            "grouped_gemm_wgrad_wrapper_sm100",
            _traced(cudnn.grouped_gemm_wgrad_wrapper_sm100, "cutedsl_wgrad"),
        )
        # cuBLAS calls are recorded by their GEMM layout
        monkeypatch.setattr(
            grouped_mlp_module,
            "general_grouped_gemm_for_grouped_tensor",
            _traced(grouped_mlp_module.general_grouped_gemm_for_grouped_tensor, None),
        )
        if disable_cudnn is None:
            monkeypatch.delenv("NVTE_DISABLE_CUDNN_UNFUSED_GEMM_IN_GROUPED_MLP", raising=False)
        else:
            monkeypatch.setenv("NVTE_DISABLE_CUDNN_UNFUSED_GEMM_IN_GROUPED_MLP", disable_cudnn)

        def _clear_caches():
            fused_cls.grouped_gemm_quant_kernel.cache_clear()
            fused_cls.grouped_gemm_wgrad_kernel.cache_clear()
            grouped_mlp_module._cudnn_unfused_gemm_disabled.cache_clear()

        _clear_caches()
        try:
            self.test_grouped_mlp(
                enable_fusion=True,
                group_size=group_size,
                # The NVFP4 coverage of test_grouped_mlp is limited to no-bias.
                bias=quantization == "mxfp8",
                hidden_size=256,
                quantization=quantization,
                single_grouped_weight=single_grouped_weight,
                activation=activation,
                strict_fusion=True,
            )
            torch.cuda.synchronize()
        finally:
            _clear_caches()

        # FC2 fprop, FC2 wgrad, FC1 dgrad, FC1 wgrad
        cutedsl_fprop_dgrad = quantization == "mxfp8" or getattr(
            cudnn.grouped_gemm_quant_wrapper_sm100, "supports_canonical_layouts", False
        )
        expected_calls = {
            None: (
                ["cutedsl", "cutedsl_wgrad", "cutedsl", "cutedsl_wgrad"]
                if cutedsl_fprop_dgrad
                else ["TN", "cutedsl_wgrad", "NN", "cutedsl_wgrad"]
            ),
            "1": ["TN", "NT", "NN", "NT"],
        }
        dense_single_group = group_size == 1 and activation == "scaled_swiglu"
        assert gemm_calls == ([] if dense_single_group else expected_calls[disable_cudnn])

    @pytest.mark.parametrize(
        "env,expected,warns",
        (
            ({}, False, False),
            ({"NVTE_DISABLE_CUDNN_UNFUSED_GEMM_IN_GROUPED_MLP": "1"}, True, False),
            ({"NVTE_DISABLE_CUDNN_UNFUSED_GEMM_IN_GROUPED_MLP": "0"}, False, False),
            # Deprecated alias: honored only while the new variable is unset
            ({"NVTE_DISABLE_CUTEDSL_WGRAD_FUSED_GROUPED_MLP": "1"}, True, True),
            ({"NVTE_DISABLE_CUTEDSL_WGRAD_FUSED_GROUPED_MLP": "0"}, False, True),
            (
                {
                    "NVTE_DISABLE_CUDNN_UNFUSED_GEMM_IN_GROUPED_MLP": "0",
                    "NVTE_DISABLE_CUTEDSL_WGRAD_FUSED_GROUPED_MLP": "1",
                },
                False,
                False,
            ),
        ),
        ids=("unset", "disabled", "enabled", "alias_disabled", "alias_enabled", "new_wins"),
    )
    def test_cudnn_unfused_gemm_disabled_env_var(
        self,
        monkeypatch,
        recwarn,
        env: dict[str, str],
        expected: bool,
        warns: bool,
    ) -> None:
        """The cuDNN unfused GEMM switch, including its deprecated wgrad-only alias."""
        for name in (
            "NVTE_DISABLE_CUDNN_UNFUSED_GEMM_IN_GROUPED_MLP",
            "NVTE_DISABLE_CUTEDSL_WGRAD_FUSED_GROUPED_MLP",
        ):
            monkeypatch.delenv(name, raising=False)
        for name, value in env.items():
            monkeypatch.setenv(name, value)

        grouped_mlp_module._cudnn_unfused_gemm_disabled.cache_clear()
        try:
            assert grouped_mlp_module._cudnn_unfused_gemm_disabled() is expected
        finally:
            grouped_mlp_module._cudnn_unfused_gemm_disabled.cache_clear()
        deprecations = [w for w in recwarn if issubclass(w.category, DeprecationWarning)]
        assert bool(deprecations) is warns

    @pytest.mark.parametrize("weight_requires_grad", (False, True))
    def test_grouped_mlp_prequantized_mxfp8_input(
        self,
        *,
        group_size: int = 4,
        hidden_size: int = 256,
        split_alignment: int = 256,
        dtype: torch.dtype = torch.bfloat16,
        device: torch.device = "cuda",
        weight_requires_grad: bool,
    ) -> None:
        """Fused grouped MLP with a rowwise-only MXFP8 GroupedTensor input.

        Production (FP8 token dispatch) path: FC1 receives an already
        rowwise-quantized input with compact scales. The fused op must feed the
        rowwise data to the forward GEMM and manufacture FC1's columnwise copy
        for wgrad. Compared bit-for-bit against a run on the dequantized wire
        input (see ``test_grouped_linear_prequantized_mxfp8_input``).
        """
        if not mxfp8_available:
            pytest.skip(reason_for_no_mxfp8)
        if not te.ops.fused.GroupedMLP_CuTeGEMMGLU.is_supported():
            pytest.skip("Fused grouped MLP (CuTeDSL) is not supported on this system")
        maybe_skip_quantization(
            "mxfp8", dims=(hidden_size, hidden_size), device=device, dtype=dtype
        )

        # Split sizes (including an empty group); sum is a multiple of 128.
        split_sizes = [split_alignment * i for i in range(group_size)]
        random.shuffle(split_sizes)
        split_sizes = torch.tensor(split_sizes, dtype=torch.int, device=device)
        total_tokens = int(split_sizes.sum().item())
        glu_interleave_size = 32

        # Wire-format FC1 input and its exact dequantization (reference input).
        x_hp = torch.rand((total_tokens, hidden_size), dtype=dtype, device=device) - 0.5
        x_wire = TestGroupedLinearOp._make_rowwise_mxfp8_wire_input(x_hp, group_size, split_sizes)
        x_ref = tex.group_dequantize(x_wire, TE_DType[dtype]).rowwise_data.view(
            total_tokens, hidden_size
        )

        probs = torch.rand((total_tokens,), dtype=dtype, device=device)
        dy = torch.rand((total_tokens, hidden_size), dtype=dtype, device=device) - 0.5

        recipe = make_recipe("mxfp8")
        with te.quantized_model_init(enabled=True, recipe=recipe):
            fc1 = te.ops.GroupedLinear(
                group_size,
                hidden_size,
                2 * hidden_size,
                bias=False,
                device=device,
                dtype=dtype,
                split_alignment=split_alignment,
            )
            fc2 = te.ops.GroupedLinear(
                group_size,
                hidden_size,
                hidden_size,
                bias=False,
                device=device,
                dtype=dtype,
                split_alignment=split_alignment,
            )
            module = te.ops.Sequential(
                fc1, te.ops.ScaledSwiGLU(glu_interleave_size=glu_interleave_size), fc2
            )
        with torch.no_grad():
            for param in module.parameters():
                param.requires_grad_(requires_grad=weight_requires_grad)

        def _run(x):
            with te.autocast(enabled=True, recipe=recipe):
                y = module(x, split_sizes, probs, split_sizes)
            fc1_wgrads, fc2_wgrads = [], []
            if weight_requires_grad:
                y.backward(dy)
                for group_idx in range(group_size):
                    fc1_w = getattr(fc1, f"weight{group_idx}")
                    fc2_w = getattr(fc2, f"weight{group_idx}")
                    fc1_wgrads.append(fc1_w.grad.detach().clone())
                    fc2_wgrads.append(fc2_w.grad.detach().clone())
                    fc1_w.grad = None
                    fc2_w.grad = None
            return y.detach(), fc1_wgrads, fc2_wgrads

        y_ref, fc1_wgrads_ref, fc2_wgrads_ref = _run(x_ref)
        y_test, fc1_wgrads_test, fc2_wgrads_test = _run(x_wire)

        # Confirm the CuTeDSL fused op was actually formed (not the fallback).
        forward_ops = module._module_groups[0]._forward_ops
        assert len(forward_ops) == 1
        assert isinstance(forward_ops[0][0], te.ops.fused.GroupedMLP_CuTeGEMMGLU)

        # Bit-exact match expected (identical quantized inputs and kernels).
        torch.testing.assert_close(y_test, y_ref, rtol=0, atol=0)
        for wgrad_test, wgrad_ref in zip(fc1_wgrads_test, fc1_wgrads_ref):
            torch.testing.assert_close(wgrad_test, wgrad_ref, rtol=0, atol=0)
        for wgrad_test, wgrad_ref in zip(fc2_wgrads_test, fc2_wgrads_ref):
            torch.testing.assert_close(wgrad_test, wgrad_ref, rtol=0, atol=0)

    @pytest.mark.parametrize("bias", (False, True))
    @pytest.mark.parametrize("weight_requires_grad", (False, True))
    def test_grouped_mlp_prequantized_mxfp8_grad(
        self,
        *,
        group_size: int = 4,
        hidden_size: int = 256,
        split_alignment: int = 256,
        dtype: torch.dtype = torch.bfloat16,
        device: torch.device = "cuda",
        bias: bool,
        weight_requires_grad: bool,
    ) -> None:
        """Fused grouped MLP with a rowwise-only MXFP8 GroupedTensor grad output.

        FC2 receives the pre-quantized grad, as an FP8 token dispatch delivers it
        on the backward pass. With ``bias`` FC2 uses ``scale_bias``, whose
        dbias/dscales need the dequantized grad rather than the fused dbias.
        """
        if not mxfp8_available:
            pytest.skip(reason_for_no_mxfp8)
        if not te.ops.fused.GroupedMLP_CuTeGEMMGLU.is_supported():
            pytest.skip("Fused grouped MLP (CuTeDSL) is not supported on this system")
        if not weight_requires_grad:
            # Independent of pre-quantization: the fused forward saves the input
            # activations whenever anything requires grad, then asserts they carry
            # columnwise data -- which is only built when the weights need grads.
            pytest.skip("Fused grouped MLP does not support frozen weights")
        maybe_skip_quantization(
            "mxfp8", dims=(hidden_size, hidden_size), device=device, dtype=dtype
        )

        # Split sizes (including an empty group); sum is a multiple of 128.
        split_sizes = [split_alignment * i for i in range(group_size)]
        random.shuffle(split_sizes)
        split_sizes = torch.tensor(split_sizes, dtype=torch.int, device=device)
        total_tokens = int(split_sizes.sum().item())
        glu_interleave_size = 32

        x = torch.rand((total_tokens, hidden_size), dtype=dtype, device=device) - 0.5
        probs = torch.rand((total_tokens,), dtype=dtype, device=device)
        dy_hp = torch.rand((total_tokens, hidden_size), dtype=dtype, device=device) - 0.5

        # Wire-format grad output and its exact dequantization (the reference grad).
        dy_wire = TestGroupedLinearOp._make_rowwise_mxfp8_wire_input(dy_hp, group_size, split_sizes)
        dy_ref = tex.group_dequantize(dy_wire, TE_DType[dtype]).rowwise_data.view(
            total_tokens, hidden_size
        )

        recipe = make_recipe("mxfp8")
        with te.quantized_model_init(enabled=True, recipe=recipe):
            fc1 = te.ops.GroupedLinear(
                group_size,
                hidden_size,
                2 * hidden_size,
                bias=bias,
                device=device,
                dtype=dtype,
                split_alignment=split_alignment,
            )
            fc2 = te.ops.GroupedLinear(
                group_size,
                hidden_size,
                hidden_size,
                bias=bias,
                device=device,
                dtype=dtype,
                scale_bias=bias,
                split_alignment=split_alignment,
            )
            module = te.ops.Sequential(
                fc1, te.ops.ScaledSwiGLU(glu_interleave_size=glu_interleave_size), fc2
            )

        # Frozen experts (weights) with a still-training bias/router is the case
        # where the dequantized grad is needed but is not a byproduct of wgrad.
        if not weight_requires_grad:
            for fc in (fc1, fc2):
                for group_idx in range(group_size):
                    getattr(fc, f"weight{group_idx}").requires_grad_(False)

        def _run(grad):
            x_in = x.detach().clone().requires_grad_()
            fc2_extra = (split_sizes, probs) if bias else (split_sizes,)
            with te.autocast(enabled=True, recipe=recipe):
                y = module(x_in, split_sizes, probs, *fc2_extra)
            _InjectGrad.apply(y, grad).backward(torch.ones_like(y))
            grads = [("dx", x_in.grad)]
            for name, fc in (("fc1", fc1), ("fc2", fc2)):
                for group_idx in range(group_size):
                    if weight_requires_grad:
                        weight = getattr(fc, f"weight{group_idx}")
                        grads.append((f"{name}_w{group_idx}", weight.grad.detach().clone()))
                        weight.grad = None
                    if bias:
                        bias_param = getattr(fc, f"bias{group_idx}")
                        grads.append((f"{name}_b{group_idx}", bias_param.grad.detach().clone()))
                        bias_param.grad = None
            return grads

        grads_ref = _run(dy_ref)
        grads_test = _run(dy_wire)

        # Confirm the CuTeDSL fused op was actually formed (not the fallback).
        forward_ops = module._module_groups[0]._forward_ops
        assert len(forward_ops) == 1
        assert isinstance(forward_ops[0][0], te.ops.fused.GroupedMLP_CuTeGEMMGLU)

        # Bit-exact match expected (identical quantized grads and kernels), except
        # bias gradients: the fused kernels generate them with an accumulation
        # that is not reproducible run to run (two runs on identical inputs differ
        # by one BF16 ulp). Same tolerances as
        # ``test_grouped_mlp_single_weight_numerics``.
        bias_tols = {"rtol": 0.05, "atol": 0.015625}
        for (name, grad_test), (_, grad_ref) in zip(grads_test, grads_ref):
            if "_b" in name:
                torch.testing.assert_close(grad_test, grad_ref, **bias_tols)
            else:
                torch.testing.assert_close(grad_test, grad_ref, rtol=0, atol=0)

    @pytest.mark.parametrize("bias", (False, True))
    @pytest.mark.parametrize("quantization", _grouped_mlp_quantization_list)
    @pytest.mark.parametrize(
        "activation",
        (
            "scaled_swiglu",
            "scaled_clamped_qgeglu",
            "scaled_clamped_qgeglu_custom",
            "scaled_srelu",
            "scaled_tanh_srelu",
        ),
    )
    @pytest.mark.parametrize("enable_fusion", (True, False), ids=("fusion_on", "fusion_off"))
    def test_grouped_mlp_fp16(
        self,
        *,
        enable_fusion: bool,
        bias: bool,
        quantization: Optional[str],
        activation: str,
    ) -> None:
        """Grouped MLP with high-precision tensors in FP16"""
        self.test_grouped_mlp(
            enable_fusion=enable_fusion,
            bias=bias,
            hidden_size=128,
            dtype=torch.float16,
            quantization=quantization,
            single_grouped_weight=True,
            activation=activation,
        )

    @pytest.mark.parametrize(
        "quantization", [q for q in _grouped_mlp_quantization_list if q is not None]
    )
    @pytest.mark.parametrize("bias", (False, True))
    @pytest.mark.parametrize("runtime_offsets_supported", (False, True))
    @pytest.mark.parametrize("enable_fusion", (True, False), ids=("fusion_on", "fusion_off"))
    def test_grouped_mlp_single_group(
        self,
        monkeypatch,
        enable_fusion: bool,
        *,
        quantization: str,
        bias: bool,
        runtime_offsets_supported: bool,
    ) -> None:
        """Single-group GroupedLinear + ScaledSwiGLU + GroupedLinear."""
        monkeypatch.setattr(
            grouped_mlp_module,
            "_cudnn_frontend_supports_single_group_runtime_offsets",
            lambda _activation_type: runtime_offsets_supported,
        )
        self.test_grouped_mlp(
            enable_fusion=enable_fusion,
            group_size=1,
            bias=bias,
            hidden_size=128,
            quantization=quantization,
            single_grouped_weight=False,
            activation="scaled_swiglu",
        )

    @pytest.mark.parametrize("mode", ("frozen_weights", "no_grad"))
    @pytest.mark.parametrize("quantization", ("mxfp8", "nvfp4_rht"))
    def test_grouped_mlp_single_group_no_weight_grad(
        self,
        *,
        mode: str,
        quantization: str,
        hidden_size: int = 128,
        tokens: int = 256,
        dtype: torch.dtype = torch.bfloat16,
        device: torch.device = "cuda",
    ) -> None:
        """Single-group fused grouped MLP when weight gradients are not needed

        Without weight gradients the FC2 input is quantized without
        column-wise data, which must still run as a dense single-group
        GEMM rather than a grouped cuBLAS GEMM.
        """

        maybe_skip_quantization(
            quantization, dims=(tokens, hidden_size), device=device, dtype=dtype
        )
        if not te.ops.fused.GroupedMLP_CuTeGEMMGLU.is_supported():
            pytest.skip("CuTe DSL fused grouped MLP is not supported")

        split_sizes = torch.tensor([tokens], dtype=torch.int, device=device)
        in_shape = (tokens, hidden_size)
        fc1_out_features = 2 * hidden_size

        x_ref, x_test = make_reference_and_test_tensors(
            in_shape,
            min=-0.25,
            max=0.25,
            quantization=quantization,
            test_dtype=dtype,
            test_device=device,
            quantizer_role=QuantizerRole(tensor_type="input"),
            requires_grad=(mode == "frozen_weights"),
        )
        dy_ref, dy_test = make_reference_and_test_tensors(
            in_shape,
            min=-0.25,
            max=0.25,
            quantization=quantization,
            test_dtype=dtype,
            test_device=device,
            quantizer_role=QuantizerRole(tensor_type="grad_output"),
            requires_grad=False,
        )
        probs_ref, probs_test = make_reference_and_test_tensors(
            (tokens,),
            test_dtype=dtype,
            test_device=device,
            requires_grad=False,
        )
        fc1_w_ref, fc1_w_test = make_reference_and_test_tensors(
            (fc1_out_features, hidden_size),
            min=-0.25,
            max=0.25,
            quantization=quantization,
            test_dtype=dtype,
            test_device=device,
            quantizer_role=QuantizerRole(tensor_type="weight"),
            requires_grad=False,
        )
        fc2_w_ref, fc2_w_test = make_reference_and_test_tensors(
            (hidden_size, hidden_size),
            min=-0.25,
            max=0.25,
            quantization=quantization,
            test_dtype=dtype,
            test_device=device,
            quantizer_role=QuantizerRole(tensor_type="weight"),
            requires_grad=False,
        )

        # Reference implementation
        fc1_out = torch.nn.functional.linear(x_ref, fc1_w_ref)
        fc1_out = fc1_out.reshape(tokens, fc1_out_features // 64, 2, 32).transpose(1, 2)
        act_in1, act_in2 = fc1_out.reshape(tokens, fc1_out_features).chunk(2, dim=-1)
        act_out = torch.nn.functional.silu(act_in1) * act_in2
        y_ref = torch.nn.functional.linear(act_out * probs_ref.unsqueeze(-1), fc2_w_ref)
        if mode == "frozen_weights":
            y_ref.backward(dy_ref)

        # Construct operations
        recipe = make_recipe(quantization)
        with te.quantized_model_init(enabled=True, recipe=recipe):
            fc1 = te.ops.GroupedLinear(
                1,
                hidden_size,
                fc1_out_features,
                bias=False,
                device=device,
                dtype=dtype,
                split_alignment=256,
            )
            fc2 = te.ops.GroupedLinear(
                1,
                hidden_size,
                hidden_size,
                bias=False,
                device=device,
                dtype=dtype,
                split_alignment=256,
            )
            module = te.ops.Sequential(fc1, te.ops.ScaledSwiGLU(glu_interleave_size=32), fc2)
        with torch.no_grad():
            fc1.weight0.copy_(fc1_w_test)
            fc2.weight0.copy_(fc2_w_test)
        for param in module.parameters():
            param.requires_grad_(False)
        del fc1_w_test, fc2_w_test

        # Forward (and backward w.r.t. input only for frozen weights)
        with te.autocast(enabled=True, recipe=recipe):
            if mode == "no_grad":
                with torch.no_grad():
                    y_test = module(x_test, split_sizes, probs_test, split_sizes)
            else:
                y_test = module(x_test, split_sizes, probs_test, split_sizes)
        if mode == "frozen_weights":
            y_test.backward(dy_test)

        # Check that operations were fused
        forward_ops = module._module_groups[0]._forward_ops
        assert len(forward_ops) == 1
        assert isinstance(forward_ops[0][0], te.ops.fused.GroupedMLP_CuTeGEMMGLU)

        # Loose tols for sanity checking
        tols = {"rtol": 0.125, "atol": 0.25}
        assert_close(y_test, y_ref, **tols)
        if mode == "frozen_weights":
            assert_close_grads(x_test, x_ref, **tols)
            assert fc1.weight0.grad is None
            assert fc2.weight0.grad is None

    @pytest.mark.skipif(not mxfp8_available, reason=reason_for_no_mxfp8)
    def test_single_grouped_weight_eval_preserves_columnwise_usage(
        self,
        *,
        dtype: torch.dtype = torch.bfloat16,
        device: torch.device = "cuda",
        group_size: int = 2,
        hidden_size: int = 128,
    ) -> None:
        """Eager eval must not drop storage still used by captured training dgrad."""

        if not te.ops.fused.GroupedMLP_CuTeGEMMGLU.is_supported():
            pytest.skip("MXFP8 fused grouped MLP is not supported on this system")

        split_sizes = torch.full(
            (group_size,),
            256,
            dtype=torch.int64,
            device=device,
        )
        num_tokens = int(split_sizes.sum())
        recipe = make_recipe("mxfp8")

        with te.quantized_model_init(enabled=True, recipe=recipe):
            fc1 = te.ops.GroupedLinear(
                group_size,
                hidden_size,
                2 * hidden_size,
                device=device,
                dtype=dtype,
                single_grouped_weight=True,
                split_alignment=256,
            )
            fc2 = te.ops.GroupedLinear(
                group_size,
                hidden_size,
                hidden_size,
                device=device,
                dtype=dtype,
                single_grouped_weight=True,
                split_alignment=256,
            )
            module = te.ops.Sequential(
                fc1,
                te.ops.ScaledSwiGLU(glu_interleave_size=32),
                fc2,
            )

        x = torch.randn(num_tokens, hidden_size, device=device, dtype=dtype, requires_grad=True)
        probs = torch.ones(num_tokens, device=device, dtype=dtype)
        with te.autocast(enabled=True, recipe=recipe):
            module(x, split_sizes, probs, split_sizes)
        assert fc1.weight.quantizer.columnwise_usage
        assert fc2.weight.quantizer.columnwise_usage

        with torch.no_grad(), te.autocast(enabled=True, recipe=recipe):
            module(x.detach(), split_sizes, probs, split_sizes)
        assert fc1.weight.quantizer.columnwise_usage
        assert fc2.weight.quantizer.columnwise_usage

    @pytest.mark.parametrize("quantization", _grouped_mlp_quantization_list)
    @pytest.mark.parametrize("single_grouped_weight", (False, True))
    @pytest.mark.parametrize("accumulate_into_main_grad", (False, True))
    @pytest.mark.parametrize("delay_wgrad_compute", (False, True))
    @pytest.mark.parametrize("activation", ("scaled_swiglu", "scaled_srelu"))
    @pytest.mark.parametrize("enable_fusion", (True, False), ids=("fusion_on", "fusion_off"))
    def test_grouped_mlp_mcore_integrations(
        self,
        *,
        enable_fusion: bool,
        quantization: Optional[str],
        single_grouped_weight: bool,
        accumulate_into_main_grad: bool,
        delay_wgrad_compute: bool,
        activation: str,
    ) -> None:
        """Grouped MLP with main_grad accumulation and delayed wgrad"""
        if not accumulate_into_main_grad and not delay_wgrad_compute:
            pytest.skip("Configuration is already tests in test_grouped_mlp")
        self.test_grouped_mlp(
            enable_fusion=enable_fusion,
            bias=False,
            hidden_size=128,
            quantization=quantization,
            single_grouped_weight=single_grouped_weight,
            accumulate_into_main_grad=accumulate_into_main_grad,
            delay_wgrad_compute=delay_wgrad_compute,
            activation=activation,
        )

    @pytest.mark.parametrize("bias", (False, True))
    @pytest.mark.parametrize("activation", ("scaled_swiglu", "scaled_clamped_qgeglu"))
    @pytest.mark.skipif(not mxfp8_available, reason=reason_for_no_mxfp8)
    def test_grouped_mlp_single_weight_numerics(
        self,
        *,
        dtype: torch.dtype = torch.bfloat16,
        bias: bool,
        activation: str,
        device: torch.device = "cuda",
        group_size: int = 4,
        hidden_size: int = 256,
        split_alignment: int = 256,
        glu_interleave_size: int = 32,
    ) -> None:
        """single_grouped_weight=True/False should match exactly for fused MXFP8 grouped MLP."""

        if not te.ops.fused.GroupedMLP_CuTeGEMMGLU.is_supported():
            pytest.skip("MXFP8 fused grouped MLP is not supported on this system")

        split_sizes = [split_alignment * (i + 1) for i in range(group_size)]
        random.shuffle(split_sizes)
        split_sizes = torch.tensor(split_sizes, dtype=torch.int64, device=device)
        in_shape = (split_sizes.sum().item(), hidden_size)
        recipe = make_recipe("mxfp8")

        x_base = torch.empty(in_shape, device=device, dtype=dtype).uniform_(-0.25, 0.25)
        probs_base = torch.empty((in_shape[0],), device=device, dtype=dtype).uniform_(-0.25, 0.25)
        dy_base = torch.empty(in_shape, device=device, dtype=dtype).uniform_(-0.25, 0.25)
        fc1_ws_base = [
            torch.empty((2 * hidden_size, hidden_size), device=device, dtype=dtype).uniform_(
                -0.25, 0.25
            )
            for _ in range(group_size)
        ]
        fc2_ws_base = [
            torch.empty((hidden_size, hidden_size), device=device, dtype=dtype).uniform_(
                -0.25, 0.25
            )
            for _ in range(group_size)
        ]
        fc1_bs_base = (
            [
                torch.empty((2 * hidden_size,), device=device, dtype=dtype).uniform_(-0.5, 0.5)
                for _ in range(group_size)
            ]
            if bias
            else None
        )
        fc2_bs_base = (
            [
                torch.empty((hidden_size,), device=device, dtype=dtype).uniform_(-0.5, 0.5)
                for _ in range(group_size)
            ]
            if bias
            else None
        )

        def _run_case(single_grouped_weight: bool) -> tuple[torch.Tensor, ...]:
            with te.quantized_model_init(enabled=True, recipe=recipe):
                scaled_act = (
                    te.ops.ScaledSwiGLU(glu_interleave_size=glu_interleave_size)
                    if activation == "scaled_swiglu"
                    else te.ops.ScaledClampedQGeGLU(glu_interleave_size=glu_interleave_size)
                )
                fc1 = te.ops.GroupedLinear(
                    group_size,
                    hidden_size,
                    2 * hidden_size,
                    bias=bias,
                    device=device,
                    dtype=dtype,
                    single_grouped_weight=single_grouped_weight,
                    split_alignment=split_alignment,
                )
                fc2 = te.ops.GroupedLinear(
                    group_size,
                    hidden_size,
                    hidden_size,
                    bias=bias,
                    device=device,
                    dtype=dtype,
                    single_grouped_weight=single_grouped_weight,
                    scale_bias=bias,
                    split_alignment=split_alignment,
                )
                module = te.ops.Sequential(fc1, scaled_act, fc2)

            with torch.no_grad():
                if single_grouped_weight:
                    fc1_weights = fc1.weight.quantized_tensors
                    if fc1_weights is None:
                        fc1_weights = fc1.weight.split_into_quantized_tensors()
                    fc2_weights = fc2.weight.quantized_tensors
                    if fc2_weights is None:
                        fc2_weights = fc2.weight.split_into_quantized_tensors()
                for group_idx in range(group_size):
                    if single_grouped_weight:
                        fc1_weights[group_idx].copy_(fc1_ws_base[group_idx])
                        fc2_weights[group_idx].copy_(fc2_ws_base[group_idx])
                    else:
                        getattr(fc1, f"weight{group_idx}").copy_(fc1_ws_base[group_idx])
                        getattr(fc2, f"weight{group_idx}").copy_(fc2_ws_base[group_idx])
                    if bias:
                        getattr(fc1, f"bias{group_idx}").copy_(fc1_bs_base[group_idx])
                        getattr(fc2, f"bias{group_idx}").copy_(fc2_bs_base[group_idx])

            x = x_base.detach().clone().requires_grad_(True)
            probs = probs_base.detach().clone().requires_grad_(True)
            dy = dy_base.detach().clone()

            with te.autocast(enabled=True, recipe=recipe):
                fc2_extra = (split_sizes, probs) if bias else (split_sizes,)
                y = module(x, split_sizes, probs, *fc2_extra)
            y.backward(dy)

            forward_ops = module._module_groups[0]._forward_ops
            backward_ops = module._module_groups[0]._backward_ops
            assert len(forward_ops) == 1
            assert isinstance(
                forward_ops[0][0],
                te.ops.fused.GroupedMLP_CuTeGEMMGLU,
            )
            assert len(backward_ops) == 1
            assert isinstance(
                backward_ops[0][0],
                te.ops.fused.GroupedMLP_CuTeGEMMGLU,
            )
            assert backward_ops[0][0] is forward_ops[0][0]

            if single_grouped_weight:
                fc1_dw = fc1.weight.grad.detach().clone()
                fc2_dw = fc2.weight.grad.detach().clone()
            else:
                fc1_dw = torch.stack(
                    [
                        getattr(fc1, f"weight{group_idx}").grad.detach().clone()
                        for group_idx in range(group_size)
                    ],
                    dim=0,
                )
                fc2_dw = torch.stack(
                    [
                        getattr(fc2, f"weight{group_idx}").grad.detach().clone()
                        for group_idx in range(group_size)
                    ],
                    dim=0,
                )

            fc1_db = None
            fc2_db = None
            if bias:
                fc1_db = torch.stack(
                    [
                        getattr(fc1, f"bias{group_idx}").grad.detach().clone()
                        for group_idx in range(group_size)
                    ],
                    dim=0,
                )
                fc2_db = torch.stack(
                    [
                        getattr(fc2, f"bias{group_idx}").grad.detach().clone()
                        for group_idx in range(group_size)
                    ],
                    dim=0,
                )

            return (
                y.detach().clone(),
                x.grad.detach().clone(),
                probs.grad.detach().clone(),
                fc1_dw,
                fc2_dw,
                fc1_db,
                fc2_db,
            )

        (
            y_false,
            dx_false,
            dprobs_false,
            fc1_dw_false,
            fc2_dw_false,
            fc1_db_false,
            fc2_db_false,
        ) = _run_case(False)
        (
            y_true,
            dx_true,
            dprobs_true,
            fc1_dw_true,
            fc2_dw_true,
            fc1_db_true,
            fc2_db_true,
        ) = _run_case(True)

        torch.testing.assert_close(y_false, y_true, rtol=0, atol=0)
        torch.testing.assert_close(dx_false, dx_true, rtol=0, atol=0)
        torch.testing.assert_close(dprobs_false, dprobs_true, rtol=0, atol=0)
        torch.testing.assert_close(fc1_dw_false, fc1_dw_true, rtol=0, atol=0)
        torch.testing.assert_close(fc2_dw_false, fc2_dw_true, rtol=0, atol=0)
        if bias:
            bias_tols = {"rtol": 0.05, "atol": 0.015625}
            torch.testing.assert_close(fc1_db_false, fc1_db_true, **bias_tols)
            torch.testing.assert_close(fc2_db_false, fc2_db_true, **bias_tols)

    # Relative RMS tolerance on FC2's weight gradient when FC2's input is regenerated in the
    # backward instead of saved. The regeneration works from FC1's quantized output, so the
    # tolerance depends on the recipe.
    _RECOMPUTE_FC2_WGRAD_RMS_TOL: dict[str, float] = {"mxfp8": 0.05, "nvfp4_rht": 0.25}

    def _run_recompute_case(
        self,
        *,
        activation: str,
        activation_recompute_in_mlp: bool,
        quantization: str,
        split_sizes: torch.Tensor,
        group_size: int,
        hidden_size: int,
        dtype: torch.dtype,
        device: torch.device | str,
        bias: bool = False,
        delay_wgrad_compute: bool = False,
        split_alignment: int = 256,
    ) -> dict:
        """Fused grouped MLP forward and backward with deterministic weights and inputs.

        Returns the output, the gradients, and the number of bytes saved for the backward.
        """
        reset_rng_states()
        recipe = make_recipe(quantization)
        with te.quantized_model_init(enabled=True, recipe=recipe):
            scaled_act = _make_scaled_activation(
                activation, activation_recompute_in_mlp=activation_recompute_in_mlp
            )
            fc1_out_features = 2 * hidden_size if is_glu_activation(scaled_act) else hidden_size
            fc1 = te.ops.GroupedLinear(
                group_size,
                hidden_size,
                fc1_out_features,
                bias=bias,
                device=device,
                dtype=dtype,
                delay_wgrad_compute=delay_wgrad_compute,
                split_alignment=split_alignment,
            )
            fc2 = te.ops.GroupedLinear(
                group_size,
                hidden_size,
                hidden_size,
                bias=bias,
                device=device,
                dtype=dtype,
                delay_wgrad_compute=delay_wgrad_compute,
                scale_bias=bias,
                split_alignment=split_alignment,
            )
            module = te.ops.Sequential(fc1, scaled_act, fc2)

        def rand(*shape):
            return torch.empty(shape, device=device, dtype=dtype).uniform_(-0.25, 0.25)

        with torch.no_grad():
            for param in module.parameters():
                param.copy_(rand(*param.shape))
        num_tokens = int(split_sizes.sum())
        x = rand(num_tokens, hidden_size).requires_grad_(True)
        probs = rand(num_tokens).requires_grad_(True)
        dy = rand(num_tokens, hidden_size)

        saved_bytes = 0

        def count_saved(tensor: torch.Tensor) -> torch.Tensor:
            nonlocal saved_bytes
            saved_bytes += tensor.numel() * tensor.element_size()
            return tensor

        fc2_extra_inputs = (split_sizes, probs) if bias else (split_sizes,)
        with torch.autograd.graph.saved_tensors_hooks(count_saved, lambda tensor: tensor):
            with te.autocast(enabled=True, recipe=recipe):
                y = module(x, split_sizes, probs, *fc2_extra_inputs)
        y.backward(dy)
        if delay_wgrad_compute:
            fc1.backward_dw()
            fc2.backward_dw()

        forward_ops = module._module_groups[0]._forward_ops
        assert len(forward_ops) == 1 and isinstance(
            forward_ops[0][0],
            (te.ops.fused.GroupedMLP_CuTeGEMMUnary, te.ops.fused.GroupedMLP_CuTeGEMMGLU),
        ), "Fused grouped MLP did not run"

        def param_grads(fc, name):
            return torch.stack([getattr(fc, f"{name}{i}").grad for i in range(group_size)])

        return {
            "y": y.detach().clone(),
            "dx": x.grad,
            "dprobs": probs.grad,
            "fc1_dw": param_grads(fc1, "weight"),
            "fc2_dw": param_grads(fc2, "weight"),
            "fc1_db": param_grads(fc1, "bias") if bias else None,
            "fc2_db": param_grads(fc2, "bias") if bias else None,
            "saved_bytes": saved_bytes,
        }

    @pytest.mark.parametrize(
        "bias, delay_wgrad_compute",
        (
            pytest.param(False, False, id="default"),
            pytest.param(True, False, id="bias"),
            pytest.param(False, True, id="delay_wgrad_compute"),
        ),
    )
    @pytest.mark.parametrize("activation", ("scaled_srelu", "scaled_tanh_srelu"))
    @pytest.mark.parametrize(
        "quantization",
        [
            pytest.param(
                "mxfp8",
                marks=pytest.mark.skipif(not mxfp8_available, reason=reason_for_no_mxfp8),
            ),
            pytest.param(
                "nvfp4_rht",
                marks=pytest.mark.skipif(not nvfp4_available, reason=reason_for_no_nvfp4),
            ),
        ],
    )
    def test_grouped_mlp_activation_recompute(
        self,
        activation: str,
        quantization: str,
        bias: bool,
        delay_wgrad_compute: bool,
        *,
        dtype: torch.dtype = torch.bfloat16,
        device: torch.device = "cuda",
        group_size: int = 4,
        hidden_size: int = 256,
    ) -> None:
        """Recomputing the activation in the backward matches saving it in the forward."""
        if not te.ops.fused.GroupedMLP_CuTeGEMMUnary.is_supported():
            pytest.skip("Fused grouped MLP is not supported on this system")
        if bias and quantization == "nvfp4_rht":
            pytest.skip("NVFP4 SReLU grouped MLP coverage is limited to no-bias")

        split_sizes = torch.tensor(
            [256 * (i + 1) for i in range(group_size)], dtype=torch.int64, device=device
        )
        common = dict(
            activation=activation,
            quantization=quantization,
            split_sizes=split_sizes,
            group_size=group_size,
            hidden_size=hidden_size,
            dtype=dtype,
            device=device,
            bias=bias,
            delay_wgrad_compute=delay_wgrad_compute,
        )
        off = self._run_recompute_case(activation_recompute_in_mlp=False, **common)
        on = self._run_recompute_case(activation_recompute_in_mlp=True, **common)

        # FC2's input (at least 4 bits per element) is no longer saved for the backward
        num_tokens = int(split_sizes.sum())
        assert off["saved_bytes"] - on["saved_bytes"] >= num_tokens * hidden_size // 2

        # Only FC2's weight gradient depends on the regenerated tensor. dprob and the bias
        # gradients are accumulated with atomics when FC2's bias is scaled, so they are not
        # reproducible bitwise in that configuration.
        for name in ("y", "dx", "fc1_dw"):
            torch.testing.assert_close(on[name], off[name], rtol=0, atol=0)
        tols = {"rtol": 0.05, "atol": 0.015625} if bias else {"rtol": 0, "atol": 0}
        torch.testing.assert_close(on["dprobs"], off["dprobs"], **tols)
        if bias:
            torch.testing.assert_close(on["fc1_db"], off["fc1_db"], **tols)
            torch.testing.assert_close(on["fc2_db"], off["fc2_db"], **tols)
        # The dSReLU kernel regenerates fc2_x bit-exactly from the saved pre-activation and
        # the NVFP4 backward re-quantizes it with the forward amax, so FC2's weight gradient
        # matches bitwise. This needs a cuDNN frontend whose forward kernels round the
        # accumulator through C's dtype before the activation; older versions regenerate a
        # tensor that differs by a few BF16 ulps, hence the tolerance. Support for the tanh
        # clamp in the Hadamard-fused kernel marks such a frontend, so only the clamped
        # SReLU is checked bitwise. MXFP8 quantizes the regenerated tensor inside the
        # dSReLU kernel with its own scales.
        regenerates_fc2_x_bitwise = (
            grouped_mlp_module._cudnn_frontend_supports_grouped_gemm_srelu_tanh_hadamard()
        )
        if (
            quantization == "nvfp4_rht"
            and activation == "scaled_tanh_srelu"
            and regenerates_fc2_x_bitwise
        ):
            torch.testing.assert_close(on["fc2_dw"], off["fc2_dw"], rtol=0, atol=0)
        else:
            assert_close_rms(
                on["fc2_dw"], off["fc2_dw"], rtol=self._RECOMPUTE_FC2_WGRAD_RMS_TOL[quantization]
            )

    @pytest.mark.parametrize("quantization", ("mxfp8", "nvfp4_rht"))
    def test_grouped_mlp_caller_buffers(
        self,
        quantization: str,
        *,
        dtype: torch.dtype = torch.bfloat16,
        device: torch.device = "cuda",
        group_size: int = 4,
        hidden_size: int = 256,
        split_alignment: int = 256,
        glu_interleave_size: int = 32,
    ) -> None:
        """Caller-provided output/grad_input buffers on the fused MXFP8/NVFP4 grouped MLP."""
        if quantization == "mxfp8" and not mxfp8_available:
            pytest.skip(reason_for_no_mxfp8)
        if quantization in nvfp4_variant_names and not nvfp4_available:
            pytest.skip(reason_for_no_nvfp4)
        if not te.ops.fused.GroupedMLP_CuTeGEMMGLU.is_supported():
            pytest.skip("Fused grouped MLP is not supported on this system")

        split_sizes = torch.tensor(
            [split_alignment * (i + 1) for i in range(group_size)],
            dtype=torch.int64,
            device=device,
        )
        num_tokens = int(split_sizes.sum())
        recipe = make_recipe(quantization)

        x_base = torch.empty((num_tokens, hidden_size), device=device, dtype=dtype).uniform_(
            -0.25, 0.25
        )
        probs_base = torch.empty((num_tokens,), device=device, dtype=dtype).uniform_(-0.25, 0.25)
        dy_base = torch.empty((num_tokens, hidden_size), device=device, dtype=dtype).uniform_(
            -0.25, 0.25
        )
        fc1_ws_base = [
            torch.empty((2 * hidden_size, hidden_size), device=device, dtype=dtype).uniform_(
                -0.25, 0.25
            )
            for _ in range(group_size)
        ]
        fc2_ws_base = [
            torch.empty((hidden_size, hidden_size), device=device, dtype=dtype).uniform_(
                -0.25, 0.25
            )
            for _ in range(group_size)
        ]

        def build() -> te.ops.Sequential:
            with te.quantized_model_init(enabled=True, recipe=recipe):
                fc1 = te.ops.GroupedLinear(
                    group_size,
                    hidden_size,
                    2 * hidden_size,
                    bias=False,
                    device=device,
                    dtype=dtype,
                    split_alignment=split_alignment,
                )
                scaled_act = te.ops.ScaledSwiGLU(glu_interleave_size=glu_interleave_size)
                fc2 = te.ops.GroupedLinear(
                    group_size,
                    hidden_size,
                    hidden_size,
                    bias=False,
                    device=device,
                    dtype=dtype,
                    split_alignment=split_alignment,
                )
                module = te.ops.Sequential(fc1, scaled_act, fc2)
            with torch.no_grad():
                for i in range(group_size):
                    getattr(fc1, f"weight{i}").copy_(fc1_ws_base[i])
                    getattr(fc2, f"weight{i}").copy_(fc2_ws_base[i])
            return module

        def run(module, *, output=None, grad_input=None):
            x = x_base.detach().clone().requires_grad_(True)
            probs = probs_base.detach().clone().requires_grad_(True)
            op_kwargs = {}
            if grad_input is not None:
                op_kwargs[module[0]] = {GRAD_INPUT_BUFFER_KEY: grad_input}
            if output is not None:
                op_kwargs[module[2]] = {OUTPUT_BUFFER_KEY: output}
            with te.autocast(enabled=True, recipe=recipe):
                y = module(x, split_sizes, probs, split_sizes, op_kwargs=op_kwargs or None)
            y.backward(dy_base)
            return y, x.grad

        # Reference: internal allocation.
        y_ref, dx_ref = run(build())

        # Caller-provided buffers.
        module = build()
        sentinel = 7.0
        out_buf = torch.full((num_tokens, hidden_size), sentinel, dtype=dtype, device=device)
        dgrad_buf = torch.full((num_tokens, hidden_size), sentinel, dtype=dtype, device=device)
        y, _ = run(module, output=out_buf, grad_input=dgrad_buf)

        # The fused op ran, the returned output aliases the buffer, and both buffers were written.
        assert isinstance(
            module._module_groups[0]._forward_ops[0][0],
            te.ops.fused.GroupedMLP_CuTeGEMMGLU,
        )
        assert y.data_ptr() == out_buf.data_ptr()
        assert not torch.all(dgrad_buf == sentinel)
        torch.testing.assert_close(y, y_ref, rtol=0, atol=0)
        torch.testing.assert_close(dgrad_buf, dx_ref, rtol=0, atol=0)

    @pytest.mark.parametrize("single_grouped_weight", (False, True))
    @pytest.mark.parametrize("delay_wgrad_compute", (False, True))
    @pytest.mark.parametrize("zero_out_wgrad", (False, True))
    @pytest.mark.skipif(not mxfp8_available, reason=reason_for_no_mxfp8)
    def test_grouped_mlp_overwrite_main_grad(
        self,
        *,
        single_grouped_weight: bool,
        delay_wgrad_compute: bool,
        zero_out_wgrad: bool,
        dtype: torch.dtype = torch.bfloat16,
        device: torch.device = "cuda",
        group_size: int = 4,
        hidden_size: int = 256,
        split_alignment: int = 256,
        glu_interleave_size: int = 32,
    ) -> None:
        """End-to-end check that the fused grouped-MLP backward writes the
        wgrad into ``weight.main_grad`` correctly under the MegatronFSDP
        ``overwrite_main_grad=True`` convention.
        ``test_grouped_mlp`` already covers the standard Megatron-LM
        ``fuse_wgrad_accumulation`` (DDP) path where the wgrad GEMM
        *accumulates* into ``main_grad``. This test focuses exclusively on
        the MegatronFSDP variant where the wgrad GEMM must *overwrite*
        ``main_grad`` (because FSDP has already ReduceScattered the previous
        accumulation), so ``main_grad`` after backward equals ``wgrad``
        regardless of the prior contents.

        Also checks both values of the legacy ``zero_out_wgrad`` flag.
        Neither changes ``main_grad``; autograd receives None in both cases.
        """

        if not te.ops.fused.GroupedMLP_CuTeGEMMGLU.is_supported():
            pytest.skip("MXFP8 fused grouped MLP is not supported on this system")

        recipe = make_recipe("mxfp8")
        split_sizes = [split_alignment * (i + 1) for i in range(group_size)]
        random.shuffle(split_sizes)
        split_sizes = torch.tensor(split_sizes, dtype=torch.int64, device=device)
        in_shape = (split_sizes.sum().item(), hidden_size)
        x_base = torch.empty(in_shape, device=device, dtype=dtype).uniform_(-0.25, 0.25)
        probs_base = torch.empty((in_shape[0],), device=device, dtype=dtype).uniform_(-0.25, 0.25)
        dy_base = torch.empty(in_shape, device=device, dtype=dtype).uniform_(-0.25, 0.25)
        fc1_ws_base = [
            torch.empty((2 * hidden_size, hidden_size), device=device, dtype=dtype).uniform_(
                -0.25, 0.25
            )
            for _ in range(group_size)
        ]
        fc2_ws_base = [
            torch.empty((hidden_size, hidden_size), device=device, dtype=dtype).uniform_(
                -0.25, 0.25
            )
            for _ in range(group_size)
        ]

        def _build_module(*, accumulate_into_main_grad: bool):
            with te.quantized_model_init(enabled=True, recipe=recipe):
                fc1 = te.ops.GroupedLinear(
                    group_size,
                    hidden_size,
                    2 * hidden_size,
                    bias=False,
                    device=device,
                    dtype=dtype,
                    single_grouped_weight=single_grouped_weight,
                    accumulate_into_main_grad=accumulate_into_main_grad,
                    delay_wgrad_compute=delay_wgrad_compute,
                    split_alignment=split_alignment,
                )
                fc2 = te.ops.GroupedLinear(
                    group_size,
                    hidden_size,
                    hidden_size,
                    bias=False,
                    device=device,
                    dtype=dtype,
                    single_grouped_weight=single_grouped_weight,
                    accumulate_into_main_grad=accumulate_into_main_grad,
                    delay_wgrad_compute=delay_wgrad_compute,
                    split_alignment=split_alignment,
                )
                scaled_act = te.ops.ScaledSwiGLU(glu_interleave_size=glu_interleave_size)
                module = te.ops.Sequential(fc1, scaled_act, fc2)

            with torch.no_grad():
                if single_grouped_weight:
                    fc1_weights = (
                        fc1.weight.quantized_tensors or fc1.weight.split_into_quantized_tensors()
                    )
                    fc2_weights = (
                        fc2.weight.quantized_tensors or fc2.weight.split_into_quantized_tensors()
                    )
                    for group_idx in range(group_size):
                        fc1_weights[group_idx].copy_(fc1_ws_base[group_idx])
                        fc2_weights[group_idx].copy_(fc2_ws_base[group_idx])
                else:
                    for group_idx in range(group_size):
                        getattr(fc1, f"weight{group_idx}").copy_(fc1_ws_base[group_idx])
                        getattr(fc2, f"weight{group_idx}").copy_(fc2_ws_base[group_idx])
            return module, fc1, fc2

        def _weight_params(fc):
            if single_grouped_weight:
                return [fc.weight]
            return [getattr(fc, f"weight{i}") for i in range(group_size)]

        def _run_backward(module, fc1, fc2):
            x = x_base.detach().clone().requires_grad_(True)
            probs = probs_base.detach().clone().requires_grad_(True)
            with te.autocast(enabled=True, recipe=recipe):
                y = module(x, split_sizes, probs, split_sizes)
            y.backward(dy_base)
            if delay_wgrad_compute:
                fc1.backward_dw()
                fc2.backward_dw()

        # Reference run: vanilla autograd, no Megatron protocol.
        ref_module, ref_fc1, ref_fc2 = _build_module(accumulate_into_main_grad=False)
        _run_backward(ref_module, ref_fc1, ref_fc2)
        ref_fc1_grads = [wp.grad.detach().clone() for wp in _weight_params(ref_fc1)]
        ref_fc2_grads = [wp.grad.detach().clone() for wp in _weight_params(ref_fc2)]

        # Test run: main_grad fusion with overwrite_main_grad=True (MegatronFSDP).
        # NaN sentinel makes a missed write loud (would surface as NaN diff).
        test_module, test_fc1, test_fc2 = _build_module(accumulate_into_main_grad=True)
        for fc in (test_fc1, test_fc2):
            MegatronTrainingHelper.init_main_grad_buffers(
                _weight_params(fc),
                fill_value=float("nan"),
                overwrite_main_grad=True,
                zero_out_wgrad=zero_out_wgrad,
            )
        _run_backward(test_module, test_fc1, test_fc2)

        # main_grad must be overwritten to exactly the ref wgrad (bitwise:
        # the wgrad GEMM is deterministic across the two runs because the
        # quantized weights and inputs are identical).
        MegatronTrainingHelper.verify_main_grad_accumulation(
            _weight_params(test_fc1), expected_main_grads=ref_fc1_grads
        )
        MegatronTrainingHelper.verify_main_grad_accumulation(
            _weight_params(test_fc2), expected_main_grads=ref_fc2_grads
        )

    @pytest.mark.parametrize(
        "single_grouped_weight,accumulate_into_main_grad,activation,quantization,glu_interleave_size",
        [
            (packed, accumulate, activation, precision, 32)
            for packed in (False, True)
            for accumulate in (False, True)
            for activation in ("scaled_swiglu", "scaled_clamped_qgeglu")
            for precision in ("mxfp8", "nvfp4_rht")
        ]
        + [
            (packed, True, "scaled_swiglu", precision, None)
            for precision, packed in (
                ("mxfp8", False),
                ("mxfp8", True),
                ("nvfp4_rht", False),
                ("nvfp4_rht_ue5m3", False),
            )
        ],
    )
    def test_grouped_mlp_cuda_graph_safe(
        self,
        *,
        dtype: torch.dtype = torch.bfloat16,
        single_grouped_weight: bool,
        accumulate_into_main_grad: bool,
        activation: str,
        quantization: str,
        device: torch.device = "cuda",
        group_size: int = 4,
        hidden_size: int = 256,
        split_alignment: int = 256,
        glu_interleave_size: Optional[int],
        token_padding: int = 2048,
    ) -> None:
        """Grouped MLP forward+backward should be CUDA graph capturable."""

        maybe_skip_quantization(quantization, device=device, dtype=dtype)
        if glu_interleave_size is None:
            precision = "nvfp4" if quantization.startswith("nvfp4") else quantization
            sf_override = "e5m3" if quantization == "nvfp4_rht_ue5m3" else None
            if not grouped_mlp_module._cudnn_frontend_supports_gate_then_up(precision, sf_override):
                pytest.skip("Uninterleaved GLU is unavailable for this scale format")
        if not te.ops.fused.GroupedMLP_CuTeGEMMGLU.is_supported():
            pytest.skip("Fused grouped MLP is not supported on this system")
        if dtype not in (torch.bfloat16, torch.float16):
            pytest.skip("Fused grouped MLP is only supported with BF16/FP16")
        if single_grouped_weight and quantization != "mxfp8":
            pytest.skip("single_grouped_weight is only supported for MXFP8")

        split_sizes = [split_alignment * (i + 1) for i in range(group_size)]
        random.shuffle(split_sizes)
        split_sizes = torch.tensor(split_sizes, dtype=torch.int64, device=device)
        # Pad the input tokens to validate the sync-free MOE
        num_active_tokens = split_sizes.sum().item()
        in_shape = (num_active_tokens + token_padding, hidden_size)
        recipe = make_recipe(quantization)
        with te.quantized_model_init(enabled=True, recipe=recipe):
            fc1 = te.ops.GroupedLinear(
                group_size,
                hidden_size,
                2 * hidden_size,
                bias=False,
                device=device,
                dtype=dtype,
                single_grouped_weight=single_grouped_weight,
                accumulate_into_main_grad=accumulate_into_main_grad,
                split_alignment=split_alignment,
            )
            fc2 = te.ops.GroupedLinear(
                group_size,
                hidden_size,
                hidden_size,
                bias=False,
                device=device,
                dtype=dtype,
                single_grouped_weight=single_grouped_weight,
                accumulate_into_main_grad=accumulate_into_main_grad,
                split_alignment=split_alignment,
            )
            scaled_act = (
                te.ops.ScaledSwiGLU(glu_interleave_size=glu_interleave_size)
                if activation == "scaled_swiglu"
                else te.ops.ScaledClampedQGeGLU(glu_interleave_size=glu_interleave_size)
            )
            module = te.ops.Sequential(
                fc1,
                scaled_act,
                fc2,
            )
            reference_fc1 = te.ops.GroupedLinear(
                group_size,
                hidden_size,
                2 * hidden_size,
                bias=False,
                device=device,
                dtype=dtype,
                single_grouped_weight=single_grouped_weight,
                accumulate_into_main_grad=accumulate_into_main_grad,
                split_alignment=split_alignment,
            )
            reference_fc2 = te.ops.GroupedLinear(
                group_size,
                hidden_size,
                hidden_size,
                bias=False,
                device=device,
                dtype=dtype,
                single_grouped_weight=single_grouped_weight,
                accumulate_into_main_grad=accumulate_into_main_grad,
                split_alignment=split_alignment,
            )
            reference_scaled_act = (
                te.ops.ScaledSwiGLU(glu_interleave_size=glu_interleave_size)
                if activation == "scaled_swiglu"
                else te.ops.ScaledClampedQGeGLU(glu_interleave_size=glu_interleave_size)
            )
            reference_module = te.ops.Sequential(
                reference_fc1,
                reference_scaled_act,
                reference_fc2,
            )
        with torch.no_grad():
            for actual, reference in zip(module.parameters(), reference_module.parameters()):
                reference.copy_(actual)

        def _init_main_grads(
            fc1: torch.nn.Module,
            fc2: torch.nn.Module,
            value: float = 0.0,
        ) -> None:
            if not accumulate_into_main_grad:
                return
            with torch.no_grad():
                if single_grouped_weight:
                    if getattr(fc1.weight, "main_grad", None) is None:
                        fc1.weight.main_grad = torch.empty(
                            fc1.weight.size(),
                            device=device,
                            dtype=torch.float32,
                        )
                    if getattr(fc2.weight, "main_grad", None) is None:
                        fc2.weight.main_grad = torch.empty(
                            fc2.weight.size(),
                            device=device,
                            dtype=torch.float32,
                        )
                    fc1.weight.main_grad.fill_(value)
                    fc2.weight.main_grad.fill_(value)
                else:
                    for group_idx in range(group_size):
                        fc1_weight = getattr(fc1, f"weight{group_idx}")
                        fc2_weight = getattr(fc2, f"weight{group_idx}")
                        if getattr(fc1_weight, "main_grad", None) is None:
                            fc1_weight.main_grad = torch.empty(
                                fc1_weight.size(),
                                device=device,
                                dtype=torch.float32,
                            )
                        if getattr(fc2_weight, "main_grad", None) is None:
                            fc2_weight.main_grad = torch.empty(
                                fc2_weight.size(),
                                device=device,
                                dtype=torch.float32,
                            )
                        fc1_weight.main_grad.fill_(value)
                        fc2_weight.main_grad.fill_(value)

        def _collect_main_grads(
            fc1: torch.nn.Module,
            fc2: torch.nn.Module,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            if single_grouped_weight:
                fc1_main_grad = fc1.weight.main_grad.detach().clone()
                fc2_main_grad = fc2.weight.main_grad.detach().clone()
            else:
                fc1_main_grad = torch.stack(
                    [
                        getattr(fc1, f"weight{group_idx}").main_grad.detach().clone()
                        for group_idx in range(group_size)
                    ],
                    dim=0,
                )
                fc2_main_grad = torch.stack(
                    [
                        getattr(fc2, f"weight{group_idx}").main_grad.detach().clone()
                        for group_idx in range(group_size)
                    ],
                    dim=0,
                )
            return fc1_main_grad, fc2_main_grad

        static_split_sizes = split_sizes.clone()

        def train_step(
            x: torch.Tensor,
            probs: torch.Tensor,
            dy: torch.Tensor,
            out_buf: torch.Tensor,
            *,
            use_graphed: bool,
        ) -> torch.Tensor:
            with te.autocast(enabled=True, recipe=recipe):
                out = (
                    graphed_module(x, static_split_sizes, probs, static_split_sizes)
                    if use_graphed
                    else module(x, static_split_sizes, probs, static_split_sizes)
                )
            out.backward(dy)
            out_buf.copy_(out)
            return out_buf

        _init_main_grads(fc1, fc2, 0.0)

        static_x = torch.randn(in_shape, device=device, dtype=dtype, requires_grad=True)
        static_probs = torch.randn((in_shape[0],), device=device, dtype=dtype, requires_grad=True)
        static_dy = torch.randn(in_shape, device=device, dtype=dtype)
        static_out_buf = torch.empty((in_shape[0], hidden_size), device=device, dtype=dtype)

        graphed_module = te.make_graphed_callables(
            module,
            (static_x, static_split_sizes, static_probs, static_split_sizes),
            num_warmup_iters=3,
            enabled=True,
            recipe=recipe,
        )

        forward_ops = module._module_groups[0]._forward_ops
        backward_ops = module._module_groups[0]._backward_ops
        assert len(forward_ops) == 1
        assert isinstance(
            forward_ops[0][0],
            te.ops.fused.GroupedMLP_CuTeGEMMGLU,
        )
        assert len(backward_ops) == 1
        assert isinstance(
            backward_ops[0][0],
            te.ops.fused.GroupedMLP_CuTeGEMMGLU,
        )
        assert backward_ops[0][0] is forward_ops[0][0]

        fresh_x = torch.randn_like(static_x)
        fresh_probs = torch.randn_like(static_probs)
        fresh_dy = torch.randn_like(static_dy)
        with torch.no_grad():
            static_x.copy_(fresh_x)
            static_probs.copy_(fresh_probs)
            static_dy.copy_(fresh_dy)

        for param in module.parameters():
            param.grad = torch.zeros_like(param)
        _init_main_grads(fc1, fc2, 0.5)
        if static_x.grad is not None:
            static_x.grad.zero_()
        if static_probs.grad is not None:
            static_probs.grad.zero_()

        graph_out = (
            train_step(static_x, static_probs, static_dy, static_out_buf, use_graphed=True)
            .detach()
            .clone()
        )
        torch.cuda.synchronize()
        graph_dx = static_x.grad.detach().clone()
        graph_dprobs = static_probs.grad.detach().clone()
        if accumulate_into_main_grad:
            graph_fc1_main_grad, graph_fc2_main_grad = _collect_main_grads(fc1, fc2)
        else:
            graph_param_grads = [param.grad.detach().clone() for param in module.parameters()]

        for param in reference_module.parameters():
            param.grad = torch.zeros_like(param)
        _init_main_grads(reference_fc1, reference_fc2, 0.5)

        expected_x = fresh_x.detach().clone().requires_grad_(True)
        expected_probs = fresh_probs.detach().clone().requires_grad_(True)
        expected_dy = fresh_dy.detach().clone()
        with te.autocast(enabled=True, recipe=recipe):
            expected_out = reference_module(
                expected_x,
                static_split_sizes,
                expected_probs,
                static_split_sizes,
            )
        expected_out.backward(expected_dy)

        _assert_fused(reference_module)

        tols = dtype_tols(dtype)
        # The padded tail is outside every expert and its outputs/gradients are
        # intentionally left uninitialized.
        assert_close(graph_out[:num_active_tokens], expected_out[:num_active_tokens], **tols)
        assert_close(graph_dx[:num_active_tokens], expected_x.grad[:num_active_tokens], **tols)
        assert_close(
            graph_dprobs[:num_active_tokens],
            expected_probs.grad[:num_active_tokens],
            **tols,
        )
        if accumulate_into_main_grad:
            expected_fc1_main_grad, expected_fc2_main_grad = _collect_main_grads(
                reference_fc1,
                reference_fc2,
            )
            assert_close(graph_fc1_main_grad, expected_fc1_main_grad, **tols)
            assert_close(graph_fc2_main_grad, expected_fc2_main_grad, **tols)
        else:
            for graph_grad, param in zip(graph_param_grads, reference_module.parameters()):
                assert_close(graph_grad, param.grad, **tols)

    @pytest.mark.skipif(not nvfp4_available, reason=reason_for_no_nvfp4)
    def test_grouped_mlp_nvfp4_rejects_single_grouped_weight(
        self,
        monkeypatch,
        *,
        dtype: torch.dtype = torch.bfloat16,
        device: torch.device = "cuda",
        group_size: int = 4,
        hidden_size: int = 256,
        split_alignment: int = 256,
    ) -> None:
        """NVFP4 with a single grouped weight fails with a clear error, not inside a kernel."""
        if not te.ops.fused.GroupedMLP_CuTeGEMMGLU.is_supported():
            pytest.skip("Fused grouped MLP is not supported on this system")
        monkeypatch.delenv("NVTE_DISABLE_CUDNN_UNFUSED_GEMM_IN_GROUPED_MLP", raising=False)
        monkeypatch.delenv("NVTE_DISABLE_CUTEDSL_WGRAD_FUSED_GROUPED_MLP", raising=False)
        grouped_mlp_module._cudnn_unfused_gemm_disabled.cache_clear()

        split_sizes = torch.full((group_size,), split_alignment, dtype=torch.int64, device=device)
        in_shape = (group_size * split_alignment, hidden_size)
        recipe = make_recipe("nvfp4_rht")
        with te.quantized_model_init(enabled=True, recipe=recipe):
            fc_kwargs = dict(
                bias=False,
                device=device,
                dtype=dtype,
                single_grouped_weight=True,
                split_alignment=split_alignment,
            )
            module = te.ops.Sequential(
                te.ops.GroupedLinear(group_size, hidden_size, 2 * hidden_size, **fc_kwargs),
                te.ops.ScaledSwiGLU(glu_interleave_size=32),
                te.ops.GroupedLinear(group_size, hidden_size, hidden_size, **fc_kwargs),
            )
        x = torch.randn(in_shape, device=device, dtype=dtype)
        probs = torch.randn((in_shape[0],), device=device, dtype=dtype)
        try:
            with pytest.raises(NotImplementedError, match="single_grouped_weight=True"):
                with te.autocast(enabled=True, recipe=recipe):
                    module(x, split_sizes, probs, split_sizes)
        finally:
            grouped_mlp_module._cudnn_unfused_gemm_disabled.cache_clear()

    # (group_size, tokens_per_group): token counts chosen so the quantized inputs' byte sizes
    # never coincide with a weight's, which the saved-tensor counting below relies on.
    @pytest.mark.skipif(not nvfp4_available, reason=reason_for_no_nvfp4)
    @pytest.mark.parametrize("group_size,tokens_per_group", ((1, 768), (4, 256)))
    def test_nvfp4_saves_columnwise_inputs_only(
        self,
        group_size: int,
        tokens_per_group: int,
        *,
        hidden_size: int = 256,
        glu_interleave_size: int = 32,
        dtype: torch.dtype = torch.bfloat16,
        device: str = "cuda",
    ) -> None:
        """The fused grouped MLP must not save the NVFP4 rowwise input copies for backward.

        Every wgrad path (the cuDNN grouped kernel, the single-group dense GEMM and the generic
        grouped GEMM fallback) reads only the columnwise tiles (data and scales) of the saved FC1
        and FC2 inputs, so the rowwise copies are dead after forward. Saving them doubled the
        activation memory held (and offloaded) for the quantized inputs.

        Checked through ``saved_tensors_hooks``: the saved set must hold exactly one FP4 data
        tensor and one scale tensor per quantized input. Grouped storage is saved as its raw
        buffers; the single-group dense path (cuDNN frontend >= 1.27) instead saves a
        ``GroupedTensor`` wrapper whose buffers are inspected directly.

        Weights require grad here: with frozen weights the input quantizers skip the columnwise
        copy and the fused op's ``mark_grouped_tensor`` call rejects the input before the pruning
        is reached.
        """
        if not te.ops.fused.GroupedMLP_CuTeGEMMGLU.is_supported():
            pytest.skip("Fused grouped MLP (CuTeDSL) is not supported on this system")

        total_tokens = group_size * tokens_per_group
        split_sizes = torch.tensor([tokens_per_group] * group_size, dtype=torch.int, device=device)
        # The fused grouped MLP requires a split alignment divisible by 256 (the default is 128).
        fc1 = te.ops.GroupedLinear(
            group_size,
            hidden_size,
            2 * hidden_size,
            bias=False,
            device=device,
            dtype=dtype,
            split_alignment=256,
        )
        fc2 = te.ops.GroupedLinear(
            group_size,
            hidden_size,
            hidden_size,
            bias=False,
            device=device,
            dtype=dtype,
            split_alignment=256,
        )
        module = te.ops.Sequential(
            fc1, te.ops.ScaledSwiGLU(glu_interleave_size=glu_interleave_size), fc2
        )
        x = torch.rand((total_tokens, hidden_size), dtype=dtype, device=device) - 0.5
        x.requires_grad_()
        probs = torch.rand((total_tokens,), dtype=dtype, device=device)
        dy = torch.rand((total_tokens, hidden_size), dtype=dtype, device=device) - 0.5

        saved = []

        def pack(t):
            if isinstance(t, GroupedTensor):
                # Dense single-group path: the wrapper is saved whole, so count its buffers.
                assert t.rowwise_data is None, "rowwise FP4 input data was saved"
                assert t.scale_inv is None, "rowwise FP4 input scales were saved"
                for buf in (t.columnwise_data, t.columnwise_scale_inv):
                    if buf is not None:
                        saved.append((buf.dtype, buf.numel()))
            elif isinstance(t, torch.Tensor):
                saved.append((t.dtype, t.numel()))
            return t

        with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
            with te.autocast(enabled=True, recipe=make_recipe("nvfp4_rht")):
                y = module(x, split_sizes, probs, split_sizes)
        forward_ops = module._module_groups[0]._forward_ops
        assert isinstance(forward_ops[0][0], te.ops.fused.GroupedMLP_CuTeGEMMGLU)

        # Byte counts that identify the quantized FC1/FC2 inputs (both are [tokens, hidden_size]
        # in NVFP4: 2 elements per byte, one E4M3 scale per 16 elements). Weights have other
        # sizes.
        fp4_data_numel = total_tokens * hidden_size // 2
        fp4_scale_numel = total_tokens * hidden_size // 16
        n_data = sum(1 for d, n in saved if d == torch.uint8 and n == fp4_data_numel)
        n_scale = sum(1 for d, n in saved if d == torch.uint8 and n == fp4_scale_numel)
        # One columnwise data + one columnwise scale tensor per quantized input (FC1 x, FC2 x).
        assert n_data == 2, f"expected 2 FP4 input data tensors saved, got {n_data}"
        assert n_scale == 2, f"expected 2 FP4 input scale tensors saved, got {n_scale}"

        # Backward still runs on what was saved.
        y.backward(dy)
        assert x.grad is not None and torch.isfinite(x.grad).all()
        for p in module.parameters():
            assert p.grad is not None and torch.isfinite(p.grad).all()

    def _run_fc1_dy_amax_from_dglu_case(
        self,
        split_sizes: list[int],
        expert_scales: list[float],
        *,
        fc1_dy_amax_from_dglu: bool,
        stochastic_rounding: bool,
        hidden_size: int,
        device: str = "cuda",
    ) -> tuple[dict[str, Optional[torch.Tensor]], list[dict], list[dict], torch.Tensor]:
        """Forward and backward of the fused NVFP4 grouped SwiGLU MLP.

        Sets ``NVTE_NVFP4_RECIPE_FC1_DY_AMAX_FROM_DGLU`` for the run. Returns the gradients,
        the calls to ``nvfp4_amax_from_dglu_amax`` and the FC1 grad output quantizations
        recorded by spies on the grouped MLP module, and the input. Each recorded quantization
        holds the BF16 dy, the quantized grouped dy and, on the dGLU-amax path, the amaxes used.
        """
        from transformer_engine.common.recipe import NVFP4BlockScaling

        num_groups = len(split_sizes)
        num_tokens = sum(split_sizes)
        fc1_out_features = 2 * hidden_size
        recipe = NVFP4BlockScaling(
            disable_rht=False,
            disable_stochastic_rounding=not stochastic_rounding,
            disable_2d_quantization=True,
        )

        torch.manual_seed(1234)
        x = (torch.rand(num_tokens, hidden_size, device=device) - 0.5) * 0.5
        x = x.to(torch.bfloat16).requires_grad_()
        probs = torch.rand(num_tokens, device=device).to(torch.bfloat16).requires_grad_()
        # Very different per-expert gradient magnitudes, so that a misplaced per-expert amax
        # would show up.
        dy = (torch.rand(num_tokens, hidden_size, device=device) - 0.5) * 0.5
        dy *= torch.repeat_interleave(
            torch.tensor(expert_scales, device=device), torch.tensor(split_sizes, device=device)
        )[:, None]
        dy = dy.to(torch.bfloat16)
        fc1_ws = [
            ((torch.rand(fc1_out_features, hidden_size, device=device) - 0.5) * 0.5)
            for _ in range(num_groups)
        ]
        fc2_ws = [
            ((torch.rand(hidden_size, hidden_size, device=device) - 0.5) * 0.5)
            for _ in range(num_groups)
        ]

        fc_kwargs = dict(bias=False, device=device, dtype=torch.bfloat16, split_alignment=256)
        fc1 = te.ops.GroupedLinear(num_groups, hidden_size, fc1_out_features, **fc_kwargs)
        fc2 = te.ops.GroupedLinear(num_groups, hidden_size, hidden_size, **fc_kwargs)
        with torch.no_grad():
            for idx in range(num_groups):
                getattr(fc1, f"weight{idx}").copy_(fc1_ws[idx])
                getattr(fc2, f"weight{idx}").copy_(fc2_ws[idx])
        module = te.ops.Sequential(fc1, te.ops.ScaledSwiGLU(glu_interleave_size=32), fc2)

        calls = []
        fc1_dy_quantizations = []
        orig_amax = grouped_mlp_module.nvfp4_amax_from_dglu_amax
        orig_quantize = grouped_mlp_module._group_quantize_for_grouped_mlp
        orig_quantize_with_amax = grouped_mlp_module._group_quantize_with_amax_for_grouped_mlp

        def spy_amax(dglu_amax, num_groups, with_rht):
            rowwise, columnwise = orig_amax(dglu_amax, num_groups, with_rht)
            calls.append(
                {
                    "dglu_amax": dglu_amax.detach().clone(),
                    "num_groups": num_groups,
                    "with_rht": with_rht,
                    "rowwise_amax": rowwise,
                    "columnwise_amax": columnwise,
                }
            )
            return rowwise, columnwise

        def snapshot(out):
            return {
                name: None if getattr(out, name) is None else getattr(out, name).detach().clone()
                for name in ("rowwise_data", "scale_inv", "amax", "columnwise_amax")
            }

        def is_fc1_dy(tensor):
            return tensor.dim() == 2 and tensor.shape == (num_tokens, fc1_out_features)

        def spy_quantize(tensor, *args, **kwargs):
            out = orig_quantize(tensor, *args, **kwargs)
            if is_fc1_dy(tensor):
                fc1_dy_quantizations.append(
                    {"dy": tensor.detach().clone(), "out": snapshot(out), "path": "default"}
                )
            return out

        def spy_quantize_with_amax(
            tensor, quantizer, num_groups, split_sizes, rowwise, columnwise, **kw
        ):
            out = orig_quantize_with_amax(
                tensor, quantizer, num_groups, split_sizes, rowwise, columnwise, **kw
            )
            if calls and rowwise is calls[-1]["rowwise_amax"]:
                assert columnwise is calls[-1]["columnwise_amax"]
                fc1_dy_quantizations.append(
                    {
                        "dy": tensor.detach().clone(),
                        "out": snapshot(out),
                        "path": "dglu_amax",
                        "rowwise_amax": rowwise.clone(),
                        "columnwise_amax": columnwise.clone(),
                    }
                )
            return out

        split_sizes_t = torch.tensor(split_sizes, dtype=torch.int, device=device)
        with pytest.MonkeyPatch.context() as patch:
            patch.setenv(
                "NVTE_NVFP4_RECIPE_FC1_DY_AMAX_FROM_DGLU", "1" if fc1_dy_amax_from_dglu else "0"
            )
            patch.setattr(grouped_mlp_module, "nvfp4_amax_from_dglu_amax", spy_amax)
            patch.setattr(grouped_mlp_module, "_group_quantize_for_grouped_mlp", spy_quantize)
            patch.setattr(
                grouped_mlp_module,
                "_group_quantize_with_amax_for_grouped_mlp",
                spy_quantize_with_amax,
            )
            grouped_mlp_module._use_fc1_dy_amax_from_dglu.cache_clear()
            try:
                with te.autocast(enabled=True, recipe=recipe):
                    y = module(x, split_sizes_t, probs, split_sizes_t)
                y.backward(dy)
            finally:
                grouped_mlp_module._use_fc1_dy_amax_from_dglu.cache_clear()
        torch.cuda.synchronize()

        backward_ops = module._module_groups[0]._backward_ops
        assert len(backward_ops) == 1
        assert isinstance(backward_ops[0][0], te.ops.fused.GroupedMLP_CuTeGEMMGLU)

        grads = {"x": x.grad, "probs": probs.grad}
        for idx in range(num_groups):
            grads[f"fc1_w{idx}"] = getattr(fc1, f"weight{idx}").grad
            grads[f"fc2_w{idx}"] = getattr(fc2, f"weight{idx}").grad
        return grads, calls, fc1_dy_quantizations, x.detach()

    @pytest.mark.skipif(not nvfp4_available, reason=reason_for_no_nvfp4)
    @pytest.mark.parametrize("stochastic_rounding", (False, True), ids=("rn", "sr"))
    def test_nvfp4_fc1_dy_amax_from_dglu(
        self,
        stochastic_rounding: bool,
        *,
        hidden_size: int = 256,
    ) -> None:
        """``NVTE_NVFP4_RECIPE_FC1_DY_AMAX_FROM_DGLU`` in the fused NVFP4 backward.

        Runs with empty experts. Checks that the dGLU-amax branch runs only with the flag,
        that the amaxes it uses are the exact amaxes of the BF16 FC1 grad output per expert
        (and four times that for the post-RHT columnwise amax), and compares the gradients
        against the default path.
        """
        if not te.ops.fused.GroupedMLP_CuTeGEMMGLU.is_supported():
            pytest.skip("Fused grouped MLP is not supported on this system")
        split_sizes = [512, 0, 256, 768, 0, 256]
        expert_scales = [1.0, 1.0, 64.0, 1.0 / 32.0, 1.0, 4.0]
        num_groups = len(split_sizes)
        bounds = [0]
        for size in split_sizes:
            bounds.append(bounds[-1] + size)

        def grad_or_zeros(grad):
            return torch.zeros(1, device="cuda") if grad is None else grad

        def rel_err(a, b):
            return ((a - b).norm() / b.norm()).item()

        grads_off, calls_off, quant_off, x = self._run_fc1_dy_amax_from_dglu_case(
            split_sizes,
            expert_scales,
            fc1_dy_amax_from_dglu=False,
            stochastic_rounding=stochastic_rounding,
            hidden_size=hidden_size,
        )
        grads_on, calls_on, quant_on, _ = self._run_fc1_dy_amax_from_dglu_case(
            split_sizes,
            expert_scales,
            fc1_dy_amax_from_dglu=True,
            stochastic_rounding=stochastic_rounding,
            hidden_size=hidden_size,
        )

        # The new branch runs only with the flag.
        assert not calls_off
        assert [q["path"] for q in quant_off] == ["default"]
        assert len(calls_on) == 1
        assert [q["path"] for q in quant_on] == ["dglu_amax"]
        call, q_on, q_off = calls_on[0], quant_on[0], quant_off[0]
        assert call["num_groups"] == num_groups
        assert call["with_rht"]
        assert call["dglu_amax"].numel() == 2 * num_groups

        # The BF16 dy is the same in both runs (the FC2 dgrad does not depend on the flag).
        dy = q_on["dy"]
        assert torch.equal(dy, q_off["dy"])

        rowwise_amax = q_on["rowwise_amax"]
        for idx in range(num_groups):
            dy_expert = dy[bounds[idx] : bounds[idx + 1]]
            if dy_expert.numel() == 0:
                # Empty expert: no amax from the epilogue, clamped to zero.
                assert rowwise_amax[idx].item() == 0.0
                continue
            expected = dy_expert.abs().amax().float()
            # Bitwise: the epilogue reduces FP32 values, the output is their BF16 rounding.
            assert rowwise_amax[idx] == expected, (idx, rowwise_amax[idx].item(), expected.item())
        assert torch.equal(q_on["columnwise_amax"], rowwise_amax * NVFP4_RHT_AMAX_BOUND)

        # The default path's exact rowwise amax matches; the bound is >= its post-RHT amax.
        out_on, out_off = q_on["out"], q_off["out"]
        assert torch.equal(out_on["amax"].view(-1), out_off["amax"].view(-1))
        assert torch.equal(out_on["amax"].view(-1), rowwise_amax)
        assert torch.all(out_on["columnwise_amax"].view(-1) >= out_off["columnwise_amax"].view(-1))
        if not stochastic_rounding:
            # Row-wise (dgrad) operand is bit-identical to the default path.
            assert torch.equal(out_on["rowwise_data"], out_off["rowwise_data"])
            assert torch.equal(out_on["scale_inv"], out_off["scale_inv"])

        # Gradients that do not depend on the FC1 dy columnwise operand are unchanged.
        names = ["probs"] + [f"fc2_w{idx}" for idx in range(num_groups)]
        if not stochastic_rounding:
            names.append("x")
        for name in names:
            assert torch.equal(grad_or_zeros(grads_on[name]), grad_or_zeros(grads_off[name])), name
        if stochastic_rounding:
            torch.testing.assert_close(grads_on["x"], grads_off["x"], rtol=0.25, atol=0.5)

        # FC1 wgrad: against the BF16 reference dy^T x per expert, the error with the looser
        # columnwise amax stays within 5% of the error with the exact amax.
        for idx in range(num_groups):
            lo, hi = bounds[idx], bounds[idx + 1]
            if lo == hi:
                assert not torch.any(grad_or_zeros(grads_on[f"fc1_w{idx}"]))
                assert not torch.any(grad_or_zeros(grads_off[f"fc1_w{idx}"]))
                continue
            ref = dy[lo:hi].float().t() @ x[lo:hi].float()
            err_on = rel_err(grads_on[f"fc1_w{idx}"].float(), ref)
            err_off = rel_err(grads_off[f"fc1_w{idx}"].float(), ref)
            assert err_on <= err_off * 1.05 + 1e-3, (idx, err_on, err_off)


# ---------------------------------------------------------------------------------------------
# DistributedWeight dispatch in the fused grouped MLP.
#
# ``test_ops_grouped_linear_distributed_weight.py`` covers the unfused ``ops.GroupedLinear``
# path. The fused op has its own weight plumbing, so it is covered here with the same kind of
# in-repo fake:
#
#   * A DistributedWeight whose shards are plain BF16 (e.g. a Megatron GTP expert under a
#     per-module MXFP8 recipe, which creates no native-quantized params) gathers as BF16. The
#     fused op must gather *before* quantizing in forward, and in backward must quantize the
#     re-gathered BF16 weight before the dgrad GEMMs read quantized storage.
#   * A DistributedWeight whose shards are native-quantized gathers as quantized tensors, which
#     must pass through unchanged (no re-quantization).
#
# The per-module recipe is MXFP8 entered inside a global NVFP4 autocast, mirroring how Megatron
# applies a ``--te-precision-config-file`` override around a fused expert MLP.
#
# As in the unfused test, the fakes apply distinct power-of-two scales in the materialize hooks
# so the gathered weights are observably the ones the GEMMs consumed. A power-of-two scale
# commutes exactly through MXFP8 quantization (E8M0 block scales shift, E4M3 data is unchanged)
# and through BF16 rounding, so the scale relations below hold bit-exactly. FC1 gets no forward
# scale because the activation between the two GEMMs is nonlinear.
# ---------------------------------------------------------------------------------------------

# Distinct powers of two: each commutes exactly through quantization and BF16 rounding.
_DIST_FC1_BWD_SCALE = 2.0
_DIST_FC2_FWD_SCALE = 4.0
_DIST_FC2_BWD_SCALE = 8.0


def _mxfp8_quantize(tensor: torch.Tensor) -> MXFP8Tensor:
    """Native-quantized stand-in: both usages, like a shard the module's own quantizer created."""
    quantizer = MXFP8Quantizer(fp8_dtype=te.DType.kFloat8E4M3, rowwise=True, columnwise=True)
    return quantizer(tensor)


class _FakeDistWeight(torch.nn.Parameter):
    """Single-process fake DistributedWeight shard of a routed-expert group.

    Every shard of the group is one of these (as with a real implementer such as GTP); only the
    leader (``weight0``) carries ``weight_list``/``_group`` and is called back by the op.
    ``materialize_group_for_forward`` / ``materialize_group_for_backward`` return the whole
    group's "gathered" weights scaled by ``fwd_scale`` / ``bwd_scale``: plain BF16 tensors (a
    BF16 shard all-gather) or MXFP8 tensors when ``gather_quantized`` (a native-quantized shard
    all-gather). ``finalize_group_grads`` models the main-grad contract: accumulate the wgrads
    into each shard's ``main_grad`` in-place and return dummies that the op discards.
    ``grad_buffer`` hands the wgrad GEMM a fresh full-shape buffer in the compute dtype.
    """

    is_distributed_weight = True
    # The fused op only takes the distributed path for a routed-expert group leader.
    is_routed_expert = True

    def _gathered(self, scale: float):
        gathered = [w.detach() * scale for w in self._group]
        if self.gather_quantized:
            gathered = [_mxfp8_quantize(w) for w in gathered]
        return gathered

    def materialize_group_for_forward(self):
        self.calls["fwd"] += 1
        return self._gathered(self.fwd_scale)

    def materialize_group_for_backward(self, **kwargs):
        self.calls["bwd"] += 1
        return self._gathered(self.bwd_scale)

    def finalize_group_grads(self, wgrads, **kwargs):
        self.calls["finalize"] += 1
        wl = list(wgrads) if isinstance(wgrads, (list, tuple)) else [wgrads]
        self.finalized_ptrs = [g.data_ptr() for g in wl]
        for w, g in zip(self._group, wl):
            w.main_grad.add_(g.to(w.main_grad.dtype))
            w.grad_added_to_main_grad = True
        return None  # real gradients are already in main_grad

    def grad_buffer(self):
        self.grad_buffer_calls += 1
        return self.wgrad_scratch


def _make_fake_dist_leader(op, num_gemms, *, fwd_scale, bwd_scale, gather_quantized):
    """Turn ``op.weight{i}`` into fake distributed shards; return the leader (``weight0``)."""
    shards = []
    for i in range(num_gemms):
        shard = _FakeDistWeight(getattr(op, f"weight{i}").data)
        shard.main_grad = torch.zeros_like(shard, dtype=torch.float32)
        shard.wgrad_scratch = torch.full_like(shard.data, 1234.0)
        shard.grad_buffer_calls = 0
        shard.grad_added_to_main_grad = False  # DDP initializes this on every param
        setattr(op, f"weight{i}", shard)
        shards.append(shard)
    leader = shards[0]
    leader.calls = {"fwd": 0, "bwd": 0, "finalize": 0}
    leader.finalized_ptrs = []
    leader.fwd_scale = fwd_scale
    leader.bwd_scale = bwd_scale
    leader.gather_quantized = gather_quantized
    leader._group = shards
    leader.weight_list = shards  # routed-expert group membership, asserted by the op
    return leader


def _skip_unless_fused_mxfp8_supported(device: str, dtype: torch.dtype) -> None:
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    if not mxfp8_available:
        pytest.skip(reason_for_no_mxfp8)
    if not GroupedMLP_CuTeGEMMGLU.is_supported():
        pytest.skip("Fused grouped MLP (CuTeDSL) is not supported on this system")
    if dtype != torch.bfloat16:
        pytest.skip("Fused grouped MLP requires BF16 data")


class _FakeSingleGroupedDistWeight(GroupedTensor):
    """Single-process fake DistributedWeight GroupedTensor owning a subset of whole experts."""

    is_distributed_weight = True
    is_routed_expert = True

    def _gathered(self, scale: float) -> GroupedTensor:
        scaled = (self._full_data * scale).contiguous()
        if self.gather_quantized:
            q = MXFP8Quantizer(fp8_dtype=te.DType.kFloat8E4M3, rowwise=True, columnwise=True)
            return tex.group_quantize(
                scaled.view(self._num_gemms * self._weight_shape[0], self._weight_shape[1]),
                q,
                self._num_gemms,
                None,
            )
        return GroupedTensor.make_grouped_tensor_from_rowwise_data(
            num_tensors=self._num_gemms,
            tensor_shape=self._weight_shape,
            rowwise_data=scaled.view(-1),
            dtype=scaled.dtype,
        )

    def materialize_group_for_forward(self):
        self.calls["fwd"] += 1
        return self._gathered(self.fwd_scale)

    def materialize_group_for_backward(self, **kwargs):
        self.calls["bwd"] += 1
        return self._gathered(self.bwd_scale)

    def finalize_group_grads(self, wgrads, **kwargs):
        self.calls["finalize"] += 1
        g = wgrads[0] if isinstance(wgrads, (list, tuple)) else wgrads
        self.finalized_ptrs = [g.data_ptr()]
        self.main_grad.add_(g[: self._owned].to(self.main_grad.dtype))
        self.grad_added_to_main_grad = True
        return None

    def grad_buffer(self):
        self.grad_buffer_calls += 1
        return self.wgrad_scratch


def _make_fake_single_grouped_dist_weight(op, num_gemms, *, fwd_scale, bwd_scale, gather_quantized):
    """Replace ``op.weight`` with a fake DistributedWeight GroupedTensor owning half the experts."""
    full_data = (
        op.weight.rowwise_data.view(num_gemms, op.out_features, op.in_features).detach().clone()
    )
    owned = max(1, num_gemms // 2)
    shard_data = full_data[:owned].clone().contiguous()

    shard = GroupedTensor.make_grouped_tensor_from_rowwise_data(
        num_tensors=owned,
        tensor_shape=(op.out_features, op.in_features),
        rowwise_data=shard_data.view(-1),
        dtype=shard_data.dtype,
    )
    param = torch.nn.Parameter(shard)
    param.__class__ = _FakeSingleGroupedDistWeight
    param._full_data = full_data
    param._num_gemms = num_gemms
    param._owned = owned
    param._weight_shape = (op.out_features, op.in_features)
    param.main_grad = torch.zeros(
        (owned, op.out_features, op.in_features), dtype=torch.float32, device=full_data.device
    )
    param.wgrad_scratch = torch.full_like(full_data, 1234.0, dtype=param.main_grad.dtype)
    param.grad_buffer_calls = 0
    param.grad_added_to_main_grad = False
    param.calls = {"fwd": 0, "bwd": 0, "finalize": 0}
    param.finalized_ptrs = []
    param.fwd_scale = fwd_scale
    param.bwd_scale = bwd_scale
    param.gather_quantized = gather_quantized
    op._parameters["weight"] = param
    return op.weight


def _make_dist_grouped_mlp(
    group_size,
    hidden_size,
    split_alignment,
    glu_interleave_size,
    dtype,
    device,
    *,
    accumulate_into_main_grad: bool = False,
    single_grouped_weight: bool = False,
):
    fc1 = te.ops.GroupedLinear(
        group_size,
        hidden_size,
        2 * hidden_size,
        bias=False,
        device=device,
        dtype=dtype,
        split_alignment=split_alignment,
        accumulate_into_main_grad=accumulate_into_main_grad,
        single_grouped_weight=single_grouped_weight,
    )
    fc2 = te.ops.GroupedLinear(
        group_size,
        hidden_size,
        hidden_size,
        bias=False,
        device=device,
        dtype=dtype,
        split_alignment=split_alignment,
        accumulate_into_main_grad=accumulate_into_main_grad,
        single_grouped_weight=single_grouped_weight,
    )
    module = te.ops.Sequential(
        fc1, te.ops.ScaledSwiGLU(glu_interleave_size=glu_interleave_size), fc2
    )
    return module, fc1, fc2


def _assert_fused(module) -> None:
    forward_ops = module._module_groups[0]._forward_ops
    assert len(forward_ops) == 1
    assert isinstance(forward_ops[0][0], GroupedMLP_CuTeGEMMGLU)


class TestGroupedMLPDistributedWeight:
    """DistributedWeight (e.g. GTP) dispatch in the fused grouped MLP; see the notes above."""

    @pytest.mark.parametrize(
        "outer_recipe,gather_quantized,glu_interleave_size,quantization,group_size,row_shards",
        [
            (outer, quantized, layout, "mxfp8", 4, False)
            for outer in (None, "nvfp4")
            for quantized in (False, True)
            for layout in (None, 32)
        ]
        + [
            (None, False, None, precision, groups, True)
            for precision in (None, "mxfp8", "nvfp4_rht")
            for groups in (1, 3)
        ],
    )
    def test_fused_grouped_mlp_distributed_weight(
        self,
        outer_recipe,
        gather_quantized,
        quantization,
        group_size,
        row_shards,
        traced_cudnn_grouped_glu_wrappers,
        *,
        hidden_size: int = 256,
        split_alignment: int = 256,
        glu_interleave_size: Optional[int],
        dtype: torch.dtype = torch.bfloat16,
        device: str = "cuda",
    ) -> None:
        """Fused grouped MLP with distributed weights: gather-then-quantize in fwd and bwd.

        ``gather_quantized=False`` is the BF16-shard case (per-module MXFP8 without
        native-quantized params); ``gather_quantized=True`` is the native-quantized-shard case,
        whose gathered tensors must pass through. ``outer_recipe="nvfp4"`` wraps the per-module
        MXFP8 autocast in a global NVFP4 one, as Megatron does for an overridden expert MLP.
        """
        if row_shards:
            self._check_sharded_weights_rematerialize(
                quantization, group_size, traced_cudnn_grouped_glu_wrappers
            )
            return
        _skip_unless_fused_mxfp8_supported(device, dtype)
        if (
            glu_interleave_size is None
            and not grouped_mlp_module._cudnn_frontend_supports_gate_then_up()
        ):
            pytest.skip("Uninterleaved GLU is unavailable")
        if outer_recipe == "nvfp4" and not nvfp4_available:
            pytest.skip(reason_for_no_nvfp4)
        torch.manual_seed(0)

        split_sizes = torch.tensor(
            [split_alignment, 2 * split_alignment, split_alignment, 2 * split_alignment],
            dtype=torch.int,
            device=device,
        )
        assert split_sizes.numel() == group_size
        total_tokens = int(split_sizes.sum().item())

        module, fc1, fc2 = _make_dist_grouped_mlp(
            group_size,
            hidden_size,
            split_alignment,
            glu_interleave_size,
            dtype,
            device,
            accumulate_into_main_grad=True,
        )
        reference, ref_fc1, ref_fc2 = _make_dist_grouped_mlp(
            group_size, hidden_size, split_alignment, glu_interleave_size, dtype, device
        )
        reference.load_state_dict(module.state_dict())

        fc1_leader = _make_fake_dist_leader(
            fc1,
            group_size,
            fwd_scale=1.0,
            bwd_scale=_DIST_FC1_BWD_SCALE,
            gather_quantized=gather_quantized,
        )
        fc2_leader = _make_fake_dist_leader(
            fc2,
            group_size,
            fwd_scale=_DIST_FC2_FWD_SCALE,
            bwd_scale=_DIST_FC2_BWD_SCALE,
            gather_quantized=gather_quantized,
        )

        x = torch.rand((total_tokens, hidden_size), dtype=dtype, device=device) - 0.5
        x.requires_grad_(True)
        ref_x = x.detach().clone().requires_grad_(True)
        probs = torch.rand((total_tokens,), dtype=dtype, device=device)
        dy = torch.rand((total_tokens, hidden_size), dtype=dtype, device=device) - 0.5

        mxfp8_recipe = make_recipe("mxfp8")
        outer = make_recipe(outer_recipe) if outer_recipe is not None else None

        def _run(mod, inp):
            outer_ctx = (
                te.autocast(enabled=True, recipe=outer) if outer is not None else nullcontext()
            )
            # Per-module MXFP8 override entered inside the global autocast (Megatron's pattern).
            with outer_ctx, te.autocast(enabled=True, recipe=mxfp8_recipe):
                y = mod(inp, split_sizes, probs, split_sizes)
            y.backward(dy)
            return y.detach()

        out = _run(module, x)
        ref_out = _run(reference, ref_x)

        # The CuTeDSL fused op was formed on both (not the unfused fallback).
        _assert_fused(module)
        _assert_fused(reference)

        # Every dispatch hook fired on both groups, and wgrad wrote directly into grad_buffer().
        for leader in (fc1_leader, fc2_leader):
            assert (
                leader.calls["fwd"] > 0 and leader.calls["bwd"] > 0 and leader.calls["finalize"] > 0
            )
            assert [w.grad_buffer_calls for w in leader._group] == [1] * group_size
            assert leader.finalized_ptrs == [w.wgrad_scratch.data_ptr() for w in leader._group]

        # fwd used the gathered FC2 weights (scale commutes exactly through quantization).
        torch.testing.assert_close(out, _DIST_FC2_FWD_SCALE * ref_out, rtol=0, atol=0)
        # dgrad used the re-gathered FC2 and FC1 weights.
        torch.testing.assert_close(
            x.grad, _DIST_FC1_BWD_SCALE * _DIST_FC2_BWD_SCALE * ref_x.grad, rtol=0, atol=0
        )
        # wgrads were reduce-scattered into main_grad: FC2's does not depend on the weight
        # scales, FC1's sees the FC2-backward scale through the activation gradient.
        tols = dtype_tols(dtype)
        for i in range(group_size):
            fc2_w, ref_fc2_w = getattr(fc2, f"weight{i}"), getattr(ref_fc2, f"weight{i}")
            fc1_w, ref_fc1_w = getattr(fc1, f"weight{i}"), getattr(ref_fc1, f"weight{i}")
            torch.testing.assert_close(fc2_w.main_grad.to(dtype), ref_fc2_w.grad, **tols)
            torch.testing.assert_close(
                fc1_w.main_grad.to(dtype), _DIST_FC2_BWD_SCALE * ref_fc1_w.grad, **tols
            )
            for w in (fc1_w, fc2_w):
                assert w.grad_added_to_main_grad is True
                assert w.grad is None, "distributed weights leave .grad unset"

    @pytest.mark.parametrize("outer_recipe", [None, "nvfp4"])
    @pytest.mark.parametrize("gather_quantized", [False, True])
    @pytest.mark.parametrize("glu_interleave_size", [None, 32])
    def test_fused_grouped_mlp_distributed_single_grouped_weight(
        self,
        outer_recipe,
        gather_quantized,
        glu_interleave_size,
        *,
        group_size: int = 4,
        hidden_size: int = 256,
        split_alignment: int = 256,
        dtype: torch.dtype = torch.bfloat16,
        device: str = "cuda",
    ) -> None:
        """Fused MXFP8 grouped MLP with distributed single_grouped_weight=True across two steps."""
        _skip_unless_fused_mxfp8_supported(device, dtype)
        if (
            glu_interleave_size is None
            and not grouped_mlp_module._cudnn_frontend_supports_gate_then_up()
        ):
            pytest.skip("Uninterleaved GLU is unavailable")
        if outer_recipe == "nvfp4" and not nvfp4_available:
            pytest.skip(reason_for_no_nvfp4)
        torch.manual_seed(0)

        split_sizes = torch.tensor(
            [split_alignment, 2 * split_alignment, split_alignment, 2 * split_alignment],
            dtype=torch.int,
            device=device,
        )
        total_tokens = int(split_sizes.sum().item())

        module, fc1, fc2 = _make_dist_grouped_mlp(
            group_size,
            hidden_size,
            split_alignment,
            glu_interleave_size,
            dtype,
            device,
            accumulate_into_main_grad=True,
            single_grouped_weight=True,
        )
        reference, ref_fc1, ref_fc2 = _make_dist_grouped_mlp(
            group_size,
            hidden_size,
            split_alignment,
            glu_interleave_size,
            dtype,
            device,
            accumulate_into_main_grad=True,
            single_grouped_weight=True,
        )
        with torch.no_grad():
            ref_fc1.weight.rowwise_data.copy_(fc1.weight.rowwise_data)
            ref_fc2.weight.rowwise_data.copy_(fc2.weight.rowwise_data)
        for ref_fc in (ref_fc1, ref_fc2):
            ref_fc.weight.main_grad = torch.zeros(
                (group_size * ref_fc.out_features, ref_fc.in_features),
                dtype=torch.float32,
                device=device,
            )

        fc1_leader = _make_fake_single_grouped_dist_weight(
            fc1,
            group_size,
            fwd_scale=1.0,
            bwd_scale=_DIST_FC1_BWD_SCALE,
            gather_quantized=gather_quantized,
        )
        fc2_leader = _make_fake_single_grouped_dist_weight(
            fc2,
            group_size,
            fwd_scale=_DIST_FC2_FWD_SCALE,
            bwd_scale=_DIST_FC2_BWD_SCALE,
            gather_quantized=gather_quantized,
        )

        mxfp8_recipe = make_recipe("mxfp8")
        outer = make_recipe(outer_recipe) if outer_recipe is not None else None
        fp32_tols = dtype_tols(torch.float32)
        owned = fc1_leader._owned

        def _run(mod, inp, probs_in, dy_in):
            outer_ctx = (
                te.autocast(enabled=True, recipe=outer) if outer is not None else nullcontext()
            )
            with outer_ctx, te.autocast(enabled=True, recipe=mxfp8_recipe):
                y = mod(inp, split_sizes, probs_in, split_sizes)
            y.backward(dy_in)
            return y.detach()

        for step in (1, 2):
            if step == 2:
                # Mutate underlying weights between steps to prove fresh rematerialization.
                with torch.no_grad():
                    for leader, ref_fc in ((fc1_leader, ref_fc1), (fc2_leader, ref_fc2)):
                        leader._full_data = (leader._full_data * 0.5).contiguous()
                        ref_fc.weight.rowwise_data.copy_(leader._full_data.view(-1))

            x = torch.rand((total_tokens, hidden_size), dtype=dtype, device=device) - 0.5
            x.requires_grad_(True)
            ref_x = x.detach().clone().requires_grad_(True)
            probs = torch.rand((total_tokens,), dtype=dtype, device=device)
            dy = torch.rand((total_tokens, hidden_size), dtype=dtype, device=device) - 0.5

            out = _run(module, x, probs, dy)
            ref_out = _run(reference, ref_x, probs, dy)

            _assert_fused(module)
            _assert_fused(reference)

            for leader in (fc1_leader, fc2_leader):
                assert leader.calls == {"fwd": step, "bwd": step, "finalize": step}
                assert leader.grad_buffer_calls == step
                assert leader.finalized_ptrs == [leader.wgrad_scratch.data_ptr()]
                assert leader.grad_added_to_main_grad is True
                assert leader.grad is None

            torch.testing.assert_close(out, _DIST_FC2_FWD_SCALE * ref_out, rtol=0, atol=0)
            torch.testing.assert_close(
                x.grad, _DIST_FC1_BWD_SCALE * _DIST_FC2_BWD_SCALE * ref_x.grad, rtol=0, atol=0
            )
            ref_fc2_grad = ref_fc2.weight.main_grad.view(
                group_size, fc2.out_features, fc2.in_features
            )
            ref_fc1_grad = ref_fc1.weight.main_grad.view(
                group_size, fc1.out_features, fc1.in_features
            )
            torch.testing.assert_close(fc2_leader.main_grad, ref_fc2_grad[:owned], **fp32_tols)
            torch.testing.assert_close(
                fc1_leader.main_grad,
                _DIST_FC2_BWD_SCALE * ref_fc1_grad[:owned],
                **fp32_tols,
            )

    def test_distributed_single_grouped_weight_validation(self, monkeypatch) -> None:
        """Malformed materialized single grouped weights fail loudly with RuntimeError."""
        q = MXFP8Quantizer(fp8_dtype=te.DType.kFloat8E4M3, rowwise=True, columnwise=True)
        # Non-GroupedTensor
        with pytest.raises(RuntimeError, match="expected GroupedTensor"):
            grouped_mlp_module._prepare_single_grouped_weight(
                torch.empty(4, 4),
                q,
                2,
                rowwise=True,
                columnwise=False,
                use_dense_single_group=False,
                label="FC1",
            )
        # Wrong num_tensors
        bad_num = GroupedTensor.make_grouped_tensor_from_rowwise_data(
            num_tensors=1,
            tensor_shape=(16, 16),
            rowwise_data=torch.empty(16 * 16, dtype=torch.bfloat16),
            dtype=torch.bfloat16,
        )
        with pytest.raises(RuntimeError, match="expected 2"):
            grouped_mlp_module._prepare_single_grouped_weight(
                bad_num,
                q,
                2,
                rowwise=True,
                columnwise=False,
                use_dense_single_group=False,
                expected_shape=(16, 16),
                label="FC1",
            )
        # Wrong logical_shape
        bad_shape = GroupedTensor.make_grouped_tensor_from_rowwise_data(
            num_tensors=2,
            tensor_shape=(8, 16),
            rowwise_data=torch.empty(2 * 8 * 16, dtype=torch.bfloat16),
            dtype=torch.bfloat16,
        )
        with pytest.raises(RuntimeError, match="logical shape"):
            grouped_mlp_module._prepare_single_grouped_weight(
                bad_shape,
                q,
                2,
                rowwise=True,
                columnwise=False,
                use_dense_single_group=False,
                expected_shape=(16, 16),
                label="FC1",
            )
        # Multiple tensors returned by materialize_weight_for_forward
        monkeypatch.setattr(
            grouped_mlp_module,
            "materialize_weight_for_forward",
            lambda _w: [bad_num, bad_num],
        )
        with pytest.raises(RuntimeError, match="expected 1 GroupedTensor"):
            grouped_mlp_module._materialize_single_grouped(bad_num, for_backward=False, label="FC1")
        # BF16 path rejects non-BF16 gathered single grouped weight
        ops = _bf16_mlp_ops(num_groups=2, single_grouped_weight=True)
        fp32_gt = GroupedTensor.make_grouped_tensor_from_rowwise_data(
            num_tensors=2,
            tensor_shape=(ops[0].out_features, ops[0].in_features),
            rowwise_data=torch.empty(
                2 * ops[0].out_features * ops[0].in_features, dtype=torch.float32
            ),
            dtype=torch.float32,
        )
        monkeypatch.setattr(
            grouped_mlp_module, "is_distributed_weight", lambda w: w is ops[0].weight
        )
        monkeypatch.setattr(
            grouped_mlp_module, "materialize_weight_for_forward", lambda _w: [fp32_gt]
        )
        with pytest.raises(RuntimeError, match="BF16 GroupedTensor"):
            grouped_mlp_module._bf16_materialize_weights(ops[0], for_backward=False)
        assert grouped_mlp_module._bf16_materialize_weights(ops[2], for_backward=False) is None

    def _check_sharded_weights_rematerialize(
        self, quantization, num_groups, traced_cudnn_grouped_glu_wrappers
    ):
        """Real fused GEMMs consume fresh full weights through the generic protocol.

        Singleton shared/dense MLPs have no routed-expert metadata. Three groups also cover
        an empty expert. The second step changes weight values and storage, while shard
        main gradients accumulate; stale materialization/pointer caches cannot pass.
        """
        precision = {None: "bf16", "mxfp8": "mxfp8", "nvfp4_rht": "nvfp4"}[quantization]
        if not grouped_mlp_module._cudnn_frontend_supports_gate_then_up(precision):
            pytest.skip("Uninterleaved GLU is unavailable")
        torch.manual_seed(123)
        recipe = make_recipe(quantization)
        module, fc1, fc2 = _make_dist_grouped_mlp(
            num_groups, 256, 256, None, torch.bfloat16, "cuda"
        )
        reference, ref_fc1, ref_fc2 = _make_dist_grouped_mlp(
            num_groups, 256, 256, None, torch.bfloat16, "cuda"
        )
        reference.load_state_dict(module.state_dict())
        leaders = [_shard_grouped_linear(fc1), _shard_grouped_linear(fc2)]
        reference_main_grads = []
        for fc in (ref_fc1, ref_fc2):
            fc._accumulate_into_main_grad = True
            for weight in fc.parameters():
                weight.main_grad = torch.zeros_like(weight, dtype=torch.float32)
                # Distributed wgrad adds an FP32 GEMM result to main_grad after reduction.
                # Accumulating inside the NVFP4 GEMM epilogue can fuse the global-scale
                # multiply with that addition, producing different FP32 rounding.
                weight.overwrite_main_grad = True
                weight.grad_added_to_main_grad = False
                weight.zero_out_wgrad = True
            reference_main_grads.append(
                [torch.zeros_like(weight.main_grad) for weight in fc.parameters()]
            )
        split_sizes = torch.tensor(
            [512] if num_groups == 1 else [256, 0, 512], device="cuda", dtype=torch.int32
        )
        total_tokens = int(split_sizes.sum().item())
        fused_cls = (
            grouped_mlp_module.GroupedMLP_CuTeGEMMGLUBf16
            if quantization is None
            else grouped_mlp_module.GroupedMLP_CuTeGEMMGLU
        )
        old_storage = []
        for step in range(2):
            if step:
                for leader, ref_fc in zip(leaders, (ref_fc1, ref_fc2)):
                    old_storage.extend(leader._full)
                    leader._full = [torch.randn_like(w) * 0.03125 for w in leader._full]
                    with torch.no_grad():
                        for idx, (full, shard) in enumerate(zip(leader._full, leader._group)):
                            old_storage.append(shard.data)
                            shard.data = full[: shard.shape[0]].clone()
                            getattr(ref_fc, f"weight{idx}").copy_(full)
            x0 = torch.randn(total_tokens, 256, device="cuda", dtype=torch.bfloat16)
            p0 = torch.rand(total_tokens, device="cuda", dtype=torch.float32)
            dy = torch.randn_like(x0)
            results = []
            for mod in (module, reference):
                x, probs = x0.clone().requires_grad_(), p0.clone().requires_grad_()
                with te.autocast(enabled=recipe is not None, recipe=recipe):
                    y = mod(x, split_sizes, probs, split_sizes)
                y.backward(dy)
                assert isinstance(mod._module_groups[0]._forward_ops[0][0], fused_cls)
                results.append((y, x.grad, probs.grad))
            for index, (actual, expected) in enumerate(zip(*results)):
                tolerance = dtype_tols(torch.bfloat16) if index == 2 else dict(rtol=0, atol=0)
                torch.testing.assert_close(actual, expected, **tolerance)
            for leader, ref_fc, accumulated in zip(
                leaders, (ref_fc1, ref_fc2), reference_main_grads
            ):
                for idx, shard in enumerate(leader._group):
                    accumulated[idx].add_(getattr(ref_fc, f"weight{idx}").main_grad)
                    expected = accumulated[idx][: shard.shape[0]]
                    torch.testing.assert_close(shard.main_grad, expected, rtol=0, atol=0)
                    assert shard.grad_added_to_main_grad
        for leader in leaders:
            assert leader.calls == {"fwd": 2, "bwd": 2, "finalize": 2}
        calls = traced_cudnn_grouped_glu_wrappers
        expected_forward = "fwd_hadamard" if quantization == "nvfp4_rht" else "fwd"
        assert any(call["kind"] == expected_forward for call in calls)
        assert any(call["kind"] == "bwd" for call in calls)
        assert all(call.get("glu_layout") == "gate_then_up" for call in calls)
        if num_groups > 1:
            assert all(call.get("weight_mode") == "discrete" for call in calls)

    @pytest.mark.parametrize("quantization", (None, "mxfp8", "nvfp4_rht"))
    def test_sharded_empty_batch(self, quantization):
        """An empty rank still joins distributed-weight collectives."""
        self.test_empty_batch_main_grad(quantization, overwrite=False, sharded=True)

    @pytest.mark.parametrize("quantization", (None, "mxfp8", "nvfp4_rht"))
    @pytest.mark.parametrize("overwrite", (False, True))
    def test_empty_batch_main_grad(self, quantization, overwrite, *, sharded=False):
        """Empty GEMMs zero overwritten gradients and preserve accumulated gradients."""
        precision = {None: "bf16", "mxfp8": "mxfp8", "nvfp4_rht": "nvfp4"}[quantization]
        if not grouped_mlp_module._cudnn_frontend_supports_gate_then_up(precision):
            pytest.skip("Uninterleaved GLU is unavailable")
        recipe = make_recipe(quantization)
        module, fc1, fc2 = _make_dist_grouped_mlp(3, 256, 256, None, torch.bfloat16, "cuda")
        leaders = [_shard_grouped_linear(fc1), _shard_grouped_linear(fc2)] if sharded else []
        if not sharded:
            for fc in (fc1, fc2):
                fc._accumulate_into_main_grad = True
        for weight in module.parameters():
            weight.main_grad = torch.full_like(weight, 0.125, dtype=torch.float32)
            weight.overwrite_main_grad = overwrite
            weight.grad_added_to_main_grad = False
            weight.zero_out_wgrad = True
        split_sizes = torch.zeros(3, device="cuda", dtype=torch.int32)
        x = torch.empty(0, 256, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        probs = torch.empty(0, device="cuda", dtype=torch.float32, requires_grad=True)
        with te.autocast(enabled=recipe is not None, recipe=recipe):
            y = module(x, split_sizes, probs, split_sizes)
        y.backward(torch.empty_like(y))
        fused_cls = (
            grouped_mlp_module.GroupedMLP_CuTeGEMMGLUBf16
            if quantization is None
            else grouped_mlp_module.GroupedMLP_CuTeGEMMGLU
        )
        assert isinstance(module._module_groups[0]._forward_ops[0][0], fused_cls)
        assert y.shape == x.shape and x.grad.shape == x.shape
        assert probs.grad.shape == probs.shape
        for leader in leaders:
            assert leader.calls == {"fwd": 1, "bwd": 1, "finalize": 1}
        for weight in module.parameters():
            assert weight.grad_added_to_main_grad
            expected = torch.full_like(weight.main_grad, 0.0 if overwrite else 0.125)
            torch.testing.assert_close(weight.main_grad, expected, rtol=0, atol=0)

    @pytest.mark.parametrize("quantization", (None, "mxfp8", "nvfp4_rht"))
    @pytest.mark.parametrize("overwrite", (False, True))
    def test_external_main_grad_refresh(
        self, quantization, overwrite, traced_cudnn_grouped_glu_wrappers
    ):
        """Refresh externally owned gradient buffers after weight/gradient rematerialization.

        FSDP changes storage while preserving parameter objects. Exercise its get_main_grad
        contract with real fused GEMMs, both overwrite and accumulation, and a NaN sentinel
        in the stale buffer. A separate full-weight fused run supplies numerical gradients.
        """
        precision = {None: "bf16", "mxfp8": "mxfp8", "nvfp4_rht": "nvfp4"}[quantization]
        if not grouped_mlp_module._cudnn_frontend_supports_gate_then_up(precision):
            pytest.skip("Uninterleaved GLU is unavailable")
        torch.manual_seed(456)
        recipe = make_recipe(quantization)
        module, fc1, fc2 = _make_dist_grouped_mlp(3, 256, 256, None, torch.bfloat16, "cuda")
        reference, ref_fc1, ref_fc2 = _make_dist_grouped_mlp(
            3, 256, 256, None, torch.bfloat16, "cuda"
        )
        reference.load_state_dict(module.state_dict())
        for fc in (fc1, fc2, ref_fc1, ref_fc2):
            fc._accumulate_into_main_grad = True
        split_sizes = torch.tensor([256, 0, 512], device="cuda", dtype=torch.int32)
        parameters = list(module.parameters())
        reference_parameters = list(reference.parameters())
        old_storage = []
        for step in range(2):
            stale_grads = []
            for weight, ref_weight in zip(parameters, reference_parameters):
                # Keep the old allocation alive so a stale device pointer reads different bytes.
                old_storage.append(weight.data)
                weight.data = torch.randn_like(weight) * 0.03125
                with torch.no_grad():
                    ref_weight.copy_(weight)
                fresh_grad = torch.full_like(weight, 0.125 + step, dtype=torch.float32)
                weight.main_grad = torch.full_like(fresh_grad, float("nan"))
                stale_grads.append(weight.main_grad)
                weight.__fsdp_param__ = True
                weight.get_main_grad = lambda buffer=fresh_grad: buffer
                ref_weight.main_grad = fresh_grad.clone()
                for param in (weight, ref_weight):
                    param.overwrite_main_grad = overwrite
                    param.grad_added_to_main_grad = False
                    param.zero_out_wgrad = True
                    param.grad = None
            x0 = torch.randn(768, 256, device="cuda", dtype=torch.bfloat16)
            p0 = torch.rand(768, device="cuda", dtype=torch.float32)
            dy = torch.randn_like(x0)
            results = []
            for mod in (module, reference):
                x, probs = x0.clone().requires_grad_(), p0.clone().requires_grad_()
                with te.autocast(enabled=recipe is not None, recipe=recipe):
                    y = mod(x, split_sizes, probs, split_sizes)
                y.backward(dy)
                results.append((y, x.grad, probs.grad))
            for index, (actual, expected) in enumerate(zip(*results)):
                tolerance = dtype_tols(torch.bfloat16) if index == 2 else dict(rtol=0, atol=0)
                torch.testing.assert_close(actual, expected, **tolerance)
            for weight, ref_weight, stale in zip(parameters, reference_parameters, stale_grads):
                assert weight.main_grad is weight.get_main_grad()
                assert torch.isnan(stale).all(), "the retired gradient buffer was overwritten"
                assert weight.grad_added_to_main_grad
                torch.testing.assert_close(weight.main_grad, ref_weight.main_grad, rtol=0, atol=0)
        calls = traced_cudnn_grouped_glu_wrappers
        expected_forward = "fwd_hadamard" if quantization == "nvfp4_rht" else "fwd"
        assert any(call["kind"] == expected_forward for call in calls)
        assert any(call["kind"] == "bwd" for call in calls)
        assert all(call.get("glu_layout") == "gate_then_up" for call in calls)
        assert all(call.get("weight_mode") == "discrete" for call in calls)

    def test_quantize_unquantized_weights_passes_through_quantized(
        self,
        *,
        group_size: int = 2,
        hidden_size: int = 128,
        dtype: torch.dtype = torch.bfloat16,
        device: str = "cuda",
    ) -> None:
        """Already-quantized gathered weights are returned as-is; plain ones are quantized."""
        from transformer_engine.pytorch.ops.fused.grouped_mlp import _quantize_unquantized_weights

        _skip_unless_fused_mxfp8_supported(device, dtype)
        torch.manual_seed(0)
        module, fc1, fc2 = _make_dist_grouped_mlp(group_size, hidden_size, 256, 32, dtype, device)
        split_sizes = torch.tensor([256] * group_size, dtype=torch.int, device=device)
        total_tokens = int(split_sizes.sum().item())
        x = torch.rand((total_tokens, hidden_size), dtype=dtype, device=device) - 0.5
        probs = torch.rand((total_tokens,), dtype=dtype, device=device)

        # A forward initializes the op's per-expert weight quantizers for the recipe.
        with te.autocast(enabled=True, recipe=make_recipe("mxfp8")):
            module(x, split_sizes, probs, split_sizes)
            pre_quantized = _mxfp8_quantize(fc2.weight0.detach())
            plain = fc2.weight1.detach()
            quantizers = [fc2.get_quantizer("forward", 2 * idx + 1) for idx in range(group_size)]
            out = _quantize_unquantized_weights(
                [pre_quantized, plain], quantizers, rowwise=True, columnwise=True
            )

        assert out[0] is pre_quantized, "quantized gathered weight must pass through unchanged"
        assert is_quantized_tensor(out[1]), "BF16 gathered weight must be quantized"
        torch.testing.assert_close(
            out[1]._rowwise_data, _mxfp8_quantize(plain)._rowwise_data, rtol=0, atol=0
        )

    @pytest.mark.parametrize("later_recipe", (None, "nvfp4"), ids=["no-recipe", "nvfp4"])
    @pytest.mark.parametrize("glu_interleave_size", (None, 32))
    def test_backward_after_recipe_change(
        self,
        later_recipe,
        *,
        group_size: int = 4,
        hidden_size: int = 256,
        split_alignment: int = 256,
        glu_interleave_size: Optional[int],
        dtype: torch.dtype = torch.bfloat16,
        device: str = "cuda",
    ) -> None:
        """Backward must quantize re-gathered BF16 weights with the quantizers saved in forward.

        A later forward under another recipe (or none) resets the ops' quantizers before the
        earlier backward runs, as with pipelined microbatches or a module shared across recipe
        scopes. Read from the live op, backward would hit ``None`` (``later_recipe=None``) or
        quantize the MXFP8 graph's weights in the wrong format (``later_recipe="nvfp4"``).
        """
        _skip_unless_fused_mxfp8_supported(device, dtype)
        if (
            glu_interleave_size is None
            and not grouped_mlp_module._cudnn_frontend_supports_gate_then_up()
        ):
            pytest.skip("Uninterleaved GLU is unavailable")
        if later_recipe == "nvfp4" and not nvfp4_available:
            pytest.skip(reason_for_no_nvfp4)
        torch.manual_seed(0)

        split_sizes = torch.tensor(
            [split_alignment, 2 * split_alignment, split_alignment, 2 * split_alignment],
            dtype=torch.int,
            device=device,
        )
        assert split_sizes.numel() == group_size
        total_tokens = int(split_sizes.sum().item())

        module, fc1, fc2 = _make_dist_grouped_mlp(
            group_size, hidden_size, split_alignment, glu_interleave_size, dtype, device
        )
        reference, ref_fc1, ref_fc2 = _make_dist_grouped_mlp(
            group_size, hidden_size, split_alignment, glu_interleave_size, dtype, device
        )
        reference.load_state_dict(module.state_dict())
        for fc in (fc1, fc2, ref_fc1, ref_fc2):
            # BF16 shards: the gathered weights are what backward has to quantize.
            _make_fake_dist_leader(
                fc, group_size, fwd_scale=1.0, bwd_scale=1.0, gather_quantized=False
            )

        x = torch.rand((total_tokens, hidden_size), dtype=dtype, device=device) - 0.5
        x.requires_grad_(True)
        ref_x = x.detach().clone().requires_grad_(True)
        probs = torch.rand((total_tokens,), dtype=dtype, device=device)
        dy = torch.rand((total_tokens, hidden_size), dtype=dtype, device=device) - 0.5
        mxfp8_recipe = make_recipe("mxfp8")

        with te.autocast(enabled=True, recipe=mxfp8_recipe):
            out = module(x, split_sizes, probs, split_sizes)
            ref_out = reference(ref_x, split_sizes, probs, split_sizes)
        _assert_fused(module)
        ref_out.backward(dy)

        # Another forward on the same module before its backward, under a different recipe.
        later_ctx = (
            te.autocast(enabled=True, recipe=make_recipe(later_recipe))
            if later_recipe is not None
            else nullcontext()
        )
        with torch.no_grad(), later_ctx:
            module(x, split_sizes, probs, split_sizes)
        if later_recipe is None:
            assert fc1.get_quantizer("forward", 1) is None, "later forward did not reset quantizers"
        else:
            assert not isinstance(fc1.get_quantizer("forward", 1), MXFP8Quantizer)

        out.backward(dy)

        torch.testing.assert_close(out, ref_out, rtol=0, atol=0)
        torch.testing.assert_close(x.grad, ref_x.grad, rtol=0, atol=0)
        for i in range(group_size):
            for fc, ref_fc in ((fc1, ref_fc1), (fc2, ref_fc2)):
                w, ref_w = getattr(fc, f"weight{i}"), getattr(ref_fc, f"weight{i}")
                torch.testing.assert_close(w.main_grad, ref_w.main_grad, rtol=0, atol=0)


class TestGroupedMLPDeterminism:
    """Determinism coverage for the CuTe DSL fused grouped MLP.

    The dSReLU and dGLU wrappers can make ``dprob`` bit-exact when the installed cuDNN FE
    accepts ``deterministic``. Anything else must refuse a determinism request rather than run
    non-deterministically.
    """

    @pytest.fixture
    def _restore_torch_determinism(self):
        """``use_deterministic_algorithms`` is process-global, so put it back."""
        previous = torch.are_deterministic_algorithms_enabled()
        yield
        torch.use_deterministic_algorithms(previous)

    @pytest.mark.parametrize(
        "allow_nondeterministic,torch_flag,expected",
        (
            (None, False, False),  # default: non-deterministic algorithms are allowed
            ("1", False, False),
            ("0", False, True),  # the TE variable alone
            (None, True, True),  # the torch flag alone, which TE must not ignore
            ("1", True, True),  # ... including when the TE variable says otherwise
            ("0", True, True),
        ),
    )
    def test_either_knob_requests_determinism(
        self,
        monkeypatch,
        _restore_torch_determinism,
        *,
        allow_nondeterministic: Optional[str],
        torch_flag: bool,
        expected: bool,
    ) -> None:
        """``=1`` is the absence of a request, not a request for non-determinism."""
        if allow_nondeterministic is None:
            monkeypatch.delenv("NVTE_ALLOW_NONDETERMINISTIC_ALGO", raising=False)
        else:
            monkeypatch.setenv("NVTE_ALLOW_NONDETERMINISTIC_ALGO", allow_nondeterministic)
        torch.use_deterministic_algorithms(torch_flag)
        assert grouped_mlp_module._deterministic_requested() is expected

    def test_bf16_refuses_determinism(self, monkeypatch) -> None:
        """The BF16 dGLU reduces ``dprob`` with atomics, so a determinism request raises."""
        if not grouped_mlp_module.GroupedMLP_CuTeGEMMGLUBf16.is_supported():
            pytest.skip("BF16 fused grouped MLP is not supported on this system")

        monkeypatch.setenv("NVTE_ALLOW_NONDETERMINISTIC_ALGO", "0")
        with pytest.raises(RuntimeError, match="dprob"):
            TestGroupedMLPFusedOp().test_grouped_mlp(
                enable_fusion=True,
                bias=False,
                hidden_size=128,
                quantization=None,
                single_grouped_weight=False,
                activation="scaled_swiglu",
            )

    @pytest.mark.skipif(not mxfp8_available, reason=reason_for_no_mxfp8)
    @pytest.mark.parametrize(
        "activation,fused_cls",
        (
            ("scaled_srelu", grouped_mlp_module.GroupedMLP_CuTeGEMMUnary),
            ("scaled_swiglu", grouped_mlp_module.GroupedMLP_CuTeGEMMGLU),
        ),
    )
    def test_determinism_either_runs_or_refuses(
        self, monkeypatch, *, activation, fused_cls
    ) -> None:
        """A request TE cannot honor must fail loudly; one it can must still be correct."""
        if not fused_cls.is_supported():
            pytest.skip("MXFP8 fused grouped MLP is not supported on this system")

        monkeypatch.setenv("NVTE_ALLOW_NONDETERMINISTIC_ALGO", "0")
        try:
            TestGroupedMLPFusedOp().test_grouped_mlp(
                enable_fusion=True,
                bias=False,
                hidden_size=128,
                quantization="mxfp8",
                single_grouped_weight=False,
                activation=activation,
            )
        except RuntimeError as e:
            # Refused loudly: TE's own check, or cuDNN declining `deterministic=True` for this
            # configuration (NotImplementedError, e.g. no Rubin kernel). Anything else is a bug.
            assert isinstance(e, NotImplementedError) or (
                grouped_mlp_module._DETERMINISM_REQUESTED in str(e)
            )
            return
        assert fused_cls.grouped_gemm_dactivation_is_deterministic()

    @pytest.mark.skipif(not mxfp8_available, reason=reason_for_no_mxfp8)
    def test_scale_bias_refuses_under_the_torch_flag(
        self, monkeypatch, _restore_torch_determinism
    ) -> None:
        """``scale_bias`` finishes ``dprob`` in a Triton kernel that reads only the env var.

        So the torch flag alone is the combination that used to pass this op's own check and
        then reduce nondeterministically anyway, on a front-end new enough to say yes.
        """
        fused_cls = grouped_mlp_module.GroupedMLP_CuTeGEMMUnary
        if not fused_cls.is_supported():
            pytest.skip("MXFP8 fused grouped MLP is not supported on this system")

        monkeypatch.delenv("NVTE_ALLOW_NONDETERMINISTIC_ALGO", raising=False)
        # warn_only so torch's own enforcement cannot raise first and mask what TE does.
        torch.use_deterministic_algorithms(True, warn_only=True)
        with pytest.raises(RuntimeError, match="dprob"):
            TestGroupedMLPFusedOp().test_grouped_mlp(
                enable_fusion=True,
                bias=True,
                hidden_size=128,
                quantization="mxfp8",
                single_grouped_weight=False,
                activation="scaled_srelu",
            )

    @pytest.mark.skipif(not mxfp8_available, reason=reason_for_no_mxfp8)
    @pytest.mark.parametrize(
        "activation,fused_cls",
        (
            ("scaled_srelu", grouped_mlp_module.GroupedMLP_CuTeGEMMUnary),
            ("scaled_swiglu", grouped_mlp_module.GroupedMLP_CuTeGEMMGLU),
        ),
    )
    def test_dprob_is_bit_exact_across_runs(self, monkeypatch, *, activation, fused_cls) -> None:
        """Repeated identical runs must give a bit-identical ``dprob``.

        An ulp of reordering passes every tolerance in this file, so only an exact
        comparison across runs can see it.
        """
        if not fused_cls.is_supported():
            pytest.skip("MXFP8 fused grouped MLP is not supported on this system")
        if not fused_cls.grouped_gemm_dactivation_is_deterministic():
            pytest.skip("the installed cuDNN frontend cannot make this dactivation deterministic")

        monkeypatch.setenv("NVTE_ALLOW_NONDETERMINISTIC_ALGO", "0")

        device = torch.device("cuda")
        dtype = torch.bfloat16
        # Measured on GB300, determinism off, 8 launches per shape (job 538058): this shape
        # gives 7/7 runs differing from run 0, so the assertion below can actually fail.
        # Shapes matter more than they look -- l=8 with the same n and tokens/group varies
        # only 2/7, which an 8-run sample reports as stable often enough to be useless, and
        # cudnn-frontend#521 measured its own l=4 / [256]*4 / n=512 as never varying.
        group_size = 16
        hidden_size = 2048
        tokens_per_group = 1024
        split_sizes = torch.tensor([tokens_per_group] * group_size, dtype=torch.int, device=device)
        num_tokens = tokens_per_group * group_size

        recipe = make_recipe("mxfp8")

        # Plain random tensors, not make_reference_and_test_tensors: this test compares two
        # runs against each other, never against a reference, so the fp64 companion and the
        # MXFP8 representability round-trip would both be allocated and thrown away.
        def _rand(*shape, requires_grad=True) -> torch.Tensor:
            out = torch.empty(shape, dtype=dtype, device=device).uniform_(-0.25, 0.25)
            return out.requires_grad_() if requires_grad else out

        x = _rand(num_tokens, hidden_size)
        dy = _rand(num_tokens, hidden_size, requires_grad=False)
        probs = _rand(num_tokens)

        # No bias, or probs.grad comes from the Triton dbias kernel instead of cuDNN.
        # GLU's FC1 produces both gate halves. GLU uses one grouped weight (dense), which
        # cudnn-frontend#1319 already supports; discrete weights need cudnn-frontend#1414.
        is_glu = fused_cls is grouped_mlp_module.GroupedMLP_CuTeGEMMGLU
        with te.quantized_model_init(enabled=True, recipe=recipe):
            module = te.ops.Sequential(
                te.ops.GroupedLinear(
                    group_size,
                    hidden_size,
                    2 * hidden_size if is_glu else hidden_size,
                    bias=False,
                    single_grouped_weight=is_glu,
                    device=device,
                    dtype=dtype,
                    split_alignment=256,
                ),
                _make_scaled_activation(activation, glu_interleave_size=32 if is_glu else None),
                te.ops.GroupedLinear(
                    group_size,
                    hidden_size,
                    hidden_size,
                    bias=False,
                    single_grouped_weight=is_glu,
                    device=device,
                    dtype=dtype,
                    split_alignment=256,
                ),
            )

        def _run() -> torch.Tensor:
            x.grad = None
            probs.grad = None
            with te.autocast(enabled=True, recipe=recipe):
                y = module(x, split_sizes, probs, split_sizes)
            y.backward(dy)
            return probs.grad.detach().clone()

        runs = [_run()]
        # Without the fusion there is no cuDNN dprob and the comparison proves nothing.
        forward_ops = module._module_groups[0]._forward_ops
        assert len(forward_ops) == 1
        assert isinstance(forward_ops[0][0], fused_cls)
        # More than two, as cudnn-frontend#521 does: the cross-CTA order that determinism
        # removes is set by the scheduler, so two runs can agree by luck.
        runs += [_run() for _ in range(int(os.getenv("NVTE_TEST_DETERMINISM_REPEATS", "4")) - 1)]
        torch.cuda.synchronize()

        assert torch.isfinite(runs[0]).all(), "dprob is not finite; the comparison would be moot"
        # Bytes, not values: torch.equal calls +0.0 and -0.0 equal, and a change in reduction
        # order can produce exactly that. Weight grads are excluded from the comparison --
        # the CuTe DSL wgrad kernel has its own K-split atomics, which this change leaves.
        for index, later in enumerate(runs[1:], start=1):
            assert torch.equal(
                runs[0].contiguous().view(torch.uint8), later.contiguous().view(torch.uint8)
            ), (
                f"dprob differs between run 0 and run {index} under determinism; max |delta| ="
                f" {(runs[0].float() - later.float()).abs().max().item()}"
            )


def test_grouped_gemm_quant_cute_matches_mxfp8_quantized() -> None:
    if not mxfp8_available:
        pytest.skip(reason_for_no_mxfp8)
    if torch.cuda.get_device_capability() < (10, 0):
        pytest.skip("Requires SM100+ for grouped GEMM quant kernel.")

    try:
        from cudnn import grouped_gemm_quant_wrapper_sm100  # pylint: disable=no-name-in-module
    except ImportError as exc:
        pytest.skip(f"grouped_gemm_quant_wrapper_sm100 unavailable: {exc}")

    device = torch.device("cuda")
    dtype = torch.bfloat16 if is_bf16_available() else torch.float16
    num_groups = 4
    m = 256
    n = 512
    k = 512
    total_m = num_groups * m
    split_sizes = torch.full((num_groups,), m, device=device, dtype=torch.int64)

    q = MXFP8Quantizer(fp8_dtype=te.DType.kFloat8E4M3, rowwise=True, columnwise=False)
    q.optimize_for_gemm = False

    torch.manual_seed(0)
    a_full = torch.randn(total_m, k, device=device, dtype=dtype)
    weights = [torch.randn(n, k, device=device, dtype=dtype) for _ in range(num_groups)]

    grouped_a = tex.group_quantize(a_full, q, num_groups, split_sizes)
    a_groups = grouped_a.split_into_quantized_tensors()
    b_groups = [q(w) for w in weights]

    # Reference GEMM on dequantized tensors.
    ref = torch.empty((total_m, n), device=device, dtype=torch.float32)
    start = 0
    for group_idx in range(num_groups):
        end = start + m
        a_deq = a_groups[group_idx].dequantize(dtype=torch.float32)
        b_deq = b_groups[group_idx].dequantize(dtype=torch.float32)
        ref[start:end, :] = a_deq @ b_deq.t()
        start = end
    ref = ref.to(dtype=torch.bfloat16).to(torch.float32)

    # Allocate empty input tensors needed for cuTE DSL kernel
    padded_offsets = torch.tensor(
        [m * (i + 1) for i in range(num_groups)],
        dtype=torch.int32,
        device=device,
    )
    inputs = {
        "a_tensor": torch.empty(1, total_m, k, dtype=torch.float8_e4m3fn, device=device).permute(
            1, 2, 0
        ),
        "b_tensor": torch.empty(num_groups, n, k, dtype=torch.float8_e4m3fn, device=device).permute(
            1, 2, 0
        ),
        "sfa_tensor": torch.empty(
            1,
            total_m // 128,
            k // 128,
            32,
            4,
            4,
            dtype=torch.float8_e8m0fnu,
            device=device,
        ).permute(3, 4, 1, 5, 2, 0),
        "sfb_tensor": torch.empty(
            num_groups,
            n // 128,
            k // 128,
            32,
            4,
            4,
            dtype=torch.float8_e8m0fnu,
            device=device,
        ).permute(3, 4, 1, 5, 2, 0),
        "alpha_tensor": torch.empty(num_groups, dtype=torch.float32, device=device),
        "prob_tensor": torch.empty(total_m, 1, 1, dtype=torch.float32, device=device),
        "padded_offsets_tensor": padded_offsets,
    }
    # Overwrite inputs with quantized data/scales from MXFP8 quantizer.
    a_data = grouped_a.rowwise_data.view(total_m, k).view(dtype=torch.float8_e4m3fn)
    a_data = a_data.unsqueeze(0).permute(1, 2, 0).contiguous()
    inputs["a_tensor"].copy_(a_data)

    a_scales = grouped_a.scale_inv.view(dtype=torch.float8_e8m0fnu)
    a_scales = a_scales.view(1, total_m // 128, 4, 32, k // 128, 4)
    a_scales = a_scales.permute(0, 1, 4, 3, 2, 5).contiguous()
    a_scales = a_scales.permute(3, 4, 1, 5, 2, 0).contiguous()
    inputs["sfa_tensor"].copy_(a_scales)

    b_data = torch.cat([w._rowwise_data.reshape(-1) for w in b_groups])
    b_data = b_data.view(dtype=torch.float8_e4m3fn)
    b_data = b_data.view(num_groups, n, k).permute(1, 2, 0).contiguous()
    inputs["b_tensor"].copy_(b_data)

    b_scales = torch.cat([w._rowwise_scale_inv for w in b_groups])
    b_scales = b_scales.view(dtype=torch.float8_e8m0fnu)
    b_scales = b_scales.view(num_groups, n // 128, 4, 32, k // 128, 4)
    b_scales = b_scales.permute(0, 1, 4, 3, 2, 5).contiguous()
    b_scales = b_scales.permute(3, 4, 1, 5, 2, 0).contiguous()
    inputs["sfb_tensor"].copy_(b_scales)

    inputs["alpha_tensor"].fill_(1.0)
    inputs["prob_tensor"].fill_(1.0)

    cute_out = grouped_gemm_quant_wrapper_sm100(
        a_tensor=inputs["a_tensor"],
        b_tensor=inputs["b_tensor"],
        sfa_tensor=inputs["sfa_tensor"],
        sfb_tensor=inputs["sfb_tensor"],
        padded_offsets=inputs["padded_offsets_tensor"],
        alpha_tensor=inputs["alpha_tensor"],
        norm_const_tensor=None,
        prob_tensor=inputs["prob_tensor"],
        acc_dtype=torch.float32,
        d_dtype=torch.bfloat16,
        cd_major="n",
        sf_vec_size=32,
        discrete_col_sfd=True,
        current_stream=None,
    )

    if isinstance(cute_out, dict):
        outputs = cute_out
    else:
        d_tensor, d_col_tensor, amax_tensor, sfd_row_tensor, sfd_col_tensor = cute_out
        outputs = {
            "d_tensor": d_tensor,
            "d_col_tensor": d_col_tensor,
            "amax_tensor": amax_tensor,
            "sfd_row_tensor": sfd_row_tensor,
            "sfd_col_tensor": sfd_col_tensor,
        }

    d_cute = outputs["d_tensor"]
    if d_cute.dim() == 3:
        d_cute = d_cute.squeeze(-1)
    tols = dtype_tols(torch.bfloat16)
    assert_close(d_cute[:total_m].float(), ref, **tols)


# ---------------------------------------------------------------------------
# BF16 fused grouped MLP (GroupedMLP_CuTeGEMMGLUBf16)
# ---------------------------------------------------------------------------
#
# Matcher and contract tests stub ``is_supported`` and run on any CUDA device; the
# end-to-end ones need SM100. ``test_grouped_mlp`` covers numerics with
# ``quantization=None``.


def _bf16_mlp_ops(
    *,
    num_groups: int = 1,
    in_features: int = 64,
    ffn_hidden: int = 128,
    activation=None,
    bias: bool = False,
    dtype: torch.dtype = torch.bfloat16,
    fc1_scale_bias: bool = False,
    fc2_scale_bias: bool = False,
    **linear_kwargs,
):
    """Build a GroupedLinear + GLU + GroupedLinear triple."""
    fc1 = te.ops.GroupedLinear(
        num_groups,
        in_features,
        2 * ffn_hidden,
        bias=bias,
        device="cuda",
        dtype=dtype,
        split_alignment=256,
        scale_bias=fc1_scale_bias,
        **linear_kwargs,
    )
    if activation is None:
        activation = te.ops.ScaledSwiGLU(glu_interleave_size=32)
    fc2 = te.ops.GroupedLinear(
        num_groups,
        ffn_hidden,
        in_features,
        bias=bias,
        device="cuda",
        dtype=dtype,
        split_alignment=256,
        scale_bias=fc2_scale_bias,
        **linear_kwargs,
    )
    return [fc1, activation, fc2]


def _bf16_mlp_inputs(ops, num_groups: int, tokens_per_group: int = 256):
    """Split sizes, input, and routing probs for ``_bf16_mlp_ops``."""
    total_tokens = num_groups * tokens_per_group
    split_sizes = torch.full((num_groups,), tokens_per_group, dtype=torch.int32, device="cuda")
    x = torch.randn(total_tokens, ops[0].in_features, dtype=torch.bfloat16, device="cuda")
    probs = torch.rand(total_tokens, dtype=torch.bfloat16, device="cuda")
    return split_sizes, x, probs


class _ShardedBf16Weight(torch.nn.Parameter):
    """Single-process fake DistributedWeight leader over row-sharded expert weights.

    Each parameter holds the first half of its rows (rank 0 of two). The leader gathers
    the full weights (``_full``), and ``finalize_group_grads`` adds rank 0's rows of each
    wgrad to ``main_grad``, like a reduce-scatter.
    """

    is_distributed_weight = True

    def materialize_group_for_forward(self):
        self.calls["fwd"] += 1
        return [w.clone() for w in self._full]

    def materialize_group_for_backward(self):
        self.calls["bwd"] += 1
        return [w.clone() for w in self._full]

    def finalize_group_grads(self, wgrads):
        self.calls["finalize"] += 1
        wgrads = list(wgrads) if isinstance(wgrads, (list, tuple)) else [wgrads]
        for shard, wgrad in zip(self._group, wgrads):
            shard.main_grad.add_(wgrad[: shard.shape[0]].float())
            shard.grad_added_to_main_grad = True
        return [torch.zeros_like(shard) for shard in self._group]

    def grad_buffer(self):
        return self.data


def _shard_grouped_linear(fc) -> _ShardedBf16Weight:
    """Replace ``fc``'s per-expert weights with row shards led by a ``_ShardedBf16Weight``."""
    full = [getattr(fc, f"weight{idx}").detach().clone() for idx in range(fc.num_groups)]
    rows = fc.out_features // 2
    shards = []
    for idx, weight in enumerate(full):
        cls = _ShardedBf16Weight if idx == 0 else torch.nn.Parameter
        shard = cls(weight[:rows].clone())
        shard.main_grad = torch.zeros(rows, fc.in_features, dtype=torch.float32, device="cuda")
        shard.grad_added_to_main_grad = False
        setattr(fc, f"weight{idx}", shard)
        shards.append(shard)
    leader = shards[0]
    leader._full = full
    leader._group = shards
    leader.calls = {"fwd": 0, "bwd": 0, "finalize": 0}
    return leader


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")
class TestGroupedMLPBf16FusedOp:
    """Tests for the BF16 fused grouped MLP."""

    @staticmethod
    def _fuse(monkeypatch, ops, recipe):
        fused_cls = grouped_mlp_module.GroupedMLP_CuTeGEMMGLUBf16
        monkeypatch.setattr(fused_cls, "is_supported", classmethod(lambda cls: True))
        return (
            grouped_mlp_module.fuse_bf16_grouped_mlp_ops(
                ops, recipe=recipe, fused_op_cls=fused_cls
            ),
            fused_cls,
        )

    @staticmethod
    def _assert_declined(fused, ops, fused_cls, msg="") -> None:
        """Same ops in the same order and nothing fused (the list itself may be new)."""
        assert list(fused) == list(ops), msg
        assert not any(isinstance(op, fused_cls) for op in fused), msg

    @staticmethod
    def _skip_unless_bf16_fusion() -> None:
        if not grouped_mlp_module.GroupedMLP_CuTeGEMMGLUBf16.is_supported():
            pytest.skip("BF16 fused grouped MLP is not supported on this system")

    @pytest.mark.parametrize(
        "arch,version_ok,has_flag,has_rubin,expected",
        (
            ((10, 0), True, True, False, True),
            ((10, 3), True, True, False, True),
            ((10, 7), True, True, False, False),  # Older FE on Rubin
            ((10, 7), True, True, True, True),
            ((10, 0), False, True, False, False),  # cuDNN frontend older than 1.32.0
            ((10, 0), True, False, False, False),  # develop before PR #1602
        ),
    )
    def test_is_supported(
        self, monkeypatch, arch, version_ok, has_flag, has_rubin, expected
    ) -> None:
        """Rubin additionally requires an explicit FE capability, not just a version."""
        fused_cls = grouped_mlp_module.GroupedMLP_CuTeGEMMGLUBf16
        monkeypatch.setattr(grouped_mlp_module, "get_device_compute_capability", lambda: arch)
        monkeypatch.setattr(
            grouped_mlp_module,
            "_cudnn_frontend_version_at_least",
            lambda v: (
                version_ok if v == grouped_mlp_module._BF16_MIN_CUDNN_FRONTEND_VERSION else True
            ),
        )

        def wrapper(*args, **kwargs):
            raise AssertionError("support detection must not launch a kernel")

        if has_flag:
            wrapper.supports_bf16_canonical_layouts = True
        if has_rubin:
            wrapper.supports_gate_then_up_archs = ((10, 7),)
            wrapper.supports_gate_then_up_precisions = ("bf16",)
            wrapper.supports_glu_layouts = ("gate_then_up",)
        for getter in (
            "grouped_gemm_kernel",
            "grouped_gemm_activation_kernel",
            "grouped_gemm_dactivation_kernel",
            "grouped_gemm_wgrad_kernel",
        ):
            monkeypatch.setattr(fused_cls, getter, classmethod(lambda cls: wrapper))
        fused_cls.is_supported.cache_clear()
        try:
            assert fused_cls.is_supported() is expected
        finally:
            # Computed under stubs; drop it so later tests re-detect.
            fused_cls.is_supported.cache_clear()

    def test_claims_unquantized_recipes_only(self, monkeypatch) -> None:
        """BF16 fuses only without a recipe, so it never replaces a quantized fusion."""
        from transformer_engine.common import recipe as te_recipe

        ops = _bf16_mlp_ops()
        fused, fused_cls = self._fuse(monkeypatch, ops, None)
        assert len(fused) == 1 and isinstance(fused[0], fused_cls)
        assert list(fused[0].basic_ops) == ops

        custom = te_recipe.CustomRecipe(qfactory=lambda role: None)
        custom.enable_cutedsl_fused_grouped_mlp = True
        for recipe in (
            te_recipe.MXFP8BlockScaling(fp8_format=te_recipe.Format.E4M3),
            te_recipe.NVFP4BlockScaling(),
            te_recipe.DelayedScaling(),
            te_recipe.Float8CurrentScaling(),
            te_recipe.Float8BlockScaling(),
            custom,
        ):
            declined, _ = self._fuse(monkeypatch, ops, recipe)
            assert declined is ops, f"BF16 matcher must decline {type(recipe).__name__}"
            assert grouped_mlp_module.fuse_bf16_ops(ops, recipe=recipe) is ops

    def test_declines_non_bf16_dtype(self, monkeypatch) -> None:
        """FP16/FP32 weights have no BF16 kernel."""
        for dtype in (torch.float16, torch.float32):
            ops = _bf16_mlp_ops(dtype=dtype)
            fused, fused_cls = self._fuse(monkeypatch, ops, None)
            self._assert_declined(fused, ops, fused_cls, f"BF16 matcher must decline {dtype}")

    @pytest.mark.parametrize(
        "activation_factory,should_fuse",
        (
            (lambda: te.ops.ScaledSwiGLU(glu_interleave_size=32), True),
            (lambda: te.ops.ScaledClampedQGeGLU(glu_interleave_size=32), True),
            # The kernel fixes clamp=+/-7.0 and alpha=1.702.
            (lambda: te.ops.ScaledClampedQGeGLU(glu_interleave_size=32, limit=5.0), False),
            (lambda: te.ops.ScaledClampedQGeGLU(glu_interleave_size=32, alpha=1.0), False),
            # No BF16 kernel.
            (lambda: te.ops.ScaledSiTUGLU(glu_interleave_size=32), False),
            (lambda: te.ops.ScaledSReLU(), False),
        ),
    )
    def test_activation_coverage(self, monkeypatch, activation_factory, should_fuse) -> None:
        """SwiGLU and default-constant GeGLU fuse; other activations decline."""
        ops = _bf16_mlp_ops(activation=activation_factory())
        fused, fused_cls = self._fuse(monkeypatch, ops, None)
        if should_fuse:
            assert len(fused) == 1 and isinstance(fused[0], fused_cls)
        else:
            self._assert_declined(fused, ops, fused_cls)

    def test_act_func_mapping(self) -> None:
        """Activations map to cuDNN act funcs; GeGLU's linear offset passes through."""
        act_funcs = grouped_mlp_module._bf16_glu_act_funcs
        assert act_funcs(te.ops.ScaledSwiGLU(glu_interleave_size=32)) == ("swiglu", "dswiglu", 0.0)
        assert act_funcs(te.ops.ScaledClampedQGeGLU(glu_interleave_size=32)) == (
            "geglu",
            "dgeglu",
            pytest.approx(1.0),
        )
        offset_geglu = te.ops.ScaledClampedQGeGLU(glu_interleave_size=32, glu_linear_offset=0.5)
        assert act_funcs(offset_geglu) == ("geglu", "dgeglu", pytest.approx(0.5))

    def test_declines_misaligned_dimensions(self, monkeypatch) -> None:
        """Dimensions the constructor would reject (not 64-aligned) decline instead."""
        for kwargs in ({"ffn_hidden": 96}, {"in_features": 96}):
            ops = _bf16_mlp_ops(**kwargs)
            fused, fused_cls = self._fuse(monkeypatch, ops, None)
            self._assert_declined(fused, ops, fused_cls, str(kwargs))

    def test_declines_wrong_glu_interleave_size(self, monkeypatch) -> None:
        """The GLU epilogue only supports 32-wide gate/up interleaving."""
        ops = _bf16_mlp_ops(activation=te.ops.ScaledSwiGLU(glu_interleave_size=64))
        fused, fused_cls = self._fuse(monkeypatch, ops, None)
        self._assert_declined(fused, ops, fused_cls)

    @pytest.mark.parametrize("split_alignment", (None, 128))
    def test_declines_split_alignment_below_256(self, monkeypatch, split_alignment) -> None:
        """Both GroupedLinear ops must declare 256-aligned splits."""
        ops = _bf16_mlp_ops()
        ops[0].split_alignment = split_alignment
        with pytest.warns(UserWarning, match="split_alignment.*divisible by 256"):
            fused, fused_cls = self._fuse(monkeypatch, ops, None)
        self._assert_declined(fused, ops, fused_cls)

    def test_forward_rejects_unaligned_token_count(self, monkeypatch) -> None:
        """A token count that is not 256-aligned raises."""
        fused_cls = grouped_mlp_module.GroupedMLP_CuTeGEMMGLUBf16
        monkeypatch.setattr(fused_cls, "is_supported", classmethod(lambda cls: True))
        op = fused_cls.__new__(fused_cls)
        with pytest.raises(ValueError, match="256"):
            op._check_token_alignment(300)
        op._check_token_alignment(512)  # must not raise

    @pytest.mark.parametrize("accumulate", (False, True))
    def test_wgrad_passes_only_bf16_backend_kwargs(self, accumulate: bool) -> None:
        """The wgrad sends BF16-backend kwargs only and forwards the accumulate flag.

        cuDNN raises on ``descriptor_workspace`` for the BF16 backend, and scale factors
        would select the block-scaled backend. A fake kernel records the call.
        """
        captured = {}

        def fake_wgrad_kernel(**kwargs):
            captured.update(kwargs)

        num_groups, out_features, in_features, tokens = 2, 64, 32, 512
        x = torch.randn(tokens, in_features, dtype=torch.bfloat16, device="cuda")
        dy = torch.randn(tokens, out_features, dtype=torch.bfloat16, device="cuda")
        wgrad = types.SimpleNamespace(
            rowwise_data=torch.empty(
                num_groups * out_features * in_features, dtype=torch.bfloat16, device="cuda"
            )
        )
        offsets = torch.tensor([256, 512], dtype=torch.int32, device="cuda")
        grouped_mlp_module._bf16_cudnn_wgrad(
            x,
            dy,
            wgrad,
            weight_shape=(out_features, in_features),
            offsets=offsets,
            accumulate=accumulate,
            wgrad_kernel_fn=fake_wgrad_kernel,
            single_grouped_weight=True,
            num_groups=num_groups,
            current_stream=0,
        )

        assert "descriptor_workspace" not in captured
        assert captured["sfa_tensor"] is None and captured["sfb_tensor"] is None
        assert captured["accumulate_on_output"] is accumulate
        assert captured["output_mode"] == "dense"
        assert tuple(captured["a_tensor"].shape) == (out_features, tokens)
        assert tuple(captured["b_tensor"].shape) == (tokens, in_features)
        assert tuple(captured["wgrad_tensor"].shape) == (num_groups, out_features, in_features)

    @pytest.mark.parametrize("single_grouped_weight", (False, True))
    @pytest.mark.parametrize("accumulate", (False, True))
    def test_wgrad_zero_tokens(self, single_grouped_weight: bool, accumulate: bool) -> None:
        """With no tokens the wgrad is zero: fresh outputs become zero, accumulated ones stay."""

        def wgrad_kernel_must_not_run(**kwargs):
            raise AssertionError("no wgrad kernel launch for zero tokens")

        num_groups, out_features, in_features = 2, 64, 32
        buffer = torch.full(
            (num_groups, out_features, in_features), 3.0, dtype=torch.bfloat16, device="cuda"
        )
        if single_grouped_weight:
            wgrad = types.SimpleNamespace(rowwise_data=buffer.view(-1))
        else:
            wgrad = [buffer[idx] for idx in range(num_groups)]
        x = torch.empty(0, in_features, dtype=torch.bfloat16, device="cuda")
        dy = torch.empty(0, out_features, dtype=torch.bfloat16, device="cuda")
        grouped_mlp_module._bf16_cudnn_wgrad(
            x,
            dy,
            wgrad,
            weight_shape=(out_features, in_features),
            offsets=torch.zeros(num_groups, dtype=torch.int32, device="cuda"),
            accumulate=accumulate,
            wgrad_kernel_fn=wgrad_kernel_must_not_run,
            single_grouped_weight=single_grouped_weight,
            num_groups=num_groups,
        )
        expected = torch.full_like(buffer, 3.0) if accumulate else torch.zeros_like(buffer)
        torch.testing.assert_close(buffer, expected, rtol=0, atol=0)

    @pytest.mark.parametrize("single_grouped_weight", (False, True))
    def test_dgrad_weight_is_n_major_without_copy(self, single_grouped_weight: bool) -> None:
        """Dgrads read the stored weights N-major: packed as-is, per-expert via pointers."""
        num_groups, in_features, out_features = 3, 64, 128
        fc = te.ops.GroupedLinear(
            num_groups,
            in_features,
            out_features,
            bias=False,
            device="cuda",
            dtype=torch.bfloat16,
            single_grouped_weight=single_grouped_weight,
        )
        kwargs = grouped_mlp_module._bf16_dgrad_weight_kwargs(fc, num_groups, torch.device("cuda"))
        assert kwargs["b_major"] == "n"
        if single_grouped_weight:
            assert set(kwargs) == {"b_tensor", "b_major"}
            b = kwargs["b_tensor"]
            assert tuple(b.shape) == (num_groups, out_features, in_features)
            assert b.is_contiguous()
            assert b.data_ptr() == fc.weight.rowwise_data.data_ptr()
        else:
            assert "b_tensor" not in kwargs
            assert kwargs["n"] == in_features
            ptrs = kwargs["b_ptrs"].tolist()
            assert ptrs == [getattr(fc, f"weight{idx}").data_ptr() for idx in range(num_groups)]

    def test_distributed_weight_matching(self, monkeypatch) -> None:
        """Distributed weights fuse unless only one of FC1/FC2 is distributed.

        Packed distributed weights and delayed wgrad still fuse: the fused op and the
        shared wgrad code raise for them, and delayed wgrad can be toggled at runtime.
        """

        def mark_distributed(*weights):
            ids = {id(w) for w in weights}
            monkeypatch.setattr(grouped_mlp_module, "is_distributed_weight", lambda w: id(w) in ids)

        ops = _bf16_mlp_ops(num_groups=2)
        mark_distributed(ops[0].weight0, ops[2].weight0)
        fused, fused_cls = self._fuse(monkeypatch, ops, None)
        assert len(fused) == 1 and isinstance(fused[0], fused_cls)

        mark_distributed(ops[0].weight0)
        fused, fused_cls = self._fuse(monkeypatch, ops, None)
        self._assert_declined(fused, ops, fused_cls, "FC1/FC2 distributed mismatch")

        ops = _bf16_mlp_ops(num_groups=2, delay_wgrad_compute=True)
        mark_distributed(ops[0].weight0, ops[2].weight0)
        fused, fused_cls = self._fuse(monkeypatch, ops, None)
        assert len(fused) == 1 and isinstance(fused[0], fused_cls)

        ops = _bf16_mlp_ops(num_groups=2, single_grouped_weight=True)
        mark_distributed(ops[0].weight, ops[2].weight)
        fused, fused_cls = self._fuse(monkeypatch, ops, None)
        assert len(fused) == 1 and isinstance(fused[0], fused_cls)

    def test_distributed_single_grouped_weight_dispatch(self) -> None:
        """BF16 fused grouped MLP with distributed single_grouped_weight=True."""
        self._skip_unless_bf16_fusion()
        fused_cls = grouped_mlp_module.GroupedMLP_CuTeGEMMGLUBf16
        torch.manual_seed(0)
        num_groups = 2
        ref_ops = _bf16_mlp_ops(num_groups=num_groups, single_grouped_weight=True)
        ops = _bf16_mlp_ops(
            num_groups=num_groups, single_grouped_weight=True, accumulate_into_main_grad=True
        )
        with torch.no_grad():
            for fc, ref_fc in ((ops[0], ref_ops[0]), (ops[2], ref_ops[2])):
                fc.weight.rowwise_data.copy_(ref_fc.weight.rowwise_data)
        leaders = [
            _make_fake_single_grouped_dist_weight(
                ops[0], num_groups, fwd_scale=1.0, bwd_scale=1.0, gather_quantized=False
            ),
            _make_fake_single_grouped_dist_weight(
                ops[2], num_groups, fwd_scale=1.0, bwd_scale=1.0, gather_quantized=False
            ),
        ]
        split_sizes, x_ref, probs_ref = _bf16_mlp_inputs(ops, num_groups)
        dy = torch.randn(x_ref.shape[0], ops[2].out_features, dtype=torch.bfloat16, device="cuda")

        outs = []
        for m in (te.ops.Sequential(*ops), te.ops.Sequential(*ref_ops)):
            x = x_ref.clone().requires_grad_(True)
            probs = probs_ref.clone().requires_grad_(True)
            y = m(x, split_sizes, probs, split_sizes)
            y.backward(dy)
            assert isinstance(m._module_groups[0]._forward_ops[0][0], fused_cls)
            outs.append((y, x.grad, probs.grad))

        for leader in leaders:
            assert leader.calls == {"fwd": 1, "bwd": 1, "finalize": 1}
            assert leader.grad_buffer_calls == 1
            assert leader.grad_added_to_main_grad is True
            assert leader.grad is None
        (y, dx, dprobs), (y_ref, dx_ref, dprobs_ref) = outs
        torch.testing.assert_close(y, y_ref, rtol=0, atol=0)
        torch.testing.assert_close(dx, dx_ref, rtol=0, atol=0)
        torch.testing.assert_close(dprobs, dprobs_ref, **dtype_tols(torch.bfloat16))
        for leader, ref_fc in zip(leaders, (ref_ops[0], ref_ops[2])):
            ref_g = ref_fc.weight.grad.view(num_groups, ref_fc.out_features, ref_fc.in_features)
            torch.testing.assert_close(
                leader.main_grad.to(torch.bfloat16),
                ref_g[: leader._owned],
                **dtype_tols(torch.bfloat16),
            )

    def test_distributed_weight_dispatch(self) -> None:
        """Every GEMM uses gathered weights and wgrads are finalized into main_grad.

        Matches the fused op on full weights: y and dx bit-exact, dprob within atomics
        noise, and each shard's ``main_grad`` equal to its rows of the full wgrad.
        """
        self._skip_unless_bf16_fusion()
        fused_cls = grouped_mlp_module.GroupedMLP_CuTeGEMMGLUBf16
        torch.manual_seed(0)
        num_groups = 2
        ref_ops = _bf16_mlp_ops(num_groups=num_groups)
        ops = _bf16_mlp_ops(num_groups=num_groups)
        for fc, ref_fc in ((ops[0], ref_ops[0]), (ops[2], ref_ops[2])):
            fc.load_state_dict(ref_fc.state_dict())
        leaders = [_shard_grouped_linear(ops[0]), _shard_grouped_linear(ops[2])]
        split_sizes, x_ref, probs_ref = _bf16_mlp_inputs(ops, num_groups)
        dy = torch.randn(x_ref.shape[0], ops[2].out_features, dtype=torch.bfloat16, device="cuda")

        outs = []
        for m in (te.ops.Sequential(*ops), te.ops.Sequential(*ref_ops)):
            x = x_ref.clone().requires_grad_(True)
            probs = probs_ref.clone().requires_grad_(True)
            y = m(x, split_sizes, probs, split_sizes)
            y.backward(dy)
            assert isinstance(m._module_groups[0]._forward_ops[0][0], fused_cls)
            outs.append((y, x.grad, probs.grad))

        for leader in leaders:
            assert leader.calls == {"fwd": 1, "bwd": 1, "finalize": 1}
        (y, dx, dprobs), (y_ref, dx_ref, dprobs_ref) = outs
        torch.testing.assert_close(y, y_ref, rtol=0, atol=0)
        torch.testing.assert_close(dx, dx_ref, rtol=0, atol=0)
        torch.testing.assert_close(dprobs, dprobs_ref, **dtype_tols(torch.bfloat16))
        for fc, ref_fc in ((ops[0], ref_ops[0]), (ops[2], ref_ops[2])):
            for idx in range(num_groups):
                shard = getattr(fc, f"weight{idx}")
                ref_grad = getattr(ref_fc, f"weight{idx}").grad
                assert shard.grad_added_to_main_grad is True
                # Distributed wgrads are computed in main_grad's dtype (FP32) before the
                # reduce-scatter, so they match the BF16 reference once rounded to BF16.
                torch.testing.assert_close(
                    shard.main_grad.bfloat16(), ref_grad[: shard.shape[0]], rtol=0, atol=0
                )

    @pytest.mark.parametrize("quantization", ("mxfp8", "nvfp4"))
    def test_quantized_weights(self, quantization: str) -> None:
        """Quantized per-expert weights run outside their recipe, as in a BF16 evaluation.

        They have no BF16 storage, so the fused op dequantizes them for its GEMMs. The
        output and dgrad match the fused op on BF16 weights holding the dequantized values,
        and a CUDA graph replay reads weights updated in place after the capture.
        """
        self._skip_unless_bf16_fusion()
        maybe_skip_quantization(quantization, device="cuda")
        fused_cls = grouped_mlp_module.GroupedMLP_CuTeGEMMGLUBf16
        torch.manual_seed(0)
        num_groups = 3
        with te.quantized_model_init(enabled=True, recipe=make_recipe(quantization)):
            ops = _bf16_mlp_ops(num_groups=num_groups, in_features=128, ffn_hidden=128)
        ref_ops = _bf16_mlp_ops(num_groups=num_groups, in_features=128, ffn_hidden=128)

        def sync_reference_weights() -> None:
            with torch.no_grad():
                for fc, ref_fc in ((ops[0], ref_ops[0]), (ops[2], ref_ops[2])):
                    for idx in range(num_groups):
                        weight = getattr(fc, f"weight{idx}")
                        assert is_quantized_tensor(weight)
                        getattr(ref_fc, f"weight{idx}").copy_(
                            weight.dequantize(dtype=torch.bfloat16)
                        )

        sync_reference_weights()
        # Evaluation freezes the weights; the inputs still take gradients through dgrad.
        for op in (*ops, *ref_ops):
            for param in op.parameters():
                param.requires_grad_(False)
        model, ref_model = te.ops.Sequential(*ops), te.ops.Sequential(*ref_ops)
        split_sizes, x0, probs0 = _bf16_mlp_inputs(ops, num_groups)
        dy = torch.randn(x0.shape[0], ops[2].out_features, dtype=torch.bfloat16, device="cuda")

        outs = []
        for m in (model, ref_model):
            x = x0.clone().requires_grad_(True)
            probs = probs0.clone().requires_grad_(True)
            y = m(x, split_sizes, probs, split_sizes)
            y.backward(dy)
            assert isinstance(m._module_groups[0]._forward_ops[0][0], fused_cls)
            outs.append((y, x.grad, probs.grad))
        (y, dx, dprobs), (y_ref, dx_ref, dprobs_ref) = outs
        torch.testing.assert_close(y, y_ref, rtol=0, atol=0)
        torch.testing.assert_close(dx, dx_ref, rtol=0, atol=0)
        # dprob is reduced with atomics.
        torch.testing.assert_close(dprobs, dprobs_ref, **dtype_tols(torch.bfloat16))

        # Evaluation forward in a CUDA graph: the dequantized copies live in the graph's
        # pool, and a replay must read the quantized weights' current values.
        static_x = x0.clone()
        side_stream = torch.cuda.Stream()
        side_stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side_stream), torch.no_grad():
            for _ in range(2):
                model(static_x, split_sizes, probs0, split_sizes)
        torch.cuda.current_stream().wait_stream(side_stream)
        graph = torch.cuda.CUDAGraph()
        with torch.no_grad(), torch.cuda.graph(graph):
            static_y = model(static_x, split_sizes, probs0, split_sizes)
        with torch.no_grad():
            for fc in (ops[0], ops[2]):
                for idx in range(num_groups):
                    weight = getattr(fc, f"weight{idx}")
                    weight.quantize_(torch.randn_like(weight.dequantize(dtype=torch.bfloat16)))
            static_x.copy_(torch.randn_like(static_x))
        sync_reference_weights()
        graph.replay()
        with torch.no_grad():
            y_ref = ref_model(static_x, split_sizes, probs0, split_sizes)
        assert not torch.equal(y_ref, y)
        torch.testing.assert_close(static_y, y_ref, rtol=0, atol=0)

    @pytest.mark.parametrize(
        "fc1_scale_bias,fc2_scale_bias,should_fuse",
        ((False, True, True), (True, False, False), (True, True, False)),
    )
    def test_scale_bias_matching(
        self, monkeypatch, fc1_scale_bias, fc2_scale_bias, should_fuse
    ) -> None:
        """FC2 scale_bias fuses; FC1 scale_bias (bias scaled before GLU) declines."""
        ops = _bf16_mlp_ops(
            num_groups=2, bias=True, fc1_scale_bias=fc1_scale_bias, fc2_scale_bias=fc2_scale_bias
        )
        fused, fused_cls = self._fuse(monkeypatch, ops, None)
        if should_fuse:
            assert len(fused) == 1 and isinstance(fused[0], fused_cls)
        else:
            self._assert_declined(fused, ops, fused_cls)

    def test_scale_bias_separate_scales(self) -> None:
        """FC2 scale_bias with scales distinct from the activation's probs.

        Compared against the unfused ops. The large FC2 bias makes ``bias * scale``
        dominate, so a mis-wired scale (ones, or the activation probs) fails.
        """
        self._skip_unless_bf16_fusion()
        torch.manual_seed(0)
        num_groups = 2
        ops = _bf16_mlp_ops(num_groups=num_groups, bias=True, fc2_scale_bias=True)
        ref_ops = _bf16_mlp_ops(num_groups=num_groups, bias=True, fc2_scale_bias=True)
        with torch.no_grad():
            for idx in range(num_groups):
                getattr(ops[0], f"bias{idx}").normal_()
                getattr(ops[2], f"bias{idx}").normal_(std=4.0)
        for fc, ref_fc in ((ops[0], ref_ops[0]), (ops[2], ref_ops[2])):
            ref_fc.load_state_dict(fc.state_dict())
        split_sizes, x0, probs0 = _bf16_mlp_inputs(ops, num_groups)
        fc2_scales0 = torch.rand(x0.shape[0], dtype=torch.bfloat16, device="cuda")
        dy = torch.randn(x0.shape[0], ops[2].out_features, dtype=torch.bfloat16, device="cuda")

        def run(model):
            x = x0.clone().requires_grad_(True)
            probs = probs0.clone().requires_grad_(True)
            fc2_scales = fc2_scales0.clone().requires_grad_(True)
            y = model(x, split_sizes, probs, split_sizes, fc2_scales)
            y.backward(dy)
            return model, (y, x.grad, probs.grad, fc2_scales.grad)

        model, out = run(te.ops.Sequential(*ops))
        fused_cls = grouped_mlp_module.GroupedMLP_CuTeGEMMGLUBf16
        assert isinstance(model._module_groups[0]._forward_ops[0][0], fused_cls)
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(
                OperationFuser,
                "forward_backward_fusion_functions",
                [
                    f
                    for f in OperationFuser.forward_backward_fusion_functions
                    if f is not grouped_mlp_module.fuse_bf16_ops
                ],
            )
            ref_model, ref_out = run(te.ops.Sequential(*ref_ops))
        assert not isinstance(ref_model._module_groups[0]._forward_ops[0][0], fused_cls)

        tols = {"rtol": 0.125, "atol": 0.25}  # BF16 GEMMs, as in test_grouped_mlp
        for name, value, ref in zip(("y", "dx", "dprobs", "dscales"), out, ref_out):
            assert value is not None, f"{name} is missing"
            assert_close(value, ref, **tols, msg=lambda m, n=name: f"{n}: {m}")
        # FC2's dbias uses the same reduction kernel in both paths.
        for fc, ref_fc, bias_tols in (
            (ops[0], ref_ops[0], tols),
            (ops[2], ref_ops[2], dtype_tols(torch.bfloat16)),
        ):
            for idx in range(num_groups):
                assert_close(
                    getattr(fc, f"bias{idx}").grad,
                    getattr(ref_fc, f"bias{idx}").grad,
                    **bias_tols,
                )

    def test_scale_bias_refuses_determinism(self, monkeypatch) -> None:
        """FC2 scale_bias reduces dscales with atomics, even with a unit activation scale."""
        self._skip_unless_bf16_fusion()
        ops = _bf16_mlp_ops(num_groups=1, bias=True, fc2_scale_bias=True)
        ops[1]._grouped_mlp_unit_activation_scale = True
        model = te.ops.Sequential(*ops)
        split_sizes, x, _ = _bf16_mlp_inputs(ops, num_groups=1)
        probs = torch.ones(x.shape[0], dtype=torch.bfloat16, device="cuda")
        fc2_scales = torch.rand(x.shape[0], dtype=torch.bfloat16, device="cuda", requires_grad=True)
        y = model(x.requires_grad_(True), split_sizes, probs, split_sizes, fc2_scales)
        fused_cls = grouped_mlp_module.GroupedMLP_CuTeGEMMGLUBf16
        assert isinstance(model._module_groups[0]._forward_ops[0][0], fused_cls)
        monkeypatch.setenv("NVTE_ALLOW_NONDETERMINISTIC_ALGO", "0")
        with pytest.raises(RuntimeError, match="dscales"):
            y.backward(torch.ones_like(y))

    def test_delayed_wgrad_runs_on_the_backward_dw_stream(self, monkeypatch) -> None:
        """A delayed wgrad launches on the stream current at ``backward_dw()``."""
        self._skip_unless_bf16_fusion()
        fused_cls = grouped_mlp_module.GroupedMLP_CuTeGEMMGLUBf16
        wgrad_kernel = fused_cls.grouped_gemm_wgrad_kernel()
        launch_streams = []

        def recording_wgrad_kernel(**kwargs):
            launch_streams.append(kwargs["current_stream"])
            return wgrad_kernel(**kwargs)

        monkeypatch.setattr(
            fused_cls, "grouped_gemm_wgrad_kernel", classmethod(lambda cls: recording_wgrad_kernel)
        )
        ops = _bf16_mlp_ops(num_groups=2, delay_wgrad_compute=True)
        model = te.ops.Sequential(*ops)
        split_sizes, x, probs = _bf16_mlp_inputs(ops, num_groups=2)
        y = model(x.requires_grad_(True), split_sizes, probs, split_sizes)
        assert isinstance(model._module_groups[0]._forward_ops[0][0], fused_cls)
        y.backward(torch.ones_like(y))
        assert not launch_streams, "wgrad must be deferred until backward_dw()"

        side_stream = torch.cuda.Stream()
        side_stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side_stream):
            ops[0].backward_dw()
            ops[2].backward_dw()
        torch.cuda.current_stream().wait_stream(side_stream)
        assert launch_streams == [side_stream.cuda_stream] * 2

    @pytest.mark.parametrize(
        "autocast_dtype,should_fuse",
        ((None, True), (torch.bfloat16, True), (torch.float16, False)),
        ids=("no_autocast", "bf16_autocast", "fp16_autocast"),
    )
    def test_autocast_dtype_matching(self, monkeypatch, autocast_dtype, should_fuse) -> None:
        """BF16 weights fuse unless autocast computes in another dtype (fresh matcher)."""
        ops = _bf16_mlp_ops(num_groups=2)
        if autocast_dtype is None:
            fused, fused_cls = self._fuse(monkeypatch, ops, None)
        else:
            with torch.autocast("cuda", dtype=autocast_dtype):
                fused, fused_cls = self._fuse(monkeypatch, ops, None)
        if should_fuse:
            assert len(fused) == 1 and isinstance(fused[0], fused_cls)
        else:
            self._assert_declined(fused, ops, fused_cls)

    def test_fp16_autocast_falls_back_on_first_selection(self) -> None:
        """A module first run under FP16 autocast runs the unfused ops."""
        self._skip_unless_bf16_fusion()
        ops = _bf16_mlp_ops(num_groups=2)
        model = te.ops.Sequential(*ops)
        split_sizes, x, probs = _bf16_mlp_inputs(ops, num_groups=2)
        with torch.autocast("cuda", dtype=torch.float16):
            y = model(x, split_sizes, probs, split_sizes)
        fused_cls = grouped_mlp_module.GroupedMLP_CuTeGEMMGLUBf16
        assert not any(isinstance(op, fused_cls) for op, _ in model._module_groups[0]._forward_ops)
        assert torch.isfinite(y).all()

    def test_cached_fusion_raises_on_later_fp16_autocast(self) -> None:
        """Fusion cached under BF16 autocast stays, so a later FP16 step hits the clear error."""
        self._skip_unless_bf16_fusion()
        ops = _bf16_mlp_ops(num_groups=2)
        model = te.ops.Sequential(*ops)
        split_sizes, x, probs = _bf16_mlp_inputs(ops, num_groups=2)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            model(x, split_sizes, probs, split_sizes)
        fused_cls = grouped_mlp_module.GroupedMLP_CuTeGEMMGLUBf16
        assert isinstance(model._module_groups[0]._forward_ops[0][0], fused_cls)
        with torch.autocast("cuda", dtype=torch.float16):
            with pytest.raises(RuntimeError, match="autocast dtype changes"):
                model(x, split_sizes, probs, split_sizes)

    def test_strided_fp32_scales(self) -> None:
        """Strided FP32 activation probs and FC2 scales match contiguous ones, fwd and bwd.

        cuDNN needs contiguous canonical probs, and ``.to(float32)`` does not copy FP32
        inputs, so a column of a ``[tokens, top_k]`` tensor must be made contiguous.
        """
        self._skip_unless_bf16_fusion()
        torch.manual_seed(0)
        num_groups = 2
        ops = _bf16_mlp_ops(num_groups=num_groups, bias=True, fc2_scale_bias=True)
        ref_ops = _bf16_mlp_ops(num_groups=num_groups, bias=True, fc2_scale_bias=True)
        with torch.no_grad():
            for idx in range(num_groups):
                getattr(ops[0], f"bias{idx}").normal_()
                getattr(ops[2], f"bias{idx}").normal_()
        for fc, ref_fc in ((ops[0], ref_ops[0]), (ops[2], ref_ops[2])):
            ref_fc.load_state_dict(fc.state_dict())
        split_sizes, x0, _ = _bf16_mlp_inputs(ops, num_groups)
        total_tokens = x0.shape[0]
        probs_2d = torch.rand(total_tokens, 2, dtype=torch.float32, device="cuda")
        scales_2d = torch.rand(total_tokens, 2, dtype=torch.float32, device="cuda")
        dy = torch.randn(total_tokens, ops[2].out_features, dtype=torch.bfloat16, device="cuda")

        def run(model, strided):
            x = x0.clone().requires_grad_(True)
            probs_base = probs_2d.clone().requires_grad_(True)
            scales_base = scales_2d.clone().requires_grad_(True)
            if strided:
                probs, scales = probs_base[:, 0], scales_base[:, 1]
                assert not probs.is_contiguous() and not scales.is_contiguous()
            else:
                probs = probs_base[:, 0].detach().clone().requires_grad_(True)
                scales = scales_base[:, 1].detach().clone().requires_grad_(True)
            y = model(x, split_sizes, probs, split_sizes, scales)
            y.backward(dy)
            dprobs = probs_base.grad[:, 0] if strided else probs.grad
            dscales = scales_base.grad[:, 1] if strided else scales.grad
            return model, (y, x.grad, dprobs, dscales)

        fused_cls = grouped_mlp_module.GroupedMLP_CuTeGEMMGLUBf16
        model, out = run(te.ops.Sequential(*ops), strided=True)
        ref_model, ref_out = run(te.ops.Sequential(*ref_ops), strided=False)
        for m in (model, ref_model):
            assert isinstance(m._module_groups[0]._forward_ops[0][0], fused_cls)

        y, dx, dprobs, dscales = out
        y_ref, dx_ref, dprobs_ref, dscales_ref = ref_out
        torch.testing.assert_close(y, y_ref, rtol=0, atol=0)
        torch.testing.assert_close(dx, dx_ref, rtol=0, atol=0)
        # dprob and dscales are reduced with atomics.
        torch.testing.assert_close(dprobs, dprobs_ref, **dtype_tols(torch.bfloat16))
        torch.testing.assert_close(dscales, dscales_ref, **dtype_tols(torch.bfloat16))
        for fc, ref_fc in ((ops[0], ref_ops[0]), (ops[2], ref_ops[2])):
            for idx in range(num_groups):
                for name in (f"weight{idx}", f"bias{idx}"):
                    torch.testing.assert_close(
                        getattr(fc, name).grad,
                        getattr(ref_fc, name).grad,
                        **dtype_tols(torch.bfloat16),
                        msg=lambda m, n=name: f"{n}: {m}",
                    )

    def test_zero_token_batch(self, monkeypatch) -> None:
        """An empty batch skips the cuDNN kernels: empty outputs and zero param grads.

        An expert-parallel rank can receive no tokens; the unfused ops accept that.
        """
        self._skip_unless_bf16_fusion()
        fused_cls = grouped_mlp_module.GroupedMLP_CuTeGEMMGLUBf16
        num_groups = 2
        ops = _bf16_mlp_ops(num_groups=num_groups, bias=True, fc2_scale_bias=True)
        model = te.ops.Sequential(*ops)
        split_sizes, x, probs = _bf16_mlp_inputs(ops, num_groups)
        model(x, split_sizes, probs, split_sizes, probs)  # non-empty step selects the fusion
        assert isinstance(model._module_groups[0]._forward_ops[0][0], fused_cls)

        def kernel_must_not_run(**kwargs):
            raise AssertionError("no cuDNN launch for an empty batch")

        for getter in (
            "grouped_gemm_kernel",
            "grouped_gemm_activation_kernel",
            "grouped_gemm_dactivation_kernel",
        ):
            monkeypatch.setattr(fused_cls, getter, classmethod(lambda cls: kernel_must_not_run))
        split_sizes, x, probs = _bf16_mlp_inputs(ops, num_groups, tokens_per_group=0)
        x.requires_grad_(True)
        probs.requires_grad_(True)
        fc2_scales = probs.detach().clone().requires_grad_(True)
        for param in model.parameters():
            param.grad = None
        y = model(x, split_sizes, probs, split_sizes, fc2_scales)
        assert tuple(y.shape) == (0, ops[2].out_features)
        y.backward(torch.empty_like(y))
        for tensor in (x, probs, fc2_scales):
            assert tuple(tensor.grad.shape) == tuple(tensor.shape)
        for fc in (ops[0], ops[2]):
            for idx in range(num_groups):
                for name in (f"weight{idx}", f"bias{idx}"):
                    grad = getattr(fc, name).grad
                    torch.testing.assert_close(grad, torch.zeros_like(grad), rtol=0, atol=0)

    def test_zero_token_batch_allows_determinism(self, monkeypatch) -> None:
        """An empty batch launches no atomic reduction, so a determinism request runs."""
        self._skip_unless_bf16_fusion()
        fused_cls = grouped_mlp_module.GroupedMLP_CuTeGEMMGLUBf16
        ops = _bf16_mlp_ops(num_groups=2, bias=True, fc2_scale_bias=True)
        model = te.ops.Sequential(*ops)
        split_sizes, x, probs = _bf16_mlp_inputs(ops, num_groups=2)
        model(x, split_sizes, probs, split_sizes, probs)  # non-empty step selects the fusion
        assert isinstance(model._module_groups[0]._forward_ops[0][0], fused_cls)

        monkeypatch.setenv("NVTE_ALLOW_NONDETERMINISTIC_ALGO", "0")
        split_sizes, x, probs = _bf16_mlp_inputs(ops, num_groups=2, tokens_per_group=0)
        probs.requires_grad_(True)
        fc2_scales = probs.detach().clone().requires_grad_(True)
        y = model(x.requires_grad_(True), split_sizes, probs, split_sizes, fc2_scales)
        y.backward(torch.empty_like(y))
        assert tuple(probs.grad.shape) == (0,) and tuple(fc2_scales.grad.shape) == (0,)

    def test_zero_token_batch_on_first_invocation(self) -> None:
        """A module whose first call is an empty batch still fuses and runs."""
        self._skip_unless_bf16_fusion()
        fused_cls = grouped_mlp_module.GroupedMLP_CuTeGEMMGLUBf16
        ops = _bf16_mlp_ops(num_groups=2)
        model = te.ops.Sequential(*ops)
        split_sizes, x, probs = _bf16_mlp_inputs(ops, num_groups=2, tokens_per_group=0)
        y = model(x.requires_grad_(True), split_sizes, probs.requires_grad_(True), split_sizes)
        assert isinstance(model._module_groups[0]._forward_ops[0][0], fused_cls)
        assert tuple(y.shape) == (0, ops[2].out_features)
        y.backward(torch.empty_like(y))
        assert tuple(x.grad.shape) == tuple(x.shape)

        split_sizes, x, probs = _bf16_mlp_inputs(ops, num_groups=2)  # then a normal step
        y = model(x, split_sizes, probs, split_sizes)
        assert tuple(y.shape) == (x.shape[0], ops[2].out_features)
        assert torch.isfinite(y).all()

    def test_zero_token_batch_distributed(self) -> None:
        """An empty rank calls the distributed-weight hooks exactly as a non-empty one does.

        Every rank must join the same gathers and reduce-scatters, or the collectives
        hang. The empty batch contributes a zero wgrad, so main_grad is unchanged.
        """
        self._skip_unless_bf16_fusion()
        num_groups = 2
        ops = _bf16_mlp_ops(num_groups=num_groups)
        leaders = [_shard_grouped_linear(ops[0]), _shard_grouped_linear(ops[2])]
        model = te.ops.Sequential(*ops)
        split_sizes, x, probs = _bf16_mlp_inputs(ops, num_groups, tokens_per_group=0)
        y = model(x.requires_grad_(True), split_sizes, probs.requires_grad_(True), split_sizes)
        fused_cls = grouped_mlp_module.GroupedMLP_CuTeGEMMGLUBf16
        assert isinstance(model._module_groups[0]._forward_ops[0][0], fused_cls)
        y.backward(torch.empty_like(y))
        for leader in leaders:
            assert leader.calls == {"fwd": 1, "bwd": 1, "finalize": 1}
        for fc in (ops[0], ops[2]):
            for idx in range(num_groups):
                shard = getattr(fc, f"weight{idx}")
                assert shard.grad_added_to_main_grad is True
                torch.testing.assert_close(
                    shard.main_grad, torch.zeros_like(shard.main_grad), rtol=0, atol=0
                )

    @pytest.mark.parametrize("frozen", ("fc1", "fc2"))
    def test_frozen_layer_gets_no_weight_grad(self, frozen: str) -> None:
        """Only trainable layers compute wgrads, even with main_grad fusion.

        The frozen layer has no ``main_grad`` buffer, which a wgrad for it would need.
        The trainable layer's wgrads must match a run with both layers trainable.
        """
        self._skip_unless_bf16_fusion()
        torch.manual_seed(0)
        num_groups = 2
        ops = _bf16_mlp_ops(num_groups=num_groups, accumulate_into_main_grad=True)
        ref_ops = _bf16_mlp_ops(num_groups=num_groups, accumulate_into_main_grad=True)
        for fc, ref_fc in ((ops[0], ref_ops[0]), (ops[2], ref_ops[2])):
            ref_fc.load_state_dict(fc.state_dict())
        frozen_fc = ops[0] if frozen == "fc1" else ops[2]
        for fc_ops in (ops, ref_ops):
            for fc in (fc_ops[0], fc_ops[2]):
                for idx in range(num_groups):
                    weight = getattr(fc, f"weight{idx}")
                    if fc is frozen_fc:
                        weight.requires_grad_(False)
                        continue
                    weight.main_grad = torch.zeros_like(weight, dtype=torch.float32)
                    weight.overwrite_main_grad = False
                    weight.grad_added_to_main_grad = False

        split_sizes, x0, probs = _bf16_mlp_inputs(ops, num_groups)
        dy = torch.randn(x0.shape[0], ops[2].out_features, dtype=torch.bfloat16, device="cuda")
        for fc_ops in (ops, ref_ops):
            y = te.ops.Sequential(*fc_ops)(
                x0.clone().requires_grad_(True), split_sizes, probs, split_sizes
            )
            y.backward(dy)

        trainable = ops[2] if frozen == "fc1" else ops[0]
        ref_trainable = ref_ops[2] if frozen == "fc1" else ref_ops[0]
        for idx in range(num_groups):
            frozen_weight = getattr(frozen_fc, f"weight{idx}")
            assert frozen_weight.grad is None and not hasattr(frozen_weight, "main_grad")
            torch.testing.assert_close(
                getattr(trainable, f"weight{idx}").main_grad,
                getattr(ref_trainable, f"weight{idx}").main_grad,
                rtol=0,
                atol=0,
            )
