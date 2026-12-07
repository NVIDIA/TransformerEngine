# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.
"""Architecture checks for direct JAX quantization entry points."""

import importlib

import jax.numpy as jnp
import pytest

from transformer_engine.jax.quantize import QuantizerFactory, QuantizeLayout, ScalingMode
from transformer_engine.jax.quantize import helper

quantization = importlib.import_module("transformer_engine.jax.cpp_extensions.quantization")


@pytest.mark.parametrize("capability", [80, 89, 90, 99, 100, 103, 107])
def test_mxfp8_requires_sm100(monkeypatch, capability):
    monkeypatch.setattr(helper, "get_cublasLt_version", lambda: 130400)
    monkeypatch.setattr(helper, "get_cuda_version", lambda: 13040)
    supported, reason = helper._check_block_scaling_fp8_support(capability)
    assert supported == (capability >= 100)
    if not supported:
        assert "compute capability 10.0" in reason


@pytest.mark.parametrize("custom_calls", [False, True])
@pytest.mark.parametrize("operation", ["quantize", "quantize_dbias", "grouped_quantize"])
def test_direct_mxfp8_rejects_unsupported_device(monkeypatch, operation, custom_calls):
    monkeypatch.setattr(helper, "_is_scaling_mode_supported", None)
    monkeypatch.setattr(helper, "get_device_compute_capability", lambda _: 90)
    for primitive in [
        quantization.QuantizePrimitive,
        quantization.DBiasQuantizePrimitive,
        quantization.GroupedQuantizePrimitive,
    ]:
        monkeypatch.setattr(primitive, "enabled", staticmethod(lambda: custom_calls))
    grouped = operation.startswith("grouped_")
    quantizer = QuantizerFactory.create(
        scaling_mode=ScalingMode.MXFP8_1D_SCALING,
        q_dtype=jnp.float8_e4m3fn,
        q_layout=QuantizeLayout.ROWWISE_COLWISE,
        n_groups=1 if grouped else None,
    )
    x = jnp.ones((1, 128, 128) if grouped else (128, 128), jnp.bfloat16)
    with pytest.raises(ValueError, match="compute capability 10.0"):
        getattr(quantization, operation)(x, quantizer)


@pytest.mark.parametrize("grouped", [False, True])
def test_no_quantization_does_not_require_mxfp8(monkeypatch, grouped):
    def unexpected_check(_):
        pytest.fail("Unquantized BF16 must not query MXFP8 support")

    monkeypatch.setattr(helper, "_is_scaling_mode_supported", None)
    monkeypatch.setattr(helper, "get_device_compute_capability", unexpected_check)
    x = jnp.ones((1, 128, 128) if grouped else (128, 128), jnp.bfloat16)
    operation = quantization.grouped_quantize if grouped else quantization.quantize
    result = operation(x, None)
    assert result.data is x
