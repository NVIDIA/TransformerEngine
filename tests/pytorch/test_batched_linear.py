# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Tests for the PyTorch BatchedLinear operation."""

from __future__ import annotations

import contextlib
import copy

import pytest
import torch

from utils import assert_close, dtype_tols, make_recipe, quantization_tols

import transformer_engine.common.recipe
import transformer_engine.pytorch as te
import transformer_engine.pytorch.ops as te_ops
import transformer_engine.pytorch.ops.basic.batched_linear as batched_linear_op
from transformer_engine.pytorch.quantization import FP8GlobalStateManager
from transformer_engine.pytorch.quantized_tensor import QuantizedTensorStorage

mxfp8_available, reason_for_no_mxfp8 = te.is_mxfp8_available(return_reason=True)


@pytest.fixture(autouse=True)
def reset_global_fp8_state():
    """Keep FP8 global state isolated between tests."""
    yield
    FP8GlobalStateManager.reset()


def _to_reference(tensor: torch.Tensor, *, requires_grad: bool) -> torch.Tensor:
    """Make an FP64 CPU reference tensor."""
    if isinstance(tensor, QuantizedTensorStorage):
        tensor = tensor.dequantize()
    return tensor.detach().to(dtype=torch.float64, device="cpu").requires_grad_(requires_grad)


def _reference_linear(
    inp: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    batch_dim: int,
) -> torch.Tensor:
    """Reference batched linear with the two supported input layouts."""
    if batch_dim == 0:
        out = torch.einsum("g...d,grd->g...r", inp, weight)
        bias_shape = [bias.size(0)] + [1] * (out.ndim - 2) + [bias.size(1)]
        return out + bias.view(bias_shape)
    return torch.einsum("...gd,grd->...gr", inp, weight) + bias


@pytest.mark.parametrize("batch_dim", (0, -2))
@pytest.mark.parametrize("quantized_compute", (False, True))
@pytest.mark.parametrize("quantized_weight", (False, True))
@pytest.mark.parametrize(
    "accumulate_into_main_grad,overwrite_main_grad",
    ((False, False), (True, False), (True, True)),
)
def test_forward_backward(
    monkeypatch: pytest.MonkeyPatch,
    *,
    batch_dim: int,
    quantized_compute: bool,
    quantized_weight: bool,
    accumulate_into_main_grad: bool,
    overwrite_main_grad: bool,
) -> None:
    """Check numerics, layouts, bias, and main-grad accumulation."""
    if (quantized_compute or quantized_weight) and not mxfp8_available:
        pytest.skip(reason_for_no_mxfp8)

    dtype = torch.bfloat16
    device = torch.device("cuda")
    batch_size, rows0, rows1 = 3, 3, 32
    in_features, out_features = 160, 96
    if batch_dim == 0:
        input_shape = (batch_size, rows0, rows1, in_features)
        output_shape = (batch_size, rows0, rows1, out_features)
    else:
        input_shape = (rows0, rows1, batch_size, in_features)
        output_shape = (rows0, rows1, batch_size, out_features)

    inp = torch.rand(input_shape, dtype=dtype, device=device, requires_grad=True)
    weight = torch.rand(
        batch_size,
        out_features,
        in_features,
        dtype=dtype,
        device=device,
    )
    bias = torch.rand(batch_size, out_features, dtype=dtype, device=device)
    grad_output = torch.rand(
        *output_shape[:-1],
        2 * output_shape[-1],
        dtype=dtype,
        device=device,
    )[..., ::2]
    assert not grad_output.is_contiguous()

    recipe = make_recipe("mxfp8")
    with te.quantized_model_init(enabled=quantized_weight, recipe=recipe):
        op = te_ops.BatchedLinear(
            batch_size,
            in_features,
            out_features,
            input_batch_dim=batch_dim,
            accumulate_into_main_grad=accumulate_into_main_grad,
            dtype=dtype,
            device=device,
        )
    with torch.no_grad():
        op.weight.copy_(weight)
        op.bias.copy_(bias)
        op.weight.main_grad = torch.full(
            op.weight.shape,
            0.5,
            dtype=torch.float32,
            device=device,
        )
        op.weight.overwrite_main_grad = overwrite_main_grad
        op.weight.grad_added_to_main_grad = False

    inp_ref = _to_reference(inp, requires_grad=True)
    weight_ref = _to_reference(op.weight, requires_grad=True)
    bias_ref = _to_reference(op.bias, requires_grad=True)
    grad_output_ref = _to_reference(grad_output, requires_grad=False)
    output_ref = _reference_linear(inp_ref, weight_ref, bias_ref, batch_dim)
    output_ref.backward(grad_output_ref)

    gemm_calls = []
    original_strided_batched_gemm = batched_linear_op.strided_batched_gemm

    def capture_strided_batched_gemm(*args, **kwargs):
        gemm_calls.append((kwargs["layout"], args[0], args[1], kwargs.get("accumulate", False)))
        return original_strided_batched_gemm(*args, **kwargs)

    monkeypatch.setattr(
        batched_linear_op,
        "strided_batched_gemm",
        capture_strided_batched_gemm,
    )
    with te.autocast(enabled=quantized_compute, recipe=recipe):
        output = op(inp)
    output.backward(grad_output)

    assert tuple(output.shape) == output_shape
    assert output.is_contiguous()
    tols = (
        quantization_tols("mxfp8") if quantized_compute or quantized_weight else dtype_tols(dtype)
    )
    assert_close(output, output_ref, **tols)
    assert_close(inp.grad, inp_ref.grad, **tols)
    assert_close(op.bias.grad, bias_ref.grad, **tols)

    if accumulate_into_main_grad:
        assert op.weight.grad is None
        assert op.weight.grad_added_to_main_grad
        grad_weight = op.weight.main_grad
        if not overwrite_main_grad:
            grad_weight = grad_weight - 0.5
        assert_close(grad_weight, weight_ref.grad, **tols)
    else:
        assert not op.weight.grad_added_to_main_grad
        assert_close(op.weight.grad, weight_ref.grad, **tols)
        torch.testing.assert_close(
            op.weight.main_grad,
            torch.full_like(op.weight.main_grad, 0.5),
            rtol=0,
            atol=0,
        )

    assert [layout for layout, _, _, _ in gemm_calls] == ["TN", "NN", "NT"]
    assert gemm_calls[-1][3] == (accumulate_into_main_grad and not overwrite_main_grad)
    if quantized_compute:

        def assert_mxfp8_usage(tensor, *, rowwise: bool, columnwise: bool) -> None:
            assert (tensor._rowwise_data is not None) == rowwise
            assert (tensor._columnwise_data is not None) == columnwise

        _, fprop_weight, fprop_input, _ = gemm_calls[0]
        _, dgrad_weight, dgrad_grad_output, _ = gemm_calls[1]
        _, wgrad_input, wgrad_grad_output, _ = gemm_calls[2]
        assert_mxfp8_usage(fprop_weight, rowwise=True, columnwise=True)
        assert_mxfp8_usage(fprop_input, rowwise=True, columnwise=True)
        assert_mxfp8_usage(dgrad_weight, rowwise=True, columnwise=True)
        assert_mxfp8_usage(dgrad_grad_output, rowwise=True, columnwise=True)
        assert_mxfp8_usage(wgrad_input, rowwise=True, columnwise=True)
        assert_mxfp8_usage(wgrad_grad_output, rowwise=True, columnwise=True)
        assert dgrad_weight is fprop_weight
        assert wgrad_input is fprop_input
        assert dgrad_grad_output is wgrad_grad_output
        if quantized_weight:
            assert fprop_weight is op.weight
            assert not op.weight._with_gemm_swizzled_scales


@pytest.mark.skipif(not mxfp8_available, reason=reason_for_no_mxfp8)
@pytest.mark.parametrize("batch_dim", (0, -2))
@pytest.mark.parametrize(
    "input_requires_grad,weight_requires_grad",
    ((True, False), (False, True)),
)
def test_mxfp8_selective_gradients(
    *,
    batch_dim: int,
    input_requires_grad: bool,
    weight_requires_grad: bool,
) -> None:
    """MXFP8 backward supports independently frozen inputs and weights."""
    recipe = make_recipe("mxfp8")
    op = te_ops.BatchedLinear(
        2,
        64,
        32,
        input_batch_dim=batch_dim,
        bias=False,
        dtype=torch.bfloat16,
        device="cuda",
    )
    op.weight.requires_grad_(weight_requires_grad)
    input_shape = (2, 32, 64) if batch_dim == 0 else (32, 2, 64)
    inp = torch.rand(
        input_shape,
        dtype=torch.bfloat16,
        device="cuda",
        requires_grad=input_requires_grad,
    )

    with te.autocast(enabled=True, recipe=recipe):
        output = op(inp)
    output.sum().backward()

    assert (inp.grad is not None) == input_requires_grad
    assert (op.weight.grad is not None) == weight_requires_grad


@pytest.mark.skipif(not mxfp8_available, reason=reason_for_no_mxfp8)
@pytest.mark.parametrize("batch_dim", (0, -2))
def test_save_original_input(monkeypatch: pytest.MonkeyPatch, batch_dim: int) -> None:
    """MXFP8 backward reconstructs its column-wise operand from the original input."""
    dtype = torch.bfloat16
    batch_size, rows = 2, 32
    in_features, out_features = 64, 32
    input_shape = (
        (batch_size, rows, in_features) if batch_dim == 0 else (rows, batch_size, in_features)
    )
    output_shape = list(input_shape)
    output_shape[-1] = out_features

    op = te_ops.BatchedLinear(
        batch_size,
        in_features,
        out_features,
        input_batch_dim=batch_dim,
        bias=False,
        save_original_input=True,
        dtype=dtype,
        device="cuda",
    )
    inp = torch.rand(input_shape, dtype=dtype, device="cuda", requires_grad=True)
    grad_output = torch.rand(output_shape, dtype=dtype, device="cuda")

    inp_ref = _to_reference(inp, requires_grad=True)
    weight_ref = _to_reference(op.weight, requires_grad=True)
    output_ref = (
        torch.einsum("g...d,grd->g...r", inp_ref, weight_ref)
        if batch_dim == 0
        else torch.einsum("...gd,grd->...gr", inp_ref, weight_ref)
    )
    output_ref.backward(_to_reference(grad_output, requires_grad=False))

    input_quantizations = []
    original_quantize = batched_linear_op.BatchedLinear._quantize_for_batched_gemm

    def capture_quantize(tensor, quantizer, batch_dim_, batch_size_, *, rowwise, columnwise):
        quantized = original_quantize(
            tensor,
            quantizer,
            batch_dim_,
            batch_size_,
            rowwise=rowwise,
            columnwise=columnwise,
        )
        if tensor.data_ptr() == inp.data_ptr():
            input_quantizations.append((quantized, rowwise, columnwise))
        return quantized

    monkeypatch.setattr(
        batched_linear_op.BatchedLinear,
        "_quantize_for_batched_gemm",
        staticmethod(capture_quantize),
    )

    recipe = make_recipe("mxfp8")
    with te.autocast(enabled=True, recipe=recipe):
        output = op(inp)
    output.backward(grad_output)

    assert [(rowwise, columnwise) for _, rowwise, columnwise in input_quantizations] == [
        (True, False),
        (False, True),
    ]
    forward_input, backward_input = (entry[0] for entry in input_quantizations)
    assert forward_input._rowwise_data is not None
    assert forward_input._columnwise_data is None
    assert backward_input._rowwise_data is None
    assert backward_input._columnwise_data is not None

    tols = quantization_tols("mxfp8")
    assert_close(output, output_ref, **tols)
    assert_close(inp.grad, inp_ref.grad, **tols)
    assert_close(op.weight.grad, weight_ref.grad, **tols)


@pytest.mark.parametrize("deferred_init", (False, True))
def test_init_method_and_rng_tracker(deferred_init: bool) -> None:
    """Initialization uses the requested RNG tracker, including after meta init."""
    events = []

    class TestRNGTracker:
        """Minimal CUDA RNG tracker interface for initialization tests."""

        @contextlib.contextmanager
        def fork(self):
            """Record entry and exit around the initialization context."""
            events.append("enter")
            try:
                yield
            finally:
                events.append("exit")

    tracker = TestRNGTracker()

    def get_rng_tracker():
        events.append("tracker")
        return tracker

    def init_method(weight):
        assert events[-1] == "enter"
        events.append("init")
        torch.nn.init.constant_(weight, 0.25)

    op = te_ops.BatchedLinear(
        2,
        32,
        64,
        device="meta" if deferred_init else "cuda",
        dtype=torch.bfloat16,
        rng_state_tracker_function=get_rng_tracker,
        init_method=init_method,
    )
    if deferred_init:
        assert not events
        assert all(param.device.type == "meta" for param in op.parameters())
        op.reset_parameters()

    inp = torch.randn(2, 32, 32, dtype=torch.bfloat16, device="cuda", requires_grad=True)
    output = op(inp)
    output.sum().backward()

    assert events == ["tracker", "enter", "init", "exit"]
    torch.testing.assert_close(
        op.weight,
        torch.full_like(op.weight, 0.25),
        rtol=0,
        atol=0,
    )
    torch.testing.assert_close(op.bias, torch.zeros_like(op.bias), rtol=0, atol=0)
    assert op.weight.device.type == "cuda"
    assert op.bias.device.type == "cuda"
    assert op.weight.grad is not None and op.weight.grad.device.type == "cuda"
    assert op.bias.grad is not None and op.bias.grad.device.type == "cuda"


@pytest.mark.skipif(not mxfp8_available, reason=reason_for_no_mxfp8)
def test_quantized_weight_inference() -> None:
    """Inference primary weight needs only row-wise compact MXFP8 data."""
    recipe = make_recipe("mxfp8")
    weight = torch.rand(2, 96, 160, device="cuda", dtype=torch.bfloat16)
    inp = torch.rand(2, 96, 160, device="cuda", dtype=torch.bfloat16)

    with torch.no_grad(), te.quantized_model_init(enabled=True, recipe=recipe):
        op = te_ops.BatchedLinear(
            2,
            160,
            96,
            bias=False,
            dtype=torch.bfloat16,
            device="cuda",
        )
    op.requires_grad_(False)
    with torch.no_grad():
        op.weight.copy_(weight)
    reference = torch.einsum("g...d,grd->g...r", inp, op.weight.dequantize())

    assert op.weight._rowwise_data is not None
    assert op.weight._columnwise_data is None
    with torch.no_grad(), te.autocast(enabled=True, recipe=recipe):
        output = op(inp)
    assert_close(output, reference, **quantization_tols("mxfp8"))
    assert not op.weight._with_gemm_swizzled_scales


@pytest.mark.skipif(not mxfp8_available, reason=reason_for_no_mxfp8)
@pytest.mark.parametrize("backward_override", ("high_precision", "dequantized"))
def test_rejects_backward_override(backward_override: str) -> None:
    """Backward overrides are not implemented."""
    op = te_ops.BatchedLinear(
        2,
        32,
        32,
        bias=False,
        dtype=torch.bfloat16,
        device="cuda",
    )
    inp = torch.randn(2, 32, 32, dtype=torch.bfloat16, device="cuda")
    recipe = transformer_engine.common.recipe.MXFP8BlockScaling(backward_override=backward_override)
    with pytest.raises(ValueError, match="does not support backward_override"):
        with te.autocast(enabled=True, recipe=recipe):
            op(inp)


def test_rejects_unsupported_layout() -> None:
    """Reject ambiguous batch dimensions."""
    with pytest.raises(ValueError, match="input_batch_dim=0 or input_batch_dim=-2"):
        te_ops.BatchedLinear(2, 32, 32, input_batch_dim=1, device="cuda")


@pytest.mark.parametrize("input_batch_dim", (0, -2))
def test_two_dim_input(input_batch_dim: int) -> None:
    """A 2D input holds one row per batch entry."""
    dtype = torch.bfloat16
    batch_size, in_features, out_features = 4, 64, 32
    op = te_ops.BatchedLinear(
        batch_size,
        in_features,
        out_features,
        input_batch_dim=input_batch_dim,
        dtype=dtype,
        device="cuda",
    )
    inp = torch.rand(batch_size, in_features, dtype=dtype, device="cuda", requires_grad=True)
    grad_output = torch.rand(batch_size, out_features, dtype=dtype, device="cuda")

    inp_ref = _to_reference(inp, requires_grad=True)
    weight_ref = _to_reference(op.weight, requires_grad=True)
    bias_ref = _to_reference(op.bias, requires_grad=True)
    output_ref = torch.einsum("gd,grd->gr", inp_ref, weight_ref) + bias_ref
    output_ref.backward(_to_reference(grad_output, requires_grad=False))

    output = op(inp)
    output.backward(grad_output)

    tols = dtype_tols(dtype)
    assert tuple(output.shape) == (batch_size, out_features)
    assert_close(output, output_ref, **tols)
    assert_close(inp.grad, inp_ref.grad, **tols)
    assert_close(op.weight.grad, weight_ref.grad, **tols)
    assert_close(op.bias.grad, bias_ref.grad, **tols)


@pytest.mark.skipif(not mxfp8_available, reason=reason_for_no_mxfp8)
def test_two_dim_input_mxfp8_inference() -> None:
    """MXFP8 inference supports one row per batch entry."""
    dtype = torch.bfloat16
    batch_size, in_features, out_features = 32, 1024, 64
    recipe = make_recipe("mxfp8")
    op = te_ops.BatchedLinear(
        batch_size,
        in_features,
        out_features,
        input_batch_dim=-2,
        bias=False,
        dtype=dtype,
        device="cuda",
    )
    inp = torch.rand(batch_size, in_features, dtype=dtype, device="cuda")
    reference = torch.einsum("gd,grd->gr", inp.float(), op.weight.float())

    with torch.no_grad(), te.autocast(enabled=True, recipe=recipe):
        output = op(inp)
    assert tuple(output.shape) == (batch_size, out_features)
    assert_close(output, reference, **quantization_tols("mxfp8"))


@pytest.mark.skipif(not mxfp8_available, reason=reason_for_no_mxfp8)
@pytest.mark.parametrize("batch_dim", (0, -2))
def test_phase_sharded_mxfp8_weight(batch_dim: int) -> None:
    """MXFP8 primary weight needs only row-wise data in forward and column-wise data in backward."""
    dtype = torch.bfloat16
    device = torch.device("cuda")
    batch_size, rows, in_features, out_features = 2, 64, 128, 96
    input_shape = (
        (batch_size, rows, in_features) if batch_dim == 0 else (rows, batch_size, in_features)
    )
    output_shape = (
        (batch_size, rows, out_features) if batch_dim == 0 else (rows, batch_size, out_features)
    )
    torch.manual_seed(17)
    inp_data = torch.rand(input_shape, dtype=dtype, device=device)
    weight_data = torch.rand(batch_size, out_features, in_features, dtype=dtype, device=device)
    bias_data = torch.rand(batch_size, out_features, dtype=dtype, device=device)
    grad_output = torch.rand(output_shape, dtype=dtype, device=device)

    recipe = make_recipe("mxfp8")
    with te.quantized_model_init(enabled=True, recipe=recipe):
        op = te_ops.BatchedLinear(
            batch_size,
            in_features,
            out_features,
            input_batch_dim=batch_dim,
            dtype=dtype,
            device=device,
        )
    with torch.no_grad():
        op.weight.copy_(weight_data)
        op.bias.copy_(bias_data)

    # Full-plane baseline
    inp_ref = inp_data.clone().requires_grad_(True)
    with te.autocast(enabled=True, recipe=recipe):
        out_ref = op(inp_ref)
    out_ref.backward(grad_output)
    dx_ref = inp_ref.grad.clone()
    dw_ref = op.weight.grad.clone()
    db_ref = op.bias.grad.clone()
    op.zero_grad(set_to_none=True)

    # Phase-sharded pass: row-wise only in forward, column-wise only in backward
    saved_row = (op.weight._rowwise_data, op.weight._rowwise_scale_inv)
    saved_col = (op.weight._columnwise_data, op.weight._columnwise_scale_inv)
    op.weight._columnwise_data = None
    op.weight._columnwise_scale_inv = None

    inp = inp_data.clone().requires_grad_(True)
    with te.autocast(enabled=True, recipe=recipe):
        out = op(inp)

    op.weight._rowwise_data = None
    op.weight._rowwise_scale_inv = None
    op.weight._columnwise_data, op.weight._columnwise_scale_inv = saved_col
    out.backward(grad_output)

    # Restore full weight planes for cleanliness
    op.weight._rowwise_data, op.weight._rowwise_scale_inv = saved_row

    torch.testing.assert_close(out, out_ref, rtol=0, atol=0)
    torch.testing.assert_close(inp.grad, dx_ref, rtol=0, atol=0)
    torch.testing.assert_close(op.weight.grad, dw_ref, rtol=0, atol=0)
    torch.testing.assert_close(op.bias.grad, db_ref, rtol=0, atol=0)


@pytest.mark.skipif(not mxfp8_available, reason=reason_for_no_mxfp8)
def test_phase_sharded_mxfp8_weight_view_adapter() -> None:
    """Backward reads the current module weight so per-call 3D views see backward planes."""

    class _ViewAdapterBatchedLinear(te_ops.BatchedLinear):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.weight = torch.nn.Parameter(
                self.weight.reshape(-1, self.in_features),
                requires_grad=self.weight.requires_grad,
            )

        def _grouped_op(self):
            operation = copy.copy(self)
            operation._parameters = self._parameters.copy()
            weight = self.weight.view(self.batch_size, self.out_features, self.in_features)
            weight.requires_grad_(self.weight.requires_grad)
            operation._parameters["weight"] = weight
            return operation

        def op_forward(self, ctx, input_, **kwargs):
            return te_ops.BatchedLinear.op_forward(self._grouped_op(), ctx, input_, **kwargs)

        def op_backward(self, ctx, grad_output):
            grad_input, grad_params = te_ops.BatchedLinear.op_backward(
                self._grouped_op(), ctx, grad_output
            )
            grad_weight = list(grad_params)[0]
            if grad_weight is not None:
                grad_weight = grad_weight.reshape(self.weight.shape)
            return grad_input, [grad_weight]

    dtype = torch.bfloat16
    device = torch.device("cuda")
    batch_size, rows, in_features, out_features = 2, 64, 128, 96
    torch.manual_seed(23)
    inp_data = torch.rand(rows, batch_size, in_features, dtype=dtype, device=device)
    weight_data = torch.rand(batch_size * out_features, in_features, dtype=dtype, device=device)
    grad_output = torch.rand(rows, batch_size, out_features, dtype=dtype, device=device)

    recipe = make_recipe("mxfp8")
    with te.quantized_model_init(enabled=True, recipe=recipe):
        op = _ViewAdapterBatchedLinear(
            batch_size,
            in_features,
            out_features,
            input_batch_dim=-2,
            bias=False,
            dtype=dtype,
            device=device,
        )
    with torch.no_grad():
        op.weight.copy_(weight_data)

    inp_ref = inp_data.clone().requires_grad_(True)
    with te.autocast(enabled=True, recipe=recipe):
        out_ref = op(inp_ref)
    out_ref.backward(grad_output)
    dx_ref = inp_ref.grad.clone()
    dw_ref = op.weight.grad.clone()
    op.zero_grad(set_to_none=True)

    saved_col = (op.weight._columnwise_data, op.weight._columnwise_scale_inv)
    op.weight._columnwise_data = None
    op.weight._columnwise_scale_inv = None

    inp = inp_data.clone().requires_grad_(True)
    with te.autocast(enabled=True, recipe=recipe):
        out = op(inp)

    op.weight._rowwise_data = None
    op.weight._rowwise_scale_inv = None
    op.weight._columnwise_data, op.weight._columnwise_scale_inv = saved_col
    out.backward(grad_output)

    torch.testing.assert_close(out, out_ref, rtol=0, atol=0)
    torch.testing.assert_close(inp.grad, dx_ref, rtol=0, atol=0)
    torch.testing.assert_close(op.weight.grad, dw_ref, rtol=0, atol=0)


@pytest.mark.skipif(not mxfp8_available, reason=reason_for_no_mxfp8)
def test_phase_sharded_mxfp8_weight_missing_columnwise_in_backward() -> None:
    """Missing column-wise data is reported in backward rather than rejecting forward."""
    dtype = torch.bfloat16
    device = torch.device("cuda")
    recipe = make_recipe("mxfp8")
    with te.quantized_model_init(enabled=True, recipe=recipe):
        op = te_ops.BatchedLinear(2, 64, 64, bias=False, dtype=dtype, device=device)

    op.weight._columnwise_data = None
    op.weight._columnwise_scale_inv = None
    inp = torch.rand(2, 64, 64, dtype=dtype, device=device, requires_grad=True)
    grad_output = torch.rand(2, 64, 64, dtype=dtype, device=device)

    with te.autocast(enabled=True, recipe=recipe):
        output = op(inp)
    with pytest.raises(RuntimeError, match="missing column-wise data required for backward"):
        output.backward(grad_output)
