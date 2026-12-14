# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

import abc
import contextlib
import copy
import dataclasses
import os
import re
import subprocess
import sys
import textwrap
import warnings
from typing import Literal, NamedTuple, Union

import pytest
import torch

try:
    from torch._dynamo.utils import counters
except ImportError:  # pragma: no cover
    counters = None
from torch._subclasses.fake_tensor import FakeTensor, FakeTensorMode
from torch._dynamo.testing import CompileCounterWithBackend

try:
    from torch._opaque_base import OpaqueBaseMeta
    from torch._library.opaque_object import (
        get_opaque_type_name,
        register_custom_class,
        MemberType,
    )

    _opaque_available = hasattr(torch._library.opaque_object, "is_opaque_constant_type")
except ImportError:
    _opaque_available = False

pytestmark = pytest.mark.skipif(
    not _opaque_available,
    reason="This PyTorch build lacks the opaque-object API required by Transformer Engine",
)

import transformer_engine.pytorch as te
import transformer_engine_torch as tex
from transformer_engine.common import recipe
from transformer_engine.pytorch.constants import FP8FwdTensorIdx, FP8BwdTensorIdx
from transformer_engine.pytorch.module.base import TransformerEngineBaseModule
from transformer_engine.pytorch.module import (
    linear as linear_module,
    layernorm_linear as layernorm_linear_module,
    layernorm_mlp as layernorm_mlp_module,
)
from transformer_engine.pytorch.quantization import FP8GlobalStateManager, QuantizerRole
from transformer_engine.pytorch.ops.basic.basic_linear import BasicLinear
from transformer_engine.pytorch.ops.basic.bias import BiasBwdArgs
from transformer_engine.pytorch.ops.fuser import OperationFuser
from transformer_engine.pytorch.ops.op import BasicOperation, OperationContext
from transformer_engine.pytorch.tensor.float8_tensor import Float8CurrentScalingQuantizer
from transformer_engine.pytorch.tensor.float8_blockwise_tensor import Float8BlockQuantizer
from transformer_engine.pytorch.tensor.mxfp8_tensor import MXFP8Quantizer
from transformer_engine.pytorch.tensor.nvfp4_tensor import NVFP4Quantizer
from transformer_engine.pytorch.quantized_tensor import (
    QuantizedTensor,
    QuantizedTensorStorage,
    Quantizer,
)
from transformer_engine.pytorch.dynamo import TensorSpec, to_tensor_spec
from transformer_engine.pytorch.dynamo.fake import fake_bgrad
from transformer_engine.pytorch import (
    is_fp8_available,
    is_mxfp8_available,
    is_fp8_block_scaling_available,
    is_nvfp4_available,
)

# Import from the local utils.py by explicit path: importing cutedsl makes a
# top-level ``utils`` package visible that would shadow it.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from utils import ModelConfig, dtype_tols, get_available_attention_backends, recipe_id

sys.path.pop(0)
from transformer_engine.pytorch.attention.dot_product_attention.backends import (
    UnfusedDotProductAttention,
)

fp8_available, reason_for_no_fp8 = is_fp8_available(return_reason=True)
mxfp8_available, reason_for_no_mxfp8 = is_mxfp8_available(return_reason=True)
fp8_block_scaling_available, reason_for_no_fp8_block_scaling = is_fp8_block_scaling_available(
    return_reason=True
)
nvfp4_available, reason_for_no_nvfp4 = is_nvfp4_available(return_reason=True)


@pytest.fixture(autouse=True)
def _reset_fp8_global_state():
    """Pending FP8 global state (e.g. delayed-scaling amax reductions) must not
    leak between tests: a leftover buffer makes a later autocast __exit__ call
    raw tex bindings, which graph-breaks fullgraph=True tests."""
    yield
    FP8GlobalStateManager.reset()


def nvfp4_row_scaled():
    nvfp4_recipe = recipe.NVFP4BlockScaling(
        disable_rht=True,
        disable_stochastic_rounding=True,
        disable_2d_quantization=True,
        row_scaled_activation=True,
        backward_override="dequantized",
    )
    nvfp4_recipe.fp4_quant_fwd_inp = recipe.QParams()
    nvfp4_recipe.fp4_quant_fwd_weight = recipe.QParams()
    nvfp4_recipe.fp4_quant_bwd_grad = recipe.QParams()
    return nvfp4_recipe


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


_all_recipes: list = []
if fp8_available:
    _all_recipes.append(recipe.Float8CurrentScaling())
if fp8_block_scaling_available:
    _all_recipes.append(recipe.Float8BlockScaling())
if mxfp8_available:
    _all_recipes.append(recipe.MXFP8BlockScaling())
if nvfp4_available:
    # Disable stochastic rounding for exact eager/compiled comparisons.
    _all_recipes.append(recipe.NVFP4BlockScaling(disable_stochastic_rounding=True))
    _all_recipes.append(nvfp4_4over6())
    _all_recipes.append(nvfp4_row_scaled())


# Modes exercised by the te.Linear tests; "reduce-overhead" = CUDA-graph trees.
_compile_modes = ["default", "reduce-overhead"]


def _cudagraph_warmup(fn, inp, *, backward: bool) -> None:
    """One eager iteration so lazily-initialized TE state (fp8 meta, workspaces)
    is allocated before any CUDA-graph capture."""
    out = fn(inp)
    if backward:
        out.sum().backward()


def _dynamo_counter(group: str, key: str):
    """Read a torch._dynamo counter; None (with a warning) if the private
    counters API is gone, so CI degrades instead of failing."""
    try:
        return counters[group][key]
    except Exception:  # pylint: disable=broad-except
        warnings.warn(f"torch._dynamo.utils.counters[{group!r}][{key!r}] unavailable")
        return None


@contextlib.contextmanager
def _assert_no_cudagraph_skips(enabled: bool):
    """Assert reduce-overhead really captured CUDA graphs: inductor may skip
    capture and silently fall back to eager, which ``fullgraph=True`` does not
    catch. No-op when ``enabled`` is False."""
    before = _dynamo_counter("inductor", "cudagraph_skips")
    yield
    if enabled and before is not None:
        skipped = _dynamo_counter("inductor", "cudagraph_skips") - before
        assert skipped == 0, (
            f"reduce-overhead fell back to eager: {skipped} cudagraph skip(s); "
            "see the 'skipping cudagraphs due to ...' log for the reason"
        )


# All compute runs inside the op and the loss grad is ones, so bit-exact.
_EAGER_ATOL, _EAGER_RTOL = 0.0, 0.0


def _flatten_outputs(out):
    return list(out) if isinstance(out, (tuple, list)) else [out]


def _assert_close_eager_compiled(fn, compiled, model, base, *, dynamic_batch=False):
    """Run ``fn`` eagerly and ``compiled`` on identical inputs; assert every
    forward output and the input / parameter gradients match."""
    inp_eager = base.detach().clone().requires_grad_(True)
    model.zero_grad(set_to_none=True)
    outs_eager = _flatten_outputs(fn(inp_eager))
    sum(o.sum() for o in outs_eager).backward()
    ref_outs = [o.detach().clone() for o in outs_eager]
    ref_igrad = inp_eager.grad.detach().clone()
    ref_pgrads = {
        name: p.grad.detach().clone() for name, p in model.named_parameters() if p.grad is not None
    }

    inp_compiled = base.detach().clone().requires_grad_(True)
    if dynamic_batch:
        torch._dynamo.mark_dynamic(inp_compiled, 0)
    model.zero_grad(set_to_none=True)
    # Clone before a later cuda-graph replay overwrites the static output buffer.
    outs_compiled = [o.clone() for o in _flatten_outputs(compiled(inp_compiled))]
    sum(o.sum() for o in outs_compiled).backward()

    assert len(outs_compiled) == len(ref_outs)
    for out, ref in zip(outs_compiled, ref_outs):
        torch.testing.assert_close(out, ref, atol=_EAGER_ATOL, rtol=_EAGER_RTOL)
    torch.testing.assert_close(inp_compiled.grad, ref_igrad, atol=_EAGER_ATOL, rtol=_EAGER_RTOL)
    pgrads = {name: p.grad for name, p in model.named_parameters() if p.grad is not None}
    assert pgrads.keys() == ref_pgrads.keys()
    for name, ref in ref_pgrads.items():
        torch.testing.assert_close(
            pgrads[name], ref, atol=_EAGER_ATOL, rtol=_EAGER_RTOL, msg=f"grad mismatch: {name}"
        )


def _run_module_compile_test(model, fp8_recipe, compile_mode, in_features, dtype=torch.bfloat16):
    device = "cuda"

    def fn(inp):
        if fp8_recipe is None:
            return model(inp)
        with te.autocast(recipe=fp8_recipe):
            return model(inp)

    torch._dynamo.reset()
    if compile_mode == "reduce-overhead":
        warm = torch.randn(32, in_features, dtype=dtype, device=device, requires_grad=True)
        outs = _flatten_outputs(fn(warm))
        sum(o.sum() for o in outs).backward()
        model.zero_grad(set_to_none=True)
    compiled = torch.compile(fn, fullgraph=True, mode=compile_mode)

    n_iters = 3 if compile_mode == "reduce-overhead" else 1
    with _assert_no_cudagraph_skips(compile_mode == "reduce-overhead"):
        for _ in range(n_iters):
            base = torch.randn(32, in_features, dtype=dtype, device=device)
            _assert_close_eager_compiled(fn, compiled, model, base)


_LINEAR_MODULES = ["Linear", "LayerNormLinear", "LayerNormMLP"]


def _make_module(module, *, dtype=torch.bfloat16, device="cuda", **kwargs):
    """Small module with dimensions suitable for FP8 GEMMs."""
    return getattr(te, module)(
        64, 128 if module == "LayerNormMLP" else 32, params_dtype=dtype, device=device, **kwargs
    )


# ---------------------------------------------------------------------------
# ToyQuantizer – opaque value-type quantizer for torch.compile
# (requires torch opaque object support, not available in older PyTorch)
# ---------------------------------------------------------------------------

if _opaque_available:

    class _ToyQuantizerMeta(OpaqueBaseMeta, abc.ABCMeta):
        pass

    class ToyQuantizer(Float8CurrentScalingQuantizer, metaclass=_ToyQuantizerMeta):
        """Quantizer with a string tag, registered as an
        opaque value type so torch.compile can treat it as a baked-in constant."""

        def __init__(self, tag: str):
            super().__init__(fp8_dtype=te.DType.kFloat8E4M3, device=torch.device("cuda"))
            self.tag = tag

        def __eq__(self, other):
            if not isinstance(other, ToyQuantizer):
                return NotImplemented
            return self.tag == other.tag and self.dtype == other.dtype

        def __hash__(self):
            return hash((type(self), self.tag, self.dtype))

        def __fx_repr__(self):
            return (
                f"ToyQuantizer(tag={self.tag!r})",
                {"ToyQuantizer": ToyQuantizer},
            )

    register_custom_class(
        ToyQuantizer,
        typ="constant",
        members={
            "__setattr__": MemberType.USE_REAL,
            "set_usage": MemberType.USE_REAL,
        },
    )

    _Q = get_opaque_type_name(ToyQuantizer)

    def _make_qfactory(tag: str):
        """Return a qfactory that produces ToyQuantizer instances tagged with *tag*.

        The factory dispatches on ``QuantizerRole.tensor_type``; the roles are
        supplied by :meth:`ToyLinear.get_quantizer_roles`.
        """

        quantizers = {
            tensor_type: ToyQuantizer(tag=f"{tag}:{tensor_type}")
            for tensor_type in (
                "input",
                "weight",
                "output",
                "grad_output",
                "grad_input",
            )
        }

        def qfactory(role: QuantizerRole):
            return quantizers[role.tensor_type]

        return qfactory

    # ---------------------------------------------------------------------------
    # ToyLinear – minimal TE module backed by BasicLinear functional ops
    # ---------------------------------------------------------------------------

    class ToyLinear(TransformerEngineBaseModule):
        """Minimal TE-compatible linear module used for torch.compile tests."""

        def __init__(
            self,
            in_features: int,
            out_features: int,
            device: str = "cuda",
            dtype: torch.dtype = torch.bfloat16,
        ) -> None:
            super().__init__()
            self.in_features = in_features
            self.out_features = out_features
            self.weight = torch.nn.Parameter(
                torch.empty(out_features, in_features, dtype=dtype, device=device)
            )
            torch.nn.init.normal_(self.weight)

        def get_quantizer_roles(self, *, fwd: bool, num_quantizers: int):
            # Supplying explicit roles keeps CustomRecipeState from emitting a
            # warning (which would graph-break under fullgraph=True) and lets the
            # qfactory dispatch per tensor slot. Order must match the module's
            # quantizer array (FP8FwdTensorIdx / FP8BwdTensorIdx).
            if fwd:
                return [
                    QuantizerRole(module_type="linear", tensor_type="input"),
                    QuantizerRole(module_type="linear", tensor_type="weight"),
                    QuantizerRole(module_type="linear", tensor_type="output"),
                ]
            return [
                QuantizerRole(module_type="linear", tensor_type="grad_output"),
                QuantizerRole(module_type="linear", tensor_type="grad_input"),
            ]

        def _get_weight_tensors(self):
            return [self.weight]

        def _get_weight_quantizers(self):
            if not self.fp8 and not self.fp8_calibration:
                return [None]
            weight_q = self.quantizers["scaling_fwd"][FP8FwdTensorIdx.GEMM1_WEIGHT]
            weight_q.internal = True
            return [weight_q]

        def forward(self, inp: torch.Tensor) -> torch.Tensor:
            inp = self.prepare_forward(inp, num_gemms=1)
            try:
                input_q = self.quantizers["scaling_fwd"][FP8FwdTensorIdx.GEMM1_INPUT]
                input_q.internal = True
                input_q.optimize_for_gemm = True
                (weight_q,) = self._get_weight_quantizers()
                grad_output_q = self.quantizers["scaling_bwd"][FP8BwdTensorIdx.GRAD_OUTPUT1]
                grad_output_q.internal = True
                grad_output_q.optimize_for_gemm = True

                return torch.ops.test_te.toy_linear(
                    inp,
                    self.weight,
                    input_q,
                    weight_q,
                    grad_output_q,
                )
            finally:
                self.end_forward()

    # ---------------------------------------------------------------------------
    # Opaque custom ops (torch.library)
    # ---------------------------------------------------------------------------

    _lib = torch.library.Library("test_te", "DEF")

    _lib.define(
        f"toy_linear(Tensor inp, Tensor weight, {_Q} input_q, {_Q} weight_q, {_Q} grad_output_q)"
        " -> Tensor"
    )

    _lib.define(
        "toy_linear_backward(Tensor grad_output, Tensor inp, Tensor weight,"
        f" {_Q} grad_output_q) -> (Tensor, Tensor)"
    )

    last_fwd_quantizers: list[dict[str, "ToyQuantizer"]] = []
    last_bwd_quantizers: list[dict[str, "ToyQuantizer"]] = []

    @torch.library.impl("test_te::toy_linear", "CompositeExplicitAutograd", lib=_lib)
    def _toy_linear_fwd_impl(inp, weight, input_q, weight_q, grad_output_q):
        last_fwd_quantizers.append(
            {
                "input_q": input_q,
                "weight_q": weight_q,
                "grad_output_q": grad_output_q,
            }
        )
        out, _, _ = BasicLinear._functional_forward(
            input=inp,
            weight=weight,
            dtype=inp.dtype,
            input_quantizer=input_q,
            weight_quantizer=weight_q,
        )
        return out

    @torch.library.register_fake("test_te::toy_linear", lib=_lib)
    def _toy_linear_fwd_fake(inp, weight, input_q, weight_q, grad_output_q):
        return inp @ weight.T

    def _toy_linear_setup_context(ctx, inputs, output):
        inp, weight, _input_q, _weight_q, grad_output_q = inputs
        ctx.save_for_backward(inp, weight)
        ctx.grad_output_q = grad_output_q

    @torch.library.impl("test_te::toy_linear_backward", "CompositeExplicitAutograd", lib=_lib)
    def _toy_linear_bwd_impl(grad_output, inp, weight, grad_output_q):
        last_bwd_quantizers.append({"grad_output_q": grad_output_q})
        dx, dw = BasicLinear._functional_backward(
            grad_output=grad_output,
            input=inp,
            weight=weight,
            grad_output_quantizer=grad_output_q,
            grad_input_quantizer=None,
        )
        return dx, dw

    @torch.library.register_fake("test_te::toy_linear_backward", lib=_lib)
    def _toy_linear_bwd_fake(grad_output, inp, weight, grad_output_q):
        return torch.empty_like(inp), torch.empty_like(weight)

    def _toy_linear_backward(ctx, grad_output):
        inp, weight = ctx.saved_tensors
        dx, dw = torch.ops.test_te.toy_linear_backward(
            grad_output,
            inp,
            weight,
            ctx.grad_output_q,
        )
        return dx, dw, None, None, None

    torch.library.register_autograd(
        "test_te::toy_linear",
        _toy_linear_backward,
        setup_context=_toy_linear_setup_context,
        lib=_lib,
    )


# ---------------------------------------------------------------------------
# Test
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not _opaque_available, reason="torch opaque object API not available")
@pytest.mark.skipif(not fp8_available, reason=reason_for_no_fp8)
def test_autocast_nested_custom():
    """One ToyLinear model used under nested te.autocast with 3 distinct
    CustomRecipe instances (each producing differently-tagged ToyQuantizers).

    Layout:
        with autocast(recipe0):           # outer
            out = model(inp)
            with autocast(recipe1):       # nested inside outer
                out = model(out)
        with autocast(recipe2):           # separate, after the nested pair
            out = model(out)

    fullgraph=True makes torch.compile raise if any graph break occurs.
    """
    dtype = torch.bfloat16
    device = "cuda"

    model = ToyLinear(32, 32, device=device, dtype=dtype)

    recipe0 = recipe.CustomRecipe(qfactory=_make_qfactory("R0"))
    recipe1 = recipe.CustomRecipe(qfactory=_make_qfactory("R1"))
    recipe2 = recipe.CustomRecipe(qfactory=_make_qfactory("R2"))

    inp = torch.randn(8, 32, dtype=dtype, device=device, requires_grad=True)

    def fn(inp):
        with te.autocast(recipe=recipe0):
            out = model(inp)
            with te.autocast(recipe=recipe1):
                out = model(out)
        with te.autocast(recipe=recipe2):
            out = model(out)
        return out

    torch._dynamo.reset()

    compiled = torch.compile(fn, fullgraph=True)
    last_fwd_quantizers.clear()
    last_bwd_quantizers.clear()

    out = compiled(inp)
    out.sum().backward()

    # Forward: 3 calls — R0, R1, R2
    assert len(last_fwd_quantizers) == 3, f"Expected 3 fwd calls, got {len(last_fwd_quantizers)}"
    for i, tag in enumerate(["R0", "R1", "R2"]):
        fq = last_fwd_quantizers[i]
        assert fq["input_q"].tag.startswith(f"{tag}:"), f"fwd[{i}] input_q: {fq['input_q'].tag}"
        assert fq["weight_q"].tag.startswith(f"{tag}:"), f"fwd[{i}] weight_q: {fq['weight_q'].tag}"
        assert fq["grad_output_q"].tag.startswith(
            f"{tag}:"
        ), f"fwd[{i}] grad_output_q: {fq['grad_output_q'].tag}"

    # Backward: 3 calls — reverse order R2, R1, R0
    assert len(last_bwd_quantizers) == 3, f"Expected 3 bwd calls, got {len(last_bwd_quantizers)}"
    for i, tag in enumerate(["R2", "R1", "R0"]):
        bq = last_bwd_quantizers[i]
        assert bq["grad_output_q"].tag.startswith(
            f"{tag}:"
        ), f"bwd[{i}] grad_output_q: {bq['grad_output_q'].tag}"


@pytest.mark.skipif(not fp8_available, reason=reason_for_no_fp8)
@pytest.mark.parametrize("fp8_recipe", _all_recipes, ids=recipe_id)
def test_autocast_sanity(fp8_recipe):
    """Smoke test: torch.nn.Linear inside a single te.autocast with each
    built-in recipe. Forward + backward under torch.compile(fullgraph=True)."""
    dtype = torch.bfloat16
    device = "cuda"

    model = torch.nn.Linear(32, 32, dtype=dtype, device=device)
    inp = torch.randn(8, 32, dtype=dtype, device=device, requires_grad=True)

    def fn(inp):
        with te.autocast(recipe=fp8_recipe):
            return model(inp)

    torch._dynamo.reset()
    compiled = torch.compile(fn, fullgraph=True)

    out = compiled(inp)
    out.sum().backward()


_UNFUSED_DPA_CONFIG = dict(
    batch_size=2,
    num_heads=4,
    head_dim=64,
    max_seqlen_q=128,
    max_seqlen_kv=128,
)


def _make_unfused_attention(dtype: torch.dtype) -> UnfusedDotProductAttention:
    cfg = _UNFUSED_DPA_CONFIG
    softmax_scale = cfg["head_dim"] ** -0.5
    module = UnfusedDotProductAttention(
        softmax_scale=softmax_scale,
        attention_type="self",
        attention_dropout=0.0,
        layer_number=1,
        softmax_type="vanilla",
        return_max_logit=False,
    )
    return module.to(dtype=dtype, device="cuda")


_EMPTY_ALIBI_CACHE = {
    "_num_heads": None,
    "_alibi_slopes": None,
    "_max_seqlen_q": None,
    "_max_seqlen_kv": None,
    "_bottom_right_alignment": True,
    "_alibi_bias": None,
    "_alibi_slopes_require_update": False,
    "_alibi_bias_require_update": False,
}


def _make_unfused_qkv(qkv_layout: str, dtype: torch.dtype, requires_grad: bool = True):
    """Build (q, k, v) tensors matching `qkv_layout`. Returns also the
    extra kwargs (`cu_seqlens_*`, `max_seqlen_*`) that the unfused module
    needs for `thd` layouts (empty dict otherwise)."""
    cfg = _UNFUSED_DPA_CONFIG
    b, s_q, s_kv = cfg["batch_size"], cfg["max_seqlen_q"], cfg["max_seqlen_kv"]
    h, d = cfg["num_heads"], cfg["head_dim"]
    qkv_format = "".join(c for c in qkv_layout.split("_")[0] if c.isalpha())

    extra: dict = {}

    def _separate(shape):
        return tuple(
            torch.randn(shape, dtype=dtype, device="cuda", requires_grad=requires_grad)
            for _ in range(3)
        )

    if qkv_layout == "bshd_bshd_bshd":
        q, k, v = _separate((b, s_q, h, d))
    elif qkv_layout == "sbhd_sbhd_sbhd":
        q, k, v = _separate((s_q, b, h, d))
    elif qkv_layout == "thd_thd_thd":
        # All sequences in the batch have the maximum length; no padding.
        cu = torch.arange(0, (b + 1) * s_q, step=s_q, dtype=torch.int32, device="cuda")
        q, k, v = _separate((b * s_q, h, d))
        extra = dict(
            cu_seqlens_q=cu,
            cu_seqlens_kv=cu,
            max_seqlen_q=s_q,
            max_seqlen_kv=s_kv,
        )
    elif qkv_layout == "bs3hd":
        # Packed: shape (b, s, 3, h, d), q/k/v are views along dim=-3.
        qkv = torch.randn(
            (b, s_q, 3, h, d),
            dtype=dtype,
            device="cuda",
            requires_grad=requires_grad,
        )
        q, k, v = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]
        # q/k/v are non-leaf views; retain their grads so the assertions in
        # the test (`q.grad is not None` etc.) work for packed layouts.
        if requires_grad:
            for t in (q, k, v):
                t.retain_grad()
    elif qkv_layout == "sbh3d":
        # Packed: shape (s, b, h, 3, d), q/k/v are views along dim=-2.
        qkv = torch.randn(
            (s_q, b, h, 3, d),
            dtype=dtype,
            device="cuda",
            requires_grad=requires_grad,
        )
        q, k, v = qkv[:, :, :, 0], qkv[:, :, :, 1], qkv[:, :, :, 2]
        if requires_grad:
            for t in (q, k, v):
                t.retain_grad()
    else:
        raise ValueError(f"Unsupported qkv_layout in test: {qkv_layout}")

    return q, k, v, extra, qkv_format


def _call_unfused(
    module: UnfusedDotProductAttention,
    qkv_layout: str,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    extra: dict,
) -> torch.Tensor:
    return module(
        _EMPTY_ALIBI_CACHE,
        q,
        k,
        v,
        qkv_layout=qkv_layout,
        attn_mask_type="causal",
        **extra,
    )


@pytest.mark.parametrize(
    "qkv_layout",
    [
        "bshd_bshd_bshd",
        "sbhd_sbhd_sbhd",
        "thd_thd_thd",
        "bs3hd",
        "sbh3d",
    ],
)
def test_unfused_dpa_torch_compile(qkv_layout):
    """Compile UnfusedDotProductAttention.forward with
    `torch.compile(fullgraph=True, mode="reduce-overhead")` for several
    qkv layouts.

    - `fullgraph=True` makes the test fail on any graph break inside the
      unfused attention path.
    - `mode="reduce-overhead"` uses the inductor cudagraphs backend, so
      forward+backward are captured into CUDA graphs and replayed on
      subsequent iterations."""
    dtype = torch.bfloat16

    module = _make_unfused_attention(dtype)

    def fn(q, k, v, extra):
        return _call_unfused(module, qkv_layout, q, k, v, extra)

    torch._dynamo.reset()
    compiled = torch.compile(fn, fullgraph=True, mode="reduce-overhead")

    for _ in range(3):
        # Compared against eager rather than only checked for finiteness: a
        # replay reusing stale buffers would pass the latter.
        q, k, v, extra, _ = _make_unfused_qkv(qkv_layout, dtype, requires_grad=True)
        inputs = (q, k, v, extra)
        replayed = _run_and_capture(compiled, inputs, {}, [q, k, v])
        eager = _run_and_capture(fn, inputs, {}, [q, k, v])
        _assert_run_matches(replayed, eager, "unfused", dtype)


# ---------------------------------------------------------------------------
# DotProductAttention under torch.compile
# ---------------------------------------------------------------------------


# Model configurations, described with the same ModelConfig the eager attention
# tests use. Which backends can run each of them is not hardcoded here --
# get_available_attention_backends() answers that, so configurations only one
# backend supports (arbitrary masks, biases, MLA head dims, ...) are covered
# rather than avoided.
def _cfg(
    model_config,
    qkv_format="bshd",
    packed=None,
    interleave_dim=-3,
    share_cu_seqlens=False,
    kv_cache=False,
):
    """A model configuration plus what DotProductAttention is handed it as.

    `packed` is "qkv" or "kv" for the declarative packed inputs, interleaved at
    `interleave_dim`, or None for separate q/k/v. `kv_cache` runs the call as a
    decoding step against an InferenceParams KV cache.
    """
    return dict(
        model_config=model_config,
        qkv_format=qkv_format,
        packed=packed,
        interleave_dim=interleave_dim,
        share_cu_seqlens=share_cu_seqlens,
        kv_cache=kv_cache,
    )


def _packed_layout(qkv_format: str, packed_dim: int, interleave_dim: int) -> str:
    """bshd + 3 @ -3 -> bs3hd; bshd + 2 @ -2 -> bsh2d; as DotProductAttention
    derives it from the declaration."""
    position = len(qkv_format) + interleave_dim + 1
    return qkv_format[:position] + str(packed_dim) + qkv_format[position:]


_DPA_COMPILE_CONFIGS = {
    "self_bshd_causal": _cfg(ModelConfig(2, 128, 4, 64, attn_mask_type="causal")),
    "self_bshd_causal_dropout": _cfg(
        ModelConfig(2, 128, 4, 64, attn_mask_type="causal", dropout_p=0.1)
    ),
    "self_sbhd_no_mask": _cfg(ModelConfig(2, 128, 4, 64, attn_mask_type="no_mask"), "sbhd"),
    "self_bshd_swa": _cfg(ModelConfig(2, 128, 4, 64, attn_mask_type="causal", window_size=(16, 0))),
    "gqa_bshd_causal": _cfg(ModelConfig(2, 128, 8, 64, num_gqa_groups=2, attn_mask_type="causal")),
    "cross_bshd_no_mask": _cfg(
        ModelConfig(2, 128, 4, 64, max_seqlen_kv=256, attn_mask_type="no_mask")
    ),
    "self_bshd_padding_causal": _cfg(ModelConfig(2, 128, 4, 64, attn_mask_type="padding_causal")),
    "self_thd_padding_causal": _cfg(
        ModelConfig(2, 128, 4, 64, attn_mask_type="padding_causal"), "thd"
    ),
    # Self attention naturally passes one cu_seqlens tensor for both q and kv,
    # which flash-attn hands to two inputs of the same autograd.Function.
    "self_thd_shared_cu_seqlens": _cfg(
        ModelConfig(2, 128, 4, 64, attn_mask_type="padding_causal"), "thd", share_cu_seqlens=True
    ),
    "packed_qkv_bs3hd": _cfg(ModelConfig(2, 128, 4, 64, attn_mask_type="causal"), packed="qkv"),
    "packed_qkv_bsh3d": _cfg(
        ModelConfig(2, 128, 4, 64, attn_mask_type="causal"), packed="qkv", interleave_dim=-2
    ),
    "packed_kv_bshd_bs2hd": _cfg(ModelConfig(2, 128, 4, 64, attn_mask_type="causal"), packed="kv"),
    "packed_kv_bshd_bsh2d": _cfg(
        ModelConfig(2, 128, 4, 64, attn_mask_type="causal"), packed="kv", interleave_dim=-2
    ),
    "packed_qkv_bs3hd_singleton": _cfg(
        ModelConfig(1, 1, 1, 64, attn_mask_type="causal"), packed="qkv"
    ),
    "packed_qkv_bsh3d_singleton": _cfg(
        ModelConfig(1, 1, 1, 64, attn_mask_type="causal"), packed="qkv", interleave_dim=-2
    ),
    "packed_kv_bshd_bs2hd_singleton": _cfg(
        ModelConfig(1, 1, 1, 64, attn_mask_type="causal"), packed="kv"
    ),
    "packed_kv_bshd_bsh2d_singleton": _cfg(
        ModelConfig(1, 1, 1, 64, attn_mask_type="causal"), packed="kv", interleave_dim=-2
    ),
    "packed_kv_thd_th2d": _cfg(
        ModelConfig(2, 128, 4, 64, attn_mask_type="padding_causal"),
        "thd",
        packed="kv",
        interleave_dim=-2,
    ),
    # Configurations below are supported by one backend only, or take a code
    # path of their own inside DotProductAttention.
    "alibi_bshd_causal": _cfg(
        ModelConfig(2, 128, 4, 64, attn_mask_type="causal", attn_bias_type="alibi")
    ),
    "post_scale_bias_bshd": _cfg(
        ModelConfig(2, 128, 4, 64, attn_bias_type="post_scale_bias", bias_shape="1hss")
    ),
    "arbitrary_mask_bshd": _cfg(ModelConfig(2, 128, 4, 64, attn_mask_type="arbitrary")),
    "mla_bshd_causal": _cfg(ModelConfig(2, 128, 4, 128, head_dim_v=64, attn_mask_type="causal")),
    "sink_softmax_bshd": _cfg(
        ModelConfig(2, 128, 4, 64, attn_mask_type="causal", softmax_type="off-by-one")
    ),
    # FlashAttention takes a fused sbhd->bshd split for sbh3d with a head
    # dimension of 128 and at least 512 tokens, and a plain transpose otherwise.
    "packed_qkv_sbh3d_fused_split": _cfg(
        ModelConfig(4, 128, 4, 128, attn_mask_type="no_mask"),
        "sbhd",
        packed="qkv",
        interleave_dim=-2,
    ),
    # A decoding step against a KV cache. FlashAttention 2 wants the non-paged
    # cache length divisible by 256.
    "kv_cache_bshd": _cfg(
        ModelConfig(2, 8, 4, 64, max_seqlen_kv=256, attn_mask_type="padding_causal_bottom_right"),
        kv_cache=True,
    ),
}


def _qkv_layout(spec: dict) -> str:
    qkv_format, packed = spec["qkv_format"], spec["packed"]
    if packed is None:
        return "_".join([qkv_format] * 3)
    if packed == "qkv":
        return _packed_layout(qkv_format, 3, spec["interleave_dim"])
    return f"{qkv_format}_{_packed_layout(qkv_format, 2, spec['interleave_dim'])}"


def _make_dpa(spec: dict, dtype: torch.dtype) -> te.DotProductAttention:
    config = spec["model_config"]
    if spec["kv_cache"]:
        # KV caching addresses the cache by layer number, and a decoding step
        # runs in inference mode.
        return (
            te.DotProductAttention(
                num_attention_heads=config.num_heads,
                kv_channels=config.kv_channels,
                num_gqa_groups=config.num_gqa_groups,
                qkv_format=spec["qkv_format"],
                attn_mask_type=config.attn_mask_type,
                layer_number=1,
            )
            .to(dtype=dtype, device="cuda")
            .eval()
        )
    return te.DotProductAttention(
        num_attention_heads=config.num_heads,
        kv_channels=config.kv_channels,
        num_gqa_groups=config.num_gqa_groups,
        attention_dropout=config.dropout_p,
        qkv_format=spec["qkv_format"],
        attn_mask_type=config.attn_mask_type,
        window_size=config.window_size,
        attention_type=config.attn_type,
        softmax_type=config.softmax_type,
    ).to(dtype=dtype, device="cuda")


def _cu_seqlens(seqlens: torch.Tensor) -> torch.Tensor:
    cu = torch.zeros(seqlens.numel() + 1, dtype=torch.int32, device="cuda")
    cu[1:] = torch.cumsum(seqlens, dim=0)
    return cu


def _make_dpa_inputs(spec: dict, dtype: torch.dtype):
    """Build the (args, kwargs) that `DotProductAttention.forward` is called
    with, plus the list of tensors whose gradients the test compares."""
    config = spec["model_config"]
    qkv_format, packed = spec["qkv_format"], spec["packed"]
    b = config.batch_size
    s_q, s_kv = config.max_seqlen_q, config.max_seqlen_kv
    h, g = config.num_heads, config.num_gqa_groups
    d_qk, d_v = config.head_dim_qk, config.head_dim_v
    padded = "padding" in config.attn_mask_type

    kwargs = {}
    if padded:
        # Sequences shorter than the maximum, so the padding mask is not
        # degenerate: with all sequences full it would be all-False, and any
        # difference in how masking is compiled would be invisible.
        seqlens_q = torch.randint(1, s_q, [b], dtype=torch.int32, device="cuda")
        seqlens_kv = (
            seqlens_q
            if config.attn_type == "self"
            else (torch.randint(1, s_kv, [b], dtype=torch.int32, device="cuda"))
        )
        cu_q = _cu_seqlens(seqlens_q)
        cu_kv = cu_q if spec["share_cu_seqlens"] else _cu_seqlens(seqlens_kv)
        kwargs.update(cu_seqlens_q=cu_q, cu_seqlens_kv=cu_kv, max_seqlen_q=s_q, max_seqlen_kv=s_kv)
        t_q, t_kv = int(cu_q[-1]), int(cu_kv[-1])
    else:
        t_q, t_kv = b * s_q, b * s_kv

    def _shape(s, t, heads, head_dim):
        return {
            "bshd": (b, s, heads, head_dim),
            "sbhd": (s, b, heads, head_dim),
            "thd": (t, heads, head_dim),
        }[qkv_format]

    def _randn(shape):
        return torch.randn(shape, dtype=dtype, device="cuda", requires_grad=True)

    if spec["kv_cache"]:
        from collections import OrderedDict
        from transformer_engine.pytorch.attention import InferenceParams

        inference_params = InferenceParams(
            max_batch_size=b,
            max_sequence_length=s_kv,
            num_heads_kv=g,
            head_dim_k=d_qk,
            dtype=dtype,
            qkv_format=qkv_format,
        )
        inference_params.allocate_memory(1)
        inference_params.pre_step(OrderedDict((i, s_q) for i in range(b)))
        qkv = [
            torch.randn(_shape(s_q, t_q, heads, d_qk), dtype=dtype, device="cuda")
            for heads in (h, g, g)
        ]
        # The sequence lengths come from the cache, not from cu_seqlens, and a
        # decoding step has no gradients to compare.
        return tuple(qkv), {"inference_params": inference_params}, []

    if packed is not None:
        # Declarative packed inputs: q/k/v are derived from one buffer by DPA
        # itself, and the layout comes from the declaration -- the only packed
        # layout that torch.compile supports.
        assert h == g and d_qk == d_v, "packed inputs require uniform heads and head dims"
        interleave_dim = spec["interleave_dim"]

        def _packed(seqlen, tokens, packed_dim):
            leading = {
                "bshd": (b, seqlen),
                "sbhd": (seqlen, b),
                "thd": (tokens,),
            }[qkv_format]
            trailing = (packed_dim, h, d_qk) if interleave_dim == -3 else (h, packed_dim, d_qk)
            return _randn(leading + trailing)

        kwargs["qkv_interleave_dim"] = interleave_dim
        if packed == "qkv":
            qkv = _packed(s_q, t_q, 3)
            kwargs["qkv_layer"] = qkv
            grad_tensors, args = [qkv], ()
        else:
            q = _randn(_shape(s_q, t_q, h, d_qk))
            kv = _packed(s_kv, t_kv, 2)
            kwargs["kv_layer"] = kv
            grad_tensors, args = [q, kv], (q,)
    else:
        q = _randn(_shape(s_q, t_q, h, d_qk))
        k = _randn(_shape(s_kv, t_kv, g, d_qk))
        v = _randn(_shape(s_kv, t_kv, g, d_v))
        grad_tensors, args = [q, k, v], (q, k, v)

    if config.attn_mask_type == "arbitrary":
        kwargs["attention_mask"] = torch.zeros(b, 1, s_q, s_kv, dtype=torch.bool, device="cuda")
    if config.attn_bias_type != "no_bias":
        kwargs["core_attention_bias_type"] = config.attn_bias_type
    if config.attn_bias_type == "post_scale_bias":
        kwargs["core_attention_bias"] = torch.randn(1, h, s_q, s_kv, dtype=dtype, device="cuda")

    return args, kwargs, grad_tensors


def _skip_unsupported(spec: dict, backend: str, dtype, inference_params=None) -> None:
    """Skip configurations the backend under test cannot run."""
    available, _, _ = get_available_attention_backends(
        spec["model_config"],
        dtype,
        _qkv_layout(spec),
        inference_params=inference_params,
        is_training=inference_params is None,
    )
    flash_supported, fused_supported, unfused_supported = available
    supported = {
        "flash": flash_supported,
        "fused": fused_supported,
        "unfused": unfused_supported,
    }[backend]
    if not supported:
        pytest.skip(f"the {backend} backend does not support this configuration")


def _force_dpa_backend(monkeypatch, backend: str) -> None:
    """Restrict DotProductAttention to a single backend."""
    from transformer_engine.pytorch.attention.dot_product_attention.dot_product_attention import (
        _attention_backends,
    )
    from transformer_engine.pytorch.attention.dot_product_attention.utils import (
        FlashAttentionUtils,
    )

    if backend == "flash" and not FlashAttentionUtils.is_installed:
        pytest.skip("flash-attn is not installed")

    for name, var in (
        ("flash", "NVTE_FLASH_ATTN"),
        ("fused", "NVTE_FUSED_ATTN"),
        ("unfused", "NVTE_UNFUSED_ATTN"),
    ):
        monkeypatch.setenv(var, "1" if name == backend else "0")
    # Backend selection is cached on the attention params only, so the env vars
    # above are not enough to invalidate it.
    _attention_backends["backend_selection_requires_update"] = True


def _assert_dpa_backend(backend: str) -> None:
    from transformer_engine.pytorch.attention.dot_product_attention.dot_product_attention import (
        _attention_backends,
    )

    assert _attention_backends[f"use_{backend}_attention"], (
        f"expected the {backend} backend to run, selected:"
        f" flash={_attention_backends['use_flash_attention']},"
        f" fused={_attention_backends['use_fused_attention']},"
        f" unfused={_attention_backends['use_unfused_attention']}"
    )


def _assert_matches_eager(actual, expected, backend: str, dtype: torch.dtype) -> None:
    """Assert a compiled result matches the eager one.

    A backend that calls the same kernel either way has to match exactly:
    compiling changes what surrounds it, not its arithmetic. The unfused
    backend is instead built from PyTorch ops, which inductor fuses and
    reassociates; that error scales with the softmax sums rather than with each
    output element, hence an absolute tolerance taken from the tensor's scale.
    """
    if backend != "unfused":
        torch.testing.assert_close(actual, expected, rtol=0.0, atol=0.0)
        return
    tols = dtype_tols(dtype)
    torch.testing.assert_close(
        actual,
        expected,
        rtol=tols["rtol"],
        atol=max(tols["atol"], 1e-3 * expected.abs().max().item()),
    )


def _run_and_capture(fn, args, kwargs, grads):
    """Run `fn` and backward through its output, returning the output and a copy
    of every input gradient.

    The output is cloned because CUDA graphs hand back tensors owned by their
    memory pool, which the next replay overwrites, and the gradients are cleared
    so that the same inputs can be reused for the other run.
    """
    out = fn(*args, **kwargs).clone()
    if grads:
        out.sum().backward()
    torch.cuda.synchronize()
    captured = []
    for tensor in grads:
        assert tensor.grad is not None
        captured.append(tensor.grad.clone())
        tensor.grad = None
    return out, captured


def _assert_run_matches(actual, expected, backend: str, dtype: torch.dtype) -> None:
    """Compare an (output, gradients) pair produced by `_run_and_capture`."""
    (out, out_grads), (ref, ref_grads) = actual, expected
    _assert_matches_eager(out, ref, backend, dtype)
    for out_grad, ref_grad in zip(out_grads, ref_grads):
        _assert_matches_eager(out_grad, ref_grad, backend, dtype)


def _compare_compiled_to_eager(
    module, args, kwargs, grads, monkeypatch, backend: str, dtype: torch.dtype, **compile_kwargs
) -> None:
    """Run the module eagerly and compiled on the same inputs, and compare both
    the output and every input gradient."""
    cpu_rng_state = torch.get_rng_state()
    cuda_rng_state = torch.cuda.get_rng_state()
    eager = _run_and_capture(module, args, kwargs, grads)

    torch._dynamo.reset()
    # Force backend selection to be re-run (and traced) inside the compiled
    # region instead of being served from the cache the eager call populated.
    _force_dpa_backend(monkeypatch, backend)
    # Reuse the eager dropout mask when comparing outputs and gradients.
    torch.set_rng_state(cpu_rng_state)
    torch.cuda.set_rng_state(cuda_rng_state)
    compiled = _run_and_capture(torch.compile(module, **compile_kwargs), args, kwargs, grads)

    _assert_dpa_backend(backend)
    _assert_run_matches(compiled, eager, backend, dtype)


@pytest.mark.parametrize("backend", ["flash", "fused", "unfused"])
@pytest.mark.parametrize("config", _DPA_COMPILE_CONFIGS.keys())
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_dpa_torch_compile(monkeypatch, backend, config, dtype):
    """`DotProductAttention` under `torch.compile(fullgraph=True)` must match
    eager in forward and backward, for every backend that supports the
    configuration.

    `fullgraph=True` makes the test fail on any graph break, so it covers the
    whole module: input unpacking, qkv layout, backend selection and the backend
    itself.
    """
    spec = _DPA_COMPILE_CONFIGS[config]
    module = _make_dpa(spec, dtype)
    args, kwargs, grads = _make_dpa_inputs(spec, dtype)
    _skip_unsupported(spec, backend, dtype, inference_params=kwargs.get("inference_params"))
    _force_dpa_backend(monkeypatch, backend)

    # Inductor uses a different RNG for unfused dropout by default. Keep the
    # eager RNG here so this numerical comparison uses the same dropout mask.
    options = (
        {"fallback_random": True} if backend == "unfused" and spec["model_config"].dropout_p else {}
    )
    _compare_compiled_to_eager(
        module, args, kwargs, grads, monkeypatch, backend, dtype, fullgraph=True, options=options
    )


@pytest.mark.parametrize("backend", ["flash", "fused", "unfused"])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize(
    "options, use_rope",
    [
        pytest.param({}, False, id="default"),
        pytest.param(dict(input_layernorm=True), False, id="layernorm"),
        pytest.param(dict(fuse_qkv_params=True), False, id="packed_h3d"),
        pytest.param(
            dict(fuse_qkv_params=True, qkv_weight_interleaved=False), False, id="packed_3hd"
        ),
        pytest.param(dict(num_gqa_groups=2), False, id="gqa"),
        pytest.param(dict(num_gqa_groups=2, fuse_qkv_params=True), True, id="gqa_rope"),
        pytest.param(dict(input_layernorm=True, rotary_pos_interleaved=True), True, id="rope"),
        pytest.param(dict(attention_type="cross"), False, id="cross"),
        pytest.param(
            dict(attention_type="cross", input_layernorm=True, fuse_qkv_params=True),
            True,
            id="cross_rope",
        ),
        pytest.param(
            dict(
                input_layernorm=True,
                normalization="RMSNorm",
                return_layernorm_output=True,
                return_bias=True,
            ),
            False,
            id="outputs",
        ),
    ],
)
@pytest.mark.parametrize("qkv_format", ["sbhd", "bshd"])
def test_mha_torch_compile(monkeypatch, backend, dtype, options, use_rope, qkv_format):
    _check_mha_compile(monkeypatch, backend, dtype, options, use_rope, qkv_format)


@pytest.mark.parametrize("backend", ["flash", "fused", "unfused"])
@pytest.mark.parametrize(
    "dtype, qkv_format, options, use_rope",
    [
        pytest.param(
            torch.bfloat16,
            "sbhd",
            dict(qk_norm_type="LayerNorm"),
            False,
            id="layernorm",
        ),
        pytest.param(
            torch.float16,
            "bshd",
            dict(qk_norm_type="LayerNorm", qk_norm_before_rope=True, fuse_qkv_params=True),
            True,
            id="layernorm_before_rope",
        ),
        pytest.param(
            torch.bfloat16,
            "bshd",
            dict(
                qk_norm_type="RMSNorm",
                qk_norm_before_rope=True,
                num_gqa_groups=2,
                fuse_qkv_params=True,
            ),
            True,
            id="rmsnorm_gqa_before_rope",
        ),
        pytest.param(
            torch.float16,
            "sbhd",
            dict(
                qk_norm_type="RMSNorm",
                attention_type="cross",
                input_layernorm=True,
                normalization="RMSNorm",
            ),
            False,
            id="rmsnorm_cross",
        ),
        pytest.param(
            torch.bfloat16,
            "sbhd",
            dict(qk_norm_type="L2Normalization", fuse_qkv_params=True),
            False,
            id="l2norm",
        ),
        pytest.param(
            torch.float16,
            "bshd",
            dict(
                qk_norm_type="L2Normalization",
                qk_norm_before_rope=True,
                num_gqa_groups=2,
                attention_type="cross",
            ),
            True,
            id="l2norm_gqa_cross_before_rope",
        ),
    ],
)
def test_mha_qk_norm_torch_compile(monkeypatch, backend, dtype, qkv_format, options, use_rope):
    _check_mha_compile(monkeypatch, backend, dtype, options, use_rope, qkv_format)


@pytest.mark.parametrize("backend", ["flash", "fused", "unfused"])
@pytest.mark.parametrize("training", [True, False])
def test_mha_torch_compile_cudagraphs(monkeypatch, backend, training):
    if counters is None:
        pytest.skip("Dynamo counters are unavailable")
    counters.clear()
    _check_mha_compile(
        monkeypatch,
        backend,
        torch.bfloat16,
        dict(input_layernorm=True, fuse_qkv_params=True, qk_norm_type="RMSNorm"),
        True,
        "bshd",
        mode="reduce-overhead",
        training=training,
    )
    assert not counters["inductor"]["cudagraph_skips"], "inductor skipped CUDA graphs"


def _check_mha_compile(
    monkeypatch,
    backend,
    dtype,
    options,
    use_rope,
    qkv_format,
    mode="default",
    training=True,
):
    torch.manual_seed(1234)
    torch._dynamo.reset()
    _force_dpa_backend(monkeypatch, backend)
    module = te.MultiheadAttention(
        256,
        4,
        attention_dropout=0.0,
        params_dtype=dtype,
        device="cuda",
        qkv_format=qkv_format,
        attn_mask_type="no_mask" if options.get("attention_type") == "cross" else "causal",
        **options,
    ).train(training)
    shape = (32, 2, 256) if qkv_format == "sbhd" else (2, 32, 256)
    inp = torch.randn(shape, device="cuda", dtype=dtype, requires_grad=training)
    kwargs = {}
    grad_tensors = [inp, *module.parameters()] if training else []
    if options.get("attention_type") == "cross":
        enc_shape = (48, 2, 256) if qkv_format == "sbhd" else (2, 48, 256)
        encoder = torch.randn(enc_shape, device="cuda", dtype=dtype, requires_grad=training)
        kwargs["encoder_output"] = encoder
        if training:
            grad_tensors.append(encoder)
    if use_rope:
        kwargs["rotary_pos_emb"] = te.RotaryPositionEmbedding(
            64, rotary_percent=0.5, interleaved=options.get("rotary_pos_interleaved", False)
        )(48)
    compiled = torch.compile(module, fullgraph=True, mode=mode)

    def run(fn, output_grads=None):
        with torch.set_grad_enabled(training):
            outputs = fn(inp, **kwargs)
        if isinstance(outputs, torch.Tensor):
            outputs = (outputs,)
        if training:
            if output_grads is None:
                output_grads = tuple(torch.randn_like(t) for t in outputs)
            torch.autograd.backward(outputs, output_grads)
        captured = [t.detach().clone() for t in outputs]
        for tensor in grad_tensors:
            assert tensor.grad is not None
            captured.append(tensor.grad.clone())
            tensor.grad = None
        return captured, output_grads

    # Compile the cold module, then exercise replay with changed inputs and weights.
    for _ in range(3):
        torch.compiler.cudagraph_mark_step_begin()
        actual, output_grads = run(compiled)
        _assert_dpa_backend(backend)
        expected, _ = run(module, output_grads)
        for result, reference in zip(actual, expected):
            torch.testing.assert_close(result, reference, **dtype_tols(dtype))
        with torch.no_grad():
            inp.copy_(torch.randn_like(inp))
            for parameter in module.parameters():
                parameter.add_(0.001)


def test_dpa_torch_compile_fused_op_unavailable(monkeypatch):
    """Without the fused attention custom op, FusedAttention is an eager island
    and everything around it is compiled: DotProductAttention traces up to the
    backend call, breaks the graph there and resumes afterwards. What crosses
    that break has to survive it -- the sub-backend enum did not, and reached
    cuDNN as the function that produced it."""
    from transformer_engine.pytorch.attention.dot_product_attention import backends

    dtype = torch.bfloat16
    spec = _DPA_COMPILE_CONFIGS["self_bshd_causal"]
    _skip_unsupported(spec, "fused", dtype)
    _force_dpa_backend(monkeypatch, "fused")
    monkeypatch.setattr(backends, "_fused_attn_op", None)

    module = _make_dpa(spec, dtype)
    args, kwargs, grads = _make_dpa_inputs(spec, dtype)
    # No fullgraph: the graph break at the eager island is the point here.
    with pytest.warns(UserWarning, match="Falling back to eager execution"):
        _compare_compiled_to_eager(module, args, kwargs, grads, monkeypatch, "fused", dtype)


@pytest.mark.parametrize("backend", ["flash", "fused", "unfused"])
@pytest.mark.parametrize(
    "config",
    ["self_bshd_causal", "kv_cache_bshd", "packed_qkv_bsh3d", "packed_kv_bshd_bsh2d"],
)
def test_dpa_torch_compile_cudagraphs(monkeypatch, backend, config):
    """`mode="reduce-overhead"`: forward and backward of DotProductAttention
    are captured into CUDA graphs and replayed on subsequent iterations."""
    dtype = torch.bfloat16
    spec = _DPA_COMPILE_CONFIGS[config]
    module = _make_dpa(spec, dtype)
    _, kwargs, _ = _make_dpa_inputs(spec, dtype)
    # Before forcing the backend: probing the available backends re-runs the
    # selection and would otherwise be cached over the forced one.
    _skip_unsupported(spec, backend, dtype, inference_params=kwargs.get("inference_params"))
    _force_dpa_backend(monkeypatch, backend)

    torch._dynamo.reset()
    counters.clear()
    compiled = torch.compile(module, fullgraph=True, mode="reduce-overhead")

    for _ in range(3):
        # Fresh inputs every iteration: a replay that reuses stale buffers would
        # still produce finite values and non-None gradients, so only comparing
        # against eager catches it.
        args, kwargs, grads = _make_dpa_inputs(spec, dtype)
        replayed = _run_and_capture(compiled, args, kwargs, grads)
        eager = _run_and_capture(module, args, kwargs, grads)
        _assert_run_matches(replayed, eager, backend, dtype)
    _assert_dpa_backend(backend)
    # Without this, inductor declining to capture -- a mutated input, a CPU
    # scalar -- would leave the test passing while measuring nothing.
    assert not counters["inductor"]["cudagraph_skips"], "inductor skipped CUDA graphs"


@pytest.mark.parametrize("backend", ["flash", "fused", "unfused"])
@pytest.mark.parametrize("paged", [False, True], ids=["non_paged", "paged"])
@pytest.mark.parametrize("cuda_graphs", [False, True], ids=["default", "cudagraphs"])
def test_dpa_torch_compile_kv_cache_decoding(monkeypatch, backend, paged, cuda_graphs):
    """Generation against a KV cache, one prefill and three single-token steps.

    The cache carries state from one step to the next, so a step that updates it
    wrongly is only visible in the step after -- hence comparing every step, and
    a cache of its own for each of the two runs.
    """
    from collections import OrderedDict
    from transformer_engine.pytorch.attention import InferenceParams

    dtype = torch.bfloat16
    spec = _DPA_COMPILE_CONFIGS["kv_cache_bshd"]
    config = spec["model_config"]
    b, ctx_len = config.batch_size, config.max_seqlen_q
    h, g, d = config.num_heads, config.num_gqa_groups, config.head_dim_qk

    def make_cache():
        kwargs = dict(
            max_batch_size=b,
            max_sequence_length=config.max_seqlen_kv,
            num_heads_kv=g,
            head_dim_k=d,
            dtype=dtype,
            qkv_format=spec["qkv_format"],
        )
        if paged:
            # One page per sequence, and FlashAttention 2 wants it divisible by 256.
            kwargs.update(is_paged=True, page_size=config.max_seqlen_kv, total_num_pages=b)
        inference_params = InferenceParams(**kwargs)
        inference_params.allocate_memory(1)
        return inference_params

    _skip_unsupported(spec, backend, dtype, inference_params=make_cache())

    gen = torch.Generator(device="cuda").manual_seed(1234)
    steps = [
        [
            torch.randn(b, seqlen, heads, d, device="cuda", dtype=dtype, generator=gen)
            for heads in (h, g, g)
        ]
        for seqlen in (ctx_len, 1, 1, 1)
    ]

    _force_dpa_backend(monkeypatch, backend)
    module = _make_dpa(spec, dtype)

    def generate(fn):
        inference_params = make_cache()
        outputs = []
        with torch.no_grad():
            for args in steps:
                inference_params.pre_step(OrderedDict((i, args[0].shape[1]) for i in range(b)))
                _force_dpa_backend(monkeypatch, backend)
                # Cloned because a CUDA graph replay overwrites what it returned.
                outputs.append(fn(*args, inference_params=inference_params).clone())
        return outputs

    eager = generate(module)

    torch._dynamo.reset()
    counters.clear()
    compile_kwargs = {"mode": "reduce-overhead"} if cuda_graphs else {}
    compiled = generate(torch.compile(module, fullgraph=True, **compile_kwargs))

    _assert_dpa_backend(backend)
    for out, ref in zip(compiled, eager):
        _assert_matches_eager(out, ref, backend, dtype)
    if cuda_graphs:
        assert not counters["inductor"]["cudagraph_skips"], "inductor skipped CUDA graphs"


@pytest.mark.skipif(not fp8_available, reason=reason_for_no_fp8)
@pytest.mark.parametrize("fp8_attention", [False, True], ids=["fp8_gemms_only", "fp8_attention"])
def test_dpa_torch_compile_fp8(monkeypatch, fp8_attention):
    """FP8 attention is not supported on the compiled path and falls back to
    eager. FP8 elsewhere in the model with attention in high precision -- the
    common training setup -- must stay compiled."""
    dtype = torch.bfloat16
    spec = _DPA_COMPILE_CONFIGS["self_bshd_causal"]
    _force_dpa_backend(monkeypatch, "unfused")

    module = _make_dpa(spec, dtype)
    args, kwargs, _ = _make_dpa_inputs(spec, dtype)
    fp8_recipe = recipe.DelayedScaling(fp8_dpa=fp8_attention)

    def fn(*args, **kwargs):
        with te.autocast(enabled=True, recipe=fp8_recipe):
            return module(*args, **kwargs)

    torch._dynamo.reset()
    _force_dpa_backend(monkeypatch, "unfused")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            torch.compile(fn)(*args, **kwargs)
        except Exception:  # pylint: disable=broad-except
            # FP8 attention is not available on every device; what matters here
            # is which path was taken, which the warning below reports.
            pass
        fell_back = any("Falling back to eager" in str(w.message) for w in caught)

    assert fell_back == fp8_attention


def _packed_views_inputs(spec, dtype, interleave_dim=-3):
    """Packed q/k/v handed over as plain views, without declaring the packing."""
    config = spec["model_config"]
    b, s = config.batch_size, config.max_seqlen_q
    h, d = config.num_heads, config.head_dim_qk
    shape = (b, s, 3, h, d) if interleave_dim == -3 else (b, s, h, 3, d)
    qkv = torch.randn(shape, dtype=dtype, device="cuda", requires_grad=True)
    q, k, v = [qkv.select(interleave_dim, i) for i in range(3)]
    return (q, k, v), {}, [qkv]


def _thd_without_max_seqlen_inputs(spec, dtype):
    """thd inputs that leave max_seqlen to be derived from cu_seqlens."""
    args, kwargs, grads = _make_dpa_inputs(spec, dtype)
    del kwargs["max_seqlen_q"], kwargs["max_seqlen_kv"]
    return args, kwargs, grads


_EAGER_FALLBACK_CASES = {
    # name: (config name, input builder)
    "packed_views_bs3hd": (
        "self_bshd_causal",
        lambda spec, dtype: _packed_views_inputs(spec, dtype, -3),
    ),
    "packed_views_bsh3d": (
        "self_bshd_causal",
        lambda spec, dtype: _packed_views_inputs(spec, dtype, -2),
    ),
    "thd_without_max_seqlen": ("self_thd_padding_causal", _thd_without_max_seqlen_inputs),
}


@pytest.mark.parametrize("backend", ["flash", "fused", "unfused"])
@pytest.mark.parametrize("case", _EAGER_FALLBACK_CASES.keys())
def test_dpa_torch_compile_eager_fallback(monkeypatch, backend, case):
    """Calls that cannot be traced run as an eager island instead, with a
    warning: recognizing packed q/k/v takes the data pointers dynamo cannot
    read, and deriving max_seqlen off cu_seqlens is a device synchronization.
    Both keep working, and both are avoidable -- by declaring the packing via
    qkv_layer/kv_layer, or by passing max_seqlen."""
    dtype = torch.bfloat16
    config_name, make_inputs = _EAGER_FALLBACK_CASES[case]
    spec = _DPA_COMPILE_CONFIGS[config_name]
    _skip_unsupported(spec, backend, dtype)
    _force_dpa_backend(monkeypatch, backend)

    module = _make_dpa(spec, dtype)
    args, kwargs, grads = make_inputs(spec, dtype)

    eager = _run_and_capture(module, args, kwargs, grads)

    torch._dynamo.reset()
    _force_dpa_backend(monkeypatch, backend)
    with pytest.warns(UserWarning, match="Falling back to eager execution"):
        fell_back = _run_and_capture(torch.compile(module), args, kwargs, grads)
    _assert_run_matches(fell_back, eager, backend, dtype)

    # The same eager island is an error when the user asked for a full graph.
    torch._dynamo.reset()
    _force_dpa_backend(monkeypatch, backend)
    with pytest.raises(Exception, match="torch.compiler.disable"):
        torch.compile(module, fullgraph=True)(*args, **kwargs)


# ---------------------------------------------------------------------------
# get_attention_backend under torch.compile
# ---------------------------------------------------------------------------


# Scalars in AttentionParams must stay concrete: assume_constant_result cannot
# convert symbolic scalars (dynamo's automatic dynamic would make changed ints
# symbolic on recompilation), so pin them static explicitly.
@torch._dynamo.config.patch(specialize_int=True, specialize_float=True, recompile_limit=32)
def test_get_attention_backend_traceable(monkeypatch):
    """get_attention_backend must trace under torch.compile(fullgraph=True)
    without graph breaks. The compiled selection must stay consistent with
    eager when NVTE_* env vars flip (dynamo guards on os.environ) and when
    attention params change, and the baked Python get_fused_attn_backend result
    must drive the selection."""
    from transformer_engine.pytorch.attention.dot_product_attention import utils as dpa_utils
    from transformer_engine.pytorch.cpp_extensions import fused_attn

    def fn(x, params):
        (
            use_flash_attention,
            _,
            use_fused_attention,
            fused_attention_backend,
            use_unfused_attention,
            _,
        ) = dpa_utils.get_attention_backend(params)
        # Encode the full selection (enabled backends + fused sub-backend) in
        # the tensor value: without a tensor op dynamo skips the frame entirely
        # (nothing gets compiled or guarded), and the output makes compiled vs
        # eager selection directly comparable.
        return (
            x
            + (1 if use_flash_attention else 0)
            + (2 if use_fused_attention else 0)
            + (4 if use_unfused_attention else 0)
            + (8 * int(fused_attention_backend) if fused_attention_backend is not None else 0)
        )

    # Dynamo only guards os.environ entries that exist at trace time (reads of
    # absent keys are not guarded yet), so set the vars explicitly.
    for env_var, value in (
        ("NVTE_FLASH_ATTN", "1"),
        ("NVTE_FUSED_ATTN", "1"),
        ("NVTE_UNFUSED_ATTN", "1"),
        ("NVTE_FP8_DPA_BWD", "1"),
        ("NVTE_DPA_FP8CS_O_in_F16", "1"),
        ("NVTE_DPA_FP8_RECIPE", ""),
        ("NVTE_UnfusedDPA_Emulate_FP8", "0"),
    ):
        monkeypatch.setenv(env_var, value)

    torch._dynamo.reset()
    compiled = torch.compile(fn, fullgraph=True)
    x = torch.zeros(8, device="cuda")
    params = dpa_utils.AttentionParams()

    torch.testing.assert_close(compiled(x, params), fn(x, params))

    # Flip env vars one by one: the compiled function must recompile (guards
    # on os.environ) and keep matching eager.
    for env_var in ("NVTE_FUSED_ATTN", "NVTE_UNFUSED_ATTN", "NVTE_FLASH_ATTN"):
        monkeypatch.setenv(env_var, "0")
        torch.testing.assert_close(compiled(x, params), fn(x, params))
        monkeypatch.setenv(env_var, "1")

    # FP8 attention (fp8_dpa recipe): covers the FP8-only branch (run_config
    # env reads, recipe filters, get_fp8_te_dtype). Flipping an FP8-only env
    # var (emulation enables UnfusedDotProductAttention) must recompile too.
    fp8_params = dpa_utils.AttentionParams(
        fp8=True, fp8_meta={"recipe": recipe.DelayedScaling(fp8_dpa=True)}
    )
    torch.testing.assert_close(compiled(x, fp8_params), fn(x, fp8_params))
    monkeypatch.setenv("NVTE_UnfusedDPA_Emulate_FP8", "1")
    torch.testing.assert_close(compiled(x, fp8_params), fn(x, fp8_params))
    monkeypatch.setenv("NVTE_UnfusedDPA_Emulate_FP8", "0")

    # Changing attention params (ints, layout string, dtype) must recompile
    # and keep matching eager, still with no graph break.
    for changed_params in (
        dpa_utils.AttentionParams(head_dim_qk=128, head_dim_v=128),
        dpa_utils.AttentionParams(max_seqlen_q=512, max_seqlen_kv=512),
        dpa_utils.AttentionParams(qkv_layout="bshd_bshd_bshd"),
        dpa_utils.AttentionParams(qkv_dtype=torch.float16),
    ):
        torch.testing.assert_close(compiled(x, changed_params), fn(x, changed_params))

    # The baked probe result must drive the selection: report no fused
    # sub-backend and expect UnfusedDotProductAttention (flash disabled, so the
    # outcome is deterministic). Use a fresh frame: already-compiled frames
    # keep the previously baked constant (assume_constant_result installs no
    # guard on the wrapped function).
    monkeypatch.setenv("NVTE_FLASH_ATTN", "0")
    monkeypatch.setattr(
        fused_attn,
        "get_fused_attn_backend",
        lambda _config: (dpa_utils.FusedAttnBackend.No_Backend, "disabled by test"),
    )

    def fn_no_backend(x, params):
        return fn(x, params)

    compiled_no_backend = torch.compile(fn_no_backend, fullgraph=True)
    torch.testing.assert_close(compiled_no_backend(x, params), x + 4.0)


# ---------------------------------------------------------------------------
# Value-opaque quantizers
# ---------------------------------------------------------------------------


def _mxfp8(dtype=te.DType.kFloat8E4M3):
    return MXFP8Quantizer(fp8_dtype=dtype)


def _blockwise(force_pow_2_scales=True):
    return Float8BlockQuantizer(
        fp8_dtype=te.DType.kFloat8E4M3,
        rowwise=True,
        columnwise=True,
        force_pow_2_scales=force_pow_2_scales,
    )


def _current_scaling(amax_epsilon=0.0):
    return Float8CurrentScalingQuantizer(
        fp8_dtype=te.DType.kFloat8E4M3,
        device=torch.device("cpu"),
        amax_epsilon=amax_epsilon,
    )


def _nvfp4(with_rht=True):
    # Default with_rht=True so the quantize round-trip below exercises the
    # derived ``rht_matrix`` tensor (the field most likely to be dropped on
    # value-key reconstruction). Post-RHT amax is required by the kernel
    # whenever RHT is on (pre-RHT amax is unsupported).
    return NVFP4Quantizer(
        fp4_dtype=te.DType.kFloat4E2M1,
        rowwise=True,
        columnwise=True,
        with_rht=with_rht,
        with_post_rht_amax=with_rht,
    )


def _hw_available(quantizer):
    """Whether this HW can actually run the quantize kernel for *quantizer*."""
    if isinstance(quantizer, MXFP8Quantizer):
        return mxfp8_available
    if isinstance(quantizer, NVFP4Quantizer):
        return nvfp4_available
    if isinstance(quantizer, Float8BlockQuantizer):
        return fp8_block_scaling_available
    return fp8_available  # Float8CurrentScalingQuantizer


_VALUE_QUANTIZERS = [
    pytest.param(_mxfp8, id="mxfp8"),
    pytest.param(_blockwise, id="float8_blockwise"),
    pytest.param(_current_scaling, id="float8_current_scaling"),
    pytest.param(
        _nvfp4,
        id="nvfp4",
        marks=pytest.mark.skipif(
            not torch.cuda.is_available(),
            reason="NVFP4Quantizer requires CUDA to construct",
        ),
    ),
]


@pytest.mark.parametrize("factory", _VALUE_QUANTIZERS)
def test_quantizer_value_object(factory):
    """Value semantics + ``__fx_repr__`` round-trip via the production FX path."""
    a = factory()

    # ``__fx_repr__`` (used by torch.compile codegen) rebuilds an equal object.
    repr_str, globals_ = a.__fx_repr__()
    rebuilt = eval(repr_str, dict(globals_))  # pylint: disable=eval-used
    assert rebuilt == a and rebuilt is not a
    assert hash(rebuilt) == hash(a)
    assert rebuilt.dtype is a.dtype
    if hasattr(a, "scale_dtype"):
        assert rebuilt.scale_dtype is a.scale_dtype
    # The deprecated amax-reduction group is never part of the value.
    assert getattr(rebuilt, "amax_reduction_group", None) is None

    # The rebuilt quantizer must also *behave* identically, not just compare
    # equal: equality only looks at the value key, so a field the kernel needs
    # but that is absent from the key (e.g. NVFP4's derived ``rht_matrix``) would
    # slip through the checks above and only blow up at quantize time. Run the
    # real quantize kernel on both and require bit-exact results.
    if _hw_available(a):
        x = torch.randn(128, 256, dtype=torch.bfloat16, device="cuda")
        torch.testing.assert_close(rebuilt(x).dequantize(), a(x).dequantize(), rtol=0.0, atol=0.0)


def test_value_quantizer_rejects_process_group():
    """A value quantizer holding a live ProcessGroup must refuse to be turned
    into a value key / FX constant (raise), not silently drop the group."""
    import torch.distributed as dist  # pylint: disable=import-outside-toplevel

    created = not dist.is_initialized()
    if created:
        dist.init_process_group(backend="gloo", store=dist.HashStore(), rank=0, world_size=1)
    try:
        q = MXFP8Quantizer(fp8_dtype=te.DType.kFloat8E4M3)
        q.amax_reduction_group = dist.group.WORLD
        # Every value-materialization path must reject it (hash, eq, __fx_repr__).
        with pytest.raises(TypeError):
            hash(q)
        with pytest.raises(TypeError):
            q.__fx_repr__()
    finally:
        if created:
            dist.destroy_process_group()


if _opaque_available:
    # A minimal custom op taking a tensor and a value-opaque quantizer that
    # quantizes + dequantizes inside it, one per production quantizer class.
    # ``test_quantizer_value_object_fullgraph`` drives this under
    # ``torch.compile(fullgraph=True)`` so the quantizer is used *inside* the
    # graph -- proving the opaque-type registration took effect (a graph break
    # would make ``fullgraph=True`` raise).
    _qdq_lib = torch.library.Library("test_te_qdq", "DEF")
    _QDQ_OPS = {}
    for _qcls in (
        MXFP8Quantizer,
        Float8BlockQuantizer,
        Float8CurrentScalingQuantizer,
        NVFP4Quantizer,
    ):
        _op = f"qdq_{_qcls.__name__}"
        _qdq_lib.define(f"{_op}(Tensor x, {get_opaque_type_name(_qcls)} q) -> Tensor")

        @torch.library.impl(f"test_te_qdq::{_op}", "CompositeExplicitAutograd", lib=_qdq_lib)
        def _qdq_impl(x, q):
            return q(x).dequantize()

        @torch.library.register_fake(f"test_te_qdq::{_op}", lib=_qdq_lib)
        def _qdq_fake(x, q):
            return torch.empty_like(x)

        _QDQ_OPS[_qcls] = getattr(torch.ops.test_te_qdq, _op)


@pytest.mark.skipif(
    not _opaque_available,
    reason="torch opaque object API not available",
)
@pytest.mark.parametrize("factory", _VALUE_QUANTIZERS)
def test_quantizer_value_object_fullgraph(factory):
    """Quantizer is usable *inside* a torch.compile(fullgraph=True) graph.

    A custom op quantizes+dequantizes with the (opaque value) quantizer; the
    compiled result must match eager. ``fullgraph=True`` raises on any graph
    break, so this proves the opaque-type registration actually took effect --
    unlike merely passing the quantizer through.
    """
    q = factory()
    if not _hw_available(q):
        pytest.skip("format not supported on this HW")

    op = _QDQ_OPS[type(q)]
    x = torch.randn(128, 256, dtype=torch.bfloat16, device="cuda")

    def fn(inp):
        return op(inp, q)

    ref = fn(x)
    torch._dynamo.reset()
    out = torch.compile(fn, fullgraph=True)(x)
    torch.testing.assert_close(out, ref, rtol=0.0, atol=0.0)


# ---------------------------------------------------------------------------
# torch.compile-traceable allocation primitives + TensorSpec
# ---------------------------------------------------------------------------


# (factory, logical shape) -- shapes respect MXFP8 (mult. of 32) / blockwise (128)
# / NVFP4 (mult. of 16) constraints.
# Format support is gated at runtime, in the tests that run a kernel; the rest is
# pure Python and works on any HW.
_SPEC_QUANTIZERS = [
    pytest.param(_current_scaling, (4, 8), id="fp8_current_scaling"),
    pytest.param(_mxfp8, (64, 128), id="mxfp8"),
    pytest.param(_blockwise, (128, 256), id="fp8_blockwise"),
    pytest.param(_nvfp4, (64, 128), id="nvfp4"),
]


def _build_from_primitives(quantizer, shape, dtype, device="cpu"):
    """Assemble a quantized tensor straight from the quantizer primitives:
    ``alloc_tensors`` (inner tensors) + ``create_metadata`` (ctx) + the storage's
    ``__tensor_unflatten__`` -- i.e. exactly what ``TensorSpec.create_tensor``
    does, but without going through :class:`TensorSpec`.
    """
    names = tuple(quantizer.inner_tensor_specs(shape))
    ctx = quantizer.create_metadata(shape, dtype=dtype)
    allocated = quantizer.alloc_tensors(shape, device=device)
    inner_tensors = {name: allocated[name] for name in names}
    storage_cls = ctx["cls"]
    # Row-major (contiguous) outer stride for ``__tensor_unflatten__``; ``meta``
    # device computes it without allocating storage.
    outer_stride = torch.empty(tuple(shape), device="meta").stride()
    return storage_cls.__tensor_unflatten__(inner_tensors, ctx, tuple(shape), outer_stride)


def _signature(tensor, names):
    """Comparable shape/dtype fingerprint of a tensor and its inner tensors."""
    sig = {"__shape__": tuple(tensor.shape), "__dtype__": tensor.dtype}
    for name in names:
        inner = getattr(tensor, name)
        sig[name] = (tuple(inner.shape), inner.dtype)
    return sig


def _skip_if_dequantize_unsupported(q):
    """Skip when this HW can't run ``dequantize()`` for the quantizer's format.

    ``dequantize()`` runs the real kernel on CUDA, so each format has its own
    availability gate (mirrors the ``is_*_available`` checks in test_numerics).
    """
    if isinstance(q, MXFP8Quantizer):
        if not mxfp8_available:
            pytest.skip(reason_for_no_mxfp8)
    elif isinstance(q, NVFP4Quantizer):
        if not nvfp4_available:
            pytest.skip(reason_for_no_nvfp4)
    elif isinstance(q, Float8BlockQuantizer):
        if not fp8_block_scaling_available:
            pytest.skip(reason_for_no_fp8_block_scaling)
    elif not fp8_available:  # Float8 current scaling
        pytest.skip(reason_for_no_fp8)


# ----- Quantizer primitives -----


@pytest.mark.parametrize("factory, shape", _SPEC_QUANTIZERS)
def test_alloc_tensors_fake(factory, shape):
    """``alloc_tensors`` produces FakeTensors with the described shapes/dtypes."""
    q = factory()
    specs = q.inner_tensor_specs(shape)
    with FakeTensorMode():
        alloc = q.alloc_tensors(shape, device="cpu")
    assert set(alloc) == set(specs)
    for name, (spec_shape, spec_dtype) in specs.items():
        assert isinstance(alloc[name], FakeTensor)
        assert tuple(alloc[name].shape) == tuple(spec_shape)
        assert alloc[name].dtype == spec_dtype


@pytest.mark.parametrize("factory, shape", _SPEC_QUANTIZERS)
@pytest.mark.parametrize("dtype_as_int", [False, True], ids=["enum", "integer"])
def test_storage_flatten_unflatten_roundtrip(factory, shape, dtype_as_int):
    """Storage flatten/unflatten round-trips with enum or integer dtype metadata.

    Build a tensor from ``alloc_tensors`` + ``create_metadata``, flatten it, then
    unflatten and verify shape/dtype and every inner buffer match before vs after.
    """
    q = factory()
    _skip_if_dequantize_unsupported(q)

    tensor = _build_from_primitives(q, shape, torch.bfloat16)
    names = tuple(q.inner_tensor_specs(shape))
    # Fill inner tensors with deterministic data (empty() may contain NaNs) so
    # the round-trip can be checked by value via dequantize().
    for name in names:
        inner = getattr(tensor, name)
        inner.copy_(torch.arange(inner.numel(), device=inner.device).reshape(inner.shape))
    before = _signature(tensor, names)
    expected = tensor.dequantize()

    flat_names, flat_ctx = tensor.__tensor_flatten__()
    assert set(flat_names) == set(names)
    dtype_kwargs = {
        name: value
        for name, value in flat_ctx["nontensor_kwargs"].items()
        if isinstance(value, te.DType)
    }
    assert dtype_kwargs
    if dtype_as_int:
        flat_ctx["nontensor_kwargs"].update(
            {name: int(value) for name, value in dtype_kwargs.items()}
        )
    inner = {name: getattr(tensor, name) for name in flat_names}
    rebuilt = type(tensor).__tensor_unflatten__(
        inner, flat_ctx, tuple(tensor.shape), tensor.stride()
    )

    assert isinstance(rebuilt, QuantizedTensor)
    assert _signature(rebuilt, flat_names) == before
    for name, expected_dtype in dtype_kwargs.items():
        assert rebuilt.get_metadata()[name] is expected_dtype
    # The reconstructed tensor dequantizes to the same values.
    torch.testing.assert_close(rebuilt.dequantize(), expected, atol=0, rtol=0, equal_nan=True)


_USAGE_COMBOS = [
    pytest.param(True, True, id="rowwise_columnwise"),
    pytest.param(True, False, id="rowwise_only"),
    pytest.param(False, True, id="columnwise_only"),
]


@pytest.mark.parametrize("factory, shape", _SPEC_QUANTIZERS)
@pytest.mark.parametrize("rowwise, columnwise", _USAGE_COMBOS)
@pytest.mark.parametrize("internal", [False, True], ids=["wrapper", "internal"])
def test_python_alloc_matches_cpp_make_empty(factory, shape, rowwise, columnwise, internal):
    """Pure-Python allocation is interchangeable with the C++ allocation.

    Builds the same quantized tensor twice: via ``Quantizer.make_empty``
    (``tex.create_empty_quantized_tensor``, the C++ path) and via the Python
    primitives ``inner_tensor_specs`` + ``create_metadata`` + ``alloc_tensors``
    + ``__tensor_unflatten__`` (exactly what ``TensorSpec.create_tensor``
    does). Checks:

    * structural parity -- same concrete class, buffer set, per-buffer
      shape/dtype/device, logical shape/dtype and flatten context;
    * functional parity -- the real C++ quantize kernel writes bit-identical
      results into the Python-allocated inner tensors as into the C++-allocated
      ones, proving the Python buffer description matches the layout
      (padding/alignment) the kernels expect.
    """

    # Two independent, identically-configured quantizers so no state can leak
    # between the two allocation paths.
    def make_quantizer():
        q = factory()
        q.set_usage(rowwise=rowwise, columnwise=columnwise)
        q.internal = internal
        return q

    q_ref = make_quantizer()
    if not _hw_available(q_ref):
        pytest.skip("format not supported on this HW")
    q_py = make_quantizer()

    ref = q_ref.make_empty(shape, dtype=torch.bfloat16, device="cuda")
    py = _build_from_primitives(q_py, shape, torch.bfloat16, device="cuda")

    # --- Structural parity ---
    assert type(py) is type(ref)
    ref_names, ref_ctx = ref.__tensor_flatten__()
    py_names, py_ctx = py.__tensor_flatten__()
    assert set(py_names) == set(ref_names)
    for name in ref_names:
        ref_inner, py_inner = getattr(ref, name), getattr(py, name)
        assert tuple(py_inner.shape) == tuple(ref_inner.shape), name
        assert py_inner.dtype == ref_inner.dtype, name
        assert py_inner.device == ref_inner.device, name

    # Logical shape / dtype (bare storages are not torch.Tensors: they expose
    # size() and _dtype instead of .shape / .dtype).
    if isinstance(ref, QuantizedTensor):
        assert tuple(py.shape) == tuple(ref.shape) == tuple(shape)
        assert py.dtype == ref.dtype == torch.bfloat16
    else:
        assert tuple(py.size()) == tuple(ref.size()) == tuple(shape)
        # pylint: disable=protected-access
        assert py._dtype == ref._dtype == torch.bfloat16

    # Flatten context. The quantizer entry needs special handling: production
    # quantizers get a value-based __eq__ from register_value_opaque_quantizer,
    # but fall back to field-wise comparison for classes that don't define one
    # (plain object.__eq__ is identity, which would spuriously fail).
    assert set(py_ctx) == set(ref_ctx)
    for key in ("cls", "is_tensor", "requires_grad"):
        assert py_ctx[key] == ref_ctx[key], key
    ref_kwargs, py_kwargs = ref_ctx["nontensor_kwargs"], py_ctx["nontensor_kwargs"]
    assert set(py_kwargs) == set(ref_kwargs)
    for key in ref_kwargs:
        rv, pv = ref_kwargs[key], py_kwargs[key]
        if isinstance(rv, Quantizer) or isinstance(pv, Quantizer):
            assert type(pv) is type(rv), key
            assert (pv.rowwise_usage, pv.columnwise_usage, pv.internal) == (
                rv.rowwise_usage,
                rv.columnwise_usage,
                rv.internal,
            ), key
            if type(rv).__eq__ is not object.__eq__:
                assert pv == rv, key
        else:
            assert pv == rv, key

    # --- Functional parity: run the real C++ quantize kernel into both ---
    x = torch.randn(*shape, dtype=torch.bfloat16, device="cuda")

    def _quantize_into(quantizer, dst):
        if internal:
            # update_quantized() only accepts the wrapper classes; internal
            # (bare storage) tensors are filled through the same underlying
            # kernel binding directly.
            tex.quantize(x, quantizer, dst, None)
        else:
            quantizer.update_quantized(x, dst)

    # Scale-inv padding is never written by the kernel and both paths allocate it
    # uninitialized; zero it so the comparison below covers only kernel output.
    for name in ref_names:
        getattr(ref, name).zero_()
        getattr(py, name).zero_()

    # Some combos are rejected by the quantize kernel itself regardless of who
    # allocated the tensor (e.g. FP8 current-scaling columnwise-only on
    # TN-capable archs: there is no rowwise data buffer and
    # nvte_compute_scale_from_amax asserts on it). Parity then means the
    # Python-allocated tensor is rejected the same way -- not a silent skip.
    try:
        _quantize_into(q_ref, ref)
    except RuntimeError:
        with pytest.raises(RuntimeError):
            _quantize_into(q_py, py)
        return
    _quantize_into(q_py, py)
    for name in ref_names:
        torch.testing.assert_close(
            getattr(py, name), getattr(ref, name), rtol=0.0, atol=0.0, equal_nan=True
        )

    # Value check through dequantize(). Some layouts cannot dequantize at all
    # (e.g. FP8 columnwise-only raises NotImplementedError) -- the C++-allocated
    # reference defines what is supported, and when it raises, the bitwise
    # buffer equality above already proves value parity.
    try:
        expected = ref.dequantize()
    except NotImplementedError:
        expected = None
    if expected is not None:
        torch.testing.assert_close(py.dequantize(), expected, rtol=0.0, atol=0.0)


# ----- TensorSpec -----


@pytest.mark.parametrize("factory, shape", _SPEC_QUANTIZERS)
def test_tensor_spec_matches_primitives(factory, shape):
    """TensorSpec is a thin wrapper: its ``create_metadata`` /
    ``create_inner_tensors`` / ``create_tensor`` match building everything
    directly from the quantizer primitives."""
    q = factory()
    spec = TensorSpec(shape=shape, dtype=torch.bfloat16, quantizer=q, device=torch.device("cpu"))
    assert spec.is_quantized

    # Metadata matches the quantizer's.
    assert spec.create_metadata() == q.create_metadata(shape, dtype=torch.bfloat16)

    # inner_names follows the storage's canonical __tensor_flatten__ order (the
    # order the real op flattens its outputs to), while create_inner_tensors
    # matches the inner_tensor_specs geometry (a name->shape/dtype mapping).
    specs = q.inner_tensor_specs(shape)
    direct = _build_from_primitives(q, shape, torch.bfloat16)
    names = tuple(direct.__tensor_flatten__()[0])
    assert set(names) == set(specs)
    assert spec.inner_names() == names
    inner_tensors = spec.create_inner_tensors()
    assert len(inner_tensors) == len(names)
    for name, inner in zip(names, inner_tensors):
        exp_shape, exp_dtype = specs[name]
        assert tuple(inner.shape) == tuple(exp_shape)
        assert inner.dtype == exp_dtype

    # The assembled tensor matches one built directly from the primitives.
    assert _signature(spec.create_tensor(), names) == _signature(direct, names)


@pytest.mark.parametrize("factory, shape", _SPEC_QUANTIZERS)
@pytest.mark.parametrize("fake", [False, True], ids=["eager", "fake"])
def test_tensor_spec_create_tensor(factory, shape, fake):
    """``create_tensor`` yields a quantized tensor with the right shape/dtype;
    its inner tensors are fake exactly under ``FakeTensorMode``."""
    q = factory()
    spec = TensorSpec(shape=shape, dtype=torch.bfloat16, quantizer=q, device=torch.device("cpu"))
    with FakeTensorMode() if fake else contextlib.nullcontext():
        out = spec.create_tensor()
    assert isinstance(out, QuantizedTensor)
    assert tuple(out.shape) == tuple(shape)
    assert out.dtype == torch.bfloat16
    for name in spec.inner_names():
        assert isinstance(getattr(out, name), FakeTensor) == fake


@pytest.mark.parametrize("factory, shape", _SPEC_QUANTIZERS)
def test_tensor_spec_create_tensor_compiles(factory, shape):
    """``TensorSpec.create_tensor`` traces under ``fullgraph=True`` (CPU)."""
    q = factory()

    def fn(x):
        spec = TensorSpec(shape=tuple(x.shape), dtype=x.dtype, quantizer=q, device=x.device)
        t = spec.create_tensor()
        acc = x.new_zeros(())
        for name in spec.inner_names():
            acc = acc + getattr(t, name).float().sum()
        return acc

    x = torch.zeros(*shape, dtype=torch.bfloat16)
    torch._dynamo.reset()
    out = torch.compile(fn, fullgraph=True)(x)
    assert out.shape == ()


def test_to_tensor_spec_plain():
    """``to_tensor_spec`` describes a plain tensor."""
    t = torch.empty(2, 3, dtype=torch.float32)
    spec = to_tensor_spec(t)
    assert not spec.is_quantized
    assert spec.shape == (2, 3)
    assert spec.dtype == torch.float32
    assert spec.inner_names() == ("data",)


@pytest.mark.parametrize("factory, shape", _SPEC_QUANTIZERS)
def test_to_tensor_spec_quantized(factory, shape):
    """``to_tensor_spec`` round-trips a quantized tensor back into a spec."""
    q = factory()
    tensor = TensorSpec(
        shape=shape, dtype=torch.bfloat16, quantizer=q, device=torch.device("cpu")
    ).create_tensor()

    spec = to_tensor_spec(tensor)
    assert spec.is_quantized
    assert spec.shape == tuple(shape)
    assert spec.dtype == torch.bfloat16
    # Same buffer layout as the original tensor.
    assert spec.inner_names() == tuple(q.inner_tensor_specs(shape))
    # Rebuilding from the derived spec matches the original tensor's structure.
    assert _signature(spec.create_tensor(), spec.inner_names()) == _signature(
        tensor, spec.inner_names()
    )


# ---------------------------------------------------------------------------
# te.Linear / te.LayerNormLinear / te.LayerNormMLP
# ---------------------------------------------------------------------------


def _check_module_outputs_and_grads(
    model,
    fp8_recipe=None,
    compile_mode=None,
    *,
    grads="all",
    check_storage=False,
    recompute_workspace=False,
):
    """Compare module outputs and gradients through parameter storage changes."""
    torch._dynamo.reset()
    training = grads != "none"
    dtype = next(model.parameters()).dtype
    in_features = model.in_features
    tolerances = (
        dict(atol=_EAGER_ATOL, rtol=_EAGER_RTOL)
        if len(model.weight_names) == 1
        else dtype_tols(dtype)
    )
    bias_mode = "returned" if model.return_bias else "fused" if model.use_bias else "none"
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(
            grads == "all"
            or (grads == "mixed" and name not in ("k_weight", "v_bias"))
            or (grads == "weight" and name == "v_weight")
        )
    reference = copy.deepcopy(model)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    ref_optimizer = torch.optim.SGD(reference.parameters(), lr=0.01)
    quant_recipe = copy.deepcopy(fp8_recipe)
    if quant_recipe is not None and quant_recipe.nvfp4():
        quant_recipe.disable_stochastic_rounding = True

    autocast_enabled = False

    def run(inp, current=model):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=autocast_enabled):
            if quant_recipe is None:
                out = current(inp)
            else:
                with te.autocast(recipe=quant_recipe):
                    out = current(inp)
        return out[0] + out[1] if bias_mode == "returned" else out

    def reference_parameters():
        weight = torch.cat([getattr(reference, name) for name in reference.weight_names])
        bias = (
            torch.cat([getattr(reference, name) for name in reference.bias_names])
            if reference.use_bias
            else (
                getattr(reference, reference.bias_names[0])
                if isinstance(reference, te.LayerNormLinear)
                else None
            )
        )
        return weight, bias, None, None

    reference._get_weight_and_bias = reference_parameters

    if compile_mode == "default" and check_storage:
        inp = torch.randn(32, in_features, device="cuda", dtype=dtype, requires_grad=True)
        out = torch.compile(model, fullgraph=True, backend="aot_eager")(inp)
        with torch.no_grad():
            model.v_weight.add_(0.01)
            reference.v_weight.add_(0.01)
        with pytest.raises(RuntimeError, match="modified by an inplace operation"):
            out.sum().backward()

    if compile_mode == "reduce-overhead":
        _cudagraph_warmup(
            run,
            torch.randn(
                32,
                in_features,
                device="cuda",
                dtype=dtype,
                requires_grad=grads in ("all", "mixed", "input"),
            ),
            backward=training,
        )
        model.zero_grad(set_to_none=True)
    actual_forward = torch.compile(run, fullgraph=True, mode=compile_mode) if compile_mode else run
    check_cats = (
        check_storage
        and compile_mode != "reduce-overhead"
        and dtype == torch.bfloat16
        and fp8_recipe is None
        and bias_mode == "fused"
    )
    mutations = (
        ["none", "optimizer", "data", "parameter", "assign", "dtype", "mixed_dtype"]
        if check_storage
        else ["none"]
    )
    if recompute_workspace:
        mutations.append("fsdp2")
    for mutation in mutations:
        autocast_enabled = mutation == "mixed_dtype"
        for current in (model, reference):
            if mutation == "data":
                current.k_weight.data = current.k_weight.detach().clone() + 0.01
                current.k_bias.data = current.k_bias.detach().clone() + 0.01
            elif mutation == "parameter":
                current.q_weight = torch.nn.Parameter(
                    current.q_weight.detach().clone() + 0.01,
                    requires_grad=current.q_weight.requires_grad,
                )
            elif mutation == "assign":
                state = {name: value.clone() for name, value in current.state_dict().items()}
                current.load_state_dict(state, assign=True)
            elif mutation == "dtype":
                current.to(torch.float64).to(dtype)
            elif mutation == "mixed_dtype":
                current.k_weight.data = current.k_weight.float()
                if current.use_bias:
                    current.k_bias.data = current.k_bias.float()
            elif mutation == "fsdp2":
                current._is_fsdp2 = True
        if mutation == "optimizer" and training:
            optimizer.step()
            ref_optimizer.step()
        for iteration in range(3):
            torch.compiler.cudagraph_mark_step_begin()
            inp = torch.randn(
                32,
                in_features,
                device="cuda",
                dtype=dtype,
                requires_grad=grads in ("all", "mixed", "input"),
            )
            ref_inp = inp.detach().clone().requires_grad_(inp.requires_grad)
            model.zero_grad(set_to_none=True)
            reference.zero_grad(set_to_none=True)
            grad = torch.randn(32, model.out_features, device="cuda", dtype=dtype)
            rng_state = torch.cuda.get_rng_state() if quant_recipe is not None else None
            profile = check_cats and iteration == 2 and mutation in ("none", "optimizer", "data")
            with (
                torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU])
                if profile
                else contextlib.nullcontext()
            ) as prof:
                with torch.set_grad_enabled(training):
                    out = actual_forward(inp)
                    if training:
                        out.backward(grad)
            if profile:
                cats = sum(event.count for event in prof.key_averages() if event.key == "aten::cat")
                expected_cats = (
                    0
                    if mutation in ("none", "optimizer")
                    else (4 if compile_mode and training else 2)
                )
                assert cats == expected_cats
            if rng_state is not None:
                torch.cuda.set_rng_state(rng_state)
            with torch.set_grad_enabled(training):
                ref_out = run(ref_inp, reference)
                if training:
                    ref_out.backward(grad)
            torch.testing.assert_close(out, ref_out, **tolerances)
            for actual, expected in zip(
                (inp, *model.parameters()), (ref_inp, *reference.parameters())
            ):
                if not actual.requires_grad:
                    assert actual.grad is None
                else:
                    assert actual.grad is not None
                    torch.testing.assert_close(actual.grad, expected.grad, **tolerances)


@pytest.mark.skipif(not _opaque_available, reason="torch opaque object API not available")
@pytest.mark.parametrize("module", ["Linear", "LayerNormLinear"])
@pytest.mark.parametrize(
    "fp8_recipe,compile_mode,dtype,parameters_split,bias_mode,grads",
    [
        (None, "default", torch.float32, ("q", "k", "v"), "fused", "all"),
        (None, "default", torch.float16, dict(q=128, k=64, v=64), "fused", "all"),
        (None, "default", torch.bfloat16, dict(q=128, k=64, v=64), "fused", "mixed"),
        (None, "reduce-overhead", torch.bfloat16, ("q", "k", "v"), "fused", "all"),
        (None, "default", torch.bfloat16, dict(q=128, k=64, v=64), "none", "all"),
        (None, "default", torch.bfloat16, dict(q=128, k=64, v=64), "returned", "all"),
    ]
    + [
        (None, "default", torch.bfloat16, dict(q=128, k=64, v=64), "fused", grads)
        for grads in ("none", "input", "weight")
    ]
    + [
        (q, "default", torch.bfloat16, dict(q=128, k=64, v=64), "fused", "all")
        for q in _all_recipes
    ]
    + [
        (
            recipe.Float8CurrentScaling(backward_override=override),
            "default",
            torch.bfloat16,
            dict(q=128, k=64, v=64),
            "fused",
            "all",
        )
        for override in ("high_precision", "dequantized")
        if fp8_available
    ],
)
def test_te_split_parameters_compile(
    module, fp8_recipe, compile_mode, dtype, parameters_split, bias_mode, grads
):
    """Check compiled split-parameter Linear and LayerNormLinear outputs and gradients."""
    model = getattr(te, module)(
        128,
        256 if isinstance(parameters_split, dict) else 384,
        params_dtype=dtype,
        device="cuda",
        parameters_split=parameters_split,
        bias=bias_mode != "none",
        return_bias=bias_mode == "returned",
    )
    with _assert_no_cudagraph_skips(compile_mode == "reduce-overhead"):
        _check_module_outputs_and_grads(
            model,
            fp8_recipe,
            compile_mode,
            grads=grads,
            check_storage=grads == "mixed",
            recompute_workspace=isinstance(fp8_recipe, recipe.Float8CurrentScaling)
            and fp8_recipe.backward_override is None,
        )


@pytest.mark.skipif(not _opaque_available, reason="torch opaque object API not available")
@pytest.mark.parametrize("compile_mode", _compile_modes)
@pytest.mark.parametrize(
    "fp8_recipe",
    [None, *_all_recipes]
    + (
        [
            recipe.CustomRecipe(
                qfactory=lambda _role: Float8CurrentScalingQuantizer(
                    te.DType.kFloat8E4M3, device="cuda"
                )
            )
        ]
        if fp8_available
        else []
    ),
    ids=lambda r: "bf16" if r is None else type(r).__name__,
)
@pytest.mark.parametrize("module", _LINEAR_MODULES)
def test_te_modules_compile(module, fp8_recipe, compile_mode):
    """Fullgraph forward/backward agrees with eager across modules, recipes and modes."""
    if module == "LayerNormMLP" and getattr(fp8_recipe, "backward_override", None) is not None:
        pytest.skip("LayerNormMLP does not support backward_override, including in eager mode")
    model = _make_module(module)
    _run_module_compile_test(model, fp8_recipe, compile_mode, 64)


_non_2d_cases = [
    pytest.param((64,), None, id="rank1-bf16"),
    pytest.param((2, 4, 4, 64), None, id="rank4-bf16"),
    *(
        pytest.param(
            (2, 4, 16, 128) if isinstance(r, recipe.Float8BlockScaling) else (2, 4, 4, 64),
            r,
            id=f"rank4-{recipe_id(r)}",
        )
        for r in _all_recipes
    ),
    *(
        pytest.param((2, 4, 8, 64), r, id=f"rank4-aligned-{recipe_id(r)}")
        for r in _all_recipes
        if isinstance(r, recipe.NVFP4BlockScaling) and not r.disable_rht
    ),
]


@pytest.mark.skipif(not _opaque_available, reason="torch opaque object API not available")
@pytest.mark.parametrize("compile_mode", _compile_modes)
@pytest.mark.parametrize("module", _LINEAR_MODULES)
@pytest.mark.parametrize("input_shape, fp8_recipe", _non_2d_cases)
def test_te_modules_compile_non_2d_input(input_shape, fp8_recipe, module, compile_mode):
    """Compiled modules preserve non-matrix activation shapes and gradients."""
    if module == "LayerNormMLP" and getattr(fp8_recipe, "backward_override", None) is not None:
        pytest.skip("LayerNormMLP does not support backward_override, including in eager mode")
    dtype = torch.bfloat16
    if isinstance(fp8_recipe, recipe.Float8BlockScaling):
        out_features = 256 if module == "LayerNormMLP" else 128
        model = getattr(te, module)(128, out_features, params_dtype=dtype, device="cuda")
    else:
        model = _make_module(module, dtype=dtype)

    def fn(inp):
        if fp8_recipe is None:
            return model(inp)
        with te.autocast(recipe=fp8_recipe):
            return model(inp)

    torch._dynamo.reset()
    if compile_mode == "reduce-overhead":
        _cudagraph_warmup(
            fn,
            torch.randn(input_shape, dtype=dtype, device="cuda", requires_grad=True),
            backward=True,
        )
        model.zero_grad(set_to_none=True)
    compiled = torch.compile(fn, fullgraph=True, mode=compile_mode)

    with _assert_no_cudagraph_skips(compile_mode == "reduce-overhead"):
        for _ in range(3 if compile_mode == "reduce-overhead" else 1):
            base = torch.randn(input_shape, dtype=dtype, device="cuda")
            _assert_close_eager_compiled(fn, compiled, model, base)


@pytest.mark.skipif(not _opaque_available, reason="torch opaque object API not available")
@pytest.mark.parametrize("compile_mode", _compile_modes)
@pytest.mark.parametrize(
    "fp8_recipe,input_shape",
    [
        pytest.param(None, (64,), id="bf16-rank1"),
        pytest.param(None, (2, 4, 4, 64), id="bf16-rank4"),
    ]
    + [
        pytest.param(fp8_recipe, shape, id=f"{name}-{shape}")
        for name, fp8_recipe in (
            ("nvfp4", recipe.NVFP4BlockScaling()),
            ("nvfp4-no-rht", recipe.NVFP4BlockScaling(disable_rht=True)),
        )
        for shape in ((1, 128, 128), (2, 4, 16, 128))
    ],
)
def test_te_linear_compiles_non_2d_input(fp8_recipe, input_shape, compile_mode):
    """Compiled Linear preserves non-matrix activation shapes in forward and backward."""
    if isinstance(fp8_recipe, recipe.NVFP4BlockScaling) and not nvfp4_available:
        pytest.skip(reason_for_no_nvfp4)
    dtype = torch.bfloat16
    out_features = 32 if fp8_recipe is None else 128
    model = te.Linear(input_shape[-1], out_features, params_dtype=dtype, device="cuda")

    def fn(inp):
        if fp8_recipe is None:
            return model(inp)
        with te.autocast(recipe=fp8_recipe):
            return model(inp)

    torch._dynamo.reset()
    if compile_mode == "reduce-overhead":
        _cudagraph_warmup(
            fn,
            torch.randn(input_shape, dtype=dtype, device="cuda", requires_grad=True),
            backward=True,
        )
        model.zero_grad(set_to_none=True)
    compiled = torch.compile(fn, fullgraph=True, mode=compile_mode)

    with _assert_no_cudagraph_skips(compile_mode == "reduce-overhead"):
        for _ in range(3 if compile_mode == "reduce-overhead" else 1):
            base = torch.randn(input_shape, dtype=dtype, device="cuda")
            _assert_close_eager_compiled(fn, compiled, model, base)


@pytest.mark.skipif(not _opaque_available, reason="torch opaque object API not available")
@pytest.mark.skipif(not fp8_available, reason=reason_for_no_fp8)
@pytest.mark.parametrize("compile_mode", _compile_modes)
@pytest.mark.parametrize("module", _LINEAR_MODULES)
def test_te_modules_compile_with_quantized_fp8_weight(module, compile_mode):
    """FP8 primary weights cross the wrapper-op boundary in both compile modes."""
    fp8_recipe = recipe.Float8CurrentScaling()
    with te.quantized_model_init(enabled=True, recipe=fp8_recipe):
        model = _make_module(module)
    weights = (model.fc1_weight, model.fc2_weight) if module == "LayerNormMLP" else (model.weight,)
    assert all(isinstance(weight, te.Float8Tensor) for weight in weights)
    _run_module_compile_test(model, fp8_recipe, compile_mode, 64)


@pytest.mark.skipif(not _opaque_available, reason="torch opaque object API not available")
@pytest.mark.skipif(not fp8_available, reason=reason_for_no_fp8)
@pytest.mark.parametrize("compile_mode", _compile_modes)
def test_te_linear_compile_with_fp8_output(compile_mode):
    """torch.compile of ``te.Linear(..., fp8_output=True)`` under no_grad:
    forward must return a working :class:`Float8Tensor` (exercises the output
    rewrap path). The differentiable case falls back to eager, so it is not
    covered here."""
    dtype = torch.bfloat16
    device = "cuda"
    fp8_recipe = recipe.Float8CurrentScaling()

    model = te.Linear(64, 32, params_dtype=dtype, device=device)

    def fn(inp):
        with te.autocast(recipe=fp8_recipe):
            return model(inp, fp8_output=True)

    torch._dynamo.reset()
    if compile_mode == "reduce-overhead":
        with torch.no_grad():
            _cudagraph_warmup(fn, torch.randn(32, 64, dtype=dtype, device=device), backward=False)
    compiled = torch.compile(fn, fullgraph=True, mode=compile_mode)

    n_iters = 3 if compile_mode == "reduce-overhead" else 1
    with _assert_no_cudagraph_skips(compile_mode == "reduce-overhead"):
        for _ in range(n_iters):
            inp = torch.randn(32, 64, dtype=dtype, device=device)
            with torch.no_grad():
                out_eager = fn(inp)
                out = compiled(inp)
            assert isinstance(
                out, te.Float8Tensor
            ), f"expected Float8Tensor output, got {type(out).__name__}"
            assert out.shape == (32, 32)
            assert (
                out._quantizer is not None
            ), "FP8 output lost its quantizer on the torch.compile path"
            deq = out.dequantize()
            assert deq.shape == (32, 32)
            assert deq.dtype == dtype
            torch.testing.assert_close(
                deq, out_eager.dequantize(), atol=_EAGER_ATOL, rtol=_EAGER_RTOL
            )


# Configs rejected by the modules' early fallback checks that a
# single-GPU unit test can construct. Distributed-only reasons (fsdp_group,
# DistributedWeight) and CPU offloading need machinery this file doesn't have;
# delayed scaling is a hard error (check_recipe_support), tested separately.
# Modes: "bwd" = fwd+bwd vs eager; "fwd_grad" = grad-enabled forward only
# (differentiable fp8_output backward hits a PyTorch limitation: the Float8
# output crossing the graph-break boundary gets a plain-tensor tangent);
# "no_grad" = forward under no_grad.
_FALLBACK_CASES = [
    (module, case)
    for module in _LINEAR_MODULES
    for case in ("fuse_wgrad_accumulation", "delayed_wgrad")
] + [
    ("Linear", "fp8_output_differentiable"),
    ("Linear", "quantized_input"),
    ("LayerNormMLP", "checkpoint"),
]


def _fallback_case(module, case, dtype, device):
    """Build ``(model, fn, mode, post_backward, reason)`` for one fallback case."""
    model_kwargs = {}
    if case == "fuse_wgrad_accumulation":
        model_kwargs["fuse_wgrad_accumulation"] = True
    elif case == "delayed_wgrad":
        model_kwargs["delay_wgrad_compute"] = True
    elif case == "checkpoint":
        model_kwargs["checkpoint"] = True
    model = _make_module(module, dtype=dtype, device=device, **model_kwargs)
    fp8_recipe = recipe.Float8CurrentScaling()

    def fn(inp):
        # Preserve the original Linear BF16 accumulation/delayed-wgrad cases;
        # the LayerNorm cases exercise those paths under FP8.
        use_fp8 = module != "Linear" or case in ("fp8_output_differentiable", "quantized_input")
        with te.autocast(enabled=use_fp8, recipe=fp8_recipe):
            if case == "fp8_output_differentiable":
                return model(inp, fp8_output=True).dequantize()
            return model(inp)

    if case == "fp8_output_differentiable":
        return model, fn, "fwd_grad", None, "differentiable fp8_output=True"
    if case == "fuse_wgrad_accumulation":
        weights = (
            (model.fc1_weight, model.fc2_weight) if module == "LayerNormMLP" else (model.weight,)
        )
        for weight in weights:
            weight.main_grad = torch.zeros_like(weight, dtype=torch.float32)
        return model, fn, "bwd", None, "fuse_wgrad_accumulation"
    if case == "delayed_wgrad":
        return model, fn, "bwd", model.backward_dw, "delayed wgrad compute"
    if case == "quantized_input":
        return model, fn, "no_grad", None, "a quantized input tensor"
    if case == "checkpoint":
        return model, fn, "bwd", None, "activation checkpointing"
    raise ValueError(case)


@pytest.mark.skipif(not _opaque_available, reason="torch opaque object API not available")
@pytest.mark.skipif(not fp8_available, reason=reason_for_no_fp8)
@pytest.mark.parametrize("module,case", _FALLBACK_CASES)
def test_te_modules_compile_eager_fallback(module, case):
    """Configs unsupported on the compiled custom-op path must fall back to
    eager under ``torch.compile`` -- warning + numerics identical to eager --
    and graph-break with the explicit reason under ``fullgraph=True``."""
    dtype, device = torch.bfloat16, "cuda"
    torch.manual_seed(0)
    model_ref, fn_ref, mode, post_bwd_ref, _ = _fallback_case(module, case, dtype, device)
    torch.manual_seed(0)
    model, fn, _, post_bwd, reason = _fallback_case(module, case, dtype, device)

    def make_inp():
        torch.manual_seed(1)
        x = torch.randn(32, 64, dtype=dtype, device=device)
        if case == "quantized_input":
            quantizer = Float8CurrentScalingQuantizer(fp8_dtype=te.DType.kFloat8E4M3, device=device)
            return quantizer(x)
        return x.requires_grad_(mode != "no_grad")

    torch._dynamo.reset()
    compiled = torch.compile(fn)
    grad_ctx = torch.no_grad() if mode == "no_grad" else contextlib.nullcontext()

    inp_ref, inp = make_inp(), make_inp()
    with grad_ctx:
        out_ref = fn_ref(inp_ref)
        with pytest.warns(UserWarning, match="Falling back to eager execution under torch.compile"):
            out = compiled(inp)
    if mode == "bwd":
        out_ref.sum().backward()
        if post_bwd_ref is not None:
            post_bwd_ref()
        out.sum().backward()
        if post_bwd is not None:
            post_bwd()
        torch.testing.assert_close(inp.grad, inp_ref.grad, atol=_EAGER_ATOL, rtol=_EAGER_RTOL)
        # Check both gradients and stateful accumulation for every parameter.
        ref_params = dict(model_ref.named_parameters())
        for name, param in model.named_parameters():
            ref_param = ref_params[name]
            if getattr(ref_param, "main_grad", None) is not None:
                assert param.grad is None
                torch.testing.assert_close(
                    param.main_grad,
                    ref_param.main_grad,
                    atol=_EAGER_ATOL,
                    rtol=_EAGER_RTOL,
                    msg=f"main_grad mismatch: {name}",
                )
            else:
                torch.testing.assert_close(
                    param.grad,
                    ref_param.grad,
                    atol=_EAGER_ATOL,
                    rtol=_EAGER_RTOL,
                    msg=f"grad mismatch: {name}",
                )
    torch.testing.assert_close(out.detach(), out_ref.detach(), atol=_EAGER_ATOL, rtol=_EAGER_RTOL)

    torch._dynamo.reset()
    compiled_fg = torch.compile(fn, fullgraph=True)
    with pytest.raises(Exception, match=re.escape(reason)):
        with grad_ctx:
            compiled_fg(make_inp())


@pytest.mark.skipif(not fp8_available, reason=reason_for_no_fp8)
def test_te_linear_compile_delayed_scaling_raises():
    """Delayed scaling is rejected under torch.compile with a hard error
    (``check_recipe_support`` in ``te.autocast.__enter__``), not a fallback.
    Without fullgraph the raising frame is skipped and re-run eagerly (where
    the guard passes), so only ``fullgraph=True`` surfaces the error."""
    dtype, device = torch.bfloat16, "cuda"
    model = te.Linear(64, 32, params_dtype=dtype, device=device)
    fp8_recipe = recipe.DelayedScaling()

    def fn(inp):
        with te.autocast(recipe=fp8_recipe):
            return model(inp)

    torch._dynamo.reset()
    inp = torch.randn(32, 64, dtype=dtype, device=device, requires_grad=True)
    with pytest.raises(Exception, match="DelayedScaling is not supported under torch.compile"):
        torch.compile(fn, fullgraph=True)(inp)


@pytest.mark.skipif(not _opaque_available, reason="torch opaque object API not available")
@pytest.mark.parametrize("compile_mode", _compile_modes)
@pytest.mark.parametrize("deferred_backward", [False, True])
@pytest.mark.parametrize(
    "fp8_recipe",
    [
        pytest.param(
            recipe.Float8CurrentScaling(),
            marks=pytest.mark.skipif(not fp8_available, reason=reason_for_no_fp8),
        ),
        pytest.param(
            recipe.Float8BlockScaling(),
            marks=pytest.mark.skipif(
                not fp8_block_scaling_available, reason=reason_for_no_fp8_block_scaling
            ),
        ),
        pytest.param(
            recipe.MXFP8BlockScaling(),
            marks=pytest.mark.skipif(not mxfp8_available, reason=reason_for_no_mxfp8),
        ),
        pytest.param(
            recipe.NVFP4BlockScaling(disable_stochastic_rounding=True),
            marks=pytest.mark.skipif(not nvfp4_available, reason=reason_for_no_nvfp4),
        ),
    ],
    ids=recipe_id,
)
@pytest.mark.parametrize("module", _LINEAR_MODULES)
def test_te_modules_compile_is_first_microbatch(
    module, fp8_recipe, compile_mode, deferred_backward, monkeypatch
):
    """Reuse cached weights across microbatches and refresh after optimizer updates."""
    dtype, device = torch.bfloat16, "cuda"
    model = getattr(te, module)(128, 128, params_dtype=dtype, device=device)
    ref_model = getattr(te, module)(128, 128, params_dtype=dtype, device=device)
    ref_model.load_state_dict(model.state_dict())
    cache_names = ("fc1_weight", "fc2_weight") if module == "LayerNormMLP" else ("weight",)
    cached_workspaces = {}

    def fn(inp, is_first):
        with te.autocast(recipe=fp8_recipe):
            return model(inp, is_first_microbatch=is_first)

    def ref_fn(inp, is_first):
        with te.autocast(recipe=fp8_recipe):
            return ref_model(inp, is_first_microbatch=is_first)

    for forward in (fn, ref_fn):
        inp = torch.randn(128, 128, dtype=dtype, device=device, requires_grad=True)
        forward(inp, None).sum().backward()

    replay_count = 0
    original_replay = torch.cuda.CUDAGraph.replay

    def replay(graph):
        nonlocal replay_count
        replay_count += 1
        return original_replay(graph)

    if compile_mode == "reduce-overhead":
        monkeypatch.setattr(torch.cuda.CUDAGraph, "replay", replay)
    torch._dynamo.reset()
    compiled = torch.compile(fn, fullgraph=True, mode=compile_mode)

    with _assert_no_cudagraph_skips(compile_mode == "reduce-overhead"):
        for step in range(5):
            if compile_mode == "reduce-overhead":
                torch.compiler.cudagraph_mark_step_begin()
            model.zero_grad(set_to_none=True)
            ref_model.zero_grad(set_to_none=True)
            pending = []
            replays_before = replay_count
            for microbatch in range(3):
                base = torch.randn(128, 128, dtype=dtype, device=device)
                inp_ref = base.detach().clone().requires_grad_(True)
                inp = base.detach().clone().requires_grad_(True)
                is_first = microbatch == 0
                out_ref = ref_fn(inp_ref, is_first)
                out = compiled(inp, is_first).clone()
                torch.testing.assert_close(out, out_ref, atol=_EAGER_ATOL, rtol=_EAGER_RTOL)

                for name in cache_names:
                    workspace = model._fp8_workspaces[name]
                    if is_first:
                        if name in cached_workspaces:
                            assert workspace is not cached_workspaces[name]
                        cached_workspaces[name] = workspace
                    else:
                        assert workspace is cached_workspaces[name]
                    torch.testing.assert_close(
                        workspace.dequantize(),
                        ref_model._fp8_workspaces[name].dequantize(),
                        atol=_EAGER_ATOL,
                        rtol=_EAGER_RTOL,
                    )

                pending.append((out, out_ref, inp, inp_ref))
                if not deferred_backward or microbatch == 2:
                    for result, ref_result, input_tensor, ref_input in pending:
                        ref_result.sum().backward()
                        result.sum().backward()
                        torch.testing.assert_close(
                            input_tensor.grad, ref_input.grad, atol=_EAGER_ATOL, rtol=_EAGER_RTOL
                        )
                        for param, ref_param in zip(model.parameters(), ref_model.parameters()):
                            torch.testing.assert_close(
                                param.grad, ref_param.grad, atol=_EAGER_ATOL, rtol=_EAGER_RTOL
                            )
                    pending.clear()
            if step == 4 and compile_mode == "reduce-overhead":
                assert replay_count > replays_before, "CUDA graphs were recorded but never replayed"
            with torch.no_grad():
                for param, ref_param in zip(model.parameters(), ref_model.parameters()):
                    param.add_(param.grad, alpha=-0.001)
                    ref_param.add_(ref_param.grad, alpha=-0.001)
            del workspace, out, out_ref, result, ref_result

    torch._dynamo.reset()


@pytest.mark.skipif(not _opaque_available, reason="torch opaque object API not available")
@pytest.mark.skipif(not fp8_available, reason=reason_for_no_fp8)
@pytest.mark.parametrize("module", ["Linear", "LayerNormLinear"])
def test_te_split_parameters_compile_is_first_microbatch(module):
    """Reuse cached split-parameter weights across microbatches and refresh after updates."""
    dtype, device = torch.bfloat16, "cuda"
    fp8_recipe = recipe.Float8CurrentScaling()
    parameters_split = dict(q=64, k=32, v=32)
    model = getattr(te, module)(
        128, 128, params_dtype=dtype, device=device, parameters_split=parameters_split
    )
    ref_model = getattr(te, module)(
        128, 128, params_dtype=dtype, device=device, parameters_split=parameters_split
    )
    ref_model.load_state_dict(model.state_dict())

    def fn(inp, is_first):
        with te.autocast(recipe=fp8_recipe):
            return model(inp, is_first_microbatch=is_first)

    def ref_fn(inp, is_first):
        with te.autocast(recipe=fp8_recipe):
            return ref_model(inp, is_first_microbatch=is_first)

    for forward in (fn, ref_fn):
        inp = torch.randn(128, 128, dtype=dtype, device=device, requires_grad=True)
        forward(inp, None).sum().backward()

    torch._dynamo.reset()
    compiled = torch.compile(fn, fullgraph=True, mode="default")
    cached_workspace = None
    for _ in range(3):
        model.zero_grad(set_to_none=True)
        ref_model.zero_grad(set_to_none=True)
        for microbatch in range(3):
            base = torch.randn(128, 128, dtype=dtype, device=device)
            inp_ref = base.detach().clone().requires_grad_(True)
            inp = base.detach().clone().requires_grad_(True)
            is_first = microbatch == 0
            out_ref = ref_fn(inp_ref, is_first)
            out = compiled(inp, is_first).clone()
            torch.testing.assert_close(out, out_ref, atol=_EAGER_ATOL, rtol=_EAGER_RTOL)
            workspace = model._fp8_workspaces["weight"]
            if is_first:
                if cached_workspace is not None:
                    assert workspace is not cached_workspace
                cached_workspace = workspace
            else:
                assert workspace is cached_workspace
            torch.testing.assert_close(
                workspace.dequantize(),
                ref_model._fp8_workspaces["weight"].dequantize(),
                atol=_EAGER_ATOL,
                rtol=_EAGER_RTOL,
            )
            out_ref.sum().backward()
            out.sum().backward()
            torch.testing.assert_close(inp.grad, inp_ref.grad, atol=_EAGER_ATOL, rtol=_EAGER_RTOL)
            for param, ref_param in zip(model.parameters(), ref_model.parameters()):
                torch.testing.assert_close(
                    param.grad, ref_param.grad, atol=_EAGER_ATOL, rtol=_EAGER_RTOL
                )
        with torch.no_grad():
            for param, ref_param in zip(model.parameters(), ref_model.parameters()):
                param.sub_(0.1 * param.grad)
                ref_param.sub_(0.1 * ref_param.grad)
    torch._dynamo.reset()


@pytest.mark.skipif(not _opaque_available, reason="torch opaque object API not available")
@pytest.mark.skipif(not fp8_available, reason=reason_for_no_fp8)
@pytest.mark.xfail(
    reason=(
        "value-opaque module state comes back as None on recompile"
        " (pytorch/pytorch#187041; fixed by #187057 (cold compile, merged)"
        " + #193190 (FX-graph-cache hit, in review))"
    ),
    strict=False,
)
def test_te_linear_compile_train_eval_switch():
    """train -> eval -> train on the same compiled ``te.Linear``, vs eager."""
    dtype = torch.bfloat16
    device = "cuda"
    fp8_recipe = recipe.Float8CurrentScaling()
    model = te.Linear(64, 32, params_dtype=dtype, device=device)

    def fn(inp):
        with te.autocast(recipe=fp8_recipe):
            return model(inp)

    torch._dynamo.reset()
    compiled = torch.compile(fn, fullgraph=True)

    def train_step():
        inp = torch.randn(16, 64, dtype=dtype, device=device, requires_grad=True)
        out = compiled(inp)
        out.sum().backward()
        inp_ref = inp.detach().clone().requires_grad_(True)
        model.zero_grad(set_to_none=True)
        out_ref = fn(inp_ref)
        out_ref.sum().backward()
        torch.testing.assert_close(
            out.detach(), out_ref.detach(), atol=_EAGER_ATOL, rtol=_EAGER_RTOL
        )
        torch.testing.assert_close(inp.grad, inp_ref.grad, atol=_EAGER_ATOL, rtol=_EAGER_RTOL)
        model.zero_grad(set_to_none=True)

    train_step()

    model.eval()
    x = torch.randn(16, 64, dtype=dtype, device=device)
    with torch.no_grad():
        out_eval = compiled(x)
        ref_eval = fn(x)
    torch.testing.assert_close(out_eval, ref_eval, atol=_EAGER_ATOL, rtol=_EAGER_RTOL)

    model.train()
    train_step()


@pytest.mark.skipif(not _opaque_available, reason="torch opaque object API not available")
@pytest.mark.parametrize(
    "module,bias_gelu_fusion",
    [
        ("Linear", False),
        ("LayerNormLinear", False),
        ("LayerNormMLP", False),
        ("LayerNormMLP", True),
    ],
)
def test_te_modules_dynamic_shapes(module, bias_gelu_fusion):
    """Batch sizes share the warmed-up outer graph and match eager outputs/gradients."""
    dtype, device = torch.bfloat16, "cuda"
    model = _make_module(module, dtype=dtype, device=device)
    if module == "LayerNormMLP":
        model.bias_gelu_nvfusion = bias_gelu_fusion

    def fn(inp):
        return model(inp)

    torch._dynamo.reset()
    # Count the outer graph independently of lazy compilation of fused helpers.
    compile_counter = CompileCounterWithBackend("inductor")
    compiled = torch.compile(fn, fullgraph=True, backend=compile_counter)
    for _ in range(2):
        warm = torch.randn(16, 64, dtype=dtype, device=device)
        torch._dynamo.mark_dynamic(warm, 0)
        compiled(warm.requires_grad_(True)).sum().backward()
    model.zero_grad(set_to_none=True)
    frames_after_warmup = compile_counter.frame_count
    assert frames_after_warmup > 0

    for batch in (16, 32, 48):
        base = torch.randn(batch, 64, dtype=dtype, device=device)
        _assert_close_eager_compiled(fn, compiled, model, base, dynamic_batch=True)

    assert compile_counter.frame_count == frames_after_warmup


# ---------------------------------------------------------------------------
# Module fake/real metadata and LayerNorm variants
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not _opaque_available, reason="torch opaque object API not available")
@pytest.mark.parametrize("module", ["LayerNormLinear", "LayerNormMLP"])
@pytest.mark.parametrize("loss_source", ["output", "normalization", "both"])
@pytest.mark.parametrize("fp8_recipe", [None, recipe.Float8CurrentScaling()])
def test_te_layernorm_output_gradients(module, loss_source, fp8_recipe):
    """Route distinct gradients from each public output to the correct backward field."""
    if fp8_recipe is not None and not fp8_available:
        pytest.skip(reason_for_no_fp8)
    model = _make_module(module, return_layernorm_output=True)

    def fn(inp):
        if fp8_recipe is None:
            output, norm_output = model(inp)
        else:
            with te.autocast(recipe=fp8_recipe):
                output, norm_output = model(inp)
        if loss_source == "output":
            return output
        if loss_source == "normalization":
            return norm_output
        return output, 0.25 * norm_output

    torch._dynamo.reset()
    compiled = torch.compile(fn, fullgraph=True)
    base = torch.randn(32, 64, dtype=torch.bfloat16, device="cuda")
    _assert_close_eager_compiled(fn, compiled, model, base)


@pytest.mark.skipif(not _opaque_available, reason="torch opaque object API not available")
@pytest.mark.parametrize(
    "case", ["linear", "layernorm_linear", "mlp_bias_gelu", "mlp_gemm_gelu", "mlp_swiglu"]
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("bias", [False, True])
@pytest.mark.parametrize("fp8_recipe", [None, recipe.Float8CurrentScaling()])
def test_te_modules_fake_matches_real(monkeypatch, case, dtype, bias, fp8_recipe):
    """Compare fake outputs, saved buffers and gradients against the eager kernels."""
    from transformer_engine.pytorch.dynamo.custom_op import _parse_arg_type, _spec_view

    if fp8_recipe is not None and not fp8_available:
        pytest.skip(reason_for_no_fp8)
    if fp8_recipe is not None and case == "mlp_gemm_gelu":
        if dtype == torch.float32 or (dtype == torch.float16 and not bias):
            pytest.skip(
                "cuBLAS FP8 GELU requires matching output and auxiliary dtypes (BF16 without bias)"
            )
    module_name = case if case in ("linear", "layernorm_linear") else "layernorm_mlp"
    module = {
        "linear": linear_module,
        "layernorm_linear": layernorm_linear_module,
        "layernorm_mlp": layernorm_mlp_module,
    }[module_name]
    checked = []

    def assert_metadata(spec, real):
        if isinstance(spec, TensorSpec):
            assert real is not None
            assert tuple(spec.shape) == tuple(real.shape)
            assert spec.dtype == to_tensor_spec(real).dtype
            assert spec.device == real.device
            names = (
                tuple(real.__tensor_flatten__()[0])
                if hasattr(real, "__tensor_flatten__")
                else ("data",)
            )
            assert spec.inner_names() == names
            for name, fake_inner in zip(names, spec.create_inner_tensors()):
                real_inner = real if name == "data" else getattr(real, name)
                assert fake_inner.shape == real_inner.shape
                assert fake_inner.dtype == real_inner.dtype
                assert fake_inner.stride() == real_inner.stride()
        elif isinstance(spec, tuple):
            assert isinstance(real, tuple) and len(spec) == len(real)
            for fake_value, real_value in zip(spec, real):
                assert_metadata(fake_value, real_value)
        elif isinstance(spec, dict):
            # No manual FSDP or checkpointing here; [] and None both denote no shards.
            for key in spec.keys() | real.keys():
                if key in ("fsdp_shapes", "checkpoint"):
                    assert not spec.get(key) and not real.get(key)
                else:
                    assert spec[key] == real[key]
        else:
            assert spec == real

    def checked_impl(direction):
        real_impl = getattr(module, f"_{module_name}_{direction}_impl")
        fake_impl = getattr(module, f"_{module_name}_{direction}_fake")

        def wrapper(args):
            spec_args = _spec_view(args, _parse_arg_type(type(args)).tensor_field_names())
            # Fake execution may change quantizer usage; leave the real invocation untouched.
            spec_args = dataclasses.replace(
                spec_args,
                **{
                    field.name: value.copy()
                    for field in dataclasses.fields(spec_args)
                    if isinstance(value := getattr(spec_args, field.name), Quantizer)
                },
            )
            expected = fake_impl(spec_args)
            actual = real_impl(args)
            assert_metadata(expected, actual)
            checked.append(direction)
            return actual

        return wrapper

    for direction in ("forward", "backward"):
        monkeypatch.setattr(module, f"_{module_name}_{direction}_impl", checked_impl(direction))
    kwargs = dict(params_dtype=dtype, device="cuda", bias=bias)
    if case != "linear":
        kwargs["return_layernorm_output"] = True
    if case == "linear":
        model = te.Linear(64, 32, **kwargs)
    elif case == "layernorm_linear":
        model = te.LayerNormLinear(64, 32, **kwargs)
    else:
        model = te.LayerNormMLP(
            64, 128, activation="swiglu" if case == "mlp_swiglu" else "gelu", **kwargs
        )
        model.bias_gelu_nvfusion = case == "mlp_bias_gelu"
        model.gemm_gelu_fusion = case == "mlp_gemm_gelu"
    inp = torch.randn(2, 16, 64, dtype=dtype, device="cuda", requires_grad=True)
    with te.autocast(enabled=fp8_recipe is not None, recipe=fp8_recipe):
        outs = _flatten_outputs(model(inp))
    sum(out.sum() for out in outs).backward()
    assert checked == ["forward", "backward"]


@pytest.mark.skipif(not _opaque_available, reason="torch opaque object API not available")
@pytest.mark.skipif(not fp8_available, reason=reason_for_no_fp8)
@pytest.mark.parametrize(
    "dtype,bias", [(torch.bfloat16, False), (torch.bfloat16, True), (torch.float16, True)]
)
@pytest.mark.parametrize("compile_mode", _compile_modes)
def test_te_layernorm_mlp_compile_fp8_gemm_gelu(dtype, bias, compile_mode):
    """Fused FP8 GEMM-GELU must preserve the auxiliary tensor dtype through backward."""
    model = te.LayerNormMLP(64, 128, params_dtype=dtype, device="cuda", bias=bias)
    model.gemm_gelu_fusion = True
    _run_module_compile_test(model, recipe.Float8CurrentScaling(), compile_mode, 64, dtype=dtype)


@pytest.mark.skipif(not _opaque_available, reason="torch opaque object API not available")
@pytest.mark.parametrize("sequence_parallel", [False, True])
@pytest.mark.parametrize("gathered", [False, True])
@pytest.mark.parametrize("input_shape", [(128, 128), (2, 64, 128)])
def test_te_layernorm_mlp_fake_gathered_output(
    monkeypatch, sequence_parallel, gathered, input_shape
):
    """The normalization gather is independent of set_parallel_mode."""
    from transformer_engine.pytorch.dynamo.custom_op import _parse_arg_type, _spec_view

    module = layernorm_mlp_module
    real_impl = module._layernorm_mlp_forward_impl
    checked = []

    def checked_impl(args):
        args = dataclasses.replace(
            args,
            sequence_parallel=sequence_parallel,
            tp_size=2,
            return_layernorm_output_gathered=gathered,
        )
        spec_args = _spec_view(args, _parse_arg_type(type(args)).tensor_field_names())
        expected = module._layernorm_mlp_forward_fake(spec_args)
        actual = real_impl(args)
        for spec, tensor in zip(expected[:2], actual[:2]):
            assert tuple(spec.shape) == tuple(tensor.shape)
        checked.append(True)
        return actual

    # Emulate a two-rank gather while exercising the real normalization and GEMMs.
    monkeypatch.setattr(module, "get_distributed_world_size", lambda group: 2)
    monkeypatch.setattr(
        module,
        "gather_along_first_dim",
        lambda tensor, group, quantizer=None: (torch.cat([tensor, tensor]), None),
    )
    monkeypatch.setattr(module, "_layernorm_mlp_forward_impl", checked_impl)
    model = te.LayerNormMLP(
        128,
        128,
        params_dtype=torch.bfloat16,
        device="cuda",
        set_parallel_mode=False,
        return_layernorm_output=True,
    )
    with torch.no_grad():
        model(torch.randn(input_shape, dtype=torch.bfloat16, device="cuda"))
    assert checked == [True]


@pytest.mark.skipif(not _opaque_available, reason="torch opaque object API not available")
@pytest.mark.parametrize("normalization", ["LayerNorm", "RMSNorm"])
@pytest.mark.parametrize("return_layernorm_output", [False, True])
@pytest.mark.parametrize("zero_centered_gamma", [False, True])
def test_te_layernorm_linear_compile_variants(
    normalization, return_layernorm_output, zero_centered_gamma
):
    """Norm-type / returned-norm-output / zero-centered-gamma variants of
    ``te.LayerNormLinear`` under torch.compile, bf16 and FP8 current scaling."""
    model = te.LayerNormLinear(
        64,
        32,
        params_dtype=torch.bfloat16,
        device="cuda",
        normalization=normalization,
        return_layernorm_output=return_layernorm_output,
        zero_centered_gamma=zero_centered_gamma,
    )
    _run_module_compile_test(model, None, "default", 64)
    if fp8_available:
        _run_module_compile_test(model, recipe.Float8CurrentScaling(), "default", 64)


@pytest.mark.skipif(not _opaque_available, reason="torch opaque object API not available")
@pytest.mark.parametrize("activation", ["gelu", "swiglu", "relu", "qgeglu"])
@pytest.mark.parametrize("normalization", ["LayerNorm", "RMSNorm"])
@pytest.mark.parametrize("return_layernorm_output", [False, True])
def test_te_layernorm_mlp_compile_variants(activation, normalization, return_layernorm_output):
    """Activation / norm-type / returned-norm-output variants of
    ``te.LayerNormMLP`` under torch.compile, bf16 and FP8 current scaling."""
    model = te.LayerNormMLP(
        64,
        128,
        params_dtype=torch.bfloat16,
        device="cuda",
        activation=activation,
        normalization=normalization,
        return_layernorm_output=return_layernorm_output,
    )
    _run_module_compile_test(model, None, "default", 64)
    if fp8_available:
        _run_module_compile_test(model, recipe.Float8CurrentScaling(), "default", 64)


@pytest.mark.skipif(not _opaque_available, reason="torch opaque object API not available")
@pytest.mark.parametrize("bias", [True, False])
def test_te_layernorm_mlp_compile_no_bias_or_frozen(bias):
    """``te.LayerNormMLP`` without biases, and with frozen FC1 weight (exercises
    the ``None`` saved-tensor / grad slots)."""
    model = te.LayerNormMLP(64, 128, params_dtype=torch.bfloat16, device="cuda", bias=bias)
    _run_module_compile_test(model, None, "default", 64)
    model.fc1_weight.requires_grad_(False)
    _run_module_compile_test(model, None, "default", 64)
    if fp8_available:
        _run_module_compile_test(model, recipe.Float8CurrentScaling(), "default", 64)


# --------------------------------------------------------------------------- #
# transformer_engine.pytorch.ops under torch.compile
# --------------------------------------------------------------------------- #


@dataclasses.dataclass(slots=True)
class _AffineFwdArgs:
    input_: torch.Tensor
    weight: torch.Tensor
    gain: float = 1.0
    offset: Union[torch.Tensor, QuantizedTensorStorage] = None


@dataclasses.dataclass(slots=True)
class _AffineBwdArgs:
    grad_output: torch.Tensor
    input_: torch.Tensor
    weight: torch.Tensor
    gain: float


class _AffineOp(BasicOperation):
    """Learnable scale with read-only gain and offset kwargs."""

    fwd_args_type = _AffineFwdArgs
    bwd_args_type = _AffineBwdArgs

    def __init__(self, weight=2.0, dtype=torch.float32):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(weight, dtype=dtype, device="cuda"))

    @classmethod
    def forward_compute(cls, args, *, in_custom_op=False):
        output = args.input_ * args.weight * args.gain
        offset = args.offset
        if isinstance(offset, QuantizedTensorStorage):
            offset = offset.dequantize()
        if offset is not None:
            output = output + offset
        return output, [()], ()

    @classmethod
    def forward_compute_fake(cls, args):
        return args.input_, [()], ()

    @classmethod
    def backward_compute(cls, args, *, in_custom_op=False):
        dy = args.grad_output
        return dy * args.weight * args.gain, [((dy * args.input_).sum() * args.gain,)], [()]

    @classmethod
    def backward_compute_fake(cls, args):
        dy = args.grad_output
        return dy, [(TensorSpec(shape=(), dtype=dy.dtype, device=dy.device),)], [()]

    def pack_forward_args(self, basic_op_ctxs, input_, *, basic_op_kwargs, **unused):
        return _AffineFwdArgs(input_, self.weight, **basic_op_kwargs[0])

    def forward_setup_context(self, basic_op_ctxs, args, aux):
        ctx = basic_op_ctxs[0]
        ctx.save_for_backward(args.input_, args.weight)
        ctx.gain = args.gain

    def pack_backward_args(self, basic_op_ctxs, grad_output, **unused):
        ctx = basic_op_ctxs[0]
        return _AffineBwdArgs(grad_output, *ctx.saved_tensors, ctx.gain)


class _BackwardAffinePair(te.ops.FusedOperation):
    def fuser_backward(self, basic_op_ctxs, grad_output, **unused):
        grads = []
        for op, ctx in reversed(list(zip(self.basic_ops, basic_op_ctxs))):
            grad_output, params, _ = op.fuser_backward(
                [ctx], grad_output, basic_op_grad_extra_outputs=[()]
            )
            grads.insert(0, params[0])
        return grad_output, grads, [(), ()]


@dataclasses.dataclass(slots=True)
class _AffinePairFwdArgs:
    input_: torch.Tensor
    weight0: torch.Tensor
    weight1: torch.Tensor
    residual: torch.Tensor


@dataclasses.dataclass(slots=True)
class _AffinePairBwdArgs:
    grad_output: torch.Tensor
    input_: torch.Tensor
    intermediate: torch.Tensor
    weight0: torch.Tensor
    weight1: torch.Tensor
    grad_extra_output: torch.Tensor


class _AffinePair(te.ops.FusedOperation):
    """Two scales with a residual input and a squared intermediate output."""

    fwd_args_type = _AffinePairFwdArgs
    bwd_args_type = _AffinePairBwdArgs

    @classmethod
    def forward_compute(cls, args, *, in_custom_op=False):
        intermediate = args.input_ * args.weight0
        output = intermediate * args.weight1 + args.residual
        return output, [(), (intermediate.square(), None)], (intermediate,)

    @classmethod
    def forward_compute_fake(cls, args):
        return args.input_, [(), (args.input_, None)], (args.input_,)

    @classmethod
    def backward_compute(cls, args, *, in_custom_op=False):
        dy = args.grad_output
        du = dy * args.weight1 + 2 * args.intermediate * args.grad_extra_output
        return (
            du * args.weight0,
            [((du * args.input_).sum(),), ((dy * args.intermediate).sum(),)],
            [(), (dy.clone(),)],
        )

    @classmethod
    def backward_compute_fake(cls, args):
        dy = args.grad_output
        scalar = TensorSpec(shape=(), dtype=dy.dtype, device=dy.device)
        return dy, [(scalar,), (scalar,)], [(), (dy,)]

    def pack_forward_args(self, basic_op_ctxs, input_, *, basic_op_extra_inputs, **unused):
        return _AffinePairFwdArgs(
            input_,
            self.basic_ops[0].weight,
            self.basic_ops[1].weight,
            basic_op_extra_inputs[1][0],
        )

    def forward_setup_context(self, basic_op_ctxs, args, aux):
        basic_op_ctxs[0].save_for_backward(args.input_, args.weight0)
        basic_op_ctxs[1].save_for_backward(aux[0], args.weight1)

    def pack_backward_args(self, basic_op_ctxs, grad_output, *, basic_op_grad_extra_outputs):
        x, weight0 = basic_op_ctxs[0].saved_tensors
        intermediate, weight1 = basic_op_ctxs[1].saved_tensors
        return _AffinePairBwdArgs(
            grad_output, x, intermediate, weight0, weight1, basic_op_grad_extra_outputs[1][0]
        )


def _compile_with_graphs(fn):
    graphs = []

    def backend(graph, inputs):
        graphs.append(graph)
        return torch._dynamo.lookup_backend("inductor")(graph, inputs)

    return torch.compile(fn, fullgraph=True, backend=backend), graphs


_ExecutionPath = Literal["custom_op", "eager"]


def _assert_custom_ops(
    graphs,
    name,
    *,
    forward: bool = True,
    backward: bool = True,
):
    targets = {
        str(node.target).removesuffix(".default").removesuffix("_base")
        for graph in graphs
        for module in graph.modules()
        if isinstance(module, torch.fx.GraphModule)
        for node in module.graph.nodes
        if node.op == "call_function"
    }
    for suffix, expected in (("", forward), ("_backward", backward)):
        assert (f"transformer_engine_compile.{name}{suffix}" in targets) == expected, targets


def _check_ops(fn, model, x, dy, kwargs=None):
    """Compare the pipeline with native PyTorch forward and autograd."""
    params = tuple(model.parameters())
    kwargs = kwargs or {}
    offset = kwargs.get("offset", 0)
    if isinstance(offset, QuantizedTensorStorage):
        offset = offset.dequantize()
    reference = x
    for i, weight in enumerate(params):
        reference = reference * weight
        if i == 0:
            reference = reference * kwargs.get("gain", 1.0) + offset
    output = fn(x, op_kwargs={0: kwargs})
    actual = output, torch.autograd.grad(output, (x, *params), dy)
    expected = reference, torch.autograd.grad(reference, (x, *params), dy)
    torch.testing.assert_close(actual, expected)


class _Scenario(NamedTuple):
    variant: str
    expected_warning: str | None
    forward_path: _ExecutionPath
    backward_path: _ExecutionPath


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize(
    "scenario",
    [
        _Scenario(
            variant="single",
            expected_warning=None,
            forward_path="custom_op",
            backward_path="custom_op",
        ),
        _Scenario(
            variant="single_forward",
            expected_warning="without a custom op for backward",
            forward_path="custom_op",
            backward_path="eager",
        ),
        _Scenario(
            variant="single_backward",
            expected_warning="without a custom op for forward",
            forward_path="eager",
            backward_path="custom_op",
        ),
        _Scenario(
            variant="single_eager",
            expected_warning="without a custom op",
            forward_path="eager",
            backward_path="eager",
        ),
        # A pipeline can dispatch each operation through its own custom op.
        _Scenario(
            variant="multi",
            expected_warning=None,
            forward_path="custom_op",
            backward_path="custom_op",
        ),
        # This test fusion only implements eager backward; forward still compiles.
        _Scenario(
            variant="backward_fusion",
            expected_warning="without a custom op for backward",
            forward_path="custom_op",
            backward_path="eager",
        ),
        _Scenario(
            variant="legacy",
            expected_warning="without a custom op",
            forward_path="eager",
            backward_path="eager",
        ),
    ],
    ids=lambda scenario: scenario.variant,
)
def test_te_ops_pipeline(scenario, dtype, monkeypatch):
    torch._dynamo.reset()
    if scenario.variant.startswith("single"):
        monkeypatch.setattr(
            _AffineOp,
            "compile_ops",
            tuple(
                op if path == "custom_op" else None
                for op, path in zip(
                    _AffineOp.compile_ops, (scenario.forward_path, scenario.backward_path)
                )
            ),
        )
    if scenario.variant == "backward_fusion":

        def fuse(ops, **unused):
            if len(ops) == 2 and all(isinstance(op, _AffineOp) for op in ops):
                return [_BackwardAffinePair(ops)]
            return ops

        monkeypatch.setattr(OperationFuser, "backward_fusion_functions", [fuse])
    ops = (
        [te.ops.Identity()]
        if scenario.variant == "legacy"
        else [
            _AffineOp(float(i + 2), dtype)
            for i in range(1 if scenario.variant.startswith("single") else 2)
        ]
    )
    model = te.ops.Sequential(*ops)
    compiled, graphs = _compile_with_graphs(model)
    # Keep products exact in BF16 across eager and fused reductions.
    x = (torch.randint(-8, 9, (8, 16), device="cuda").to(dtype) / 8).requires_grad_()
    dy = torch.randint_like(x, -8, 9) / 8
    with (
        pytest.warns(UserWarning, match=scenario.expected_warning)
        if scenario.expected_warning
        else contextlib.nullcontext()
    ):
        _check_ops(compiled, model, x, dy)
    _check_ops(model, model, x, dy)
    _assert_custom_ops(
        graphs,
        "_affineop",
        forward=scenario.forward_path == "custom_op",
        backward=scenario.backward_path == "custom_op",
    )
    if scenario.variant == "single_forward":
        compiled, graphs = _compile_with_graphs(model)
        with torch.no_grad():
            torch.testing.assert_close(compiled(x), x * ops[0].weight)
        _assert_custom_ops(graphs, "_affineop", backward=False)


@pytest.mark.parametrize(
    "forward,backward", [(True, True), (True, False), (False, True), (False, False)]
)
def test_te_ops_registration(forward, backward, monkeypatch):
    registered = []

    def register(**kwargs):
        registered.append(kwargs["op_name"])
        return kwargs["impl"]

    def compute(args, *, in_custom_op=False):
        return in_custom_op

    monkeypatch.setattr("transformer_engine.pytorch.ops.op.register_custom_op", register)
    monkeypatch.setattr(_AffineOp, "forward_compute", staticmethod(compute))
    monkeypatch.setattr(_AffineOp, "backward_compute", staticmethod(compute))
    monkeypatch.setattr(_AffineOp, "fwd_args_type", _AffineFwdArgs if forward else None)
    monkeypatch.setattr(_AffineOp, "bwd_args_type", _AffineBwdArgs if backward else None)
    monkeypatch.setattr(_AffineOp, "compile_ops", (None, None))
    _AffineOp._register_compile_ops()
    assert registered == (["_affineop"] if forward else []) + (
        ["_affineop_backward"] if backward else []
    )
    for custom_op, enabled in zip(_AffineOp.compile_ops, (forward, backward)):
        if enabled:
            assert custom_op(None) is True
        else:
            assert custom_op is None
    assert _AffineOp.forward_compute(None) is False
    assert _AffineOp.backward_compute(None) is False


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("use_custom_ops", [False, True])
def test_te_ops_fused_compute_contract(use_custom_ops):
    """Exercise the shared interface directly; pipeline fusion stays gated under compile."""
    torch._dynamo.reset()
    fused = _AffinePair([_AffineOp(2.0), _AffineOp(3.0)])
    x = torch.randn(8, 16, device="cuda", requires_grad=True)
    residual = torch.randn_like(x, requires_grad=True)
    dy, dextra = torch.randn_like(x), torch.randn_like(x)

    def run(input_, extra_input, grad_output, grad_extra_output):
        ctxs = [OperationContext(), OperationContext()]
        output, extras = fused.fuser_forward(
            ctxs,
            input_,
            basic_op_extra_inputs=[(), (extra_input,)],
            prev_op_grad_output_quantizer=None,
            next_op_input_quantizer=None,
            basic_op_kwargs=[{}, {}],
            use_custom_ops=use_custom_ops,
        )
        for ctx in ctxs:
            ctx.saved_tensors = ctx.to_save
        grads = fused.fuser_backward(
            ctxs,
            grad_output,
            basic_op_grad_extra_outputs=[(), (grad_extra_output, None)],
            use_custom_ops=use_custom_ops,
        )
        return output, extras, grads

    graphs = []
    if use_custom_ops:
        run, graphs = _compile_with_graphs(run)
    with torch.no_grad():
        actual = run(x, residual, dy, dextra)
    weight0, weight1 = tuple(fused.parameters())
    intermediate = x * weight0
    output, extra = intermediate * weight1 + residual, intermediate.square()
    dx, dw0, dw1, dr = torch.autograd.grad(
        (output, extra), (x, weight0, weight1, residual), (dy, dextra)
    )
    expected = output, [(), (extra, None)], (dx, [(dw0,), (dw1,)], [(), (dr,)])
    torch.testing.assert_close(actual, expected)
    _assert_custom_ops(graphs, "_affinepair", forward=use_custom_ops, backward=use_custom_ops)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.skipif(not fp8_available, reason=reason_for_no_fp8)
def test_te_ops_forward_kwargs_compile():
    torch._dynamo.reset()
    model = te.ops.Sequential(_AffineOp())
    compiled, graphs = _compile_with_graphs(model)
    quantizer = Float8CurrentScalingQuantizer(
        fp8_dtype=te.DType.kFloat8E4M3, device=torch.device("cuda")
    )
    x = torch.randn(8, 16, device="cuda", requires_grad=True)
    dy = torch.randn_like(x)
    for i, value in enumerate((0.5, 0.5, 1.5, -0.5)):
        offset = quantizer(torch.full((16,), value, device="cuda"))
        _check_ops(compiled, model, x, dy, {"offset": offset})
        if i == 1:
            warmed_graph_count = len(graphs)
        elif i > 1:
            assert len(graphs) == warmed_graph_count, "Tensor kwarg triggered recompilation"
    _assert_custom_ops(graphs, "_affineop")
    with pytest.warns(UserWarning, match="non-tensor keyword arguments"):
        for gain in (3.0, 5.0):
            _check_ops(compiled, model, x, dy, {"gain": gain})
    _assert_custom_ops(graphs[-1:], "_affineop", forward=False, backward=False)


@pytest.mark.skipif(not fp8_available, reason=reason_for_no_fp8)
@pytest.mark.parametrize("backward", [False, True])
def test_te_ops_bias_compile_with_fp8_input(backward):
    """A quantized tensor subclass must cross the Bias custom-op boundary."""
    torch._dynamo.reset()
    quantizer = Float8CurrentScalingQuantizer(fp8_dtype=te.DType.kFloat8E4M3, device="cuda")
    x = quantizer(torch.randn(32, 64, device="cuda", dtype=torch.bfloat16))
    model = te.ops.Bias(64, device="cuda", dtype=torch.bfloat16)
    compiled = torch.compile(lambda inp: model(inp), fullgraph=True)

    with contextlib.nullcontext() if backward else torch.no_grad():
        expected = model(x)
        actual = compiled(x)
        torch.testing.assert_close(actual, expected)
        if backward:
            dy = torch.randn_like(expected)
            expected_db = torch.autograd.grad(expected, model.bias, dy)[0]
            actual_db = torch.autograd.grad(actual, model.bias, dy)[0]
            torch.testing.assert_close(actual_db, expected_db)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(
    "dtype,quantization,shape,disable_rht_fusion,case,grads",
    [
        (dtype, quantization, (2, 16, 32), False, case, grads)
        for dtype in (torch.float16, torch.bfloat16)
        for quantization in (None, "fp8")
        for case in ("linear", "bias", "pair", "unfused")
        for grads in ("all", "input", "weight", "bias", "none")
    ]
    + [
        (torch.bfloat16, "nvfp4", (2, 16, 128), False, "pair", "all"),
        (torch.bfloat16, "nvfp4", (64, 128), False, "pair", "all"),
        (torch.bfloat16, "nvfp4", (64, 128), True, "pair", "all"),
        (torch.bfloat16, "nvfp4-no-rht", (2, 16, 128), False, "pair", "all"),
    ],
)
def test_te_ops_linear_bias_compile(
    dtype, quantization, shape, disable_rht_fusion, case, grads, monkeypatch
):
    monkeypatch.setenv("NVTE_NVFP4_DISABLE_RHT_CAST_FUSION", str(int(disable_rht_fusion)))
    _check_linear_bias_compile(dtype, quantization, case, grads, monkeypatch, input_shape=shape)


@pytest.mark.skipif(not nvfp4_available, reason=reason_for_no_nvfp4)
@pytest.mark.parametrize("mode", ["rht", "2d", "row-scaled"])
def test_te_ops_bias_nvfp4_layout(mode, monkeypatch):
    quantizer = NVFP4Quantizer(
        columnwise=True,
        with_rht=mode == "rht",
        with_post_rht_amax=mode == "rht",
        with_2d_quantization=mode == "2d",
        row_scaled_nvfp4=mode == "row-scaled",
        with_random_sign_mask=False,
    )

    def bgrad(inp):
        dx, ((db,),), _ = te.ops.Bias.compile_ops[1](BiasBwdArgs(inp, quantizer))
        return dx, db

    torch._dynamo.reset()
    compiled, graphs = _compile_with_graphs(bgrad)
    # Pairs preserve alignment, including distinct nonzero remainders.
    shapes = ((128, 128), (256, 256), (96, 160), (160, 224))
    if mode == "row-scaled":
        shapes = shapes[:1]
    cases = [(False, True, shape) for shape in shapes]
    if mode == "rht":
        cases += [(True, True, (128, 128)), (False, True, (128, 128))]
    if mode != "row-scaled":
        cases.append((False, False, (128, 128)))

    for i, (disable_fusion, optimize_for_gemm, shape) in enumerate(cases):
        monkeypatch.setenv("NVTE_NVFP4_DISABLE_RHT_CAST_FUSION", str(int(disable_fusion)))
        quantizer.optimize_for_gemm = optimize_for_gemm
        inp = torch.randn(shape, device="cuda", dtype=torch.bfloat16)
        torch._dynamo.mark_dynamic(inp, (0, 1))
        previous_graph_count = len(graphs)
        dx, db = compiled(inp)
        expected_db, expected_dx = tex.bgrad_quantize(inp, quantizer)
        assert dx._with_gemm_swizzled_scales == optimize_for_gemm
        assert expected_dx._with_gemm_swizzled_scales == optimize_for_gemm
        torch.testing.assert_close(db, expected_db, atol=0, rtol=0)
        torch.testing.assert_close(dx.dequantize(), expected_dx.dequantize(), atol=0, rtol=0)
        torch.testing.assert_close(
            dx._columnwise_data, expected_dx._columnwise_data, atol=0, rtol=0
        )
        if i < len(shapes) and i % 2 == 1:
            assert len(graphs) == previous_graph_count

    shape = (64, 1, 128)
    inp = torch.randn(shape, device="cuda", dtype=torch.bfloat16)
    _, expected_dx = tex.bgrad_quantize(inp, quantizer)
    _, dx_spec = fake_bgrad(to_tensor_spec(inp), quantizer)
    metadata = dx_spec.create_metadata()
    assert (
        metadata["nontensor_kwargs"]["with_gemm_swizzled_scales"]
        == expected_dx._with_gemm_swizzled_scales
    )
    for name, (inner_shape, inner_dtype) in dx_spec.quantizer.inner_tensor_specs(shape).items():
        inner = getattr(expected_dx, name)
        assert inner.shape == inner_shape
        assert inner.dtype == inner_dtype


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("backward_override", ["high_precision", "dequantized"])
def test_te_ops_linear_bias_backward_override(dtype, backward_override, monkeypatch):
    _check_linear_bias_compile(
        dtype, "fp8", "pair", "all", monkeypatch, backward_override=backward_override
    )


@pytest.mark.skipif(not fp8_available, reason=reason_for_no_fp8)
@pytest.mark.parametrize(
    "input_dtype,weight_dtype",
    [(torch.float32, torch.bfloat16), (torch.bfloat16, torch.float32)],
)
def test_te_ops_linear_saved_fp8_dtype_with_autocast(input_dtype, weight_dtype):
    """Saved FP8 tensors retain their source dtype across the custom-op boundary."""
    torch._dynamo.reset()
    model = te.ops.BasicLinear(32, 64, device="cuda", dtype=weight_dtype)
    eager_model = copy.deepcopy(model)
    fp8_recipe = recipe.Float8CurrentScaling()

    def run(module, inp):
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            with te.autocast(recipe=fp8_recipe):
                return module(inp)

    compiled, graphs = _compile_with_graphs(lambda inp: run(model, inp))
    x = torch.randn(16, 32, device="cuda", dtype=input_dtype, requires_grad=True)
    eager_x = x.detach().clone().requires_grad_()
    actual = compiled(x)
    expected = run(eager_model, eager_x)
    torch.testing.assert_close(actual, expected)

    dy = torch.randn_like(actual)
    actual_grads = torch.autograd.grad(actual, (x, model.weight), dy)
    expected_grads = torch.autograd.grad(expected, (eager_x, eager_model.weight), dy)
    torch.testing.assert_close(actual_grads, expected_grads)
    _assert_custom_ops(graphs, "basiclinear")

    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        with te.autocast(recipe=fp8_recipe):
            args = model.pack_forward_args(
                [OperationContext()],
                x,
                prev_op_grad_output_quantizer=None,
                next_op_input_quantizer=None,
                basic_op_kwargs=[{}],
            )
            _, _, (saved_input, saved_weight) = model.forward_compute_fake(args)
    assert saved_input.dtype == x.dtype
    assert saved_weight.dtype == model.weight.dtype


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_te_ops_linear_workspace_fake_mode(monkeypatch):
    def unexpected_allocation(*args, **kwargs):
        pytest.fail("Fake initialization must not populate the real workspace cache")

    monkeypatch.setattr(
        "transformer_engine.pytorch.ops.basic.basic_linear.get_cublas_workspace",
        unexpected_allocation,
    )
    with FakeTensorMode():
        te.ops.BasicLinear(32, 64, device="cuda", dtype=torch.bfloat16)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("training", [False, True])
@pytest.mark.parametrize(
    "initial_device,quantization",
    [("cuda", None), ("cpu", None), ("meta", None), ("cuda", "nvfp4"), ("cuda", "nvfp4-no-rht")],
)
def test_te_ops_linear_bias_cold_cudagraphs(training, initial_device, quantization):
    """A fresh process prevents earlier GEMMs from hiding lazy workspace allocation."""
    if quantization is not None and not nvfp4_available:
        pytest.skip(reason_for_no_nvfp4)
    script = textwrap.dedent(
        """
        import contextlib
        import copy
        import sys
        import torch
        import transformer_engine.pytorch as te
        from transformer_engine.common import recipe
        from transformer_engine.pytorch.cpp_extensions.gemm import get_cublas_workspace
        from torch._dynamo.utils import counters

        training, initial_device, quantization = sys.argv[1:]
        training = training == "True"
        is_nvfp4 = quantization != "None"
        quant_recipe = (
            recipe.NVFP4BlockScaling(
                disable_rht=quantization == "nvfp4-no-rht",
                disable_stochastic_rounding=True,
            )
            if is_nvfp4
            else None
        )
        in_features, out_features = (128, 128) if is_nvfp4 else (32, 64)
        batch_size = 32
        eager_tols = {"rtol": 0, "atol": 0} if is_nvfp4 else {}
        assert get_cublas_workspace.cache_info().currsize == 0
        linear = te.ops.BasicLinear(
            in_features, out_features, device=initial_device, dtype=torch.bfloat16
        )
        if initial_device == "cpu":
            assert get_cublas_workspace.cache_info().currsize == 0
            linear.cuda()
        elif initial_device == "meta":
            assert get_cublas_workspace.cache_info().currsize == 0
            linear.to_empty(device="cuda")
            linear.reset_parameters()
        assert get_cublas_workspace.cache_info().currsize > 0
        model = te.ops.Sequential(linear, te.ops.Bias(out_features, dtype=torch.bfloat16))
        reference_model = copy.deepcopy(model)
        x = torch.randn(
            batch_size, in_features, device="cuda", dtype=torch.bfloat16, requires_grad=training
        )
        targets = (x, *model.parameters())
        reference_targets = (x, *reference_model.parameters())
        dy = torch.randn(batch_size, out_features, device="cuda", dtype=torch.bfloat16)

        def forward(x, module):
            if quant_recipe is None:
                return module(x)
            with te.autocast(recipe=quant_recipe):
                return module(x)

        compiled = torch.compile(forward, fullgraph=True, mode="reduce-overhead")
        counters.clear()
        with contextlib.nullcontext() if training else torch.no_grad():
            for _ in range(5):
                torch.compiler.cudagraph_mark_step_begin()
                actual = compiled(x, model)
                if training:
                    grads = torch.autograd.grad(actual, targets, dy)
                # Eager reference runs only after the first compiled invocation.
                expected = forward(x, reference_model)
                torch.testing.assert_close(actual, expected, **eager_tols)
                if training:
                    expected_grads = torch.autograd.grad(expected, reference_targets, dy)
                    torch.testing.assert_close(grads, expected_grads, **eager_tols)
                    del grads, expected_grads
                del actual, expected
        torch.cuda.synchronize()
        assert not counters["inductor"]["cudagraph_skips"], counters["inductor"]
        assert counters["inductor"]["cudagraph_recorded_non_static_inputs"] > 0, dict(
            counters["inductor"]
        )
        """
    )
    result = subprocess.run(
        [sys.executable, "-c", script, str(training), initial_device, str(quantization)],
        capture_output=True,
        text=True,
        check=False,
        timeout=180,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def _check_linear_bias_compile(
    dtype,
    quantization,
    case,
    grads,
    monkeypatch,
    *,
    backward_override=None,
    input_shape=(2, 16, 32),
):
    is_nvfp4 = quantization in ("nvfp4", "nvfp4-no-rht")
    if quantization == "fp8" and not fp8_available:
        pytest.skip(reason_for_no_fp8)
    if is_nvfp4 and not nvfp4_available:
        pytest.skip(reason_for_no_nvfp4)
    if (case == "linear" and grads == "bias") or (case == "bias" and grads == "weight"):
        pytest.skip("Requested parameter is absent")
    torch._dynamo.reset()
    if case == "unfused":
        monkeypatch.setattr(OperationFuser, "forward_fusion_functions", [])
    in_features = input_shape[-1]
    out_features = 128 if is_nvfp4 else 64
    ops = []
    if case != "bias":
        ops.append(te.ops.BasicLinear(in_features, out_features, dtype=dtype))
        ops[-1].weight.requires_grad_(grads in ("all", "weight"))
    if case != "linear":
        ops.append(te.ops.Bias(in_features if case == "bias" else out_features, dtype=dtype))
        ops[-1].bias.requires_grad_(grads in ("all", "bias"))
    model = te.ops.Sequential(*ops)
    eager_model = copy.deepcopy(model)
    quant_recipe = None
    if quantization == "fp8":
        quant_recipe = recipe.Float8CurrentScaling(backward_override=backward_override)
    elif is_nvfp4:
        quant_recipe = recipe.NVFP4BlockScaling(
            disable_rht=quantization == "nvfp4-no-rht", disable_stochastic_rounding=True
        )
    eager_tols = {"rtol": 0, "atol": 0} if is_nvfp4 else {}

    def run(x, module=model):
        if quant_recipe is None:
            return module(x)
        with te.autocast(recipe=quant_recipe):
            return module(x)

    compiled, graphs = _compile_with_graphs(run)
    x = torch.randn(input_shape, device="cuda", dtype=dtype)
    x.requires_grad_(grads in ("all", "input"))
    targets = tuple(t for t in (x, *model.parameters()) if t.requires_grad)
    eager_targets = tuple(t for t in (x, *eager_model.parameters()) if t.requires_grad)
    graph_count = None
    with torch.no_grad() if grads == "none" else contextlib.nullcontext():
        for iteration in range(3):
            check_reference = iteration == 0 and not is_nvfp4
            with torch.no_grad():
                for tensor in (x, *model.parameters()):
                    if check_reference:
                        # These binary fractions survive FP8 quantization exactly,
                        # allowing a strict comparison with native PyTorch.
                        tensor.copy_(torch.randint(-2, 3, tensor.shape, device=tensor.device) / 16)
                    else:
                        tensor.uniform_(-0.5, 0.5)
                for param, eager_param in zip(model.parameters(), eager_model.parameters()):
                    eager_param.copy_(param)
            actual = compiled(x)
            expected = run(x, eager_model)
            torch.testing.assert_close(actual, expected, **eager_tols)
            if check_reference:
                reference = x.double()
                for op in ops:
                    reference = (
                        torch.nn.functional.linear(reference, op.weight.double())
                        if isinstance(op, BasicLinear)
                        else reference + op.bias.double()
                    )
                torch.testing.assert_close(
                    actual, reference, check_dtype=False, **dtype_tols(dtype)
                )
            if targets:
                dy = (
                    torch.randint_like(actual, -2, 3) / 16
                    if check_reference
                    else torch.randn_like(actual)
                )
                actual_grads = torch.autograd.grad(actual, targets, dy)
                torch.testing.assert_close(
                    actual_grads, torch.autograd.grad(expected, eager_targets, dy), **eager_tols
                )
                if check_reference:
                    torch.testing.assert_close(
                        actual_grads,
                        torch.autograd.grad(reference, targets, dy.double()),
                        **dtype_tols(dtype),
                    )
            if iteration == 1:
                graph_count = len(graphs)
            elif iteration == 2:
                assert len(graphs) == graph_count
    _assert_custom_ops(
        graphs,
        "forwardlinearbiasactivation",
        forward=case == "pair",
        backward=False,
    )
    _assert_custom_ops(
        graphs,
        "basiclinear",
        forward=case in ("linear", "unfused"),
        backward=case != "bias" and grads in ("all", "input", "weight"),
    )
    _assert_custom_ops(
        graphs,
        "bias",
        forward=case in ("bias", "unfused"),
        backward=case != "linear" and bool(targets),
    )


def _ops_activation_reference(
    name,
    x,
    *,
    beta1=4.0,
    beta2=25.0,
    limit=7.0,
    alpha=1.702,
    glu_linear_offset=1.0,
    interleave_size=None,
):
    gate = None
    if name in ("GLU", "GEGLU", "QGEGLU", "ReGLU", "SReGLU", "SwiGLU", "SiTUGLU", "ClampedSwiGLU"):
        if interleave_size is None:
            x, gate = x.chunk(2, dim=-1)
        else:
            x, gate = x.reshape(*x.shape[:-1], -1, 2, interleave_size).unbind(-2)
            x, gate = x.flatten(-2), gate.flatten(-2)
    if name in ("GELU", "GEGLU"):
        x = torch.nn.functional.gelu(x, approximate="tanh")
    elif name in ("QGELU", "QGEGLU"):
        x = x * torch.sigmoid(1.702 * x)
    elif name in ("ReLU", "ReGLU"):
        x = x.relu()
    elif name in ("SReLU", "SReGLU"):
        x = x.relu().square()
    elif name in ("SiLU", "SwiGLU"):
        x = torch.nn.functional.silu(x)
    elif name == "SiTUGLU":
        x = beta1 * torch.tanh(x / beta1) * x.sigmoid()
        gate = beta2 * torch.tanh(gate / beta2)
    elif name == "ClampedSwiGLU":
        x = x.clamp(max=limit)
        x = x * torch.sigmoid(alpha * x)
        gate = gate.clamp(min=-limit, max=limit) + glu_linear_offset
    elif name == "GLU":
        x = x.sigmoid()
    else:
        raise ValueError(name)
    return x if gate is None else x * gate


def _check_te_ops_activation_compile(
    activation,
    *,
    dtype=torch.float32,
    layout="contiguous",
    cache_input=False,
    autocast=False,
    training=True,
    interleave_size=None,
    dynamic=False,
    activation_kwargs=None,
):
    if (layout == "fp8" or cache_input) and not fp8_available:
        pytest.skip(reason_for_no_fp8)
    torch._dynamo.reset()
    activation_kwargs = activation_kwargs or {}
    kwargs = {"cache_quantized_input": cache_input, **activation_kwargs}
    if interleave_size is not None:
        kwargs["glu_interleave_size"] = interleave_size
    model = te.ops.Sequential(getattr(te.ops, activation)(**kwargs))

    def run(x):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=autocast):
            return model(x)

    compiled, graphs = _compile_with_graphs(run)
    eager_reference = autocast or dynamic
    tols = {} if eager_reference else dtype_tols(dtype)
    for step, rows in enumerate((16, 16, 32, 48) if dynamic else (32,)):
        shape = (rows, 64) if dynamic else (2, 16, 64)
        x = torch.randn(shape, device="cuda", dtype=dtype)
        if layout == "fp8" or (cache_input and not eager_reference):
            quantizer = Float8CurrentScalingQuantizer(te.DType.kFloat8E4M3, device="cuda")
            x = quantizer(x)
            if layout != "fp8":
                x = x.dequantize()
        if layout == "strided":
            x = x.transpose(0, 1)
        x = x.detach().requires_grad_(training)
        if dynamic:
            torch._dynamo.mark_dynamic(x, 0)
        ref_x = (
            x.detach().clone()
            if eager_reference
            else (x.dequantize() if layout == "fp8" else x).detach().double()
        ).requires_grad_(training)
        with torch.set_grad_enabled(training):
            if layout == "strided":
                with pytest.raises(
                    Exception, match="requires contiguous inputs under torch.compile"
                ):
                    compiled(x)
                actual = run(x)
            else:
                actual = compiled(x)
            expected = (
                run(ref_x)
                if eager_reference
                else _ops_activation_reference(
                    activation, ref_x, interleave_size=interleave_size, **activation_kwargs
                )
            )
            torch.testing.assert_close(actual.to(expected.dtype), expected, **tols)
            if training:
                dy = torch.randn_like(actual)
                got = torch.autograd.grad(actual, x, dy)[0]
                want = torch.autograd.grad(expected, ref_x, dy.to(expected.dtype))[0]
                torch.testing.assert_close(got.to(want.dtype), want, **tols)
        if autocast:
            assert actual.dtype == torch.bfloat16
            torch.testing.assert_close(x, ref_x)
        if dynamic:
            if step == 1:
                graph_count = len(graphs)
            elif step > 1:
                assert len(graphs) == graph_count
    if layout != "strided":
        _assert_custom_ops(graphs, activation.lower(), backward=training)


@pytest.mark.parametrize(
    "activation",
    [
        "GELU",
        "GEGLU",
        "GLU",
        "QGELU",
        "QGEGLU",
        "ReLU",
        "ReGLU",
        "SReLU",
        "SReGLU",
        "SiLU",
        "SwiGLU",
        "SiTUGLU",
        "ClampedSwiGLU",
    ],
)
def test_te_ops_activation_compile(activation):
    _check_te_ops_activation_compile(activation, dtype=torch.bfloat16)


@pytest.mark.parametrize("activation", ["GELU", "GEGLU", "SwiGLU"])
@pytest.mark.parametrize(
    "dtype,layout,cache_input",
    [
        (torch.float32, "contiguous", False),
        (torch.float16, "contiguous", False),
        (torch.bfloat16, "strided", False),
        (torch.bfloat16, "fp8", False),
        (torch.bfloat16, "contiguous", True),
        (torch.bfloat16, "fp8", True),
    ],
)
def test_te_ops_activation_variants_compile(activation, dtype, layout, cache_input):
    _check_te_ops_activation_compile(
        activation, dtype=dtype, layout=layout, cache_input=cache_input
    )


@pytest.mark.parametrize("activation", ["GELU", "SwiGLU", "SiTUGLU", "ClampedSwiGLU"])
@pytest.mark.parametrize("cache_input", [False, True])
@pytest.mark.parametrize("training", [False, True])
def test_te_ops_activation_autocast_compile(activation, cache_input, training):
    _check_te_ops_activation_compile(
        activation, cache_input=cache_input, autocast=True, training=training
    )


@pytest.mark.parametrize("activation", ["SwiGLU", "SiTUGLU", "ClampedSwiGLU"])
@pytest.mark.parametrize("cache_input", [False, True])
@pytest.mark.parametrize("interleave_size", [None, 4])
def test_te_ops_swiglu_dynamic_compile(activation, cache_input, interleave_size):
    _check_te_ops_activation_compile(
        activation, cache_input=cache_input, interleave_size=interleave_size, dynamic=True
    )


@pytest.mark.parametrize("beta1,beta2", [(0.75, 1.5), (3.0, 12.0)])
def test_te_ops_situglu_parameters_compile(beta1, beta2):
    _check_te_ops_activation_compile(
        "SiTUGLU",
        cache_input=True,
        interleave_size=4,
        activation_kwargs={"beta1": beta1, "beta2": beta2},
    )


@pytest.mark.parametrize("limit,alpha,glu_linear_offset", [(0.75, 1.3, 0.0), (1.25, 2.0, 0.5)])
def test_te_ops_clamped_swiglu_parameters_compile(limit, alpha, glu_linear_offset):
    _check_te_ops_activation_compile(
        "ClampedSwiGLU",
        cache_input=True,
        interleave_size=4,
        activation_kwargs={"limit": limit, "alpha": alpha, "glu_linear_offset": glu_linear_offset},
    )


@pytest.mark.parametrize(
    "normalization,activation,quantization,training,mode",
    [
        (norm, act, quant, training, mode)
        for quant in (None, "fp8", "nvfp4", "nvfp4_no_rht")
        for norm, act, training, mode in (
            ("LayerNorm", "GELU", True, "default"),
            (None, "ReLU", True, "default"),
            (None, "GEGLU", True, "default"),
            ("RMSNorm", "SwiGLU", True, "default"),
            (None, "SiTUGLU", True, "default"),
            (None, "ClampedSwiGLU", True, "default"),
            ("LayerNorm", "GELU", False, "default"),
            ("RMSNorm", "SwiGLU", False, "default"),
            ("LayerNorm", "GELU", True, "reduce-overhead"),
            ("RMSNorm", "SwiGLU", True, "reduce-overhead"),
        )
    ]
    + [
        ("LayerNorm", "GELU", "mxfp8", True, "default"),
        ("RMSNorm", "SwiGLU", "mxfp8", True, "default"),
        ("LayerNorm", "GELU", "mxfp8", False, "default"),
        ("LayerNorm", "GELU", "mxfp8", True, "reduce-overhead"),
        ("RMSNorm", "SwiGLU", "mxfp8", True, "reduce-overhead"),
    ],
)
def test_te_ops_mlp_compile(normalization, activation, quantization, training, mode, monkeypatch):
    nvfp4 = quantization in ("nvfp4", "nvfp4_no_rht")
    if nvfp4 and not nvfp4_available:
        pytest.skip(reason_for_no_nvfp4)
    if quantization == "fp8" and not fp8_available:
        pytest.skip(reason_for_no_fp8)
    if quantization == "mxfp8" and not mxfp8_available:
        pytest.skip(reason_for_no_mxfp8)
    dtype = torch.float16 if quantization is None else torch.bfloat16
    tols = {"rtol": 0, "atol": 0} if nvfp4 or not training else {}
    torch._dynamo.reset()
    counters.clear()
    monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", False)
    in_features, hidden = (128, 128) if nvfp4 or quantization == "mxfp8" else (32, 64)
    gated = activation in ("GEGLU", "SwiGLU", "SiTUGLU", "ClampedSwiGLU")
    cache_input = training and activation == "GELU" and quantization == "fp8"
    if quantization == "mxfp8":
        rows = 128
    elif quantization == "nvfp4" and (activation == "GELU" or normalization is not None):
        rows = 64
    else:
        rows = 32
    ops = [
        te.ops.Linear(in_features, hidden * (2 if gated else 1), device="cuda", dtype=dtype),
        getattr(te.ops, activation)(cache_quantized_input=cache_input),
        te.ops.Linear(hidden, in_features, device="cuda", dtype=dtype),
    ]
    if normalization is not None:
        ops.insert(0, getattr(te.ops, normalization)(in_features, device="cuda", dtype=dtype))
    model = te.ops.Sequential(*ops).train(training).requires_grad_(training)
    if training:
        with torch.no_grad():
            for param in model.parameters():
                param.copy_(torch.randint(0, 3, param.shape, device=param.device) / 32)
    eager_model = copy.deepcopy(model)
    if nvfp4:
        quant_recipe = recipe.NVFP4BlockScaling(
            disable_rht=quantization == "nvfp4_no_rht", disable_stochastic_rounding=True
        )
    elif quantization == "mxfp8":
        quant_recipe = recipe.MXFP8BlockScaling()
    else:
        quant_recipe = recipe.Float8CurrentScaling(backward_override=None) if quantization else None

    def run(x, module=model):
        if quant_recipe is None:
            return module(x)
        with te.autocast(recipe=quant_recipe):
            return module(x)

    if mode == "default":
        compiled, graphs = _compile_with_graphs(run)
    else:
        compiled, graphs = torch.compile(run, fullgraph=True, mode=mode), []
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    eager_optimizer = torch.optim.SGD(eager_model.parameters(), lr=0.01)
    for step in range(4 if training else 1):
        torch.compiler.cudagraph_mark_step_begin()
        shape = (2, rows // 2, in_features) if training else (rows, in_features)
        x = torch.randn(shape, device="cuda", dtype=dtype, requires_grad=training)
        if training and step == 0:
            # Keep the independent reference reductions well-conditioned.
            with torch.no_grad():
                x.copy_(torch.randint(0, 9, x.shape, device=x.device) / 8)
        eager_x = x.detach().clone().requires_grad_(training)
        with torch.set_grad_enabled(training):
            actual = compiled(x)
            expected = run(eager_x, eager_model)
        torch.testing.assert_close(actual, expected, **tols)
        if not training:
            continue
        dy = torch.randn_like(actual)
        if step == 0:
            dy.copy_(torch.randint(0, 9, dy.shape, device=dy.device) / 8)
        actual.backward(dy)
        expected.backward(dy)
        torch.testing.assert_close(x.grad, eager_x.grad, **tols)
        for param, reference in zip(model.parameters(), eager_model.parameters()):
            torch.testing.assert_close(param.grad, reference.grad, **tols)
        if quantization is None and normalization is None and step == 0:
            ref_x = x.detach().clone().requires_grad_()
            params = [p.detach().clone().requires_grad_() for p in model.parameters()]
            ref = torch.nn.functional.linear(ref_x.float(), *[p.float() for p in params[:2]])
            ref = _ops_activation_reference(activation, ref.to(dtype).float()).to(dtype)
            ref = torch.nn.functional.linear(ref.float(), *[p.float() for p in params[2:]])
            ref = ref.to(dtype)
            grads = torch.autograd.grad(ref, (ref_x, *params), dy)
            torch.testing.assert_close(actual, ref, **dtype_tols(dtype))
            for got, want in zip((x.grad, *(p.grad for p in model.parameters())), grads):
                torch.testing.assert_close(got, want, **dtype_tols(dtype))
        optimizer.step()
        eager_optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        eager_optimizer.zero_grad(set_to_none=True)
        if step == 1:
            graph_count = len(graphs)
        elif step > 1:
            assert len(graphs) == graph_count
        del actual, expected, x, eager_x
    if mode == "default":
        if normalization is not None:
            _assert_custom_ops(graphs, normalization.lower(), backward=training)
        fused = training and quantization is not None and activation in ("GELU", "ReLU")
        _assert_custom_ops(graphs, activation.lower(), backward=training and not fused)
        _assert_custom_ops(graphs, "backwardactivationbias", forward=False, backward=fused)
    else:
        assert not counters["inductor"]["cudagraph_skips"], counters["inductor"]
        assert counters["inductor"]["cudagraph_recorded_non_static_inputs"] > 0


def _ops_normalization_reference(normalization, x, params, *, eps, zero_centered_gamma):
    if normalization == "L2Normalization":
        return x * torch.rsqrt(x.square().sum(-1, keepdim=True) + eps)
    weight = params[0] + 1 if zero_centered_gamma else params[0]
    if normalization == "RMSNorm":
        return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps) * weight
    return torch.nn.functional.layer_norm(x, weight.shape, weight, params[1], eps)


def _check_te_ops_normalization_compile(
    normalization,
    *,
    dtype=torch.float32,
    layout="contiguous",
    zero_centered_gamma=False,
    autocast=False,
    training=True,
    dynamic=False,
    use_module=False,
):
    if layout == "fp8" and not fp8_available:
        pytest.skip(reason_for_no_fp8)
    torch._dynamo.reset()
    eps = 1e-5
    if normalization == "L2Normalization":
        model = te.ops.Sequential(te.ops.L2Normalization(eps=eps))
    elif use_module:
        model = getattr(te, normalization)(
            64, eps=eps, zero_centered_gamma=zero_centered_gamma, device="cuda", dtype=dtype
        )
    else:
        model = te.ops.Sequential(
            getattr(te.ops, normalization)(
                64, eps=eps, zero_centered_gamma=zero_centered_gamma, device="cuda", dtype=dtype
            )
        )
    params = tuple(model.parameters())
    with torch.no_grad():
        for param in params:
            param.copy_(torch.randn_like(param))

    def run(x):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=autocast):
            return model(x)

    compiled, graphs = _compile_with_graphs(run)
    eager_reference = autocast or dynamic
    tols = {} if eager_reference else dtype_tols(dtype)
    for step, rows in enumerate((16, 16, 32, 48) if dynamic else (32,)):
        shape = (rows, 64) if dynamic else (2, 16, 64)
        x = torch.randn(shape, device="cuda", dtype=dtype)
        if layout == "fp8":
            quantizer = Float8CurrentScalingQuantizer(te.DType.kFloat8E4M3, device="cuda")
            x = quantizer(x)
        if layout == "strided":
            x = x.transpose(0, 1)
        x = x.detach().requires_grad_(training)
        if dynamic:
            torch._dynamo.mark_dynamic(x, 0)
        if eager_reference:
            ref_x = x.detach().clone().requires_grad_(training)
            ref_params = params
        else:
            ref_x = (x.dequantize() if layout == "fp8" else x).detach().double()
            ref_x.requires_grad_(training)
            ref_params = tuple(p.detach().double().requires_grad_(training) for p in params)
        with torch.set_grad_enabled(training):
            if layout == "strided":
                with pytest.raises(
                    Exception, match="requires contiguous inputs under torch.compile"
                ):
                    compiled(x)
                actual = run(x)
            else:
                actual = compiled(x)
            expected = (
                run(ref_x)
                if eager_reference
                else _ops_normalization_reference(
                    normalization,
                    ref_x,
                    ref_params,
                    eps=eps,
                    zero_centered_gamma=zero_centered_gamma,
                )
            )
            torch.testing.assert_close(actual.to(expected.dtype), expected, **tols)
            if training:
                dy = torch.randn_like(actual)
                got = torch.autograd.grad(actual, (x, *params), dy)
                want = torch.autograd.grad(expected, (ref_x, *ref_params), dy.to(expected.dtype))
                for grad, reference in zip(got, want):
                    torch.testing.assert_close(grad.to(reference.dtype), reference, **tols)
        if autocast and normalization != "L2Normalization":
            assert actual.dtype == torch.bfloat16
        if dynamic:
            if step == 1:
                graph_count = len(graphs)
            elif step > 1:
                assert len(graphs) == graph_count
    if layout != "strided":
        _assert_custom_ops(graphs, normalization.lower(), backward=training)


@pytest.mark.parametrize(
    "normalization,dtype,layout,training",
    [
        ("LayerNorm", torch.float32, "contiguous", True),
        ("LayerNorm", torch.float16, "contiguous", False),
        ("LayerNorm", torch.bfloat16, "strided", True),
        ("LayerNorm", torch.bfloat16, "fp8", True),
        ("RMSNorm", torch.float16, "contiguous", False),
        ("RMSNorm", torch.bfloat16, "fp8", True),
        ("L2Normalization", torch.bfloat16, "contiguous", True),
        ("L2Normalization", torch.float16, "contiguous", False),
        ("L2Normalization", torch.bfloat16, "fp8", True),
    ],
)
def test_te_ops_normalization_variants_compile(normalization, dtype, layout, training):
    _check_te_ops_normalization_compile(
        normalization, dtype=dtype, layout=layout, training=training
    )


@pytest.mark.parametrize("normalization", ["LayerNorm", "RMSNorm"])
def test_te_ops_normalization_autocast_compile(normalization):
    _check_te_ops_normalization_compile(
        normalization, zero_centered_gamma=True, autocast=True, use_module=True
    )


@pytest.mark.parametrize("normalization", ["LayerNorm", "RMSNorm"])
def test_te_ops_normalization_dynamic_compile(normalization):
    _check_te_ops_normalization_compile(normalization, dynamic=True)


@pytest.mark.parametrize("normalization", ["LayerNorm", "RMSNorm"])
@pytest.mark.parametrize("quantization", [None, "fp8"])
def test_te_ops_normalization_multidim_compile(normalization, quantization):
    if quantization == "fp8" and not fp8_available:
        pytest.skip(reason_for_no_fp8)
    torch._dynamo.reset()
    dtype = torch.bfloat16
    norm = getattr(te.ops, normalization)((2, 32), device="cuda", dtype=dtype)
    with torch.no_grad():
        for param in norm.parameters():
            param.copy_(torch.randn_like(param))
    ops = [norm]
    if quantization == "fp8":
        ops.append(te.ops.BasicLinear(32, 32, device="cuda", dtype=dtype))
    model = te.ops.Sequential(*ops)
    eager_model = copy.deepcopy(model)
    quant_recipe = recipe.Float8CurrentScaling(backward_override=None) if quantization else None

    def run(x, module=model):
        if quant_recipe is None:
            return module(x)
        with te.autocast(recipe=quant_recipe):
            return module(x)

    compiled, graphs = _compile_with_graphs(run)
    x = torch.randn(16, 2, 32, device="cuda", dtype=dtype, requires_grad=True)
    eager_x = x.detach().clone().requires_grad_()
    actual = compiled(x)
    expected = run(eager_x, eager_model)
    torch.testing.assert_close(actual, expected)
    dy = torch.randn_like(actual)
    actual.backward(dy)
    expected.backward(dy)
    torch.testing.assert_close(x.grad, eager_x.grad)
    for param, reference in zip(model.parameters(), eager_model.parameters()):
        torch.testing.assert_close(param.grad, reference.grad)
    _assert_custom_ops(graphs, normalization.lower(), backward=True)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("tensor_format", ["sbhd", "bshd", "thd"])
@pytest.mark.parametrize("interleaved", [False, True])
@pytest.mark.parametrize("cp_size", [1, 2])
def test_rope_torch_compile(dtype, tensor_format, interleaved, cp_size):
    from transformer_engine.pytorch.attention.rope import apply_rotary_pos_emb

    torch.manual_seed(4321)
    freqs = te.RotaryPositionEmbedding(64, rotary_percent=0.5, interleaved=interleaved)(40)
    positions = torch.tensor([1, 3], device="cuda", dtype=torch.int32)
    cu_seqlens = torch.tensor([0, 16, 24], device="cuda", dtype=torch.int32)
    shape = {"sbhd": (16, 2, 4, 64), "bshd": (2, 16, 4, 64), "thd": (24 // cp_size, 4, 64)}[
        tensor_format
    ]
    inp = torch.randn((*shape[:-1], 128), device="cuda", dtype=dtype)[..., ::2].requires_grad_()
    kwargs = dict(
        tensor_format=tensor_format,
        start_positions=positions,
        interleaved=interleaved,
        cu_seqlens=cu_seqlens if tensor_format == "thd" else None,
        cp_size=cp_size,
        cp_rank=cp_size - 1,
    )

    def fused(x):
        return apply_rotary_pos_emb(x, freqs, fused=True, **kwargs)

    torch._dynamo.reset()
    actual = torch.compile(fused, fullgraph=True)(inp)
    expected = apply_rotary_pos_emb(inp.float(), freqs, fused=False, **kwargs).to(dtype)
    grad = torch.randn_like(expected)
    (actual_grad,) = torch.autograd.grad(actual, inp, grad)
    (expected_grad,) = torch.autograd.grad(expected, inp, grad)
    torch.testing.assert_close(actual, expected, **dtype_tols(dtype))
    torch.testing.assert_close(actual_grad, expected_grad, **dtype_tols(dtype))
