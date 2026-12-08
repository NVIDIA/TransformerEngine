# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

import math

import pytest
import torch

import transformer_engine.pytorch as te
from transformer_engine.pytorch.ops.fused.grouped_mlp import (
    GroupedMLP_CuTeGEMMGLU,
    fuse_glu_ops,
)
from transformer_engine.pytorch.ops.fuser import OperationFuser
from transformer_engine.pytorch.utils import deinterleave_glu_tensor
from transformer_engine.pytorch.models import DeepSeekV3Layer, DeepSeekV3MoE, MultiLatentAttention
from utils import make_recipe, quantization_tols

SEQ_LEN = 128
BATCH = 2
HIDDEN = 256
HEADS = 4
DTYPE = torch.bfloat16

MLA_KWARGS = dict(
    q_lora_rank=96,
    kv_lora_rank=64,
    qk_nope_head_dim=64,
    qk_rope_head_dim=32,
    v_head_dim=64,
)


def _input(requires_grad=True):
    torch.manual_seed(1234)
    return torch.randn(
        SEQ_LEN, BATCH, HIDDEN, dtype=DTYPE, device="cuda", requires_grad=requires_grad
    )


@pytest.mark.parametrize("mscale_all_dim", [0.0, 1.0])
def test_mla_yarn_softmax_scale(mscale_all_dim):
    mla = MultiLatentAttention(
        HIDDEN,
        HEADS,
        params_dtype=DTYPE,
        rope_scaling_factor=40.0,
        original_max_position_embeddings=64,
        mscale_all_dim=mscale_all_dim,
        **MLA_KWARGS,
    )
    m = 0.1 * mscale_all_dim * math.log(40.0) + 1.0
    qk_head_dim = MLA_KWARGS["qk_nope_head_dim"] + MLA_KWARGS["qk_rope_head_dim"]
    assert mla.softmax_scale == pytest.approx(m * m / math.sqrt(qk_head_dim))


def test_mla_inference_mode_then_training():
    mla = MultiLatentAttention(HIDDEN, HEADS, params_dtype=DTYPE, **MLA_KWARGS)
    with torch.inference_mode():
        mla(_input(requires_grad=False))
    x = _input(requires_grad=True)
    mla(x).sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()


def test_dense_layer_rejects_moe_kwargs():
    with pytest.raises(TypeError, match="topk"):
        DeepSeekV3Layer(HIDDEN, HEADS, ffn_hidden_size=128, topk=2, **MLA_KWARGS)


@pytest.mark.parametrize("shared", [False, True], ids=["no_shared", "shared"])
@pytest.mark.parametrize("grouped", [False, True], ids=["ungrouped", "grouped"])
@pytest.mark.parametrize("topk", [2, 4])
@pytest.mark.parametrize("quantization", [None, "fp8_block_scaling"])
def test_moe_matches_dense_reference(shared, grouped, topk, quantization):
    """Routed output must equal the prob-weighted sum of the selected expert MLPs."""
    if quantization is not None:
        available, reason = te.is_fp8_block_scaling_available(return_reason=True)
        if not available:
            pytest.skip(reason)
    torch.manual_seed(0)
    num_experts = 4
    moe = DeepSeekV3MoE(
        HIDDEN,
        moe_ffn_hidden_size=128,
        num_experts=num_experts,
        topk=topk,
        num_groups=2 if grouped else None,
        group_topk=topk // 2 if grouped else None,
        shared_expert_ffn_hidden_size=128 if shared else None,
        params_dtype=DTYPE,
    )
    x = _input()
    with te.autocast(enabled=quantization is not None, recipe=make_recipe(quantization)):
        out = moe(x)
    assert out.shape == x.shape
    assert torch.isfinite(out).all()
    out.sum().backward()
    assert torch.isfinite(x.grad).all()
    for name, parameter in moe.named_parameters():
        if parameter.requires_grad:
            assert parameter.grad is not None, name
            assert torch.isfinite(parameter.grad).all(), name

    tokens = x.detach().reshape(-1, HIDDEN)
    probs, _ = moe._route(moe.gate(tokens).float())
    assert (probs > 0).sum(dim=1).eq(topk).all()
    assert moe._last_tokens_per_expert.sum().item() == tokens.shape[0] * topk

    fc1, _, fc2 = moe.experts
    quantizers = [
        te.Float8BlockQuantizer(
            fp8_dtype=te.DType.kFloat8E4M3,
            rowwise=True,
            columnwise=False,
            block_scaling_dim=dim,
        )
        for dim in (1, 2)
    ]

    def qdq(tensor, block_dim):
        if quantization is None:
            return tensor
        return quantizers[block_dim - 1](tensor).dequantize(dtype=DTYPE)

    ref_tokens = qdq(tokens, 1)
    ref = torch.zeros_like(tokens)
    for e in range(num_experts):
        w1 = deinterleave_glu_tensor(qdq(getattr(fc1, f"weight{e}"), 2), 32)
        w2 = qdq(getattr(fc2, f"weight{e}"), 2)
        gate_part, lin_part = (ref_tokens @ w1.t()).chunk(2, dim=-1)
        act = torch.nn.functional.silu(gate_part.float()) * lin_part.float()
        act = qdq(act.to(DTYPE) * probs[:, e : e + 1].to(DTYPE), 1)
        ref += act @ w2.t()
    if shared:
        with te.autocast(enabled=quantization is not None, recipe=make_recipe(quantization)):
            ref += moe.shared_expert(tokens)
    torch.testing.assert_close(out.reshape(-1, HIDDEN), ref, rtol=0.05, atol=0.05)

    bias_before = moe.expert_bias.clone()
    moe.update_expert_bias()
    assert torch.isfinite(moe.expert_bias).all()
    if topk < num_experts:
        assert not torch.equal(bias_before, moe.expert_bias)


@pytest.mark.parametrize("quantization", ["mxfp8", "nvfp4_rht"])
def test_moe_fused_quantized_uneven_expert_rows(monkeypatch, quantization):
    available_fn = te.is_mxfp8_available if quantization == "mxfp8" else te.is_nvfp4_available
    available, reason = available_fn(return_reason=True)
    if not available:
        pytest.skip(reason)

    recipe = make_recipe(quantization)
    torch.manual_seed(0)
    moe = DeepSeekV3MoE(HIDDEN, 128, num_experts=2, topk=1, params_dtype=DTYPE)
    fused_ops = fuse_glu_ops(list(moe.experts), recipe=recipe)
    if (
        fuse_glu_ops not in OperationFuser.forward_backward_fusion_functions
        or len(fused_ops) != 1
        or not isinstance(fused_ops[0], GroupedMLP_CuTeGEMMGLU)
    ):
        pytest.skip("requires the fused grouped MLP")
    reference = DeepSeekV3MoE(HIDDEN, 128, num_experts=2, topk=1, params_dtype=DTYPE)
    reference.load_state_dict(moe.state_dict())
    with torch.no_grad():
        for module in (moe, reference):
            module.gate.weight.zero_()
            module.gate.weight[0, 0] = 1
            module.gate.weight[1, 0] = -1

    tokens = torch.empty(512, HIDDEN, device="cuda", dtype=DTYPE).uniform_(-0.25, 0.25)
    tokens[:128, 0] = 2
    tokens[128:, 0] = -2
    x = tokens.detach().requires_grad_()
    x_ref = tokens.detach().clone().requires_grad_()
    grad = torch.empty_like(tokens).uniform_(-0.25, 0.25)
    splits = []
    moe.experts.register_forward_pre_hook(lambda _module, args: splits.append(args[1].clone()))

    with te.autocast(enabled=True, recipe=recipe):
        out = moe(x)
    out.backward(grad.clone())
    assert torch.equal(splits[0], torch.tensor([256, 512], device="cuda"))
    fused_op = moe.experts._module_groups[0]._forward_ops[0][0]
    assert isinstance(fused_op, GroupedMLP_CuTeGEMMGLU)

    monkeypatch.setattr(
        OperationFuser,
        "forward_backward_fusion_functions",
        [fn for fn in OperationFuser.forward_backward_fusion_functions if fn is not fuse_glu_ops],
    )
    ref_splits = []
    reference.experts.register_forward_pre_hook(
        lambda _module, args: ref_splits.append(args[1].clone())
    )
    with te.autocast(enabled=True, recipe=make_recipe(quantization)):
        ref_out = reference(x_ref)
    ref_out.backward(grad.clone())
    assert torch.equal(ref_splits[0], splits[0])

    tols = quantization_tols(quantization)
    torch.testing.assert_close(out, ref_out, **tols)
    torch.testing.assert_close(x.grad, x_ref.grad, **tols)
    ref_params = dict(reference.named_parameters())
    for name, param in moe.named_parameters():
        torch.testing.assert_close(param.grad, ref_params[name].grad, **tols)
