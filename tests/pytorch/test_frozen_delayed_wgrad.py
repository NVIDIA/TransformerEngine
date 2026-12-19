# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.
"""Delayed weight gradient computation with frozen weights (e.g. PEFT)."""

import pytest
import torch
from torch import nn

import transformer_engine.pytorch as te


@pytest.mark.parametrize("module_cls", [te.Linear, te.LayerNormLinear])
@pytest.mark.parametrize("bias", [False, True])
def test_frozen_linear_backward_dw(module_cls, bias):
    """Frozen Linear and LayerNormLinear skip delayed wgrad without error."""
    torch.manual_seed(7)
    hidden_size, batch_size = 32, 8
    delayed = module_cls(
        hidden_size,
        hidden_size,
        bias=bias,
        params_dtype=torch.bfloat16,
        device="cuda",
        delay_wgrad_compute=True,
        fuse_wgrad_accumulation=False,
    )
    regular = module_cls(
        hidden_size,
        hidden_size,
        bias=bias,
        params_dtype=torch.bfloat16,
        device="cuda",
        delay_wgrad_compute=False,
        fuse_wgrad_accumulation=False,
    )
    regular.load_state_dict(delayed.state_dict())

    for module in (delayed, regular):
        module.weight.requires_grad_(False)

    assert not delayed.need_backward_dw()

    x = torch.randn(batch_size, hidden_size, device="cuda", dtype=torch.bfloat16)
    x_delayed = x.detach().clone().requires_grad_(True)
    x_regular = x.detach().clone().requires_grad_(True)

    delayed(x_delayed).float().sum().backward()
    delayed.backward_dw()
    regular(x_regular).float().sum().backward()

    assert delayed.weight.grad is None
    assert regular.weight.grad is None
    if bias:
        if regular.bias.grad is None:
            assert delayed.bias.grad is None
        else:
            torch.testing.assert_close(delayed.bias.grad, regular.bias.grad, rtol=0, atol=0)
    torch.testing.assert_close(x_delayed.grad, x_regular.grad, rtol=0, atol=0)
    if module_cls is te.LayerNormLinear:
        torch.testing.assert_close(
            delayed.layer_norm_weight.grad,
            regular.layer_norm_weight.grad,
            rtol=0,
            atol=0,
        )


@pytest.mark.parametrize("freeze_fc1", [False, True])
@pytest.mark.parametrize("freeze_fc2", [False, True])
@pytest.mark.parametrize("microbatches", [1, 2])
def test_frozen_layernorm_mlp_backward_dw(freeze_fc1, freeze_fc2, microbatches):
    """LayerNormMLP handles partially or fully frozen weights with delayed wgrad."""
    torch.manual_seed(11)
    hidden_size, ffn_hidden_size, batch_size = 32, 64, 4
    delayed = te.LayerNormMLP(
        hidden_size,
        ffn_hidden_size,
        params_dtype=torch.bfloat16,
        delay_wgrad_compute=True,
        fuse_wgrad_accumulation=False,
    )
    regular = te.LayerNormMLP(
        hidden_size,
        ffn_hidden_size,
        params_dtype=torch.bfloat16,
        delay_wgrad_compute=False,
        fuse_wgrad_accumulation=False,
    )
    regular.load_state_dict(delayed.state_dict())

    for module in (delayed, regular):
        module.fc1_weight.requires_grad_(not freeze_fc1)
        module.fc2_weight.requires_grad_(not freeze_fc2)

    assert delayed.need_backward_dw() is (not (freeze_fc1 and freeze_fc2))

    x = torch.randn(batch_size * microbatches, hidden_size, device="cuda", dtype=torch.bfloat16)
    delayed_xs = [mb.detach().clone().requires_grad_(True) for mb in x.chunk(microbatches)]
    regular_xs = [mb.detach().clone().requires_grad_(True) for mb in x.chunk(microbatches)]

    for mb in delayed_xs:
        delayed(mb).float().sum().backward()
    for _ in range(microbatches):
        delayed.backward_dw()

    for mb in regular_xs:
        regular(mb).float().sum().backward()

    tol = 1e-2 if microbatches > 1 else 0.0
    for dx, rx in zip(delayed_xs, regular_xs):
        torch.testing.assert_close(dx.grad, rx.grad, rtol=tol, atol=tol)
    torch.testing.assert_close(
        delayed.layer_norm_weight.grad, regular.layer_norm_weight.grad, rtol=tol, atol=tol
    )

    if freeze_fc1:
        assert delayed.fc1_weight.grad is None
    else:
        torch.testing.assert_close(
            delayed.fc1_weight.grad, regular.fc1_weight.grad, rtol=tol, atol=tol
        )
    torch.testing.assert_close(delayed.fc1_bias.grad, regular.fc1_bias.grad, rtol=tol, atol=tol)

    if freeze_fc2:
        assert delayed.fc2_weight.grad is None
    else:
        torch.testing.assert_close(
            delayed.fc2_weight.grad, regular.fc2_weight.grad, rtol=tol, atol=tol
        )
        torch.testing.assert_close(delayed.fc2_bias.grad, regular.fc2_bias.grad, rtol=tol, atol=tol)


def test_frozen_grouped_linear_need_backward_dw():
    """Frozen GroupedLinear module and op report need_backward_dw() == False."""
    num_gemms, hidden_size = 2, 16
    module = te.GroupedLinear(
        num_gemms,
        hidden_size,
        hidden_size,
        bias=False,
        params_dtype=torch.bfloat16,
        device="cuda",
        delay_wgrad_compute=True,
        fuse_wgrad_accumulation=False,
    )
    assert module.need_backward_dw()
    for idx in range(num_gemms):
        getattr(module, f"weight{idx}").requires_grad_(False)
    assert not module.need_backward_dw()
    module.backward_dw()

    op = te.ops.GroupedLinear(
        num_gemms,
        hidden_size,
        hidden_size,
        bias=False,
        dtype=torch.bfloat16,
        accumulate_into_main_grad=False,
        delay_wgrad_compute=True,
        single_grouped_weight=False,
    )
    assert op.need_backward_dw()
    for idx in range(num_gemms):
        getattr(op, f"weight{idx}").requires_grad_(False)
    assert not op.need_backward_dw()
    op.backward_dw()


@pytest.mark.parametrize("with_order", [False, True])
@pytest.mark.parametrize("freeze_all", [False, True])
def test_graphed_frozen_delayed_wgrad(with_order, freeze_all):
    """make_graphed_callables succeeds with frozen delayed-wgrad layers."""
    torch.manual_seed(13)
    hidden_size, batch_size = 32, 8
    dtype = torch.bfloat16
    block = nn.Sequential(
        te.Linear(
            hidden_size,
            hidden_size,
            bias=False,
            params_dtype=dtype,
            device="cuda",
            delay_wgrad_compute=True,
            fuse_wgrad_accumulation=False,
        ),
        te.Linear(
            hidden_size,
            hidden_size,
            bias=False,
            params_dtype=dtype,
            device="cuda",
            delay_wgrad_compute=True,
            fuse_wgrad_accumulation=False,
        ),
    )
    reference = nn.Sequential(
        te.Linear(
            hidden_size,
            hidden_size,
            bias=False,
            params_dtype=dtype,
            device="cuda",
            delay_wgrad_compute=False,
            fuse_wgrad_accumulation=False,
        ),
        te.Linear(
            hidden_size,
            hidden_size,
            bias=False,
            params_dtype=dtype,
            device="cuda",
            delay_wgrad_compute=False,
            fuse_wgrad_accumulation=False,
        ),
    )
    reference.load_state_dict(block.state_dict())

    for model in (block, reference):
        model[0].weight.requires_grad_(False)
        if freeze_all:
            model[1].weight.requires_grad_(False)

    graph_options = {}
    if with_order:
        graph_options = {"_order": [1, -1, -1.5], "_num_layers_per_chunk": [1]}
    graphed = te.make_graphed_callables(
        block,
        (torch.randn(batch_size, hidden_size, device="cuda", dtype=dtype, requires_grad=True),),
        **graph_options,
    )
    try:
        block.zero_grad(set_to_none=True)
        reference.zero_grad(set_to_none=True)
        x = torch.randn(batch_size, hidden_size, device="cuda", dtype=dtype)
        x_graphed = x.detach().clone().requires_grad_(True)
        x_ref = x.detach().clone().requires_grad_(True)

        out_graphed = graphed(x_graphed)
        out_ref = reference(x_ref)
        torch.testing.assert_close(out_graphed, out_ref, rtol=0, atol=0)

        grad_out = torch.randn_like(out_graphed)
        out_graphed.backward(grad_out)
        graphed.backward_dw()
        out_ref.backward(grad_out)

        torch.testing.assert_close(x_graphed.grad, x_ref.grad, rtol=0, atol=0)
        assert block[0].weight.grad is None
        if freeze_all:
            assert block[1].weight.grad is None
        else:
            torch.testing.assert_close(
                block[1].weight.grad, reference[1].weight.grad, rtol=0, atol=0
            )
    finally:
        graphed.reset()


@pytest.mark.parametrize("freeze_fc1,freeze_fc2", [(True, False), (False, True)])
def test_graphed_partially_frozen_layernorm_mlp(freeze_fc1, freeze_fc2):
    """make_graphed_callables works with partially frozen delayed-wgrad LayerNormMLP."""
    torch.manual_seed(17)
    hidden_size, ffn_hidden_size, batch_size = 32, 64, 8
    dtype = torch.bfloat16
    mlp = te.LayerNormMLP(
        hidden_size,
        ffn_hidden_size,
        params_dtype=dtype,
        delay_wgrad_compute=True,
        fuse_wgrad_accumulation=False,
    )
    reference = te.LayerNormMLP(
        hidden_size,
        ffn_hidden_size,
        params_dtype=dtype,
        delay_wgrad_compute=False,
        fuse_wgrad_accumulation=False,
    )
    reference.load_state_dict(mlp.state_dict())

    for model in (mlp, reference):
        model.fc1_weight.requires_grad_(not freeze_fc1)
        model.fc2_weight.requires_grad_(not freeze_fc2)

    graphed = te.make_graphed_callables(
        mlp,
        (torch.randn(batch_size, hidden_size, device="cuda", dtype=dtype, requires_grad=True),),
    )
    try:
        mlp.zero_grad(set_to_none=True)
        reference.zero_grad(set_to_none=True)
        x = torch.randn(batch_size, hidden_size, device="cuda", dtype=dtype)
        x_graphed = x.detach().clone().requires_grad_(True)
        x_ref = x.detach().clone().requires_grad_(True)

        out_graphed = graphed(x_graphed)
        out_ref = reference(x_ref)
        torch.testing.assert_close(out_graphed, out_ref, rtol=0, atol=0)

        grad_out = torch.randn_like(out_graphed)
        out_graphed.backward(grad_out)
        graphed.backward_dw()
        out_ref.backward(grad_out)

        torch.testing.assert_close(x_graphed.grad, x_ref.grad, rtol=0, atol=0)
        if freeze_fc1:
            assert mlp.fc1_weight.grad is None
            torch.testing.assert_close(mlp.fc2_weight.grad, reference.fc2_weight.grad)
        else:
            assert mlp.fc2_weight.grad is None
            torch.testing.assert_close(mlp.fc1_weight.grad, reference.fc1_weight.grad)
    finally:
        graphed.reset()
