# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Opt-in context-parallel projections for MultiheadAttention."""

import torch
import transformer_engine_torch as tex

from ..cpp_extensions import general_gemm
from ..distributed_weight import is_distributed_weight
from ..module._common import apply_normalization
from ..module.base import _2X_ACC_WGRAD
from ..module.layernorm_linear import LayerNormLinear
from ..module.linear import Linear


class _Projection(torch.autograd.Function):
    """The descriptor supplies rank-local GEMM operands after each exchange."""

    @staticmethod
    def forward(ctx, x, weight, projection):
        out, wgrad_input, packed_weight = projection.forward(weight, x)
        # Save the original Parameter even when packing allocated a copy. Autograd
        # must detect updates between this forward and its backward.
        ctx.save_for_backward(
            wgrad_input if ctx.needs_input_grad[1] else None,
            packed_weight if ctx.needs_input_grad[0] else None,
            weight,
        )
        ctx.projection = projection
        return out

    @staticmethod
    def backward(ctx, dy):
        wgrad_input, packed_weight, weight = ctx.saved_tensors
        projection = ctx.projection
        need_dx, need_dw, _ = ctx.needs_input_grad
        dx = dw = None
        dy = dy.contiguous()
        if need_dx or projection.peer:
            # Frozen QKV input still needs the inverse exchange to form local dW.
            dx, dy = projection.dgrad(packed_weight if need_dx else weight, dy, need_dx)
        if need_dw:
            dw, *_ = general_gemm(
                wgrad_input,
                dy,
                out_dtype=weight.dtype,
                layout="NT",
                grad=True,
                use_split_accumulator=_2X_ACC_WGRAD,
            )
            dw = projection.restore_weight_rows(dw)
        return dx, dw, None


class _LocalNorm(torch.autograd.Function):
    """Keep the input, affine weight and statistics that produced each graph's projection."""

    @staticmethod
    def forward(ctx, x, gamma, beta, module, sm_margin):
        matrix = x.contiguous().view(-1, x.shape[-1])
        out, mean, rsigma = apply_normalization(
            matrix,
            None,
            gamma,
            beta,
            module.eps,
            None,
            x.dtype,
            module.normalization,
            sm_margin,
            module.zero_centered_gamma,
        )
        ctx.save_for_backward(matrix, gamma, mean, rsigma)
        ctx.zero_centered_gamma = module.zero_centered_gamma
        ctx.sm_margin = module.bwd_ln_sm_margin
        return out.view_as(x)

    @staticmethod
    def backward(ctx, dz):
        x, gamma, mean, rsigma = ctx.saved_tensors
        grad = dz.contiguous().view_as(x)
        if mean is None:
            dx, dg = tex.rmsnorm_bwd(grad, x, rsigma, gamma, ctx.sm_margin, ctx.zero_centered_gamma)
            db = None
        else:
            dx, dg, db = tex.layernorm_bwd(
                grad, x, mean, rsigma, gamma, ctx.sm_margin, ctx.zero_centered_gamma
            )
        return dx.view_as(dz), dg, db, None, None


def _norm_supported(module, inp):
    if module.normalization == "RMSNorm" and module.layer_norm_bias is None:
        params = (module.layer_norm_weight,)
    elif module.normalization == "LayerNorm":
        params = (module.layer_norm_weight, module.layer_norm_bias)
    else:
        return False
    return all(
        type(p) is torch.nn.Parameter
        and not is_distributed_weight(p)
        and p.dtype == inp.dtype == torch.bfloat16
        and p.device == inp.device
        and p.shape == (module.in_features,)
        and p.is_contiguous()
        for p in params
    )


def cp_a2a_linear(module, inp, projection):
    """Project using the parameters of a native, bias-free Linear."""
    if type(module) is not Linear:
        raise ValueError("CP projection requires a native Linear")
    projection.validate(module, inp)
    return _Projection.apply(inp, module.weight, projection)


def cp_a2a_layernorm_linear(module, inp, projection):
    """Return projected and normalized activations in their respective layouts."""
    if (
        type(module) is not LayerNormLinear
        or not projection.peer
        or not _norm_supported(module, inp)
    ):
        raise ValueError(
            "Normalized CP projection requires native QKV and local BF16 norm parameters"
        )
    projection.validate(module, inp)
    margin = module.fwd_ln_sm_margin if torch.is_grad_enabled() else module.inf_ln_sm_margin
    z = _LocalNorm.apply(inp, module.layer_norm_weight, module.layer_norm_bias, module, margin)
    return _Projection.apply(z, module.weight, projection), z
