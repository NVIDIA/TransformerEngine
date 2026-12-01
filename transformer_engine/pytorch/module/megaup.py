# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Opt-in context-parallel projections for MultiheadAttention."""

import torch
import transformer_engine_torch as tex

from ..cpp_extensions import general_gemm
from ..distributed_weight import is_distributed_weight
from ._common import apply_normalization
from .base import _2X_ACC_WGRAD
from .layernorm_linear import LayerNormLinear
from .linear import Linear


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


class TELinearMegaUp(Linear):
    """TE Linear with an optional MHA-negotiated MegaUP projection descriptor."""

    def forward(
        self,
        inp,
        is_first_microbatch=None,
        fp8_output=False,
        fp8_grad=False,
        *,
        _cp_projection=None,
    ):
        if _cp_projection is None:
            return super().forward(inp, is_first_microbatch, fp8_output, fp8_grad)
        _cp_projection.validate(self, inp, fp8_output, fp8_grad)
        out = _Projection.apply(inp, self.weight, _cp_projection)
        return (out, None) if self.return_bias else out


class TELayernormLinearMegaUp(LayerNormLinear):
    """TE LayerNormLinear with an optional context-parallel QKV projection."""

    def _megaup_norm_supported(self, inp):
        """Check the affine operands before ranks commit to the fused CP geometry."""
        if self.normalization == "RMSNorm" and self.layer_norm_bias is None:
            params = (self.layer_norm_weight,)
        elif self.normalization == "LayerNorm":
            params = (self.layer_norm_weight, self.layer_norm_bias)
        else:
            return False
        return all(
            type(p) is torch.nn.Parameter
            and not is_distributed_weight(p)
            and p.dtype == inp.dtype == torch.bfloat16
            and p.device == inp.device
            and p.shape == (self.in_features,)
            and p.is_contiguous()
            for p in params
        )

    def forward(
        self,
        inp,
        is_first_microbatch=None,
        fp8_output=False,
        fp8_grad=False,
        *,
        _cp_projection=None,
    ):
        if _cp_projection is None:
            return super().forward(inp, is_first_microbatch, fp8_output, fp8_grad)
        _cp_projection.validate(self, inp, fp8_output, fp8_grad)
        if not _cp_projection.peer or not self._megaup_norm_supported(inp):
            raise ValueError("Normalized CP projection requires QKV and local BF16 norm parameters")

        margin = self.fwd_ln_sm_margin if torch.is_grad_enabled() else self.inf_ln_sm_margin
        z = _LocalNorm.apply(inp, self.layer_norm_weight, self.layer_norm_bias, self, margin)
        out = _Projection.apply(z, self.weight, _cp_projection)
        if self.return_bias:
            # The descriptor accepts bias-free projections; TE exposes the empty bias here.
            bias = getattr(self, self.bias_names[0]).to(z)
            return (out, bias, z) if self.return_layernorm_output else (out, bias)
        return (out, z) if self.return_layernorm_output else out
