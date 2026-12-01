# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Opt-in context-parallel projections for MultiheadAttention."""

import os

import torch
import transformer_engine_torch as tex

from ..cpp_extensions import general_gemm
from ..device import te_device_type
from ..distributed import get_distributed_world_size
from ..distributed_weight import is_distributed_weight
from ..quantization import FP8GlobalStateManager
from ..utils import init_method_constant
from ._common import apply_normalization
from .base import _2X_ACC_WGRAD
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
    """Save local statistics per graph so retained backward can consume them again."""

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


class TELayernormLinearMegaUp(TELinearMegaUp):
    """Local TE LayerNorm or RMSNorm followed by a TP1 projection.

    Uses the LayerNormLinear constructor and return order. Quantized execution
    and tensor-parallel normalization require the native LayerNormLinear.
    """

    def __init__(
        self,
        in_features,
        out_features,
        eps=1e-5,
        sequence_parallel=False,
        fuse_wgrad_accumulation=False,
        tp_group=None,
        tp_size=1,
        get_rng_state_tracker=None,
        init_method=None,
        bias=True,
        normalization="LayerNorm",
        return_bias=False,
        params_dtype=None,
        parallel_mode=None,
        return_layernorm_output=False,
        return_layernorm_output_gathered=False,
        parameters_split=None,
        zero_centered_gamma=False,
        device=te_device_type(),
        ub_overlap_ag=False,
        ub_overlap_rs=False,
        ub_overlap_rs_dgrad=False,
        ub_bulk_wgrad=False,
        ub_bulk_dgrad=False,
        ub_name=None,
        delay_wgrad_compute=False,
        symmetric_ar_type=None,
        name=None,
    ):
        if normalization not in ("LayerNorm", "RMSNorm"):
            raise ValueError(f"Unsupported normalization {normalization!r}")
        size = tp_size if tp_group is None else get_distributed_world_size(tp_group)
        if parallel_mode == "row" or size != 1:
            raise NotImplementedError(
                "Use native LayerNormLinear for tensor-parallel normalization"
            )
        if FP8GlobalStateManager.with_fp8_parameters():
            raise NotImplementedError("Use native LayerNormLinear for quantized parameters")
        super().__init__(
            in_features,
            out_features,
            sequence_parallel=sequence_parallel,
            fuse_wgrad_accumulation=fuse_wgrad_accumulation,
            tp_group=tp_group,
            tp_size=tp_size,
            get_rng_state_tracker=get_rng_state_tracker,
            init_method=init_method,
            bias=bias,
            return_bias=return_bias,
            params_dtype=params_dtype,
            parallel_mode=parallel_mode,
            parameters_split=parameters_split,
            device=device,
            ub_overlap_ag=ub_overlap_ag,
            ub_overlap_rs=ub_overlap_rs,
            ub_overlap_rs_dgrad=ub_overlap_rs_dgrad,
            ub_bulk_wgrad=ub_bulk_wgrad,
            ub_bulk_dgrad=ub_bulk_dgrad,
            ub_name=ub_name,
            delay_wgrad_compute=delay_wgrad_compute,
            symmetric_ar_type=symmetric_ar_type,
            name=name,
        )
        # Local normalization selects the activation dtype before Linear.prepare_forward.
        self.allow_different_data_and_param_types = False
        self.eps, self.normalization = eps, normalization
        self.zero_centered_gamma = zero_centered_gamma
        self.return_layernorm_output = return_layernorm_output
        self.return_layernorm_output_gathered = (
            return_layernorm_output and return_layernorm_output_gathered
        )
        self.fwd_ln_sm_margin = int(os.getenv("NVTE_FWD_LAYERNORM_SM_MARGIN", "0"))
        self.bwd_ln_sm_margin = int(os.getenv("NVTE_BWD_LAYERNORM_SM_MARGIN", "0"))
        self.inf_ln_sm_margin = int(os.getenv("NVTE_INF_LAYERNORM_SM_MARGIN", "0"))

        # Register the same initialization metadata as TE. Deferred materialization
        # and reset_parameters can initialize these flat parameters with the weights.
        def norm_parameter(name, value):
            param = torch.nn.Parameter(
                torch.full((in_features,), value, dtype=params_dtype, device=device)
            )
            self.register_parameter(name, param, init_fn=init_method_constant(value))
            param.sequence_parallel = False

        norm_parameter("layer_norm_weight", float(not zero_centered_gamma))
        if normalization == "LayerNorm":
            norm_parameter("layer_norm_bias", 0.0)
        else:
            self.layer_norm_bias = None

    def reset_parameters(self, defer_init=False):
        super().reset_parameters(defer_init)
        if not defer_init and hasattr(self, "layer_norm_weight"):
            self.layer_norm_weight.sequence_parallel = False
            if self.layer_norm_bias is not None:
                self.layer_norm_bias.sequence_parallel = False

    def forward(
        self,
        inp,
        is_first_microbatch=None,
        fp8_output=False,
        fp8_grad=False,
        *,
        _cp_projection=None,
    ):
        if (
            fp8_output
            or fp8_grad
            or FP8GlobalStateManager.is_fp8_enabled()
            or FP8GlobalStateManager.is_fp8_calibration()
        ):
            raise NotImplementedError("Use native LayerNormLinear for quantized normalization")
        if _cp_projection is None and (
            self.fsdp_group is not None
            or self.is_fsdp2
            or any(
                type(p) not in (torch.Tensor, torch.nn.Parameter) or is_distributed_weight(p)
                for p in self.parameters(recurse=False)
            )
        ):
            raise NotImplementedError(
                "Use native LayerNormLinear for distributed or wrapped weights"
            )
        self.set_activation_dtype(inp)
        dtype = self.activation_dtype
        gamma = self.layer_norm_weight.to(dtype)
        beta = None if self.layer_norm_bias is None else self.layer_norm_bias.to(dtype)
        margin = self.fwd_ln_sm_margin if torch.is_grad_enabled() else self.inf_ln_sm_margin
        z = _LocalNorm.apply(inp.to(dtype), gamma, beta, self, margin)
        result = super().forward(
            z, is_first_microbatch, fp8_output, fp8_grad, _cp_projection=_cp_projection
        )
        if self.return_bias:
            out, bias = result
            # Native LayerNormLinear returns its empty bias tensor when bias=False.
            result = (out, bias if self.use_bias else getattr(self, self.bias_names[0]).to(z))
        if self.return_layernorm_output:
            return (*result, z) if self.return_bias else (result, z)
        return result
