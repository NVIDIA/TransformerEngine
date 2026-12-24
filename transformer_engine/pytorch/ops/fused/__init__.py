# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Compound tensor operation supported by the operation fuser."""

from ..fuser import register_backward_fusion, register_forward_fusion
from .backward_activation_bias import BackwardActivationBias
from .backward_add_rmsnorm import BackwardAddRMSNorm
from .backward_linear_add import BackwardLinearAdd
from .backward_linear_scale import BackwardLinearScale
from .forward_grouped_linear_scaled_glu import ForwardGroupedLinearScaledGLU
from .forward_linear_bias_activation import ForwardLinearBiasActivation
from .forward_linear_bias_add import ForwardLinearBiasAdd
from .forward_linear_scale_add import ForwardLinearScaleAdd
from .userbuffers_backward_linear import UserbuffersBackwardLinear
from .userbuffers_forward_linear import UserbuffersForwardLinear

# Register forward fusions
register_forward_fusion(UserbuffersForwardLinear.fuse_forward_ops)
register_forward_fusion(ForwardLinearBiasAdd.fuse_forward_ops)
register_forward_fusion(ForwardLinearBiasActivation.fuse_forward_ops)
register_forward_fusion(ForwardLinearScaleAdd.fuse_forward_ops)
register_forward_fusion(ForwardGroupedLinearScaledGLU.fuse_forward_ops)

# Register backward fusions
register_backward_fusion(UserbuffersBackwardLinear.fuse_backward_ops)
register_backward_fusion(BackwardLinearAdd.fuse_backward_ops)
register_backward_fusion(BackwardLinearScale.fuse_backward_ops)
register_backward_fusion(BackwardActivationBias.fuse_backward_ops)
register_backward_fusion(BackwardAddRMSNorm.fuse_backward_ops)

# Experimental fusions. These modules self-register their joint forward-backward fusions at import
# with prepend=True, so import order sets their priority: moe_overlap is imported last so FusedMoE
# runs before the grouped-MLP fusions and claims the whole dispatch-to-combine window, which
# otherwise the grouped-MLP fusion would split at its inner GEMM and activation.
from .grouped_mlp import (  # pylint: disable=wrong-import-position
    GroupedMLP_CuTeGEMMGLU,
    GroupedMLP_CuTeGEMMUnary,
    GroupedMLP_CuTeGEMMGLUBf16,
)
from .moe_overlap import FusedMoE  # pylint: disable=wrong-import-position
