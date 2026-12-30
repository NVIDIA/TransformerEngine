# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Single tensor operations supported by the operation fuser."""

from .activation import (
    GELU,
    GEGLU,
    GLU,
    QGELU,
    QGEGLU,
    ReLU,
    ReGLU,
    SReLU,
    ScaledSReLU,
    ScaledTanhSReLU,
    SReGLU,
    SiLU,
)
from .add_extra_input import AddExtraInput
from .all_gather import AllGather
from .all_reduce import AllReduce
from .batched_linear import BatchedLinear
from .basic_linear import BasicLinear
from .bias import Bias
from .combine import MoeCombine
from .constant_scale import ConstantScale
from .dispatch import MoeDispatch
from .dropout import Dropout
from .grouped_linear import GroupedLinear, is_op_fuser_grouped_tensor_path_supported
from .identity import Identity
from .l2normalization import L2Normalization
from .layer_norm import LayerNorm
from .make_extra_output import MakeExtraOutput
from .quantize import Quantize
from .reduce_scatter import ReduceScatter
from .reshape import Reshape
from .rmsnorm import RMSNorm
from .silu_gate import SiLUGate
from .swap_main_with_extra import SwapMainWithExtra
from .swiglu import (
    ClampedSwiGLU,
    ScaledClampedQGeGLU,
    ScaledSiTUGLU,
    ScaledSwiGLU,
    SiTUGLU,
    SwiGLU,
)
