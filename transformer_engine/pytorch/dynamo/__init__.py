# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""torch.compile glue for Transformer Engine."""

from .quantizer_opaque import register_value_opaque_quantizer, is_value_opaque_quantizer
from .tensor_spec import GroupedTensorSpec, TensorSpec, to_tensor_spec
from .custom_op import (
    register_custom_op,
    register_custom_op_with_autograd,
    TensorOrQuantized,
)

__all__ = [
    "register_value_opaque_quantizer",
    "is_value_opaque_quantizer",
    "GroupedTensorSpec",
    "TensorSpec",
    "to_tensor_spec",
    "register_custom_op",
    "register_custom_op_with_autograd",
    "TensorOrQuantized",
]
