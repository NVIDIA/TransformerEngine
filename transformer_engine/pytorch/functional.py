# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Stateless PyTorch operations."""

from typing import Optional

import torch
from torch.nn import functional as F

from .cpp_extensions.gemm import general_gemm


def linear(
    input: torch.Tensor,  # pylint: disable=redefined-builtin
    weight: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    *,
    batch_invariant: bool = False,
) -> torch.Tensor:
    """Apply ``input @ weight.T + bias`` to an input of shape ``[..., in_features]``.

    With ``batch_invariant=True``, use cuDNN's batch-invariant BF16 forward
    GEMM. Each output row is bitwise stable when other input rows change.
    The input, weight and optional bias must be BF16 CUDA tensors on the same
    device. Both feature dimensions must be multiples of eight. The target
    GPU and cuDNN Frontend must support the batch-invariant numerical note.
    Gradients use ordinary PyTorch operations.
    """
    if batch_invariant:
        output, *_ = general_gemm(weight, input, bias=bias, batch_invariant=True)
        return output
    return F.linear(input, weight, bias)
