# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Python representation of Transformer Engine's C++ data types."""

from enum import IntEnum


class DType(IntEnum):
    """Transformer Engine data types, exposed as ``transformer_engine.pytorch.DType``.

    This Python enum corresponds to ``NVTEDType`` in the C API and its members
    have the same integer values.

    Use ``DType(value)`` to explicitly convert a serialized integer tag.
    Dtype arguments to C++ bindings require a member of this enum.

    Checkpoints from before Transformer Engine 2.17 may contain the legacy
    ``transformer_engine_torch.DType`` enum, which is no longer supported.
    Use a compatible Transformer Engine version to load these checkpoints and
    resave them with Python ``DType`` members before upgrading. Checkpoints
    containing the Python enum remain supported.
    """

    kByte = 0
    kInt16 = 1
    kInt32 = 2
    kInt64 = 3
    kFloat32 = 4
    kFloat16 = 5
    kBFloat16 = 6
    kFloat8E4M3 = 7
    kFloat8E5M2 = 8
    kFloat8E8M0 = 9
    kFloat4E2M1 = 10
    kFloat8UE5M3 = 11
