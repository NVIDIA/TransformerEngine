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

    @classmethod
    def _missing_(cls, value):
        if isinstance(value, _LegacyDType):
            return value._dtype
        return None


class _LegacyDType:
    """Deserialize constructor arguments or BUILD state of the former pybind11 enum.

    Registered only under its old pickle name, not as a runtime enum API.
    New saves reduce to the public Python enum instead of this compatibility
    object.
    """

    __slots__ = ("_dtype",)

    def __init__(self, value):
        self.__setstate__(value)

    def __setstate__(self, state):
        state_type = type(state)
        if state_type is not int:
            raise TypeError("Legacy Transformer Engine dtype tag must be a plain integer")
        self._dtype = DType(state)

    def __reduce__(self):
        return DType, (int(self._dtype),)
