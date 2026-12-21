# Copyright (c) 2026, Alibaba Group.
# SPDX-License-Identifier: Apache-2.0
"""DeepGEMM-for-sail (PPU fork, t-head/DeepGEMM-for-sail).

The PPU fork only implements dense NT kernels (nn/tn/tt are unreachable) and
has no dense MXFP8 kernel, so only contiguous BF16 NT fprop is served here.
"""

from . import DeepGEMMBackend


class SailBackend(DeepGEMMBackend):
    name = "sail"

    def supports(self, *, op: str, dtype: str, grad: bool) -> bool:
        return op == "nt" and dtype == "bf16" and not grad

    def _supports_prepacked_te_scales(self) -> bool:
        return True

    def gemm(self, *, op: str, dtype: str, a, b, out, accumulate: bool) -> None:
        if not self.supports(op=op, dtype=dtype, grad=False):
            raise ValueError(f"Sail DeepGEMM does not support op={op!r}, dtype={dtype!r}")
        if not a.is_contiguous() or not b.is_contiguous():
            raise ValueError("Sail DeepGEMM requires contiguous NT operands")
        self.module.bf16_gemm_nt(a, b, out, c=out if accumulate else None)
