# Copyright (c) 2026, Alibaba Group.
# SPDX-License-Identifier: Apache-2.0
"""Optional DeepGEMM backend for TransformerEngine dense GEMMs.

Enabled per-process via ``NVTE_DEEPGEMM_BACKEND=1``. Any call that does not
match the supported contract (dtype/layout/epilogue/arch) transparently falls
back to the native TE path, so enabling the backend is always safe.
"""

from .dispatch import try_gemm
from .grouped import try_grouped_gemm

__all__ = ["try_gemm", "try_grouped_gemm"]
