# Copyright (c) 2026, Alibaba Group.
# SPDX-License-Identifier: Apache-2.0
"""Lazy loading and vendor selection for DeepGEMM.

Two distributions are supported behind the same interface:

* ``upstream``: deepseek-ai/DeepGEMM (NVIDIA SM10x; BF16 + MXFP8 dense)
* ``sail``: t-head/DeepGEMM-for-sail (PPU; BF16 dense NT)

The fork is recognized by its ``acblaslt_gemm_nt`` binding. Set
``NVTE_DEEPGEMM_VENDOR`` to ``nvidia`` or ``ppu`` to skip auto-detection.
"""

import threading

import torch

from . import env
from .backends import select

_lock = threading.Lock()
_backend = None
_checked = False


def detect_vendor(module) -> str:
    return "sail" if hasattr(module, "acblaslt_gemm_nt") else "upstream"


def _load():
    try:
        import deep_gemm  # pylint: disable=import-outside-toplevel
    except Exception:  # pragma: no cover - optional dependency
        return None

    detected = detect_vendor(deep_gemm)
    vendor = env.vendor()
    if vendor in ("", "auto"):
        vendor = "ppu" if detected == "sail" else "nvidia"
    if vendor == "ppu":
        if detected != "sail":
            return None
    elif vendor == "nvidia":
        if detected != "upstream" or not torch.cuda.is_available():
            return None
        major, _ = torch.cuda.get_device_capability()
        if major != 10:
            return None
    else:
        return None

    try:
        # DeepGEMM silently routes some dense GEMMs to cuBLASLt otherwise.
        if hasattr(deep_gemm, "use_deterministic_algorithms"):
            deep_gemm.use_deterministic_algorithms(True)
    except Exception:  # pragma: no cover
        return None
    return select(detected, deep_gemm)


def backend():
    """Return the selected DeepGEMM backend adapter, or ``None``."""
    global _backend, _checked
    if _backend is not None:
        return _backend
    if _checked:
        return None
    with _lock:
        if _backend is not None:
            return _backend
        if _checked:
            return None
        _checked = True
        _backend = _load()
        return _backend


def vendor():
    """Return ``"upstream"``/``"sail"`` once loaded, otherwise ``None``."""
    bk = backend()
    return None if bk is None else bk.name


def is_available() -> bool:
    return backend() is not None
