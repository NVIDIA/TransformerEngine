# Copyright (c) 2026, Alibaba Group.
# SPDX-License-Identifier: Apache-2.0
"""Backend adapters implementing one interface for every DeepGEMM flavor.

``dispatch.py`` normalizes a TransformerEngine GEMM call into a canonical
operation and hands it to the selected backend:

* ``op``: ``"nt"`` (``a @ b.T``) or ``"tn"`` (``a.T @ b``)
* ``dtype``: ``"bf16"`` or ``"mxfp8"``
* ``a``/``b``: tensors (BF16) or ``(data, packed_scale)`` pairs (MXFP8)

A backend only advertises what its kernels actually provide; anything else is
rejected by ``supports()`` and falls back to the native TE path.
"""


from .. import env

_TRUE = ("1", "true", "on", "yes")
_FALSE = ("0", "false", "off", "no")


class DeepGEMMBackend:
    """Shared protocol for upstream (NVIDIA) and for-sail (PPU) DeepGEMM."""

    name = "base"

    def __init__(self, module):
        self.module = module

    def supports(self, *, op: str, dtype: str, grad: bool) -> bool:
        raise NotImplementedError

    def gemm(self, *, op: str, dtype: str, a, b, out, accumulate: bool) -> None:
        raise NotImplementedError

    def supports_grouped(self, *, layout: str, dtype: str) -> bool:
        return False

    def grouped_gemm(
        self, *, layout: str, dtype: str, a, b, out, grouped_layout, accumulate: bool
    ) -> None:
        raise NotImplementedError

    def _supports_prepacked_te_scales(self) -> bool:
        return False

    def prepacked_te_scales(self) -> bool:
        """Whether TE's swizzled E8M0 uint8 scales can be passed as prepacked UE8M0 int32."""
        mode = env.prepacked_scales()
        if mode in _TRUE:
            return True
        if mode in _FALSE:
            return False
        return self._supports_prepacked_te_scales()


def select(vendor: str, module) -> DeepGEMMBackend:
    if vendor == "upstream":
        from .upstream import UpstreamBackend

        return UpstreamBackend(module)
    if vendor == "sail":
        from .sail import SailBackend

        return SailBackend(module)
    raise ValueError(f"Unknown DeepGEMM vendor: {vendor!r}")


__all__ = ["DeepGEMMBackend", "select"]
