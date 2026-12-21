# Copyright (c) 2026, Alibaba Group.
# SPDX-License-Identifier: Apache-2.0
"""Upstream NVIDIA DeepGEMM (deepseek-ai/DeepGEMM)."""

import torch

from . import DeepGEMMBackend


class UpstreamBackend(DeepGEMMBackend):
    name = "upstream"

    def supports(self, *, op: str, dtype: str, grad: bool) -> bool:
        if dtype == "mxfp8":
            return op == "nt"
        if dtype == "bf16":
            return op in ("nt", "tn")
        return False

    def gemm(self, *, op: str, dtype: str, a, b, out, accumulate: bool) -> None:
        if dtype == "bf16":
            fn = self.module.bf16_gemm_nt if op == "nt" else self.module.bf16_gemm_tn
            fn(a, b, out, c=out if accumulate else None)
            return
        if dtype == "mxfp8":
            (a_data, a_scale), (b_data, b_scale) = a, b
            ppu_gemm_nt = getattr(self.module, "ppu0017_fp8_gemm_nt", None)
            if self.prepacked_te_scales() and callable(ppu_gemm_nt):
                a_is_transposed = (
                    not a_data.is_contiguous() and a_data.t().is_contiguous()
                )
                b_is_transposed = (
                    not b_data.is_contiguous() and b_data.t().is_contiguous()
                )
                if (
                    not a_is_transposed
                    and not b_is_transposed
                    and a_data.is_contiguous()
                    and b_data.is_contiguous()
                ):
                    ppu_gemm_nt(
                        (a_data, a_scale),
                        (b_data, b_scale),
                        out,
                        c=out if accumulate else None,
                        recipe=(1, 1, 32),
                    )
                    return
                if (
                    not a_is_transposed
                    and a_data.is_contiguous()
                    and b_is_transposed
                    and not accumulate
                    and out.dtype == torch.bfloat16
                ):
                    ppu_gemm_nn = getattr(
                        self.module, "ppu0017_fp8_gemm_nn", None
                    )
                    if callable(ppu_gemm_nn):
                        ppu_gemm_nn(
                            (a_data, a_scale),
                            (b_data.t(), b_scale),
                            out,
                            recipe=(1, 1, 32),
                        )
                        return
                if a_is_transposed and b_is_transposed:
                    ppu_gemm_tn = getattr(
                        self.module, "ppu0017_fp8_gemm_tn", None
                    )
                    if callable(ppu_gemm_tn) and (
                        (not accumulate and out.dtype == torch.bfloat16)
                        or (accumulate and out.dtype == torch.float32)
                    ):
                        ppu_gemm_tn(
                            (a_data.t(), a_scale),
                            (b_data.t(), b_scale),
                            out,
                            c=out if accumulate else None,
                            recipe=(1, 1, 32),
                        )
                        return
                if not a_data.is_contiguous():
                    a_data = a_data.contiguous()
                if not b_data.is_contiguous():
                    b_data = b_data.contiguous()
                ppu_gemm_nt(
                    (a_data, a_scale),
                    (b_data, b_scale),
                    out,
                    c=out if accumulate else None,
                    recipe=(1, 1, 32),
                )
                return
            self.module.fp8_gemm_nt(
                (a_data, a_scale),
                (b_data, b_scale),
                out,
                c=out if accumulate else None,
                recipe=(1, 1, 32),
            )
            return
        raise ValueError(f"Upstream DeepGEMM does not support dtype {dtype!r}")

    def supports_grouped(self, *, layout: str, dtype: str) -> bool:
        return dtype in ("bf16", "mxfp8") and layout in ("TN", "NN", "NT")

    def _supports_prepacked_te_scales(self) -> bool:
        # DeepGEMM-for-sail (PPU) packs UE8M0 in TE's 128x4 swizzle layout;
        # upstream NVIDIA DeepGEMM uses MN-major packed scales instead.
        mod = self.module
        if mod is None:
            return False
        return hasattr(mod, "ppu0017_fp8_gemm_nt") or hasattr(mod, "acblaslt_gemm_nt")

    def grouped_gemm(
        self, *, layout: str, dtype: str, a, b, out, grouped_layout, accumulate: bool
    ) -> None:
        if dtype == "bf16":
            if layout == "TN":
                self.module.m_grouped_bf16_gemm_nt_contiguous(
                    a, b, out, grouped_layout, use_psum_layout=True
                )
            elif layout == "NN":
                self.module.m_grouped_bf16_gemm_nn_contiguous(
                    a, b, out, grouped_layout, use_psum_layout=True
                )
            else:
                self.module.k_grouped_bf16_gemm_tn_contiguous(
                    a,
                    b,
                    out,
                    None,
                    grouped_layout,
                    out if accumulate else None,
                    use_psum_layout=True,
                )
            return
        if dtype == "mxfp8":
            (a_data, a_scale), (b_data, b_scale) = a, b
            if layout == "TN":
                self.module.m_grouped_fp8_fp4_gemm_nt_contiguous(
                    (a_data, a_scale),
                    (b_data, b_scale),
                    out,
                    grouped_layout,
                    recipe=(1, 1, 32),
                    use_psum_layout=True,
                )
            elif layout == "NN":
                self.module.m_grouped_fp8_fp4_gemm_nn_contiguous(
                    (a_data, a_scale),
                    (b_data, b_scale),
                    out,
                    grouped_layout,
                    recipe=(1, 1, 32),
                    use_psum_layout=True,
                )
            else:
                self.module.k_grouped_fp8_gemm_tn_contiguous(
                    (a_data, a_scale),
                    (b_data, b_scale),
                    out,
                    None,
                    grouped_layout,
                    out if accumulate else None,
                    recipe=(1, 1, 32),
                    use_psum_layout=True,
                )
            return
        raise ValueError(f"Upstream DeepGEMM does not support grouped dtype {dtype!r}")
