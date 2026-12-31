# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Grouped weight gradient chained into the overlapped backward (SM 10.0, 10.3 and 10.7).

``weight_grad[e] = grad[rows of e]^T x[rows of e]`` per expert, with ``grad`` [rows,m], ``x``
[rows,n] and ``weight_grad`` [experts,m,n] written or added to.

Operands:
- BF16: ``grad`` and ``x`` BF16.
- MXFP8: ``grad`` and ``x`` columnwise E4M3 with GEMM-swizzled columnwise scales.
- Both: ``weight_grad`` BF16 or FP32, ``expert_row_ends`` [experts] int64, ``workspace`` uint8,
  ``counter`` [1] int32, stream.

Schedule: a persistent grid that claims output tiles from ``counter`` (in ``workspace``). It is a
plain launch that starts once the kernel before it completes. With ``dependents_at_entry`` it
starts beside the kernel before it and ends after it; that kernel must not write its inputs and
triggers only after the kernels before it complete. The kernel behind it starts at entry. The stock
MXFP8 kernel only lets the kernel behind it start at entry.
"""

import functools
from dataclasses import dataclass

import cutlass
from cutlass import cute

from ..utils import DELAYED_TENSOR_SCALING
from ._common import (
    EpGemmConfig,
    compile_launch,
    CLUSTER_MN,
    MMA_TILER_MN,
    SF_VEC_SIZE,
    fake_tensor,
    fe_module,
    fp8_fake,
    is_sm107,
    kernel_class,
    register_function,
    scale_fake,
)


@dataclass(frozen=True)
class WgradConfig(EpGemmConfig):
    """Static configuration of one compiled weight-gradient launch."""

    rows: int  # receive capacity in rows
    m: int  # columns of grad, rows of each expert's weight gradient
    n: int  # columns of x, columns of each expert's weight gradient
    num_experts: int  # local experts
    num_clusters: int  # persistent clusters
    fp32_out: bool = False  # FP32 instead of BF16 weight gradient
    accumulate: bool = False  # add to the weight gradient instead of writing it
    dependents_at_entry: bool = False  # let the kernel behind it start at entry
    scaling_mode: int = DELAYED_TENSOR_SCALING  # operand scaling (NVTEScalingMode)
    token_alignment: int = 0  # rows per expert slab are a multiple of it
    routed_tokens: int = 0  # rows a rank receives on average

    @property
    def wide(self) -> bool:
        """Whether the launch runs the 256 x 512 BF16 kernel: a written BF16 weight gradient of a
        shape it implements."""
        if self.mxfp8 or self.accumulate or self.fp32_out:
            return False
        return kernel_class("wgrad_wide_bf16").can_implement(self.m, self.n)


def _mxfp8_kernels():
    """(stock, global-descriptor, A-reuse) MXFP8 weight-gradient kernel classes of the device and
    moe_utils."""
    if is_sm107():
        return (
            kernel_class("wgrad_mxfp8_rubin"),
            kernel_class("wgrad_mxfp8_dense_rubin"),
            kernel_class("wgrad_mxfp8_reuse_rubin"),
            fe_module("moe_utils"),
        )
    return (
        kernel_class("wgrad_mxfp8"),
        kernel_class("wgrad_mxfp8_dense"),
        kernel_class("wgrad_mxfp8_reuse"),
        fe_module("moe_utils"),
    )


def _padded_tokens(cfg: WgradConfig) -> int:
    """Rows a rank receives with each expert slab padded by half the token alignment on average:
    the token count cuDNN FE picks the MXFP8 kernel and sizes its A ring from."""
    return cfg.routed_tokens + cfg.num_experts * cfg.token_alignment // 2


def _global_descriptor_kernel(cfg: WgradConfig):
    """Class of an MXFP8 weight gradient written in BF16, which reads global descriptors: the one
    keeping A across the N tiles of an expert where cuDNN FE prefers it (short experts on
    average), else the dense one; None for the others."""
    if cfg.accumulate or cfg.fp32_out:
        return None
    _, dense, reuse, _ = _mxfp8_kernels()
    shape = {"ab_bits": 8, "c_bits": 16, "has_global_scale": False}
    if not dense.can_implement(cfg.m, cfg.n, **shape):
        return None
    if reuse.prefer_over_dense(
        cfg.m, cfg.n, **shape, tokens=_padded_tokens(cfg), experts=cfg.num_experts
    ):
        return reuse
    return dense


def _pdl_options(cfg: WgradConfig, stock: bool = False) -> dict:
    """PDL options of the launch. With ``dependents_at_entry`` the launch overlaps the kernel before
    it and ends after it; the stock MXFP8 kernel only lets the kernel behind it start at entry."""
    if cfg.dependents_at_entry and not stock:
        return {"use_pdl": True, "pdl_mode": "trigger_then_wait_at_exit"}
    return {"use_pdl": False, "launch_pdl_dependents_at_entry": cfg.dependents_at_entry}


def build_kernel(cfg: WgradConfig):
    """Weight-gradient kernel for ``cfg``. Persistent clusters claim output tiles from an atomic
    counter in the workspace. An MXFP8 weight gradient written in BF16 reads A, B and the scales
    through global descriptors; a BF16 one runs the 256 x 512 kernel where ``cfg.wide`` says."""
    common = {
        "acc_dtype": cutlass.Float32,
        "use_2cta_instrs": True,
        "mma_tiler_mn": MMA_TILER_MN,
        "cluster_shape_mn": CLUSTER_MN,
        "accumulate_on_output": cfg.accumulate,
        "expert_cnt": cfg.num_experts,
        "atomic_counter_claim": True,
    }
    if cfg.mxfp8:
        stock, _, _, moe_utils = _mxfp8_kernels()
        cls = _global_descriptor_kernel(cfg)
        if cls is None:
            cls = stock
        elif hasattr(cls, "a_stages_for"):
            # The A-reuse kernel sizes its A ring to the average padded expert.
            common["a_stages"] = cls.a_stages_for(_padded_tokens(cfg), cfg.num_experts)
        common.update(_pdl_options(cfg, cls is stock))
        return cls(
            sf_vec_size=SF_VEC_SIZE,
            weight_mode=moe_utils.MoEWeightMode.DENSE,
            input_order=moe_utils.WGradInputOrder.Tensor2D,
            **common,
        )
    if cfg.wide:
        return kernel_class("wgrad_wide_bf16")(
            expert_cnt=cfg.num_experts,
            atomic_counter_claim=True,
            **_pdl_options(cfg),
        )
    moe_utils = fe_module("moe_utils")
    return kernel_class("wgrad_bf16")(
        weight_mode=moe_utils.MoEWeightMode.DENSE,
        input_order=moe_utils.WGradInputOrder.Tensor2D,
        **common,
        **_pdl_options(cfg),
    )


@functools.lru_cache(maxsize=None)
def workspace_layout(cfg: WgradConfig):
    """Total bytes and byte offset of the tile counter of ``cfg``'s workspace."""
    kernel = build_kernel(cfg)
    return kernel.get_workspace_bytes(), kernel.get_desc_workspace_bytes()


def _compile(cfg: WgradConfig):
    """Compile the launch wrapper of ``cfg`` with TVM-FFI."""
    kernel = build_kernel(cfg)
    rows, m, n, experts, num_clusters = cfg.rows, cfg.m, cfg.n, cfg.num_experts, cfg.num_clusters

    def views(grad, x, weight_grad):
        # grad^T as (m, rows), x as (rows, n), weight_grad as (experts, m, n).
        return (
            cute.make_tensor(grad.iterator, cute.make_layout((m, rows), stride=(1, m))),
            cute.make_tensor(x.iterator, cute.make_layout((rows, n), stride=(n, 1))),
            cute.make_tensor(
                weight_grad.iterator, cute.make_layout((experts, m, n), stride=(m * n, n, 1))
            ),
        )

    out_fake = fake_tensor(
        cutlass.Float32 if cfg.fp32_out else cutlass.BFloat16, (experts, m, n), (2, 1, 0), 16
    )
    tail = (
        fake_tensor(cutlass.Int64, (experts,), (0,), 16),
        fake_tensor(cutlass.Uint8, (workspace_layout(cfg)[0],), (0,), 128),
        # Tile counter in the workspace, zeroed by the caller.
        fake_tensor(cutlass.Int32, (1,), (0,), 16),
    )
    if cfg.mxfp8:
        k_scales = rows // SF_VEC_SIZE

        @cute.jit
        def launch_mxfp8(
            grad, x, grad_scales, x_scales, weight_grad, expert_row_ends, workspace, counter, stream
        ):
            a, b, out = views(grad, x, weight_grad)
            # Columnwise scales as (columns, rows / 32) over the per-expert swizzled atoms.
            sfa = cute.make_tensor(
                grad_scales.iterator, cute.make_layout((m, k_scales), stride=(k_scales, 1))
            )
            sfb = cute.make_tensor(
                x_scales.iterator, cute.make_layout((n, k_scales), stride=(k_scales, 1))
            )
            kernel(
                a, b, sfa, sfb, out, expert_row_ends, workspace, num_clusters, stream,
                scheduler_counter=counter,
            )  # fmt: skip

        return compile_launch(
            launch_mxfp8,
            fp8_fake((rows, m), (1, 0)),
            fp8_fake((rows, n), (1, 0)),
            scale_fake(rows, m),
            scale_fake(rows, n),
            out_fake,
            *tail,
        )

    fakes = (
        fake_tensor(cutlass.BFloat16, (rows, m), (1, 0), 16),
        fake_tensor(cutlass.BFloat16, (rows, n), (1, 0), 16),
        out_fake,
        *tail,
    )

    @cute.jit
    def launch(grad, x, weight_grad, expert_row_ends, workspace, counter, stream):
        a, b, out = views(grad, x, weight_grad)
        kernel(
            a, b, out, expert_row_ends, workspace, num_clusters, stream, scheduler_counter=counter
        )

    return compile_launch(launch, *fakes)


def get_ep_wgrad_workspace_layout(*args):
    """[total bytes, counter offset] of the workspace of this configuration. ``args`` are the fields
    of WgradConfig, in the order of its C++ EpWgradConfig."""
    return list(workspace_layout(WgradConfig(*args)))


def get_ep_wgrad_function(fn_name, *args) -> bool:
    """Compile and register the weight gradient of this configuration as ``fn_name``; return
    whether it is."""
    cfg = WgradConfig(*args)
    return register_function(fn_name, lambda: _compile(cfg), "EP weight-gradient grouped GEMM")
