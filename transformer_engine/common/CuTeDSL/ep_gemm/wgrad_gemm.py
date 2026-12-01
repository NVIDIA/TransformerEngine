# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Grouped weight gradient chained into the overlapped backward (SM 10.0, 10.3 and 10.7).

``weight_grad[e] = grad[rows of e]^T x[rows of e]`` per expert: ``grad`` [rows, m] and ``x``
[rows, n] BF16, or MXFP8 columnwise data with their GEMM-swizzled columnwise scales,
``weight_grad`` [experts, m, n] BF16 or FP32, written or added to. Operands: ``expert_row_ends``
[experts] int32, ``workspace`` uint8, stream.

Each launch is a persistent grid that claims output tiles from an atomic counter in ``workspace``,
so launches sharing one workspace split the tiles across SMs.
"""

import functools
from dataclasses import dataclass, field

import cutlass
from cutlass import cute

from ..utils import DELAYED_TENSOR_SCALING, MXFP8_1D_SCALING
from ._loader import (
    compile_launch,
    device_compute_capability,
    CLUSTER_MN,
    MMA_TILER_MN,
    SF_VEC_SIZE,
    fake_tensor,
    fp8_fake,
    import_gemm_modules,
    is_sm107,
    register_function,
    scale_fake,
)


@dataclass(frozen=True)
class WgradConfig:
    """Static configuration of one compiled weight-gradient launch."""

    rows: int  # receive capacity in rows
    m: int  # columns of grad, rows of each expert's weight gradient
    n: int  # columns of x, columns of each expert's weight gradient
    num_experts: int  # local experts
    num_clusters: int  # persistent clusters
    fp32_out: bool = False  # FP32 instead of BF16 weight gradient
    accumulate: bool = False  # add to the weight gradient instead of writing it
    scaling_mode: int = DELAYED_TENSOR_SCALING  # operand scaling (NVTEScalingMode)
    # Kernels, workspace layouts and compiled functions are specific to the device architecture.
    capability: tuple = field(default_factory=device_compute_capability)

    @property
    def mxfp8(self) -> bool:
        """Whether the operands are MXFP8 rather than BF16."""
        return self.scaling_mode == MXFP8_1D_SCALING


def _mxfp8_kernel():
    """MXFP8 weight-gradient kernel class of the device and moe_utils."""
    if is_sm107():
        module, moe_utils = import_gemm_modules("moe_blockscaled_grouped_gemm_wgrad_rubin")
        return module.BlockScaledMoEGroupedGemmWgradRubinKernel, moe_utils
    module, moe_utils = import_gemm_modules("moe_blockscaled_grouped_gemm_wgrad")
    return module.BlockScaledMoEGroupedGemmWgradKernel, moe_utils


def reads_descriptors(cfg: WgradConfig) -> bool:
    """Whether the launches of ``cfg`` read per-expert descriptors from a ``descriptors_only``
    launch."""
    del cfg
    # TODO(phuonguyen): cuDNN FE has no descriptors-only / reuse wgrad kernels, so the single
    # kernel reads its operands directly and no descriptor pre-launch is needed.
    return False


def build_kernel(cfg: WgradConfig):
    """Weight-gradient kernel for ``cfg``. Persistent clusters claim output tiles from an atomic
    counter in the workspace, so launches sharing one workspace split the tiles across SMs."""
    # cuDNN FE splits the output tiles across SMs with atomic_counter_claim. Its finer overlap is
    # performance-only and not upstreamed yet: use_pdl (WAR for PR #2898), wait_primary_at_start,
    # signal_unit_tokens, the MXFP8 descriptor-reuse kernels and the 256 x 512 wide BF16 kernel.
    # TODO(phuonguyen): restore them once cuDNN FE adds them; correctness holds without them.
    common = dict(
        acc_dtype=cutlass.Float32,
        use_2cta_instrs=True,
        mma_tiler_mn=MMA_TILER_MN,
        cluster_shape_mn=CLUSTER_MN,
        accumulate_on_output=cfg.accumulate,
        expert_cnt=cfg.num_experts,
        atomic_counter_claim=True,
    )
    if cfg.mxfp8:
        kernel_class, moe_utils = _mxfp8_kernel()
        return kernel_class(
            sf_vec_size=SF_VEC_SIZE,
            weight_mode=moe_utils.MoEWeightMode.DENSE,
            input_order=moe_utils.WGradInputOrder.Tensor2D,
            **common,
        )
    module, moe_utils = import_gemm_modules("moe_grouped_gemm_wgrad")
    return module.MoEGroupedGemmWgradBF16Kernel(
        weight_mode=moe_utils.MoEWeightMode.DENSE,
        input_order=moe_utils.WGradInputOrder.Tensor2D,
        **common,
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
        fake_tensor(cutlass.Int32, (experts,), (0,), 16),
        fake_tensor(cutlass.Uint8, (workspace_layout(cfg)[0],), (0,), 128),
        # Shared tile counter: launches into one workspace split one tile list.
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


def _config(
    rows, m, n, num_experts, num_clusters, fp32_out, accumulate, wait_primary_at_start,
    signal_unit_tokens, scaling_mode, descriptors_only, token_alignment, routed_tokens,
):  # fmt: skip
    """Build a WgradConfig from the entry-point arguments. The overlap-selection arguments
    (wait_primary_at_start, signal_unit_tokens, descriptors_only, token_alignment, routed_tokens) select
    cuDNN FE optimizations that are not upstreamed yet (see build_kernel); they are accepted for ABI
    stability and currently ignored."""
    del wait_primary_at_start, signal_unit_tokens, descriptors_only, token_alignment, routed_tokens
    return WgradConfig(
        rows, m, n, num_experts, num_clusters, bool(fp32_out), bool(accumulate), int(scaling_mode)
    )


def get_ep_wgrad_workspace_layout(
    rows, m, n, num_experts, num_clusters, fp32_out, accumulate, wait_primary_at_start,
    signal_unit_tokens, scaling_mode, descriptors_only, token_alignment, routed_tokens,
):  # fmt: skip
    """[total bytes, counter offset] of the workspace of this configuration."""
    return list(workspace_layout(_config(
        rows, m, n, num_experts, num_clusters, fp32_out, accumulate, wait_primary_at_start,
        signal_unit_tokens, scaling_mode, descriptors_only, token_alignment, routed_tokens,
    )))  # fmt: skip


def get_ep_wgrad_reads_descriptors(
    rows, m, n, num_experts, num_clusters, fp32_out, accumulate, wait_primary_at_start,
    signal_unit_tokens, scaling_mode, descriptors_only, token_alignment, routed_tokens,
) -> bool:  # fmt: skip
    """Whether the launches of this configuration read the per-expert descriptors of a
    ``descriptors_only`` launch."""
    return reads_descriptors(_config(
        rows, m, n, num_experts, num_clusters, fp32_out, accumulate, wait_primary_at_start,
        signal_unit_tokens, scaling_mode, descriptors_only, token_alignment, routed_tokens,
    ))  # fmt: skip


def get_ep_wgrad_function(
    fn_name, rows, m, n, num_experts, num_clusters, fp32_out, accumulate, wait_primary_at_start,
    signal_unit_tokens, scaling_mode, descriptors_only, token_alignment, routed_tokens,
) -> bool:  # fmt: skip
    """Compile and register the weight gradient of this configuration as ``fn_name``; return
    whether it is."""
    cfg = _config(
        rows, m, n, num_experts, num_clusters, fp32_out, accumulate, wait_primary_at_start,
        signal_unit_tokens, scaling_mode, descriptors_only, token_alignment, routed_tokens,
    )  # fmt: skip
    return register_function(fn_name, lambda: _compile(cfg), "EP weight-gradient grouped GEMM")
