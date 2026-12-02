# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Grouped weight gradient chained into the overlapped backward (SM 10.0, 10.3 and 10.7).

``weight_grad[e] = grad[rows of e]^T x[rows of e]`` per expert: ``grad`` [rows, m] and ``x``
[rows, n] BF16, or MXFP8 columnwise data with their GEMM-swizzled columnwise scales,
``weight_grad`` [experts, m, n] BF16 or FP32, written or added to. Operands: ``expert_row_ends``
[experts] int32 (int64 with ``int64_offsets``), ``workspace`` uint8, stream.

Each launch is a persistent grid that claims output tiles from an atomic counter in ``workspace``,
so launches sharing one workspace split the tiles across SMs. It is a programmatic dependent of the
kernel before it and lets the kernel behind it start early.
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
    bf16_wgrad_waits_on_signal,
    fake_tensor,
    fp8_fake,
    import_gemm_modules,
    is_sm107,
    offsets_dtype,
    register_function,
    scale_fake,
    wide_bf16_wgrad_kernel,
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
    wait_primary_at_start: bool = False  # wait for the kernel before it ahead of any load
    token_alignment: int = 0  # rows per expert slab are a multiple of it
    routed_tokens: int = 0  # rows a rank receives on average
    signal_unit_tokens: int = 0  # rows per dispatch flag the launch takes, 0: none
    int64_offsets: bool = False  # int64 instead of int32 expert row ends
    # Kernels, workspace layouts and compiled functions are specific to the device architecture.
    capability: tuple = field(default_factory=device_compute_capability)

    @property
    def mxfp8(self) -> bool:
        """Whether the operands are MXFP8 rather than BF16."""
        return self.scaling_mode == MXFP8_1D_SCALING

    @property
    def waits_on_signal(self) -> bool:
        """Whether each tile waits for the dispatch flags of its rows instead of the kernel before
        it: BF16 with a cuDNN frontend that has the wait."""
        return self.signal_unit_tokens > 0 and not self.mxfp8 and bf16_wgrad_waits_on_signal()

    @property
    def wide(self) -> bool:
        """Whether the launch runs the 256 x 512 BF16 kernel: a written BF16 weight gradient on
        whose shape it implements, with no wait on the dispatch flags."""
        if self.mxfp8 or self.accumulate or self.fp32_out or self.waits_on_signal:
            return False
        kernel_class = wide_bf16_wgrad_kernel()
        return kernel_class is not None and kernel_class.can_implement(self.m, self.n)


def _mxfp8_kernels():
    """(stock, global-descriptor, A-reuse) MXFP8 weight-gradient kernel classes of the device and
    moe_utils."""
    if is_sm107():
        stock, dense, reuse, moe_utils = import_gemm_modules(
            "moe_blockscaled_grouped_gemm_wgrad_rubin",
            "moe_blockscaled_grouped_gemm_wgrad_dense_rubin",
            "moe_blockscaled_grouped_gemm_wgrad_reuse_rubin",
        )
        return (
            stock.BlockScaledMoEGroupedGemmWgradRubinKernel,
            dense.BlockScaledMoEGroupedGemmWgradDenseRubinKernel,
            reuse.BlockScaledMoEGroupedGemmWgradReuseRubinKernel,
            moe_utils,
        )
    stock, dense, reuse, moe_utils = import_gemm_modules(
        "moe_blockscaled_grouped_gemm_wgrad",
        "moe_blockscaled_grouped_gemm_wgrad_dense",
        "moe_blockscaled_grouped_gemm_wgrad_reuse",
    )
    return (
        stock.BlockScaledMoEGroupedGemmWgradKernel,
        dense.BlockScaledMoEGroupedGemmWgradDenseKernel,
        reuse.BlockScaledMoEGroupedGemmWgradReuseKernel,
        moe_utils,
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


def reads_descriptors(cfg: WgradConfig) -> bool:
    """Whether the launches of ``cfg`` read per-expert descriptors from a ``descriptors_only``
    launch."""
    del cfg
    # The cuDNN FE stock kernel builds its per-expert descriptors in its own helper kernel.
    return False


def build_kernel(cfg: WgradConfig):
    """Weight-gradient kernel for ``cfg``. Persistent clusters claim output tiles from an atomic
    counter in the workspace, so launches sharing one workspace split the tiles across SMs. An
    MXFP8 weight gradient written in BF16 reads A, B and the scales through global descriptors; a
    BF16 one runs the 256 x 512 kernel where ``cfg.wide`` says.

    A launch with ``wait_primary_at_start`` waits for the kernel before it, then lets the kernel
    behind it start. Another launch follows one that did and reads nothing the kernel before it
    writes: the global-descriptor kernels let the kernel behind them start at entry and wait at
    exit; the others, which launch a helper kernel first, wait at start. A BF16 launch that waits
    on the dispatch flags instead starts beside the kernel before it and waits for it at exit."""
    common = dict(
        acc_dtype=cutlass.Float32,
        use_2cta_instrs=True,
        mma_tiler_mn=MMA_TILER_MN,
        cluster_shape_mn=CLUSTER_MN,
        accumulate_on_output=cfg.accumulate,
        expert_cnt=cfg.num_experts,
        atomic_counter_claim=True,
        use_pdl=True,
    )
    if cfg.mxfp8:
        stock, _, _, moe_utils = _mxfp8_kernels()
        kernel_class = _global_descriptor_kernel(cfg)
        if kernel_class is None:
            kernel_class = stock
            common["launch_pdl_dependents_at_entry"] = cfg.wait_primary_at_start
        else:
            common["pdl_mode"] = (
                "wait_then_trigger" if cfg.wait_primary_at_start else "trigger_then_wait_at_exit"
            )
            if hasattr(kernel_class, "a_stages_for"):
                # The A-reuse kernel sizes its A ring to the average padded expert.
                common["a_stages"] = kernel_class.a_stages_for(_padded_tokens(cfg), cfg.num_experts)
        return kernel_class(
            sf_vec_size=SF_VEC_SIZE,
            weight_mode=moe_utils.MoEWeightMode.DENSE,
            input_order=moe_utils.WGradInputOrder.Tensor2D,
            **common,
        )
    if cfg.wide:
        return wide_bf16_wgrad_kernel()(
            expert_cnt=cfg.num_experts,
            atomic_counter_claim=True,
            use_pdl=True,
            launch_pdl_dependents_at_entry=cfg.wait_primary_at_start,
        )
    module, moe_utils = import_gemm_modules("moe_grouped_gemm_wgrad")
    if cfg.waits_on_signal:
        common["pdl_mode"] = "trigger_then_wait_at_exit"
        common["streaming_signal_rows"] = cfg.signal_unit_tokens
    else:
        common["launch_pdl_dependents_at_entry"] = cfg.wait_primary_at_start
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
        fake_tensor(offsets_dtype(cfg.int64_offsets), (experts,), (0,), 16),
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

    if not cfg.signal_unit_tokens:
        return compile_launch(launch, *fakes)
    waits_on_signal = cfg.waits_on_signal

    @cute.jit
    def launch_signal(grad, x, weight_grad, expert_row_ends, workspace, counter, signal, stream):
        a, b, out = views(grad, x, weight_grad)
        if cutlass.const_expr(waits_on_signal):
            kernel(
                a, b, out, expert_row_ends, workspace, num_clusters, stream,
                scheduler_counter=counter, streaming_signal=signal,
            )  # fmt: skip
        else:
            # A cuDNN frontend without the wait: the flags go unread.
            kernel(
                a, b, out, expert_row_ends, workspace, num_clusters, stream,
                scheduler_counter=counter,
            )  # fmt: skip

    signal_fake = fake_tensor(cutlass.Int32, (rows // cfg.signal_unit_tokens,), (0,), 4)
    return compile_launch(launch_signal, *fakes, signal_fake)


def _config(
    rows, m, n, num_experts, num_clusters, fp32_out, accumulate, wait_primary_at_start,
    signal_unit_tokens, scaling_mode, descriptors_only, token_alignment, routed_tokens,
    int64_offsets=False,
):  # fmt: skip
    """Build a WgradConfig from the entry-point arguments. descriptors_only selects a cuDNN FE
    kernel that does not exist (see build_kernel); it is accepted for ABI stability and ignored.
    A launch with signal_unit_tokens takes the dispatch flags, which it reads where the kernel
    waits on them and ignores elsewhere (it then waits as wait_primary_at_start says)."""
    del descriptors_only
    return WgradConfig(
        rows, m, n, num_experts, num_clusters, bool(fp32_out), bool(accumulate), int(scaling_mode),
        bool(wait_primary_at_start), token_alignment, routed_tokens, int(signal_unit_tokens),
        bool(int64_offsets),
    )  # fmt: skip


def get_ep_wgrad_workspace_layout(
    rows, m, n, num_experts, num_clusters, fp32_out, accumulate, wait_primary_at_start,
    signal_unit_tokens, scaling_mode, descriptors_only, token_alignment, routed_tokens,
    int64_offsets=False,
):  # fmt: skip
    """[total bytes, counter offset] of the workspace of this configuration."""
    return list(workspace_layout(_config(
        rows, m, n, num_experts, num_clusters, fp32_out, accumulate, wait_primary_at_start,
        signal_unit_tokens, scaling_mode, descriptors_only, token_alignment, routed_tokens,
        int64_offsets,
    )))  # fmt: skip


def get_ep_wgrad_reads_descriptors(
    rows, m, n, num_experts, num_clusters, fp32_out, accumulate, wait_primary_at_start,
    signal_unit_tokens, scaling_mode, descriptors_only, token_alignment, routed_tokens,
    int64_offsets=False,
) -> bool:  # fmt: skip
    """Whether the launches of this configuration read the per-expert descriptors of a
    ``descriptors_only`` launch."""
    return reads_descriptors(_config(
        rows, m, n, num_experts, num_clusters, fp32_out, accumulate, wait_primary_at_start,
        signal_unit_tokens, scaling_mode, descriptors_only, token_alignment, routed_tokens,
        int64_offsets,
    ))  # fmt: skip


def get_ep_wgrad_function(
    fn_name, rows, m, n, num_experts, num_clusters, fp32_out, accumulate, wait_primary_at_start,
    signal_unit_tokens, scaling_mode, descriptors_only, token_alignment, routed_tokens,
    int64_offsets=False,
) -> bool:  # fmt: skip
    """Compile and register the weight gradient of this configuration as ``fn_name``; return
    whether it is."""
    cfg = _config(
        rows, m, n, num_experts, num_clusters, fp32_out, accumulate, wait_primary_at_start,
        signal_unit_tokens, scaling_mode, descriptors_only, token_alignment, routed_tokens,
        int64_offsets,
    )  # fmt: skip
    return register_function(fn_name, lambda: _compile(cfg), "EP weight-gradient grouped GEMM")
