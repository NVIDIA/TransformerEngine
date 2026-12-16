# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Local BF16 shared-expert GEMMs scheduled within the four EP API launch chains.

The caller owns every tensor, initializes the workspace before the routed chain, and guarantees
that shared inputs are ready independently of that chain. Dense group-one kernels have no
communication signals or helper launches. With PDL they compute before waiting at exit; every
stage joins the routed chain before completing. Each shared kernel keeps only its first cluster
in the exit join; other clusters retire after their scheduler and output-store tails complete.

Weights and gate/up intermediates use canonical gate-then-up order. Backward uses FP32 dactivation before writing BF16 gradients.
The caller accumulates gradients and combines the local and routed outputs.
"""

import functools
import math
from dataclasses import dataclass

import cutlass
from cutlass import cute
from cutlass.cute.nvgpu import OperandMajorMode

from ._common import (
    EpGemmConfig,
    CLUSTER_MN,
    MMA_TILER_MN,
    compile_launch,
    fake_tensor,
    fe_module,
    kernel_class,
    register_function,
    rows_view as _grouped_rows_view,
    weight_view,
)


@dataclass(frozen=True)
class SharedGemmConfig(EpGemmConfig):
    """The C++ shared configuration, in registration-argument order.

    Stages: 0 FC1+activation, 1 FC2, 2 FC2 dgrad+dGLU and wgrad, 3 FC1 dgrad and wgrad.
    ``num_clusters`` counts two-SM clusters for every kernel, including weight gradients.
    """

    stage: int
    rows: int
    hidden: int
    ffn: int
    num_clusters: int
    use_pdl: bool = False
    swiglu_limit: float = 0.0
    atomic_counter_claim: bool = False
    release_fc2_dependents: bool = False

    def __post_init__(self):
        if self.release_fc2_dependents and (self.stage != 1 or self.use_pdl):
            raise ValueError("Only ordinary shared FC2 may release its dependent Reduce")
        if self.atomic_counter_claim and self.stage != 0:
            raise ValueError("deferred atomic_counter_claim supports shared FC1 stage 0 only")
        if self.stage not in (0, 1, 2, 3):
            raise ValueError("shared stage must be 0, 1, 2 or 3")
        if min(self.rows, self.hidden, self.ffn, self.num_clusters) <= 0:
            raise ValueError("shared rows, hidden, ffn and num_clusters must be positive")
        if self.hidden % 256 or self.ffn % 256:
            raise ValueError("shared hidden and ffn must be multiples of 256")
        if not math.isfinite(self.swiglu_limit) or self.swiglu_limit < 0:
            raise ValueError("shared swiglu_limit must be finite and nonnegative")


# The native workspace initializer writes these fields before any PDL primary is launched.
ROW_END_OFFSET = 0
ALPHA_OFFSET = 16
COUNTER_OFFSET = 32


def _matrix_rows(rows):
    # A static singleton M axis can collapse in the TMA descriptor while the MMA
    # still addresses an M tile. Preserve that axis without padding the allocation.
    return cutlass.Int32(rows) if rows == 1 else rows


def rows_view(tensor, rows, cols):
    return _grouped_rows_view(tensor, _matrix_rows(rows), cols)


@functools.lru_cache(maxsize=None)
def workspace_layout(cfg: SharedGemmConfig):
    """Bytes and offsets: total, int32 claim counter, int64 row end, FP32 unit alpha.

    The local dGLU emits no dP, so every stage needs only one aligned metadata block.
    """
    return 128, COUNTER_OFFSET, ROW_END_OFFSET, ALPHA_OFFSET


def _gemm_kernel(cfg, kind):
    common = dict(
        acc_dtype=cutlass.Float32,
        use_2cta_instrs=True,
        mma_tiler_mn=MMA_TILER_MN,
        cluster_shape_mn=CLUSTER_MN,
        vectorized_f32=False,
        expert_cnt=1,
        weight_mode=fe_module("moe_utils").MoEWeightMode.DENSE,
        use_dynamic_sched=cfg.atomic_counter_claim,
        use_pdl=cfg.use_pdl,
        # FC2 must observe FC1's entire activation before FC2 starts. Independent
        # release of its successor does not relax the FC1 -> FC2 edge.
        launch_pdl_dependents_at_entry=cfg.use_pdl or cfg.release_fc2_dependents,
    )
    if kind == "fc1":
        return kernel_class("dispatch_fwd_bf16")(
            act_func="geglu" if cfg.swiglu_limit else "swiglu",
            enable_bias=False,
            generate_c=True,
            glu_layout="gate_then_up",
            pdl_elected_exit_join=cfg.use_pdl,
            caller_initialized_scheduler=cfg.atomic_counter_claim,
            **common,
        )
    if kind == "dglu":
        return kernel_class("dispatch_bwd_bf16")(
            act_func="dgeglu" if cfg.swiglu_limit else "dswiglu",
            glu_layout="gate_then_up",
            geglu_alpha=1.0,
            glu_clamp_max=cfg.swiglu_limit or 7.0,
            glu_clamp_min=-(cfg.swiglu_limit or 7.0),
            deterministic=True,
            # Shared experts have no routing probability or probability gradient.
            generate_dprob=False,
            pdl_elected_exit_join=cfg.use_pdl,
            **common,
        )
    return kernel_class("combine_bf16")(
        generate_c=False,
        enable_bias=False,
        # Stage/use_pdl are already part of the immutable compile and FFI cache identity.
        pdl_elected_exit_join=cfg.use_pdl,
        **common,
    )


def _wgrad_kernel(cfg):
    moe = fe_module("moe_utils")
    return kernel_class("wgrad_bf16")(
        acc_dtype=cutlass.Float32,
        use_2cta_instrs=True,
        mma_tiler_mn=MMA_TILER_MN,
        cluster_shape_mn=CLUSTER_MN,
        accumulate_on_output=False,
        expert_cnt=1,
        weight_mode=moe.MoEWeightMode.DENSE,
        input_order=moe.WGradInputOrder.Tensor2D,
        atomic_counter_claim=True,
        use_pdl=cfg.use_pdl,
        pdl_mode="trigger_then_wait_at_exit" if cfg.use_pdl else "wait_at_start",
        pdl_elected_exit_join=cfg.use_pdl,
    )


def _workspace_tensor(workspace, offset, dtype, shape, stride, alignment):
    pointer = cute.make_ptr(
        dtype,
        workspace.iterator.toint() + offset,
        cute.AddressSpace.gmem,
        assumed_align=alignment,
    )
    return cute.make_tensor(pointer, cute.make_layout(shape, stride=stride))


def _metadata(workspace, rows):
    row_end = _workspace_tensor(workspace, ROW_END_OFFSET, cutlass.Int64, (1,), (1,), 16)
    alpha = _workspace_tensor(workspace, ALPHA_OFFSET, cutlass.Float32, (1,), (1,), 16)
    # A broadcast scalar is sufficient: the shared branch has no routing probabilities.
    probability = cute.make_tensor(alpha.iterator, cute.make_layout((rows, 1, 1), stride=(0, 0, 0)))
    counter = _workspace_tensor(workspace, COUNTER_OFFSET, cutlass.Int32, (1,), (1,), 16)
    return row_end, alpha, probability, counter


def _wgrad_views(grad, x, output, rows, m, n):
    return (
        cute.make_tensor(grad.iterator, cute.make_layout((m, rows), stride=(1, m))),
        cute.make_tensor(x.iterator, cute.make_layout((rows, n), stride=(n, 1))),
        cute.make_tensor(output.iterator, cute.make_layout((1, m, n), stride=(m * n, n, 1))),
    )


def _fakes(cfg):
    def bf16(shape):
        return fake_tensor(cutlass.BFloat16, shape, tuple(reversed(range(len(shape)))), 16)

    return bf16, fake_tensor(cutlass.Uint8, (workspace_layout(cfg)[0],), (0,), 128)


def _compile_fc1(cfg):
    rows, h, f, clusters = cfg.rows, cfg.hidden, cfg.ffn, cfg.num_clusters
    kernel = _gemm_kernel(cfg, "fc1")
    bf16, ws = _fakes(cfg)

    @cute.jit
    def launch(x, weight, gate_up, activation, workspace, stream):
        ends, alpha, prob, _ = _metadata(workspace, rows)
        kernel(
            rows_view(x, rows, h), weight_view(weight, 2 * f, h, 1, n_major=False),
            cutlass.Int32(0), cutlass.Int32(0), cutlass.Int64(0), OperandMajorMode.K,
            workspace.iterator + (COUNTER_OFFSET if cfg.atomic_counter_claim else 0),
            rows_view(gate_up, rows, 2 * f), rows_view(activation, rows, f),
            ends, alpha, prob, None, clusters, stream,
            linear_offset=0.0, geglu_alpha=1.0,
            glu_clamp_max=cfg.swiglu_limit or 7.0, glu_clamp_min=-(cfg.swiglu_limit or 7.0),
        )  # fmt: skip

    return compile_launch(
        launch, bf16((rows, h)), bf16((1, 2 * f, h)), bf16((rows, 2 * f)), bf16((rows, f)), ws
    )


def _compile_fc2(cfg):
    rows, h, f, clusters = cfg.rows, cfg.hidden, cfg.ffn, cfg.num_clusters
    kernel = _gemm_kernel(cfg, "gemm")
    bf16, ws = _fakes(cfg)

    @cute.jit
    def launch(activation, weight, output, workspace, stream):
        ends, alpha, prob, _ = _metadata(workspace, rows)
        out = rows_view(output, rows, h)
        kernel(
            rows_view(activation, rows, f), weight_view(weight, h, f, 1, n_major=False),
            cutlass.Int32(0), cutlass.Int32(0), cutlass.Int64(0), OperandMajorMode.K,
            workspace.iterator, out, out, ends, alpha, None, prob, clusters, stream,
        )  # fmt: skip

    return compile_launch(launch, bf16((rows, f)), bf16((1, h, f)), bf16((rows, h)), ws)


def _compile_fc2_backward(cfg):
    rows, h, f, clusters = cfg.rows, cfg.hidden, cfg.ffn, cfg.num_clusters
    dglu = _gemm_kernel(cfg, "dglu")
    wgrad = _wgrad_kernel(cfg)
    bf16, ws = _fakes(cfg)

    @cute.jit
    def launch(dy, weight, gate_up, activation, dgate_up, dweight, workspace, stream):
        ends, alpha, prob, counter = _metadata(workspace, rows)
        dglu(
            rows_view(dy, rows, h), weight_view(weight, f, h, 1, n_major=True),
            cutlass.Int32(0), cutlass.Int32(0), cutlass.Int64(0), OperandMajorMode.K,
            workspace.iterator, rows_view(gate_up, rows, 2 * f), rows_view(dgate_up, rows, 2 * f),
            ends, alpha, alpha, prob, None, cutlass.Float32(0.0), None, clusters, stream,
        )  # fmt: skip
        a, b, out = _wgrad_views(dy, activation, dweight, rows, h, f)
        wgrad(a, b, out, ends, workspace, clusters, stream, scheduler_counter=counter)

    return compile_launch(
        launch,
        bf16((rows, h)),
        bf16((1, h, f)),
        bf16((rows, 2 * f)),
        bf16((rows, f)),
        bf16((rows, 2 * f)),
        bf16((1, h, f)),
        ws,
    )


def _compile_fc1_backward(cfg):
    rows, h, f, clusters = cfg.rows, cfg.hidden, cfg.ffn, cfg.num_clusters
    # Distinct instances keep compile-time TMA attributes local to each call.
    gate_gemm, up_gemm = _gemm_kernel(cfg, "gemm"), _gemm_kernel(cfg, "gemm")
    wgrad = _wgrad_kernel(cfg)
    bf16, ws = _fakes(cfg)

    @cute.jit
    def launch(x, weight, dgate_up, dx_gate, dx_up, dweight, workspace, stream):
        ends, alpha, prob, counter = _metadata(workspace, rows)
        gate_grad = cute.make_tensor(
            dgate_up.iterator,
            cute.make_layout((_matrix_rows(rows), f, 1), stride=(2 * f, 1, rows * 2 * f)),
        )
        up_grad = cute.make_tensor(
            dgate_up.iterator + f,
            cute.make_layout((_matrix_rows(rows), f, 1), stride=(2 * f, 1, rows * 2 * f)),
        )
        gate_weight = cute.make_tensor(
            weight.iterator, cute.make_layout((h, f, 1), stride=(1, h, f * h))
        )
        up_weight = cute.make_tensor(
            weight.iterator + f * h, cute.make_layout((h, f, 1), stride=(1, h, f * h))
        )
        gate_out, up_out = rows_view(dx_gate, rows, h), rows_view(dx_up, rows, h)
        gate_gemm(
            gate_grad, gate_weight, cutlass.Int32(0), cutlass.Int32(0), cutlass.Int64(0),
            OperandMajorMode.K, workspace.iterator, gate_out, gate_out, ends, alpha, None,
            prob, clusters, stream,
        )  # fmt: skip
        up_gemm(
            up_grad, up_weight, cutlass.Int32(0), cutlass.Int32(0), cutlass.Int64(0),
            OperandMajorMode.K, workspace.iterator, up_out, up_out, ends, alpha, None,
            prob, clusters, stream,
        )  # fmt: skip
        a, b, out = _wgrad_views(dgate_up, x, dweight, rows, 2 * f, h)
        wgrad(a, b, out, ends, workspace, clusters, stream, scheduler_counter=counter)

    return compile_launch(
        launch,
        bf16((rows, h)),
        bf16((1, 2 * f, h)),
        bf16((rows, 2 * f)),
        bf16((rows, h)),
        bf16((rows, h)),
        bf16((1, 2 * f, h)),
        ws,
    )


def get_ep_shared_gemm_workspace_layout(*args):
    """Workspace bytes and initializer offsets for the positional C++ configuration."""
    return list(workspace_layout(SharedGemmConfig(*args)))


def get_ep_shared_gemm_function(fn_name, *args):
    """Compile and register one stage; return False only for an unsupported device."""
    cfg = SharedGemmConfig(*args)
    compiler = (_compile_fc1, _compile_fc2, _compile_fc2_backward, _compile_fc1_backward)[cfg.stage]
    return register_function(fn_name, lambda: compiler(cfg), "EP local shared-expert GEMM")
