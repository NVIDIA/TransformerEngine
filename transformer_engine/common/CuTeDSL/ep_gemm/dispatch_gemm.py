# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Signal-aware grouped GEMMs that follow an EP dispatch (SM 10.0, 10.3 and 10.7).

An M tile starts once each of its slots s has ``signal[s] == s``. Rows = receive rows.

    mode      a         b (weight)  outputs
    forward   [rows,k]  [E,n,k]     c [rows,n]; d [rows,n/2] = silu(gate) * up * prob
    backward  [rows,k]  [E,k,n]     d [rows,2n] = grad of c; dprob [rows] FP32, added to

Forward is FC1 (gate and up alternate in 32-column blocks of ``c``, or the gate half comes first,
as ``glu_layout`` says). Backward is the FC2 data gradient with the GLU backward in the
epilogue; its ``c`` is the FC1 output [rows,2n].

Operands:
- BF16: as in the table.
- MXFP8: ``a`` and ``b`` in E4M3, the backward ``b`` columnwise. ``sfa`` is compact (as the
  dispatch delivers it) and ``sfb`` swizzled.
    - forward: ``c`` BF16, ``d`` E4M3 with swizzled ``sfd``; takes no ``prob`` and a
      ``norm_const`` [1] FP32 of 1.
    - backward: ``d`` rowwise (``sfd_row`` swizzled) and ``d_col`` columnwise (``sfd_col``), and
      ``h`` [rows,n] columnwise (``sfh_col`` swizzled per expert). Without ``d_col`` or ``h`` in the
      configuration, pass None for it and its scale; it is not written.
- Both: ``expert_row_ends`` [E] int64, ``alpha`` [E] FP32, ``workspace`` uint8, stream. ``prob``
  [rows] FP32 is an operand of the BF16 forward and of both backwards.

Options:
- ``device_layout``: the forward also waits for the dispatch to write ``expert_row_ends`` and the
  entry before it (expert 0's offset), both -1 beforehand; the kernel waits until they are >= 0.
- ``deterministic``: ``dprob`` is added to atomically by default; with this it is written to one
  FP32 slot per row and N tile, [rows * _dprob_slots_per_row(n)], to sum in a fixed order.
"""

import functools
import math
from dataclasses import dataclass

import cutlass
from cutlass import cute
from cutlass.cute.nvgpu import OperandMajorMode

from ..utils import DELAYED_TENSOR_SCALING
from ._common import (
    EpGemmConfig,
    CLUSTER_MN,
    MMA_TILER_MN,
    ROWS_PER_TILE,
    blockscaled_kwargs,
    compile_launch,
    fake_tensor,
    fe_module,
    fp8_fake,
    is_sm107,
    kernel_class,
    prob_view,
    register_function,
    rows_view,
    scale_fake,
    tail_fakes,
    weight_view,
)


@dataclass(frozen=True)
class DispatchGemmConfig(EpGemmConfig):
    """Static configuration of one compiled dispatch grouped GEMM."""

    rows: int  # receive capacity in rows, a multiple of slot_rows
    k: int  # reduction size
    n: int  # GEMM columns: forward 2 * ffn (gate and up), backward ffn
    num_experts: int  # local experts
    num_clusters: int  # persistent clusters beside the dispatch's SMs
    backward: bool = False
    scaling_mode: int = DELAYED_TENSOR_SCALING  # operand scaling (NVTEScalingMode)
    token_alignment: int = ROWS_PER_TILE  # rows per expert slab are a multiple of it
    device_layout: bool = False  # forward: the dispatch writes the expert row ends
    d_col: bool = True  # MXFP8 backward: writes the columnwise d and its scales
    h: bool = True  # MXFP8 backward: writes the columnwise h and its scales
    deterministic: bool = False  # backward: dprob in per-N-tile slots instead of atomics
    glu_gate_then_up: bool = False  # gate and up are whole halves of c, not 32-column blocks

    swiglu_limit: float = 0.0  # Gate upper clamp and symmetric up clamp
    activation: int = 0
    probability_in_fc2: bool = False
    geglu_alpha: float = 1.0
    linear_offset: float = 0.0

    def __post_init__(self):
        if self.mxfp8 and self.probability_in_fc2:
            raise ValueError("probability_in_fc2 is a BF16-only control; MXFP8 already weights FC2")
        if self.activation not in (0, 1):
            raise ValueError("unsupported EP activation")
        if self.activation and self.swiglu_limit:
            raise ValueError("SiTU does not support SwiGLU clamping")
        if not math.isfinite(self.swiglu_limit) or self.swiglu_limit < 0:
            raise ValueError("swiglu_limit must be finite and >= 0 (0 = disabled)")
        if not 0 < self.geglu_alpha < math.inf or not math.isfinite(self.linear_offset):
            raise ValueError("geglu_alpha must be positive and finite and linear_offset finite")
        if not self.swiglu_limit and (self.geglu_alpha != 1.0 or self.linear_offset != 0.0):
            raise ValueError("non-default GLU parameters require a positive swiglu_limit")

    @property
    def glu_layout(self) -> str:
        """GLU channel order of the first GEMM's output, as the kernels name it."""
        return "gate_then_up" if self.glu_gate_then_up else "interleaved_32"

    @property
    def slot_rows(self) -> int:
        """Rows per ``signal[]`` entry: the expert alignment, at most one row tile."""
        return min(self.token_alignment, ROWS_PER_TILE)

    @property
    def signal_capacity(self) -> int:
        """Entries of ``signal[]``, one per slot of the capacity."""
        return self.rows // self.slot_rows


def _backward_kernel_class(mxfp8: bool):
    """Class of the device's dGLU backward kernel for BF16 or MXFP8 operands."""
    if not mxfp8:
        return kernel_class("dispatch_bwd_bf16")
    return kernel_class("dispatch_bwd_mxfp8_rubin" if is_sm107() else "dispatch_bwd_mxfp8")


def supports_rubin_mxfp8_activation(*, situ: bool) -> bool:
    """Check both halves of training before routing a window to the SM107 provider."""
    activation = "situglu" if situ else "geglu"
    fwd = kernel_class("dispatch_fwd_mxfp8_rubin")
    bwd = kernel_class("dispatch_bwd_mxfp8_rubin")
    return activation in getattr(fwd, "supported_mxfp8_activations", ()) and (
        "d" + activation in getattr(bwd, "supported_mxfp8_h_activations", ())
    )


def build_kernel(cfg: DispatchGemmConfig):
    """Kernel for ``cfg``; row tiles wait on ``signal[]`` and the kernel behind it may start at
    entry."""
    rubin = is_sm107()
    if rubin and cfg.mxfp8 and (cfg.activation or cfg.swiglu_limit):
        if not supports_rubin_mxfp8_activation(situ=bool(cfg.activation)):
            raise ValueError("cuDNN frontend lacks the requested Rubin MXFP8 GLU or dGLU h output")
    activation = "situglu" if cfg.activation else ("geglu" if cfg.swiglu_limit else "swiglu")
    deterministic = {"deterministic": True} if cfg.backward and cfg.deterministic else {}
    if cfg.mxfp8:
        # The TMA warp turns the received compact scales into the GEMM's layout per tile.
        common = {
            **blockscaled_kwargs(cfg.num_experts),
            "streaming_signal_capacity": cfg.signal_capacity,
            "compact_sfa_sf_warp": True,
            "use_pdl": True,
            "launch_pdl_dependents_at_entry": True,
            "producer_is_pdl_primary": True,
            "glu_layout": cfg.glu_layout,
        }
        if cfg.backward:
            return _backward_kernel_class(True)(
                discrete_col_sfd=True,
                act_func="d" + activation,
                **deterministic,
                **common,
            )
        if rubin:
            # The fused SwiGLU GEMM. Compact scale rows of whole TMA boxes load by TMA, others
            # through registers with the opt-in shared memory.
            # smem_capacity / max_ab_stages / compact_sfa_rows are computed internally by cuDNN FE.
            return kernel_class("dispatch_fwd_mxfp8_rubin")(
                generate_sfd=True,
                discrete_col_sfd=False,
                act_func=activation,
                enable_bias=False,
                generate_c=True,
                device_layout=cfg.device_layout,
                **{**common, "vectorized_f32": True},
            )
        return kernel_class("dispatch_fwd_mxfp8")(
            act_func=activation,
            generate_sfd=True,
            discrete_col_sfd=False,
            enable_bias=False,
            device_layout=cfg.device_layout,
            **common,
        )
    common = {
        "acc_dtype": cutlass.Float32,
        "use_2cta_instrs": True,
        "mma_tiler_mn": MMA_TILER_MN,
        "cluster_shape_mn": CLUSTER_MN,
        "vectorized_f32": False,
        "expert_cnt": cfg.num_experts,
        "use_dynamic_sched": True,
        "streaming_signal_capacity": cfg.signal_capacity,
        "use_pdl": True,
        "launch_pdl_dependents_at_entry": True,
        "producer_is_pdl_primary": True,
        "glu_layout": cfg.glu_layout,
    }
    moe_utils = fe_module("moe_utils")
    if cfg.backward:
        if cfg.swiglu_limit:
            common.update(
                geglu_alpha=cfg.geglu_alpha,
                glu_clamp_max=cfg.swiglu_limit,
                glu_clamp_min=-cfg.swiglu_limit,
            )
        return _backward_kernel_class(False)(
            weight_mode=moe_utils.MoEWeightMode.DENSE,
            act_func="d" + activation,
            **deterministic,
            **common,
        )
    return kernel_class("dispatch_fwd_bf16")(
        weight_mode=moe_utils.MoEWeightMode.DENSE,
        act_func=activation,
        generate_c=True,
        enable_bias=False,
        device_layout=cfg.device_layout,
        **common,
    )


@functools.lru_cache(maxsize=None)
def workspace_layout(cfg: DispatchGemmConfig):
    """Total bytes and byte offsets of the claim counter, ``signal[]`` and scheduler state."""
    helpers = fe_module("moe_kernel_helpers")
    offsets = helpers.streaming_signal_workspace_offsets(build_kernel(cfg))
    return offsets["total_bytes"], offsets["counter"], offsets["signal"], offsets["state"]


def _prologue(cfg: DispatchGemmConfig):
    """Kernel, (rows, k, n, experts, num_clusters) and workspace tail fakes shared by a compiler."""
    kernel = build_kernel(cfg)
    dims = (cfg.rows, cfg.k, cfg.n, cfg.num_experts, cfg.num_clusters)
    tail = tail_fakes(cfg.rows, cfg.num_experts, workspace_layout(cfg)[0])
    return kernel, dims, tail


def _dprob_slots_per_row(n):
    """Slots per row of the deterministic routing-weight gradient of a GEMM with n columns: one per
    N tile. Tiles are scheduled per cluster, so the count rounds up to the cluster's N extent."""
    cluster_n = CLUSTER_MN[1]
    return -(-n // (MMA_TILER_MN[1] * cluster_n)) * cluster_n


def _slots_view(slots, rows, n_slots):
    """[rows * n_slots] slots as the kernel's (rows, n_slots, 1) tensor."""
    return cute.make_tensor(
        slots.iterator, cute.make_layout((rows, n_slots, 1), stride=(n_slots, 1, rows * n_slots))
    )


def _dprob_view(cfg: DispatchGemmConfig, dprob, rows, n_slots):
    """The routing-weight gradient output: ``n_slots`` per row when deterministic, else one."""
    return _slots_view(dprob, rows, n_slots) if cfg.deterministic else prob_view(dprob, rows)


def _glu_parameters(cfg):
    """Clamped SwiGLU and QGeGLU share the parameterized GeGLU epilogue."""
    if not cfg.swiglu_limit:
        return {}
    return {
        "linear_offset": cfg.linear_offset,
        "geglu_alpha": cfg.geglu_alpha,
        "glu_clamp_max": cfg.swiglu_limit,
        "glu_clamp_min": -cfg.swiglu_limit,
    }


def _compile_forward(cfg: DispatchGemmConfig):
    """FC1: SwiGLU GEMM with the weight [experts, n, k], writing ``c`` and ``d``."""
    kernel, (rows, k, n, experts, num_clusters), tail = _prologue(cfg)
    d_cols = n // 2
    params = _glu_parameters(cfg)

    @cute.jit
    def launch(a, b, c, d, expert_row_ends, alpha, prob, workspace, stream):
        weight = weight_view(b, n, k, experts, n_major=False)
        kernel(
            rows_view(a, rows, k), weight, cutlass.Int32(0), cutlass.Int32(0), cutlass.Int64(0),
            OperandMajorMode.K, workspace.iterator, rows_view(c, rows, n),
            rows_view(d, rows, d_cols), expert_row_ends, alpha, prob_view(prob, rows), None,
            num_clusters, stream, **params,
        )  # fmt: skip

    return compile_launch(
        launch,
        fake_tensor(cutlass.BFloat16, (rows, k), (1, 0), 16),
        fake_tensor(cutlass.BFloat16, (experts, n, k), (2, 1, 0), 16),
        fake_tensor(cutlass.BFloat16, (rows, n), (1, 0), 16),
        fake_tensor(cutlass.BFloat16, (rows, d_cols), (1, 0), 16),
        *tail,
    )


def _compile_backward(cfg: DispatchGemmConfig):
    """FC2 data gradient with the forward weight [experts, k, n] read N-major, and SwiGLU backward
    in the epilogue (unit alpha and beta)."""
    kernel, (rows, k, n, experts, num_clusters), tail = _prologue(cfg)
    n_slots = _dprob_slots_per_row(n) if cfg.deterministic else 1

    @cute.jit
    def launch(a, b, c, d, dprob, h, expert_row_ends, alpha, prob, workspace, stream):
        weight = weight_view(b, n, k, experts, n_major=True)
        dprob_out = _dprob_view(cfg, dprob, rows, n_slots)
        kernel(
            rows_view(a, rows, k), weight, cutlass.Int32(0), cutlass.Int32(0), cutlass.Int64(0),
            OperandMajorMode.K, workspace.iterator, rows_view(c, rows, 2 * n),
            rows_view(d, rows, 2 * n), expert_row_ends, alpha, alpha, prob_view(prob, rows),
            dprob_out, cutlass.Float32(cfg.linear_offset), None, num_clusters, stream,
            activation=rows_view(h, rows, n) if cfg.h else None,
        )  # fmt: skip

    return compile_launch(
        launch,
        fake_tensor(cutlass.BFloat16, (rows, k), (1, 0), 16),
        fake_tensor(cutlass.BFloat16, (experts, k, n), (2, 1, 0), 16),
        fake_tensor(cutlass.BFloat16, (rows, 2 * n), (1, 0), 16),
        fake_tensor(cutlass.BFloat16, (rows, 2 * n), (1, 0), 16),
        fake_tensor(cutlass.Float32, (rows * n_slots,), (0,), 16),
        fake_tensor(cutlass.BFloat16, (rows, n), (1, 0), 16) if cfg.h else None,
        *tail,
    )


def _compile_forward_mxfp8(cfg: DispatchGemmConfig):
    """MXFP8 FC1: SwiGLU GEMM writing the BF16 ``c`` and the E4M3 ``d`` with its scales."""
    kernel, (rows, k, n, experts, num_clusters), tail = _prologue(cfg)
    d_cols = n // 2
    params = _glu_parameters(cfg)

    @cute.jit
    def launch(a, b, sfb, sfa, c, d, sfd, expert_row_ends, alpha, norm_const, workspace, stream):
        weight = weight_view(b, n, k, experts, n_major=False)
        kernel(
            rows_view(a, rows, k), weight, sfb, cutlass.Int32(0), cutlass.Int32(0),
            cutlass.Int64(0), OperandMajorMode.K, workspace.iterator, rows_view(c, rows, n),
            rows_view(d, rows, d_cols), None, sfa, sfd, None, None, norm_const, expert_row_ends,
            alpha, None, None, num_clusters, stream, **params,
        )  # fmt: skip

    row_ends, alpha, _, workspace = tail
    return compile_launch(
        launch,
        fp8_fake((rows, k), (1, 0)),
        fp8_fake((experts, n, k), (2, 1, 0)),
        scale_fake(experts * n, k),
        scale_fake(rows, k),
        fake_tensor(cutlass.BFloat16, (rows, n), (1, 0), 16),
        fp8_fake((rows, d_cols), (1, 0)),
        scale_fake(rows, d_cols),
        row_ends,
        alpha,
        fake_tensor(cutlass.Float32, (1,), (0,), 4),
        workspace,
    )


def _optional_rows_view(t, rows, cols):
    """``rows_view`` of an optional operand."""
    return None if t is None else rows_view(t, rows, cols)


def _compile_backward_mxfp8(cfg: DispatchGemmConfig):
    """MXFP8 FC2 data gradient with the columnwise forward weight [experts, k, n] read N-major,
    SwiGLU backward in the epilogue, and the forward activation recomputed columnwise when
    requested."""
    kernel, (rows, k, n, experts, num_clusters), tail = _prologue(cfg)
    n_slots = _dprob_slots_per_row(n) if cfg.deterministic else 1
    rubin = is_sm107()
    params = _glu_parameters(cfg)
    # SM107 takes linear_offset positionally before dbias, not again in **params.
    offset = params.pop("linear_offset", 0.0) if rubin else None

    @cute.jit
    def launch(
        a, b, sfb, sfa, c, d, d_col, sfd_row, sfd_col, h, sfh_col, dprob, expert_row_ends, alpha,
        prob, norm_const, workspace, stream,
    ):  # fmt: skip
        linear_offset = (cutlass.Float32(offset),) if rubin else ()
        weight = weight_view(b, n, k, experts, n_major=True)
        dprob_out = _dprob_view(cfg, dprob, rows, n_slots)
        kernel(
            rows_view(a, rows, k), weight, sfb, cutlass.Int32(0), cutlass.Int32(0),
            cutlass.Int64(0), OperandMajorMode.K, workspace.iterator, rows_view(c, rows, 2 * n),
            rows_view(d, rows, 2 * n), _optional_rows_view(d_col, rows, 2 * n), sfa, sfd_row,
            sfd_col, None, norm_const, expert_row_ends, alpha, alpha, prob_view(prob, rows),
            dprob_out, *linear_offset, None, num_clusters, stream,
            h_tensor=_optional_rows_view(h, rows, n), sfh_col_tensor=sfh_col, **params,
        )  # fmt: skip

    row_ends, alpha, prob, workspace = tail
    return compile_launch(
        launch,
        fp8_fake((rows, k), (1, 0)),
        fp8_fake((experts, k, n), (2, 1, 0)),
        scale_fake(experts * n, k),
        scale_fake(rows, k),
        fake_tensor(cutlass.BFloat16, (rows, 2 * n), (1, 0), 16),
        fp8_fake((rows, 2 * n), (1, 0)),
        fp8_fake((rows, 2 * n), (1, 0)) if cfg.d_col else None,
        scale_fake(rows, 2 * n),
        scale_fake(rows, 2 * n) if cfg.d_col else None,
        fp8_fake((rows, n), (1, 0)) if cfg.h else None,
        scale_fake(rows, n) if cfg.h else None,
        fake_tensor(cutlass.Float32, (rows * n_slots,), (0,), 16),
        row_ends,
        alpha,
        prob,
        fake_tensor(cutlass.Float32, (1,), (0,), 4),
        workspace,
    )


_COMPILERS = {
    (False, False): _compile_forward,
    (True, False): _compile_backward,
    (False, True): _compile_forward_mxfp8,
    (True, True): _compile_backward_mxfp8,
}


def get_ep_dispatch_gemm_workspace_layout(*args):
    """[total bytes, counter, signal, state] byte offsets of the workspace of this configuration.
    ``args`` are the fields of DispatchGemmConfig, in the order of its C++ EpDispatchGemmConfig."""
    return list(workspace_layout(DispatchGemmConfig(*args)))


def get_ep_dispatch_gemm_function(fn_name, *args) -> bool:
    """Compile and register the GEMM of this configuration as ``fn_name``; return whether it is."""
    cfg = DispatchGemmConfig(*args)
    compile_fn = _COMPILERS[cfg.backward, cfg.mxfp8]
    return register_function(fn_name, lambda: compile_fn(cfg), "EP dispatch grouped GEMM")
