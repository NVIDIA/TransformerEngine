# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Loading of the EP grouped GEMMs from the cuDNN frontend package, with TVM-FFI registration.

The kernels ship in the installed nvidia-cudnn-frontend package (``cudnn.gemm.cutedsl.grouped``),
compiled once per configuration and registered under a name chosen by C++.
"""

import importlib
import logging
from dataclasses import dataclass, field

import tvm_ffi

from ... import _cudnn_frontend_at_least
from ..utils import INT64, MXFP8_1D_SCALING, device_compute_capability, tvm_ffi_function

logger = logging.getLogger(__name__)

# First nvidia-cudnn-frontend with the signal-aware kernels and the PDL controls they rely on.
MIN_CUDNN_FRONTEND = "1.35.1"


def require_cudnn_frontend():
    """Raise ImportError unless nvidia-cudnn-frontend is at least ``MIN_CUDNN_FRONTEND``."""
    if not _cudnn_frontend_at_least(MIN_CUDNN_FRONTEND):
        raise ImportError(
            f"The EP grouped GEMMs need nvidia-cudnn-frontend {MIN_CUDNN_FRONTEND} or newer, for"
            " the signal-aware kernels with PDL."
        )


require_cudnn_frontend()


@dataclass(frozen=True, kw_only=True)
class EpGemmConfig:
    """Fields shared by the EP grouped GEMM configurations, which define ``scaling_mode``."""

    # Kernels, workspace layouts and compiled functions are specific to the device architecture.
    capability: tuple = field(default_factory=device_compute_capability)

    @property
    def mxfp8(self) -> bool:
        """Whether the operands are MXFP8 rather than BF16."""
        return self.scaling_mode == MXFP8_1D_SCALING


MMA_TILER_MN = (256, 256)
CLUSTER_MN = (2, 1)
# Rows per M tile. A smaller expert alignment ends an expert in a tail tile.
ROWS_PER_TILE = MMA_TILER_MN[0] // 2 * CLUSTER_MN[0]
# Values per MXFP8 E8M0 scale.
SF_VEC_SIZE = 32

# cuDNN frontend package holding the EP grouped GEMM kernels.
_PKG = "cudnn.gemm.cutedsl.grouped"

# Grouped-GEMM kernel classes as "module.Class" paths under _PKG. The _rubin variants run on
# SM 10.7; the BF16 kernels run on every supported architecture (cuDNN FE resizes their shared
# memory for SM 10.7).
_KERNELS = {
    "dispatch_fwd_bf16": "glu.moe_grouped_gemm_glu_bias.MoEGroupedGemmGluBiasBf16Kernel",
    "dispatch_bwd_bf16": "dglu.moe_grouped_gemm_dglu_dbias.MoEGroupedGemmDgluDbiasBf16Kernel",
    "combine_bf16": "unfused.moe_grouped_gemm.MoEGroupedGemmBf16Kernel",
    "wgrad_bf16": "wgrad.moe_grouped_gemm_wgrad.MoEGroupedGemmWgradBF16Kernel",
    "wgrad_wide_bf16": "wgrad.moe_grouped_gemm_wgrad_wide.MoEGroupedGemmWgradWideBF16Kernel",
    "dispatch_fwd_mxfp8": (
        "glu.moe_blockscaled_grouped_gemm_glu_bias.BlockScaledMoEGroupedGemmGluBiasKernel"
    ),
    "dispatch_fwd_mxfp8_rubin": (
        "glu.moe_blockscaled_grouped_gemm_glu_rubin.BlockScaledMoEGroupedGemmGluKernel"
    ),
    "dispatch_bwd_mxfp8": (
        "dglu.moe_blockscaled_grouped_gemm_dglu_dbias.BlockScaledMoEGroupedGemmDgluDbiasKernel"
    ),
    "dispatch_bwd_mxfp8_rubin": (
        "dglu.moe_blockscaled_grouped_gemm_dglu_rubin.BlockScaledMoEGroupedGemmDgluKernel"
    ),
    "combine_mxfp8": "quant.grouped_gemm_quant.BlockScaledMoEGroupedGemmQuantKernel",
    "combine_mxfp8_rubin": (
        "quant.moe_blockscaled_grouped_gemm_quant_rubin.BlockScaledMoEGroupedGemmQuantKernel"
    ),
    "wgrad_mxfp8": "wgrad.moe_blockscaled_grouped_gemm_wgrad.BlockScaledMoEGroupedGemmWgradKernel",
    "wgrad_mxfp8_dense": (
        "wgrad.moe_blockscaled_grouped_gemm_wgrad_dense.BlockScaledMoEGroupedGemmWgradDenseKernel"
    ),
    "wgrad_mxfp8_reuse": (
        "wgrad.moe_blockscaled_grouped_gemm_wgrad_reuse.BlockScaledMoEGroupedGemmWgradReuseKernel"
    ),
    "wgrad_mxfp8_rubin": (
        "wgrad.moe_blockscaled_grouped_gemm_wgrad_rubin.BlockScaledMoEGroupedGemmWgradRubinKernel"
    ),
    "wgrad_mxfp8_dense_rubin": (
        "wgrad.moe_blockscaled_grouped_gemm_wgrad_dense_rubin"
        ".BlockScaledMoEGroupedGemmWgradDenseRubinKernel"
    ),
    "wgrad_mxfp8_reuse_rubin": (
        "wgrad.moe_blockscaled_grouped_gemm_wgrad_reuse_rubin"
        ".BlockScaledMoEGroupedGemmWgradReuseRubinKernel"
    ),
}

# Compute capabilities with the EP grouped GEMM kernels; other devices run the unfused ops.
SUPPORTED = ((10, 0), (10, 3), (10, 7))


def kernel_class(name):
    """The grouped-GEMM kernel class registered under ``name`` in ``_KERNELS``."""
    module, cls = _KERNELS[name].rsplit(".", 1)
    return getattr(importlib.import_module(f"{_PKG}.{module}"), cls)


def fe_module(name):
    """A module of the kernel package, for its helper enums and schedulers (e.g. ``moe_utils``)."""
    return importlib.import_module(f"{_PKG}.{name}")


def is_sm107():
    """Whether the current device runs the SM 10.7 kernels."""
    return device_compute_capability() == (10, 7)


def unsupported_device_reason(what):
    """Why ``what`` cannot run on the current device, or None."""
    if device_compute_capability() in SUPPORTED:
        return None
    supported = ", ".join(f"{major}.{minor}" for major, minor in SUPPORTED)
    major, minor = device_compute_capability()
    return f"The {what} needs SM {supported}, got SM {major}.{minor}."


def fake_tensor(dtype, shape, order, align):
    """A compact fake gmem tensor to compile against."""
    import cutlass  # pylint: disable=import-outside-toplevel
    from cutlass import cute  # pylint: disable=import-outside-toplevel

    return cute.runtime.make_fake_compact_tensor(
        dtype, shape, stride_order=order, memspace=cutlass.AddressSpace.gmem, assumed_align=align
    )


def rows_view(t, rows, cols):
    """Row-major [rows, cols] operand as the kernel's (rows, cols, 1) tensor."""
    from cutlass import cute  # pylint: disable=import-outside-toplevel

    return cute.make_tensor(
        t.iterator, cute.make_layout((rows, cols, 1), stride=(cols, 1, rows * cols))
    )


def weight_view(b, n, k, experts, n_major):
    """Weight [experts, n, k], or N-major [experts, k, n], as the kernel's (n, k, experts) tensor."""
    from cutlass import cute  # pylint: disable=import-outside-toplevel

    stride = (1, n, k * n) if n_major else (k, 1, n * k)
    return cute.make_tensor(b.iterator, cute.make_layout((n, k, experts), stride=stride))


def compile_launch(launch, *fakes):
    """Compile ``launch`` with TVM-FFI against fake operands and a fake stream."""
    from cutlass import cute  # pylint: disable=import-outside-toplevel

    return cute.compile(launch, *fakes, cute.runtime.make_fake_stream(), options="--enable-tvm-ffi")


def prob_view(prob, rows):
    """[rows] probabilities as the kernel's (rows, 1, 1) tensor."""
    from cutlass import cute  # pylint: disable=import-outside-toplevel

    return cute.make_tensor(prob.iterator, cute.make_layout((rows, 1, 1), stride=(1, 1, 1)))


def fp8_fake(shape, order):
    """A fake E4M3 operand."""
    import cutlass  # pylint: disable=import-outside-toplevel

    return fake_tensor(cutlass.Float8E4M3FN, shape, order, 16)


def scale_fake(rows, cols):
    """Fake E8M0 scales of a [rows, cols] MXFP8 operand, compact or GEMM-swizzled."""
    import cutlass  # pylint: disable=import-outside-toplevel

    return fake_tensor(cutlass.Float8E8M0FNU, (rows * cols // SF_VEC_SIZE,), (0,), 16)


def blockscaled_kwargs(num_experts):
    """Constructor arguments shared by the MXFP8 kernels."""
    import cutlass  # pylint: disable=import-outside-toplevel

    moe_utils = fe_module("moe_utils")
    return {
        "sf_vec_size": SF_VEC_SIZE,
        "acc_dtype": cutlass.Float32,
        "use_2cta_instrs": True,
        "mma_tiler_mn": MMA_TILER_MN,
        "cluster_shape_mn": CLUSTER_MN,
        "vectorized_f32": False,
        "expert_cnt": num_experts,
        "weight_mode": moe_utils.MoEWeightMode.DENSE,
        "use_dynamic_sched": True,
    }


def row_ends_fake(experts, row_ends_dtype):
    """Fake per-expert row ends of row_ends_dtype (NVTEDType): int64 16-byte aligned, or int32 at
    the element alignment, so that any int32 buffer of the expert token offsets works (its row ends
    start at its second entry)."""
    import cutlass  # pylint: disable=import-outside-toplevel

    if row_ends_dtype == INT64:
        return fake_tensor(cutlass.Int64, (experts,), (0,), 16)
    return fake_tensor(cutlass.Int32, (experts,), (0,), 4)


def tail_fakes(rows, experts, ws_bytes, row_ends_dtype=INT64):
    """Fake row ends (int64 or int32), alpha, prob and workspace operands shared by every
    launch."""
    import cutlass  # pylint: disable=import-outside-toplevel

    return (
        row_ends_fake(experts, row_ends_dtype),
        fake_tensor(cutlass.Float32, (experts,), (0,), 16),
        fake_tensor(cutlass.Float32, (rows,), (0,), 16),
        fake_tensor(cutlass.Uint8, (ws_bytes,), (0,), 128),
    )


def register_function(fn_name, compile_fn, what) -> bool:
    """Register the kernel on demand. Return False on an unsupported device; a failed compile
    raises, and the next call retries it."""
    if tvm_ffi.get_global_func(fn_name, allow_missing=True) is not None:
        return True
    if (reason := unsupported_device_reason(what)) is not None:
        logger.warning("%s", reason)
        return False
    try:
        tvm_ffi.register_global_func(fn_name, tvm_ffi_function(compile_fn()), override=True)
    except Exception as e:  # pylint: disable=broad-exception-caught
        raise RuntimeError(f"The {what} is not available: {e}") from e
    return True
