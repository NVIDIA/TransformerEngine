# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Loading of the EP grouped GEMMs from the cuDNN frontend package, with TVM-FFI registration.

The kernels ship in the installed nvidia-cudnn-frontend package (``cudnn.gemm.cutedsl.grouped``),
compiled once per configuration and registered under a name chosen by C++.
"""

import importlib
import logging
from dataclasses import dataclass

import tvm_ffi

from ..utils import device_compute_capability, tvm_ffi_function

logger = logging.getLogger(__name__)

MMA_TILER_MN = (256, 256)
CLUSTER_MN = (2, 1)
# Rows per M tile. A smaller expert alignment ends an expert in a tail tile.
ROWS_PER_TILE = MMA_TILER_MN[0] // 2 * CLUSTER_MN[0]
# Values per MXFP8 E8M0 scale.
SF_VEC_SIZE = 32

# cuDNN frontend package holding the EP grouped GEMM kernels.
# TODO(phuonguyen): gate on a cuDNN FE minimum version once the kernels are upstreamed.
_PKG = "cudnn.gemm.cutedsl.grouped"

# Dotted path within _PKG for each module name the kernels load.
_MODULE_PATHS = {
    "moe_utils": "moe_utils",
    "moe_kernel_helpers": "moe_kernel_helpers",
    "moe_streaming_output_chunk_tile_scheduler": "moe_streaming_output_chunk_tile_scheduler",
    # MXFP8 kernels (the BF16 path does not load these).
    "moe_blockscaled_grouped_gemm_quant_sm100": "quant.grouped_gemm_quant",
    "moe_blockscaled_grouped_gemm_quant_rubin": "quant.moe_blockscaled_grouped_gemm_quant_rubin",
    "moe_blockscaled_grouped_gemm_glu_rubin": "glu.moe_blockscaled_grouped_gemm_glu_rubin",
    "moe_blockscaled_grouped_gemm_glu_bias": "glu.moe_blockscaled_grouped_gemm_glu_bias",
    "moe_blockscaled_grouped_gemm_dglu_dbias": "dglu.moe_blockscaled_grouped_gemm_dglu_dbias",
    "moe_blockscaled_grouped_gemm_dglu_rubin": "dglu.moe_blockscaled_grouped_gemm_dglu_rubin",
    "moe_blockscaled_grouped_gemm_wgrad": "wgrad.moe_blockscaled_grouped_gemm_wgrad",
    "moe_blockscaled_grouped_gemm_wgrad_rubin": "wgrad.moe_blockscaled_grouped_gemm_wgrad_rubin",
    "moe_blockscaled_grouped_gemm_wgrad_dense": "wgrad.moe_blockscaled_grouped_gemm_wgrad_dense",
    "moe_blockscaled_grouped_gemm_wgrad_reuse": "wgrad.moe_blockscaled_grouped_gemm_wgrad_reuse",
    "moe_blockscaled_grouped_gemm_wgrad_dense_rubin": (
        "wgrad.moe_blockscaled_grouped_gemm_wgrad_dense_rubin"
    ),
    "moe_blockscaled_grouped_gemm_wgrad_reuse_rubin": (
        "wgrad.moe_blockscaled_grouped_gemm_wgrad_reuse_rubin"
    ),
    "moe_grouped_gemm_wgrad": "wgrad.moe_grouped_gemm_wgrad",
    "moe_grouped_gemm_wgrad_wide": "wgrad.moe_grouped_gemm_wgrad_wide",
}


@dataclass(frozen=True)
class GemmArch:
    """BF16 grouped GEMM kernels of one architecture as ``module.Class`` paths under ``_PKG``."""

    dispatch_fwd: str  # FC1 + SwiGLU
    dispatch_bwd: str  # FC2 data gradient + SwiGLU backward
    combine: str  # FC2, FC1 data gradient


_SM100 = GemmArch(
    dispatch_fwd="glu.moe_grouped_gemm_glu_bias.MoEGroupedGemmGluBiasBf16Kernel",
    dispatch_bwd="dglu.moe_grouped_gemm_dglu_dbias.MoEGroupedGemmDgluDbiasBf16Kernel",
    combine="unfused.moe_grouped_gemm.MoEGroupedGemmBf16Kernel",
)
# Kernels by compute capability; other architectures run the unfused ops. SM 10.7 runs the SM 10.0
# BF16 kernels, which cuDNN FE sizes to the device's shared memory.
GEMM_ARCHS = {(10, 0): _SM100, (10, 3): _SM100, (10, 7): _SM100}


def gemm_arch():
    """The kernels of the current device (the SM 10.0 ones on an unsupported device)."""
    return GEMM_ARCHS.get(device_compute_capability(), _SM100)


def is_sm107():
    """Whether the current device runs the SM 10.7 kernels."""
    return device_compute_capability() == (10, 7)


def import_gemm_modules(*names):
    """Import the named modules of the kernel package (and ``moe_utils`` last)."""
    return tuple(
        importlib.import_module(f"{_PKG}.{_MODULE_PATHS.get(name, name)}")
        for name in (*names, "moe_utils")
    )


def import_bf16_kernel(role):
    """The current device's BF16 kernel class of ``role`` (a ``GemmArch`` field) and
    ``moe_utils``."""
    module_name, class_name = getattr(gemm_arch(), role).rsplit(".", 1)
    module = importlib.import_module(f"{_PKG}.{module_name}")
    return getattr(module, class_name), importlib.import_module(f"{_PKG}.moe_utils")


def wide_bf16_wgrad_kernel():
    """The SM 10.x 256 x 512 BF16 weight-gradient kernel class."""
    return import_gemm_modules("moe_grouped_gemm_wgrad_wide")[0].MoEGroupedGemmWgradWideBF16Kernel


def unsupported_device_reason(what):
    """Why ``what`` cannot run on the current device, or None."""
    if device_compute_capability() in GEMM_ARCHS:
        return None
    supported = ", ".join(f"{major}.{minor}" for major, minor in GEMM_ARCHS)
    major, minor = device_compute_capability()
    return f"The {what} needs SM {supported}, got SM {major}.{minor}."


def fake_tensor(dtype, shape, order, align):
    """A compact fake gmem tensor to compile against."""
    from cutlass import cute  # pylint: disable=import-outside-toplevel

    return cute.runtime.make_fake_compact_tensor(
        dtype, shape, stride_order=order, memspace=cute.AddressSpace.gmem, assumed_align=align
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


def dprob_n_slots(n):
    """Slots per row of the deterministic routing-weight gradient of a GEMM with n columns: one per
    N tile. Tiles are scheduled per cluster, so the count rounds up to the cluster's N extent."""
    cluster_n = CLUSTER_MN[1]
    return -(-n // (MMA_TILER_MN[1] * cluster_n)) * cluster_n


def slots_view(slots, rows, n_slots):
    """[rows * n_slots] slots as the kernel's (rows, n_slots, 1) tensor."""
    from cutlass import cute  # pylint: disable=import-outside-toplevel

    return cute.make_tensor(
        slots.iterator, cute.make_layout((rows, n_slots, 1), stride=(n_slots, 1, rows * n_slots))
    )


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

    moe_utils = import_gemm_modules()[0]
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


def tail_fakes(rows, experts, ws_bytes):
    """Fake int64 row ends, alpha, prob and workspace operands shared by every launch."""
    import cutlass  # pylint: disable=import-outside-toplevel

    return (
        fake_tensor(cutlass.Int64, (experts,), (0,), 16),
        fake_tensor(cutlass.Float32, (experts,), (0,), 16),
        fake_tensor(cutlass.Float32, (rows,), (0,), 16),
        fake_tensor(cutlass.Uint8, (ws_bytes,), (0,), 128),
    )


def register_function(fn_name, compile_fn, what) -> bool:
    """Compile and register ``fn_name`` unless registered; return whether it is. False means the
    device is unsupported. A failed compile or import raises, so that it is reported with its cause
    and retried by the next call."""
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
