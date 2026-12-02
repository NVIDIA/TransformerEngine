# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Loading of the EP grouped GEMMs from the cuDNN frontend package, with TVM-FFI registration.

The kernels ship in the installed nvidia-cudnn-frontend package (``cudnn.gemm.cutedsl.grouped``),
compiled once per configuration and registered under a name chosen by C++.
"""

import functools
import importlib
import inspect
import logging
from dataclasses import dataclass
from typing import Optional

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
# TODO(phuonguyen): gate on a cuDNN FE minimum version once the kernels ship versioned.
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
    # MXFP8 kernel module names, loaded on demand by the MXFP8 paths.
    mxfp8_modules: tuple


_SM100 = GemmArch(
    dispatch_fwd="glu.moe_grouped_gemm_glu_bias.MoEGroupedGemmGluBiasBf16Kernel",
    dispatch_bwd="dglu.moe_grouped_gemm_dglu_dbias.MoEGroupedGemmDgluDbiasBf16Kernel",
    combine="unfused.moe_grouped_gemm.MoEGroupedGemmBf16Kernel",
    mxfp8_modules=(
        "moe_blockscaled_grouped_gemm_quant_sm100",
        "moe_blockscaled_grouped_gemm_glu_bias",
        "moe_blockscaled_grouped_gemm_dglu_dbias",
        "moe_blockscaled_grouped_gemm_wgrad",
        "moe_blockscaled_grouped_gemm_wgrad_dense",
        "moe_blockscaled_grouped_gemm_wgrad_reuse",
    ),
)
# SM 10.7 (Rubin) has no BF16 kernels in cuDNN FE yet, so the BF16 roles reuse the SM 10.0 ones.
# TODO(phuonguyen): point these at real Rubin BF16 kernels when cuDNN FE adds them; validate on
# Rubin hardware.
_SM107 = GemmArch(
    dispatch_fwd=_SM100.dispatch_fwd,
    dispatch_bwd=_SM100.dispatch_bwd,
    combine=_SM100.combine,
    mxfp8_modules=(
        "moe_blockscaled_grouped_gemm_quant_rubin",
        "moe_blockscaled_grouped_gemm_glu_rubin",
        "moe_blockscaled_grouped_gemm_dglu_rubin",
        "moe_blockscaled_grouped_gemm_wgrad_rubin",
        "moe_blockscaled_grouped_gemm_wgrad_dense_rubin",
        "moe_blockscaled_grouped_gemm_wgrad_reuse_rubin",
    ),
)
# Kernels by compute capability; other architectures run the unfused ops.
GEMM_ARCHS = {(10, 0): _SM100, (10, 3): _SM100, (10, 7): _SM107}


def gemm_arch():
    """The kernels of the current device (the SM 10.0 ones on an unsupported device)."""
    return GEMM_ARCHS.get(device_compute_capability(), _SM100)


def is_sm107():
    """Whether the current device runs the SM 10.7 kernels."""
    return device_compute_capability() == (10, 7)


def import_gemm_modules(*names):
    """Import the named modules of the kernel package (and ``moe_utils`` last)."""
    out = []
    for name in (*names, "moe_utils"):
        out.append(importlib.import_module(f"{_PKG}.{_MODULE_PATHS.get(name, name)}"))
    return tuple(out)


def import_bf16_kernel(role):
    """The current device's BF16 kernel class of ``role`` (a ``GemmArch`` field) and
    ``moe_utils``."""
    module_name, class_name = getattr(gemm_arch(), role).rsplit(".", 1)
    module = importlib.import_module(f"{_PKG}.{module_name}")
    return getattr(module, class_name), importlib.import_module(f"{_PKG}.moe_utils")


# What TE reads from the kernel package, module by module (dotted names are nested attributes).
_SHARED_INTERFACE = {
    "moe_utils": ("MoEWeightMode.DENSE", "WGradInputOrder.Tensor2D"),
    "moe_kernel_helpers": ("streaming_signal_workspace_offsets",),
    "moe_streaming_output_chunk_tile_scheduler": (
        "StreamingOutputNotifyConfig",
        "StreamingOutputNotifyMode.N_CHUNK",
        "streaming_output_notify_capacity",
        "streaming_output_notify_offsets",
    ),
}


def _missing(obj, dotted_names):
    """The names of ``dotted_names`` that ``obj`` lacks."""
    missing = []
    for dotted in dotted_names:
        target = obj
        for part in dotted.split("."):
            target = getattr(target, part, None)
        if target is None:
            missing.append(dotted)
    return missing


@functools.lru_cache(maxsize=None)
def _gemm_interface_reason(capability, mxfp8, int64_offsets):
    del capability  # The cache key: the architecture the checks ran on.
    problems = []
    try:
        if int64_offsets and not int64_offsets_supported():
            problems.append(
                f"{_PKG} lacks INT64_OFFSETS: install a cuDNN frontend whose grouped GEMMs take"
                " int64 expert offsets"
            )
        for name, attributes in _SHARED_INTERFACE.items():
            missing = _missing(import_gemm_modules(name)[0], attributes)
            if missing:
                problems.append(f"{name} lacks {', '.join(missing)}")
        arch = gemm_arch()
        for role in ("dispatch_fwd", "dispatch_bwd", "combine"):
            module_name, class_name = getattr(arch, role).rsplit(".", 1)
            module = importlib.import_module(f"{_PKG}.{module_name}")
            if getattr(module, class_name, None) is None:
                problems.append(f"{module_name} lacks {class_name}")
        if mxfp8:
            for module_name in arch.mxfp8_modules:
                import_gemm_modules(module_name)
    except ImportError as e:
        problems.append(f"cannot import {e.name or e}")
    if problems:
        return (
            "the cuDNN frontend grouped GEMM kernels do not match Transformer Engine: "
            + "; ".join(problems)
        )
    return None


def gemm_interface_reason(mxfp8=False, int64_offsets=False) -> Optional[str]:
    """Why the installed cuDNN frontend lacks what the EP grouped GEMMs read, or None; ``mxfp8``
    also checks the MXFP8 kernels, ``int64_offsets`` int64 expert offsets. Checked once per
    architecture and setting."""
    return _gemm_interface_reason(device_compute_capability(), mxfp8, int64_offsets)


def int64_offsets_supported() -> bool:
    """Whether the cuDNN frontend grouped GEMMs take int64 expert offsets (int32 always works)."""
    try:
        return getattr(importlib.import_module(_PKG), "INT64_OFFSETS", False)
    except ImportError:
        return False


@functools.lru_cache(maxsize=None)
def dglu_skips_column_outputs() -> bool:
    """Whether the MXFP8 dGLU leaves out its columnwise D when given none (older cuDNN
    frontends always write it)."""
    try:
        return getattr(importlib.import_module(_PKG), "DGLU_OPTIONAL_SFD_COL", False)
    except ImportError:
        return False


@functools.lru_cache(maxsize=None)
def bf16_wgrad_waits_on_signal() -> bool:
    """Whether the SM 10.x BF16 weight gradient can wait per tile on a readiness signal (older
    cuDNN frontends lack it)."""
    try:
        return getattr(importlib.import_module(_PKG), "BF16_WGRAD_STREAMING_SIGNAL", False)
    except ImportError:
        return False


@functools.lru_cache(maxsize=None)
def wide_bf16_wgrad_kernel():
    """The SM 10.x 256 x 512 BF16 weight-gradient kernel class when it claims from a caller's tile
    counter and checks its shapes, else None (older cuDNN frontends)."""
    try:
        kernel_class = import_gemm_modules("moe_grouped_gemm_wgrad_wide")[0]
        kernel_class = kernel_class.MoEGroupedGemmWgradWideBF16Kernel
    except (ImportError, AttributeError):
        return None
    try:
        params = inspect.signature(kernel_class.__call__).parameters
    except (TypeError, ValueError):
        return None
    if "scheduler_counter" not in params or not hasattr(kernel_class, "can_implement"):
        return None
    return kernel_class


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


def tail_tile_kwargs(token_alignment, fused=False):
    """Constructor arguments for experts padded to ``token_alignment`` rows."""
    del token_alignment, fused
    # TODO(phuonguyen): cuDNN FE has no sub-tile (tail) kernels, so experts pad to a full row tile
    # and no tail arguments are passed. Restore the tail arguments once tail-tiles land.
    return {}


def mxfp8_tail_tile_kwargs(token_alignment):
    """``tail_tile_kwargs`` of the MXFP8 kernels."""
    del token_alignment
    # TODO(phuonguyen): see tail_tile_kwargs; cuDNN FE has no MXFP8 tail kernels yet.
    return {}


def offsets_dtype(int64_offsets):
    """CuTe dtype of the expert row ends: Int64 needs a cuDNN frontend with INT64_OFFSETS."""
    import cutlass  # pylint: disable=import-outside-toplevel

    if int64_offsets and not int64_offsets_supported():
        raise RuntimeError(f"{_PKG} lacks INT64_OFFSETS: it takes int32 expert offsets only")
    return cutlass.Int64 if int64_offsets else cutlass.Int32


def tail_fakes(rows, experts, ws_bytes, int64_offsets=False):
    """Fake row ends, alpha, prob and workspace operands shared by every launch."""
    import cutlass  # pylint: disable=import-outside-toplevel

    return (
        fake_tensor(offsets_dtype(int64_offsets), (experts,), (0,), 16),
        fake_tensor(cutlass.Float32, (experts,), (0,), 16),
        fake_tensor(cutlass.Float32, (rows,), (0,), 16),
        fake_tensor(cutlass.Uint8, (ws_bytes,), (0,), 128),
    )


def register_function(fn_name, compile_fn, what) -> bool:
    """Compile and register ``fn_name`` unless registered; return whether it is."""
    try:
        if tvm_ffi.get_global_func(fn_name, allow_missing=True) is not None:
            return True
        if (reason := unsupported_device_reason(what)) is not None:
            logger.warning("%s", reason)
            return False
        tvm_ffi.register_global_func(fn_name, tvm_ffi_function(compile_fn()), override=True)
        return True
    except Exception as e:  # pylint: disable=broad-exception-caught
        logger.error("The %s is not available: %s", what, e)
        return False
