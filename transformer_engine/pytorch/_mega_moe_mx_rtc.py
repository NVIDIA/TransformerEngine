# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# See LICENSE for license information.

"""In-process NVRTC and cooperative launches for V900 two-stage MegaMoE."""

import ctypes as ct
from functools import lru_cache
import os
from pathlib import Path

import torch
from cuda.bindings import driver as cu, nvrtc


# Four FP8 data and E8M0 scale stages, their barriers and the BF16 epilogue.
_SMEM = 4 * 384 * 132 + 4 * 16 + 8 * 8 * 68 * 4
_U64 = ct.c_uint64


class _Args(ct.Structure):
    """Match Args in v900_moe.hpp. Unused arguments are initialized to zero."""

    _fields_ = [("peers", _U64 * 8)] + [
        (name, _U64)
        for name in "route input data sa sb out rows cap ready prefix batch k rank tiles offsets".split()
    ]


def _checked(result):
    code, *values = result
    if int(code):
        raise RuntimeError(f"V900 MegaMoE RTC failed with {code!r}")
    return values[0] if values else None


def _include_paths():
    root = Path(__file__).resolve().parents[2]
    paths = [
        root / "transformer_engine/common/gemm/actlize_overlay/include",
        root / "include/cutlass3",
    ]
    if os.getenv("NVTE_CUTLASS3_INCLUDE_DIR"):
        paths.insert(0, Path(os.environ["NVTE_CUTLASS3_INCLUDE_DIR"]))
    overlay = next((p for p in paths if (p / "nvte/v900_moe.hpp").is_file()), None)
    if overlay is None:
        raise RuntimeError("Set NVTE_CUTLASS3_INCLUDE_DIR to the updated TE RTC include tree")
    paths = [root / "include/cutlass3_v900", root / "3rdparty/cutlass3/include"]
    if os.getenv("NVTE_V900_CUTLASS_DIR"):
        paths.insert(0, Path(os.environ["NVTE_V900_CUTLASS_DIR"]) / "include")
    vendor = next((p for p in paths if (p / "ppu/cute/arch/mma_acompute10700.hpp").is_file()), None)
    if vendor is None:
        raise RuntimeError("Set NVTE_V900_CUTLASS_DIR to the V900 CUTLASS checkout")
    sdk = Path(
        os.getenv(
            "NVTE_CUDA_INCLUDE_PATH",
            Path(os.environ.get("CUDA_HOME", "/usr/local/cuda")) / "include",
        )
    )
    return vendor, overlay, sdk, sdk / "cccl"


@lru_cache(None)
def _compile(header, source=None):
    # Match the grouped backend. The PPU disk cache can miss changes in
    # included headers. Cache the image and per-device modules in process.
    options = [
        b"--no-cache",
        b"--std=c++17",
        b"--gpu-architecture=sm_90a",
        b"-DNDEBUG",
        b"-DCUTE_ARCH_MMA_SM90A_ENABLED",
        b"-DCUTE_ARCH_TMA_SM90_ENABLED",
        *(f"-I{p}".encode() for p in _include_paths()),
    ]
    if source is None:
        source = f"#include <nvte/{header}.hpp>\n".encode()
    program = _checked(nvrtc.nvrtcCreateProgram(source, f"{header}.cu".encode(), 0, [], []))
    try:
        (status,) = nvrtc.nvrtcCompileProgram(program, len(options), options)
        if int(status):
            log = bytes(_checked(nvrtc.nvrtcGetProgramLogSize(program)))
            _checked(nvrtc.nvrtcGetProgramLog(program, log))
            raise RuntimeError(
                f"{header} compilation failed ({status!r})\n{log.decode(errors='replace')}"
            )
        image = bytes(_checked(nvrtc.nvrtcGetCUBINSize(program)))
        _checked(nvrtc.nvrtcGetCUBIN(program, image))
        return image
    finally:
        _checked(nvrtc.nvrtcDestroyProgram(program))


@lru_cache(None)
def _module(device, header):
    # torch.cuda.device has already selected the owning primary context.
    return _checked(cu.cuModuleLoadData(_compile(header)))


@lru_cache(None)
def _kernel(device, name, smem):
    header = "v900_moe_stage" if name == "mx_stage_source_kernel" else "v900_moe"
    fn = _checked(cu.cuModuleGetFunction(_module(device, header), name.encode()))
    if smem:
        attr = cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES
        _checked(cu.cuFuncSetAttribute(fn, attr, smem))
    return fn


def _map(tensor, rows, cols, height):
    u32, u64 = cu.cuuint32_t, cu.cuuint64_t
    return _checked(
        cu.cuTensorMapEncodeTiled(
            cu.CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_UINT8,
            u32(2),
            tensor.data_ptr(),
            [u64(cols), u64(rows)],
            [u64(cols)],
            [u32(128), u32(height)],
            [u32(1), u32(1)],
            cu.CUtensorMapInterleave.CU_TENSOR_MAP_INTERLEAVE_NONE,
            cu.CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_128B,
            cu.CUtensorMapL2promotion.CU_TENSOR_MAP_L2_PROMOTION_NONE,
            cu.CUtensorMapFloatOOBfill.CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE,
        )
    )


def launch(name, *, peers=(), maps=(), grid=141, threads=256, **fields):
    """Pass both descriptors by value. Cooperative residency is required by the producer warps."""
    args = _Args(
        **{key: v.data_ptr() if isinstance(v, torch.Tensor) else v for key, v in fields.items()}
    )
    args.peers = (_U64 * 8)(*(p.data_ptr() for p in peers))
    descriptors = (_U64 * 32)()
    for i, spec in enumerate(maps):
        descriptor = _map(*spec)
        ct.memmove(ct.addressof(descriptors) + i * 128, descriptor.getPtr(), 128)
    argv = (ct.c_void_p * 2)(ct.addressof(args), ct.addressof(descriptors))
    smem = _SMEM if maps else 0
    func = _kernel(torch.cuda.current_device(), name, smem)
    stream = cu.CUstream(torch.cuda.current_stream().cuda_stream)
    _checked(
        cu.cuLaunchCooperativeKernel(
            func, grid, 1, 1, threads, 1, 1, smem, stream, ct.addressof(argv)
        )
    )


def stage_source(dst, src):
    """Pack each warp's 32 x 4 words as four contiguous stripes in symmetric memory."""
    if not (
        src.shape == dst.shape == (4096, 5120)
        and src.dtype == dst.dtype == torch.bfloat16
        and src.device == dst.device
        and src.is_cuda
        and src.is_contiguous()
        and dst.is_contiguous()
        and src.data_ptr() % 16 == 0
    ):
        raise ValueError("Expected a 4096 x 5120 BF16 source panel")
    # TIRx emits parameters in destination, source order.
    func = _kernel(torch.cuda.current_device(), "mx_stage_source_kernel", 0)
    stream = cu.CUstream(torch.cuda.current_stream().cuda_stream)
    args = (ct.c_void_p * 2)(dst.data_ptr(), src.data_ptr())
    argv = (ct.c_void_p * 2)(ct.addressof(args), ct.addressof(args) + ct.sizeof(ct.c_void_p))
    _checked(cu.cuLaunchKernel(func, 10240, 1, 1, 256, 1, 1, 0, stream, ct.addressof(argv), 0))
