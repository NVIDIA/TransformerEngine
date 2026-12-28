# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Bounded cuDNN norm progress tests; run on otherwise idle B200 GPUs.

Set NVTE_TEST_CUDNN_NORM_OVERLAP=1 for this resource-sensitive suite. The optional
two-GPU mode uses CUDA IPC, not NCCL: it tests a cross-GPU resource-dependency
cycle, not an original model-training workload. Each holder has a 5 s watchdog.
"""

import argparse
import ctypes
import datetime
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import pytest
import torch


@pytest.fixture(scope="session")
def norm_overlap_library(tmp_path_factory):
    """Compile the CUDA-only helper without changing TE's production library."""
    if os.getenv("NVTE_TEST_CUDNN_NORM_OVERLAP") != "1":
        pytest.skip("Set NVTE_TEST_CUDNN_NORM_OVERLAP=1 on idle B200 GPUs")
    assert torch.cuda.is_available(), "The requested overlap suite requires CUDA"
    prop = torch.cuda.get_device_properties(0)
    assert (prop.major, prop.minor) == (
        10,
        0,
    ) and prop.multi_processor_count == 148, "Requires a 148-SM B200"
    version = importlib.metadata.version("nvidia-cudnn-frontend")
    assert tuple(int(v) for v in version.split(".")[:2]) >= (1, 36), version
    # The package loads the common library globally before the private extension.
    import transformer_engine.pytorch  # pylint: disable=import-outside-toplevel,unused-import
    import transformer_engine_torch as tex  # pylint: disable=import-outside-toplevel

    assert tex.get_cudnn_version() >= 93100, "Requires cuDNN 9.31 or newer"
    nvcc = shutil.which("nvcc")
    assert nvcc, "nvcc is required to build the holder"
    library = tmp_path_factory.mktemp("norm_overlap") / "holder.so"
    subprocess.run(
        [
            nvcc,
            "-O2",
            "-std=c++17",
            "-arch=sm_100",
            "-shared",
            "-Xcompiler",
            "-fPIC",
            str(Path(__file__).with_name("cudnn_norm_overlap.cu")),
            "-o",
            str(library),
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=120,
    )
    return library


@pytest.mark.parametrize("norm", ["rmsnorm", "layernorm"])
@pytest.mark.parametrize("hidden", [10240, 16384, 8192])
@pytest.mark.parametrize("margin", [0, 36])
def test_cudnn_norm_progress(norm_overlap_library, norm, hidden, margin):
    """The opt-out must protect overlap independently of the SM margin."""
    _run_worker(norm_overlap_library, norm, hidden, 48, margin=margin)


@pytest.mark.parametrize("norm", ["rmsnorm", "layernorm"])
@pytest.mark.parametrize("dtype", ["bfloat16", "float16", "float32"])
@pytest.mark.parametrize("margin", [0, 36])
def test_cudnn_norm_input_types(norm_overlap_library, norm, dtype, margin):
    """The independent launch policy must preserve supported input dtypes."""
    _run_worker(norm_overlap_library, norm, 10240, 0, margin=margin, dtype=dtype)


@pytest.mark.parametrize("norm", ["rmsnorm", "layernorm"])
@pytest.mark.parametrize("margin", [0, 36])
@pytest.mark.parametrize("policy", [None, "0"], ids=["unset", "disabled"])
def test_cudnn_norm_default_policy(norm_overlap_library, norm, margin, policy):
    """No SM margin implicitly requests the opt-out."""
    _run_worker(norm_overlap_library, norm, 10240, 0, margin=margin, policy=policy)


@pytest.mark.parametrize("norm", ["rmsnorm", "layernorm"])
@pytest.mark.parametrize("hidden", [10240, 16384])
@pytest.mark.parametrize("margin", [0, 36])
def test_cudnn_norm_peer_progress(norm_overlap_library, norm, hidden, margin):
    """Both GPUs must finish norm before either peer holder's watchdog fires."""
    if torch.cuda.device_count() < 2:
        pytest.skip("Two GPUs are required for the peer dependency test")
    assert torch.cuda.can_device_access_peer(0, 1), "Requires peer-accessible B200 GPUs"
    _run_worker(norm_overlap_library, norm, hidden, 48, margin=margin, distributed=True)


def _run_worker(
    library, norm, hidden, held, *, margin, distributed=False, dtype="bfloat16", policy="1"
):
    env = os.environ.copy()
    env.update(
        NVTE_NORM_FWD_USE_CUDNN="1",
        NVTE_CUDNN_MXFP8_NORM_OUTPUT_IN_INPUT_DTYPE="0",
        CUDA_MODULE_LOADING="EAGER",
    )
    setting = "NVTE_CUDNN_MXFP8_NORM_DISABLE_COOPERATIVE"
    if policy is None:
        env.pop(setting, None)
    else:
        env[setting] = policy
    command = [sys.executable]
    if distributed:
        command += ["-m", "torch.distributed.run", "--standalone", "--nproc-per-node=2"]
    command += [
        str(Path(__file__).resolve()),
        "--library",
        str(library),
        "--norm",
        norm,
        "--hidden",
        str(hidden),
        "--held",
        str(held),
    ]
    if distributed:
        command.append("--distributed")
    command += ["--dtype", dtype, "--margin", str(margin)]
    result = subprocess.run(
        command, env=env, text=True, capture_output=True, timeout=180, check=False
    )
    print(result.stdout)
    print(result.stderr)
    assert result.returncode == 0, result.stdout + "\n" + result.stderr
    expected = 2 if distributed else 1
    assert result.stdout.count('"progress": "PASS"') == expected, result.stdout


def _check(status):
    assert status == 0, f"CUDA holder returned error {status}"


def _load_holder(path):
    library = ctypes.CDLL(path)
    pointer = ctypes.c_void_p
    library.holder_create.argtypes = [ctypes.POINTER(pointer)]
    library.holder_start.argtypes = [pointer, ctypes.c_int, ctypes.c_int, pointer]
    library.holder_read.argtypes = [pointer, ctypes.POINTER(ctypes.c_int)]
    library.holder_export.argtypes = [pointer, pointer]
    library.holder_import.argtypes = [pointer, pointer, ctypes.c_int]
    library.holder_release.argtypes = [pointer, pointer, ctypes.c_int]
    library.holder_finish.argtypes = [pointer]
    library.holder_destroy.argtypes = [pointer]
    return library


def _check_numerics(x, weight, bias, out, mean, rsigma):
    reference_mean = x.float().mean(dim=1) if mean is not None else 0
    centered = x.float() - (reference_mean[:, None] if mean is not None else 0)
    reference_rsigma = torch.rsqrt(centered.square().mean(dim=1) + 1e-5)
    torch.testing.assert_close(rsigma, reference_rsigma, atol=0, rtol=5e-5)
    if mean is not None:
        torch.testing.assert_close(mean, reference_mean, atol=1e-5, rtol=5e-5)
    reference = centered * reference_rsigma[:, None] * weight.float()
    if bias is not None:
        reference += bias.float()
    rows, hidden = x.shape
    for direction, axis, shape in [
        ("rowwise", 1, (rows, hidden // 32)),
        ("columnwise", 0, (rows // 32, hidden)),
    ]:
        data = getattr(out, f"_{direction}_data").view(torch.float8_e4m3fn).float()
        scales = getattr(out, f"_{direction}_scale_inv").view(torch.uint8)[: shape[0], : shape[1]]
        decoded = data * torch.exp2(scales.float() - 127).repeat_interleave(32, dim=axis)
        # Existing BF16/MXFP8 normalization reference tolerances.
        tolerance = 7e-2 if x.dtype == torch.bfloat16 else 6.25e-2
        torch.testing.assert_close(decoded, reference, atol=tolerance, rtol=tolerance)


def _worker(args):
    rank = int(os.getenv("LOCAL_RANK", "0")) if args.distributed else 0
    log_dir = os.getenv("NVTE_TEST_CUDNN_NORM_LOG_DIR")
    if log_dir:
        directory = Path(log_dir)
        directory.mkdir(parents=True, exist_ok=True)
        prefix = (
            directory
            / f"{args.norm}-{args.hidden}-{args.held}-margin{args.margin}-rank{rank}-{os.getpid()}"
        )
        os.environ.update(
            CUDNN_LOGLEVEL_DBG="3",
            CUDNN_LOGDEST_DBG=f"{prefix}.backend.log",
            CUDNN_FRONTEND_LOG_INFO="1",
            CUDNN_FRONTEND_LOG_FILE=f"{prefix}.frontend.log",
        )
    import transformer_engine.pytorch as te  # pylint: disable=import-outside-toplevel
    import transformer_engine_torch as tex  # pylint: disable=import-outside-toplevel
    from transformer_engine.pytorch.constants import (
        TE_DType,
    )  # pylint: disable=import-outside-toplevel

    expected_source = os.getenv("EXPECTED_TE_SOURCE")
    if expected_source:
        assert (
            Path(te.__file__).resolve().is_relative_to(Path(expected_source).resolve())
        ), te.__file__
    torch.cuda.set_device(rank)
    if args.distributed:
        torch.distributed.init_process_group("gloo", timeout=datetime.timedelta(seconds=60))
    torch.manual_seed(1234)
    x = torch.randn(8192, args.hidden, dtype=getattr(torch, args.dtype), device="cuda")
    weight = torch.randn(args.hidden, dtype=x.dtype, device="cuda")
    bias = torch.randn_like(weight) if args.norm == "layernorm" else None
    quantizer = te.MXFP8Quantizer(te.DType.kFloat8E4M3, rowwise=True, columnwise=True)
    quantizer.optimize_for_gemm = False

    def norm(margin):
        if bias is None:
            return tex.rmsnorm_fwd(
                x, weight, 1e-5, None, quantizer, TE_DType[x.dtype], margin, False
            )
        return tex.layernorm_fwd(
            x, weight, bias, 1e-5, None, quantizer, TE_DType[x.dtype], margin, False
        )

    margin = args.margin
    target_sms = torch.cuda.get_device_properties(rank).multi_processor_count - margin

    def mark_phase(message):
        print(f"NORM_PHASE rank={rank} {message}", file=sys.stderr, flush=True)

    # Use exactly the same tensor signature to exercise full -> limited -> full cache lookup.
    for target_margin in (0, 36, 0):
        mark_phase(f"warmup begin margin={target_margin}")
        for _ in range(3):
            out, mean, rsigma = norm(target_margin)
        torch.cuda.synchronize()
        mark_phase(f"warmup end margin={target_margin}")
        _check_numerics(x, weight, bias, out, mean, rsigma)
    library = _load_holder(args.library)
    holder = ctypes.c_void_p()
    _check(library.holder_create(ctypes.byref(holder)))
    holder_stream = torch.cuda.Stream()
    compute_stream = torch.cuda.current_stream()
    poll = (ctypes.c_int * 5)()
    records = []
    try:
        if args.distributed:
            handle = (ctypes.c_char * 64)()
            _check(library.holder_export(holder, handle))
            handles = [None, None]
            torch.distributed.all_gather_object(handles, bytes(handle))
            peer_handle = ctypes.create_string_buffer(handles[1 - rank], 64)
            _check(library.holder_import(holder, peer_handle, 1 - rank))
        for iteration in range(5):
            holder_before = None
            if args.held:
                _check(library.holder_start(holder, args.held, 5000, holder_stream.cuda_stream))
                deadline = time.monotonic() + 2
                while True:
                    _check(library.holder_read(holder, poll))
                    if (
                        poll[0] == 0
                        and poll[1] == args.held
                        and poll[3] == 0
                        and poll[4] == args.held
                    ):
                        break
                    assert time.monotonic() < deadline, list(poll)
                assert poll[2] == 0 and poll[4] == args.held, list(poll)
                holder_before = list(poll)
            if args.distributed:
                # CPU/Gloo barrier: both holders must be ready before either norm releases its peer.
                torch.distributed.barrier()
            start = time.monotonic()
            mark_phase(f"iteration={iteration} begin margin={margin} held={args.held}")
            out, mean, rsigma = norm(margin)
            if args.held:
                _check(
                    library.holder_release(
                        holder, compute_stream.cuda_stream, int(args.distributed)
                    )
                )
                _check(library.holder_finish(holder))
                _check(library.holder_read(holder, poll))
            torch.cuda.synchronize()
            mark_phase(f"iteration={iteration} end")
            records.append(
                {
                    "iteration": iteration,
                    "seconds": time.monotonic() - start,
                    "holder_before": holder_before,
                    "holder": list(poll) if args.held else None,
                }
            )
            _check_numerics(x, weight, bias, out, mean, rsigma)
            if args.distributed:
                torch.distributed.barrier()
        mark_phase("full-SM control begin margin=0")
        out, mean, rsigma = norm(0)
        torch.cuda.synchronize()
        mark_phase("full-SM control end")
        _check_numerics(x, weight, bias, out, mean, rsigma)
        passed = all(record["holder"] is None or record["holder"][2] == 0 for record in records)
        print(
            json.dumps(
                {
                    "rank": rank,
                    "norm": args.norm,
                    "hidden": args.hidden,
                    "dtype": args.dtype,
                    "held": args.held,
                    "target_sms": target_sms,
                    "margin": margin,
                    "disable_cooperative": os.getenv(
                        "NVTE_CUDNN_MXFP8_NORM_DISABLE_COOPERATIVE", "0"
                    ),
                    "te_pytorch_source": te.__file__,
                    "frontend_version": importlib.metadata.version("nvidia-cudnn-frontend"),
                    "cudnn_version": tex.get_cudnn_version(),
                    "records": records,
                    "progress": "PASS" if passed else "FAIL",
                }
            ),
            flush=True,
        )
        assert passed, "Norm waited for the SM holder watchdog; see per-iteration records"
    finally:
        _check(library.holder_destroy(holder))
        if args.distributed:
            torch.distributed.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", required=True)
    parser.add_argument("--norm", choices=["rmsnorm", "layernorm"], required=True)
    parser.add_argument("--hidden", type=int, required=True)
    parser.add_argument("--dtype", choices=["bfloat16", "float16", "float32"], default="bfloat16")
    parser.add_argument("--held", type=int, choices=[0, 48], required=True)
    parser.add_argument("--margin", type=int, choices=[0, 36], default=36)
    parser.add_argument("--distributed", action="store_true")
    _worker(parser.parse_args())
