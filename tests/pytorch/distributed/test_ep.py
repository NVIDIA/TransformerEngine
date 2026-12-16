# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.
"""Launch each distributed EP configuration in a fresh torchrun invocation."""

import ctypes
import json
import os
import re
import signal
import subprocess
import sys
import time
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

WORKER = Path(__file__).resolve().with_name("run_ep.py")
KILL_GRACE_S = 10
PROBE_TIMEOUT_S = 300
PR_SET_PDEATHSIG = 1
PR_SET_CHILD_SUBREAPER = 36


@dataclass(frozen=True)
class Case:
    """Worker flags and optional overrides for one EP pass."""

    name: str
    zero_copy: bool = False
    eager: bool = False
    overflow: bool = False
    mxfp8: bool = False
    fused: bool = False
    overlap: bool = False
    dtype_pass: bool = False
    max_token_dtype: str = "bfloat16"
    overrides: dict = field(default_factory=dict)


CASES = [
    Case("default"),
    Case("zero_copy", zero_copy=True),
    Case("eager", eager=True),
    Case("overflow", overflow=True),
    Case("dtypes", dtype_pass=True, max_token_dtype="float32"),
    Case("mxfp8", mxfp8=True),
    Case("mxfp8_zero_copy", mxfp8=True, zero_copy=True),
    Case("mxfp8_eager", mxfp8=True, eager=True),
    Case("fused", fused=True),
    Case("fused_overflow", fused=True, overflow=True),
    Case("fused_mxfp8", fused=True, mxfp8=True),
    Case("overlap", overlap=True, mxfp8=True),
    Case("overlap_eager", overlap=True, mxfp8=True, eager=True),
    Case("overlap_overflow", overlap=True, mxfp8=True, overflow=True),
    Case(
        "overlap_split",
        overlap=True,
        mxfp8=True,
        overrides={"NVTE_EP_OVERLAP_CONFIG": "256", "NVTE_EP_COMM_SMS": "12,20,24,16"},
    ),
    Case(
        "overlap_h1536",
        overlap=True,
        mxfp8=True,
        overrides={"NVTE_EP_OVERLAP_CONFIG": "1024", "NVTE_EP_HIDDEN_DIM": "1536"},
    ),
    Case(
        "overlap_deterministic",
        overlap=True,
        mxfp8=True,
        overrides={
            "NVTE_EP_DETERMINISTIC": "1",
            "NVTE_EP_TEST_FILTER": "test_moe_overlap_op_bitwise",
        },
    ),
    Case(
        "overlap_sm_env",
        overlap=True,
        mxfp8=True,
        overrides={
            "NCCL_EP_DISPATCH_SMS": "16",
            "NVTE_EP_TEST_FILTER": "test_moe_overlap_rejects_sm_env",
        },
    ),
]
CLASSIC_CASE = Case("classic_pg", overrides={"TORCH_DIST_USE_NCCL2": "0"})


def _selected_cases():
    return [CLASSIC_CASE] if os.environ.get("NVTE_TEST_EP_CLASSIC_PG") == "1" else CASES


def _worker_env(case):
    env = os.environ.copy()
    env.update(
        NVTE_EP_ZERO_COPY=str(int(case.zero_copy)),
        NVTE_EP_EAGER=str(int(case.eager)),
        NVTE_EP_OVERFLOW=str(int(case.overflow)),
        NVTE_EP_MXFP8_PASS=str(int(case.mxfp8)),
        NVTE_EP_FUSED_PREPARE_DISPATCH=str(int(case.fused)),
        NVTE_EP_OVERLAP=str(int(case.overlap)),
        NVTE_EP_DTYPE_PASS=str(int(case.dtype_pass)),
        NVTE_EP_MAX_TOKEN_DTYPE=case.max_token_dtype,
        **case.overrides,
    )
    cache_dir = env.get("NCCL_EP_JIT_CACHE_DIR") or str(
        Path(env.get("TMPDIR") or "/tmp") / f"nccl_ep_jit_cache_{os.getuid()}"
    )
    Path(cache_dir).mkdir(parents=True, exist_ok=True)
    env["NCCL_EP_JIT_CACHE_DIR"] = cache_dir
    return env


def _timeout(case):
    timeout = int(os.environ.get("NVTE_TEST_EP_TIMEOUT_S", "180"))
    # The overlap passes compile CuTeDSL GEMMs on first use.
    return max(timeout, 600) if case.overlap else timeout


def _worker_command(ranks, rank_logs):
    return [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        "--nnodes=1",
        f"--nproc-per-node={ranks}",
        "--max-restarts=0",
        f"--log-dir={rank_logs}",
        "--tee=3",
        str(WORKER),
    ]


def _probe(*command):
    return subprocess.run(
        command, capture_output=True, text=True, timeout=PROBE_TIMEOUT_S, check=False
    )


def _probe_output(result):
    return f"exit {result.returncode}\n{result.stdout}{result.stderr}"


@cache
def _visible_devices():
    result = _probe(
        sys.executable,
        "-c",
        "import importlib.util, json, sys\n"
        "if importlib.util.find_spec('torch') is None: sys.exit(3)\n"
        "import torch\n"
        "count = torch.cuda.device_count()\n"
        "ranks = min(count, 8) if count >= 4 else 0\n"
        "devices = [torch.cuda.get_device_properties(i) for i in range(ranks)]\n"
        "print(json.dumps([count, [[d.major, str(d.uuid)] for d in devices]]))",
    )
    if result.returncode == 3:
        pytest.skip("EP requires PyTorch with CUDA support")
    assert result.returncode == 0, f"CUDA device probe failed ({_probe_output(result)})"
    return json.loads(result.stdout)


@cache
def _has_nvlink(uuid):
    gpu_id = uuid if uuid.startswith("GPU-") else f"GPU-{uuid}"
    result = _probe("nvidia-smi", "nvlink", "--status", "-i", gpu_id)
    # nvidia-smi can return a failure status for devices without NVLink support.
    if result.returncode and "not supported" not in (result.stdout + result.stderr).lower():
        pytest.fail(f"NVLink probe failed for {gpu_id} ({_probe_output(result)})")
    return bool(re.search(r"Link [0-9]+:.*GB/s", result.stdout))


def _rank_count(visible):
    override = os.environ.get("NVTE_TEST_EP_NUM_RANKS")
    if not override:
        if visible < 4:
            pytest.skip(f"EP requires at least 4 CUDA-visible GPUs (found {visible})")
        return min(visible, 8)
    try:
        ranks = int(override)
    except ValueError:
        pytest.fail(f"NVTE_TEST_EP_NUM_RANKS must be an integer (got {override!r})")
    if not 4 <= ranks <= visible:
        pytest.fail(f"NVTE_TEST_EP_NUM_RANKS must be between 4 and {visible} (got {ranks})")
    return min(ranks, 8)


def _check_classic_pg():
    result = _probe(
        sys.executable,
        "-c",
        "import pathlib, sys, torch\n"
        "header = 'include/torch/csrc/distributed/c10d/ProcessGroupNCCL.hpp'\n"
        "try: (pathlib.Path(torch.__file__).parent / header).stat()\n"
        "except FileNotFoundError: sys.exit(3)",
    )
    if result.returncode == 3:
        pytest.skip("This PyTorch build has no classic ProcessGroupNCCL")
    assert (
        result.returncode == 0
    ), f"Classic ProcessGroupNCCL probe failed ({_probe_output(result)})"


@cache
def _overlap_probe():
    try:
        result = _probe(
            sys.executable,
            "-c",
            "import transformer_engine.pytorch.ep as ep; print(int(ep._moe_overlap_available()))",
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        return False, str(error)
    if result.returncode == 0 and result.stdout.strip() in ("0", "1"):
        return result.stdout.strip() == "1", None
    return False, _probe_output(result)


def _check_overlap():
    available, error = _overlap_probe()
    if error and (os.environ.get("NVTE_MOE_OVERLAP") or "0") != "0":
        pytest.fail(f"Overlap availability probe failed with NVTE_MOE_OVERLAP enabled\n{error}")
    if not available:
        reason = "Overlapped MoE requires NVTE_MOE_OVERLAP=1, SM 10.x and cuDNN frontend >= 1.35.1"
        pytest.skip(f"{reason}\nProbe failed: {error}" if error else reason)


def _reap_children():
    while True:
        try:
            pid, _ = os.waitpid(-1, os.WNOHANG)
        except ChildProcessError:
            return True
        if pid == 0:
            return False


def _cleanup_children(worker, grace):
    # The supervisor is a dedicated subreaper, so torchrun's orphaned rank sessions
    # become its children even if torchrun exited before cleanup began.
    terminated = set()
    deadline = time.monotonic() + grace
    if worker.returncode is None:
        try:
            os.killpg(worker.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        terminated.add(worker.pid)
    while not _reap_children():
        now = time.monotonic()
        if now >= deadline + 1:
            raise RuntimeError("EP worker processes survived SIGKILL")
        children = Path("/proc/thread-self/children").read_text(encoding="ascii").split()
        for pid in map(int, children):
            if now >= deadline or pid not in terminated:
                try:
                    os.kill(pid, signal.SIGKILL if now >= deadline else signal.SIGTERM)
                except ProcessLookupError:
                    pass
                terminated.add(pid)
        time.sleep(0.02)


def _supervise(command, timeout, grace, parent_pid):
    interrupted = False

    def interrupt(_signum, _frame):
        nonlocal interrupted
        interrupted = True

    signal.signal(signal.SIGTERM, interrupt)
    libc = ctypes.CDLL(None, use_errno=True)
    if (
        libc.prctl(PR_SET_PDEATHSIG, signal.SIGTERM, 0, 0, 0) != 0
        or libc.prctl(PR_SET_CHILD_SUBREAPER, 1, 0, 0, 0) != 0
    ):
        errno = ctypes.get_errno()
        raise OSError(errno, os.strerror(errno))
    # Check for parent death before the kernel armed the signal.
    if interrupted or os.getppid() != parent_pid:
        return 130

    # Popen's context manager waits without a timeout when cleanup itself fails.
    # pylint: disable-next=consider-using-with
    worker = subprocess.Popen(command, start_new_session=True)
    deadline = time.monotonic() + timeout if timeout else float("inf")
    try:
        while worker.poll() is None:
            if interrupted:
                print("EP launcher interrupted", flush=True)
                return 130
            if time.monotonic() >= deadline:
                print(f"EP worker timed out after {timeout:g}s", flush=True)
                return 124
            time.sleep(0.02)
        return worker.returncode if worker.returncode >= 0 else 128 - worker.returncode
    finally:
        try:
            _cleanup_children(worker, grace)
        finally:
            # Cleanup may have reaped the worker while terminating its descendants.
            worker.poll()


def _run_worker(command, env, timeout, log, grace=KILL_GRACE_S):
    supervisor = [
        sys.executable,
        str(Path(__file__).resolve()),
        str(timeout),
        str(grace),
        str(os.getpid()),
        *command,
    ]
    with log.open("w", encoding="utf-8") as output:
        with subprocess.Popen(
            supervisor, env=env, stdout=output, stderr=subprocess.STDOUT, start_new_session=True
        ) as process:
            try:
                return process.wait()
            finally:
                if process.poll() is None:
                    process.terminate()
                    process.wait(timeout=grace + 3)


def _check_worker_result(returncode, output, log, rank_logs, ranks, *, keep_log):
    tail = "\n".join(output.splitlines()[-40:])
    log_header = f"EP worker log ({log})\n"
    diagnostic = log_header + (tail if keep_log else output)
    if returncode != 0:
        pytest.fail(f"torchrun exited with {returncode}\n{diagnostic}", pytrace=False)
    # torchrun tees the streams into the combined log and saves each rank under its run ID.
    attempts = list(rank_logs.glob("*/attempt_0"))
    if len(attempts) != 1:
        pytest.fail(f"Missing or ambiguous torchrun rank logs\n{diagnostic}", pytrace=False)
    executed = 0
    for rank in range(ranks):
        rank_dir = attempts[0] / str(rank)
        try:
            stdout = (rank_dir / "stdout.log").read_text(encoding="utf-8", errors="replace")
            stderr = (rank_dir / "stderr.log").read_text(encoding="utf-8", errors="replace")
        except FileNotFoundError as error:
            pytest.fail(
                f"Missing log for EP rank {rank}: {error.filename}\n{diagnostic}", pytrace=False
            )
        for stream, contents in (("stdout", stdout), ("stderr", stderr)):
            failure = re.search(r"^(?:\[rank\d+\]:[ \t]*)?(?:FAILED|Traceback).*", contents, re.M)
            if failure:
                pytest.fail(
                    f"EP rank {rank} reported a failure on {stream}\n{failure[0]}\n{diagnostic}",
                    pytrace=False,
                )
        ran = list(re.finditer(r"^Ran (\d+) tests? in \d+(?:\.\d+)?s$", stdout, re.MULTILINE))
        completed = list(re.finditer(r"^OK(?: \(skipped=(\d+)\))?$", stdout, re.MULTILINE))
        if len(ran) == len(completed) == 1 and ran[0].end() <= completed[0].start():
            tests_run = int(ran[0][1])
            if tests_run == 0:
                continue
            # A setUpClass skip counts as skipped but does not increment testsRun.
            class_skips = re.findall(r"^setUpClass .* \.\.\. skipped(?: |$)", stdout, re.MULTILINE)
            rank_executed = tests_run + len(class_skips) - int(completed[0][1] or 0)
            if rank_executed >= 0:
                executed += rank_executed
                continue
        rank_tail = "\n".join(stdout.splitlines()[-40:])
        pytest.fail(
            f"Missing or malformed unittest summary for EP rank {rank}\n{rank_tail}\n{diagnostic}",
            pytrace=False,
        )
    if executed == 0:
        pytest.skip(f"No EP worker tests executed\n{log_header}{tail}")


@pytest.mark.parametrize("case", _selected_cases(), ids=lambda case: case.name)
def test_multi_process_ep(case):
    """Run one named EP pass on the CUDA-visible GPUs."""
    if "PYTEST_XDIST_WORKER" in os.environ:
        pytest.fail("EP GPU launches must run serially. Disable pytest-xdist with -n 0.")
    visible, devices = _visible_devices()
    ranks = _rank_count(visible)
    selected = devices[:ranks]
    if any(major < 9 for major, _ in selected):
        pytest.skip("NCCL EP requires SM 90 or newer on all selected GPUs")
    if not all(_has_nvlink(uuid) for _, uuid in selected):
        pytest.skip("NCCL EP requires active NVLink on the selected GPUs")
    if case is CLASSIC_CASE:
        _check_classic_pg()
    if case.overlap:
        _check_overlap()

    timeout = _timeout(case)
    log = Path(f"stdout_ep_{case.name}.txt").resolve()
    keep_log = os.environ.get("NVTE_TEST_EP_DIRECT") != "1" or os.environ.get("KEEP_EP_LOGS")
    print(f"Running {WORKER.name} [{case.name}] on {ranks} GPUs (timeout={timeout}s, log={log})")
    try:
        with TemporaryDirectory(prefix="nvte-ep-ranks-") as rank_logs:
            rank_logs = Path(rank_logs)
            returncode = _run_worker(
                _worker_command(ranks, rank_logs), _worker_env(case), timeout, log
            )
            _check_worker_result(
                returncode,
                log.read_text(encoding="utf-8", errors="replace"),
                log,
                rank_logs,
                ranks,
                keep_log=keep_log,
            )
    finally:
        if not keep_log:
            log.unlink(missing_ok=True)


if __name__ == "__main__":
    sys.exit(_supervise(sys.argv[4:], float(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3])))
