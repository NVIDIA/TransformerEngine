# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.
"""Run the selected distributed EP configurations in one torchrun session."""

from contextlib import suppress
import ctypes
import json
import os
import re
import signal
import subprocess
import sys
import time
from functools import cache
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

from ep_session import CASES, CLASSIC, is_overlap, result_path

WORKER = Path(__file__).resolve().with_name("run_ep.py")
KILL_GRACE_S = SHUTDOWN_TIMEOUT_S = 10
PR_SET_PDEATHSIG = 1
PR_SET_CHILD_SUBREAPER = 36


def _worker_env(cases):
    env = os.environ.copy()
    if cases == [CLASSIC]:
        env["TORCH_DIST_USE_NCCL2"] = CASES[CLASSIC]["TORCH_DIST_USE_NCCL2"]
    cache_dir = env.get("NCCL_EP_JIT_CACHE_DIR") or str(
        Path(env.get("TMPDIR") or "/tmp") / f"nccl_ep_jit_cache_{os.getuid()}"
    )
    Path(cache_dir).mkdir(parents=True, exist_ok=True)
    env["NCCL_EP_JIT_CACHE_DIR"] = cache_dir
    return env


def _timeout(case):
    timeout = int(os.environ.get("NVTE_TEST_EP_TIMEOUT_S", "180"))
    # The overlap passes compile CuTeDSL GEMMs on first use.
    return max(timeout, 600) if is_overlap(case) else timeout


def _worker_command(ranks, directory, cases):
    launcher = [sys.executable, "-m", "torch.distributed.run"]
    return [
        *launcher,
        "--standalone",
        "--nnodes=1",
        f"--nproc-per-node={ranks}",
        "--max-restarts=0",
        str(WORKER),
        str(directory),
        *cases,
    ]


def _probe(*command):
    return subprocess.run(command, capture_output=True, text=True, timeout=300, check=False)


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


def _check_overlap(ranks):
    try:
        result = _probe(
            sys.executable,
            "-c",
            "import sys, torch\n"
            "from transformer_engine.pytorch.ep import _moe_overlap_available\n"
            "for rank in range(int(sys.argv[1])):\n"
            "    torch.cuda.set_device(rank)\n"
            "    if not _moe_overlap_available(): print(0); break\n"
            "else: print(1)",
            str(ranks),
        )
        if result.returncode == 0 and result.stdout.strip() == "1":
            return
        error = (
            "" if result.returncode == 0 and result.stdout.strip() == "0" else _probe_output(result)
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        error = str(exc)
    if error and (os.environ.get("NVTE_MOE_OVERLAP") or "0") != "0":
        pytest.fail(f"Overlap availability probe failed with NVTE_MOE_OVERLAP enabled\n{error}")
    pytest.skip(
        f"Overlapped MoE requires NVTE_MOE_OVERLAP=1, SM 10.x and cuDNN frontend >= 1.35.1\n{error}"
    )


def _reap_children():
    try:
        while os.waitpid(-1, os.WNOHANG)[0]:
            pass
    except ChildProcessError:
        return True
    return False


def _cleanup_children(worker, grace):
    # The supervisor is a dedicated subreaper, so torchrun's orphaned rank sessions
    # become its children even if torchrun exited before cleanup began.
    terminated = set()
    deadline = time.monotonic() + grace
    if worker.returncode is None:
        with suppress(ProcessLookupError):
            os.killpg(worker.pid, signal.SIGTERM)
        terminated.add(worker.pid)
    while not _reap_children():
        now = time.monotonic()
        if now >= deadline + 1:
            raise RuntimeError("EP worker processes survived SIGKILL")
        children = Path("/proc/thread-self/children").read_text(encoding="ascii").split()
        for pid in map(int, children):
            if now >= deadline or pid not in terminated:
                with suppress(ProcessLookupError):
                    os.kill(pid, signal.SIGKILL if now >= deadline else signal.SIGTERM)
                terminated.add(pid)
        time.sleep(0.02)


def _supervise(command, grace, parent_pid):
    interrupted = False

    def interrupt(_signum, _frame):
        nonlocal interrupted
        interrupted = True

    signal.signal(signal.SIGTERM, interrupt)
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(PR_SET_PDEATHSIG, signal.SIGTERM, 0, 0, 0) or libc.prctl(
        PR_SET_CHILD_SUBREAPER, 1, 0, 0, 0
    ):
        errno = ctypes.get_errno()
        raise OSError(errno, os.strerror(errno))
    # Check for parent death before the kernel armed the signal.
    if interrupted or os.getppid() != parent_pid:
        return 130

    # pylint: disable-next=consider-using-with
    worker = subprocess.Popen(command, start_new_session=True)
    try:
        while worker.poll() is None:
            if interrupted:
                return 130
            time.sleep(0.02)
        return worker.returncode if worker.returncode >= 0 else 128 - worker.returncode
    finally:
        _cleanup_children(worker, grace)


def _wait_cases(process, directory, cases, ranks, started, outcomes):
    completed = started
    for ordinal, case in enumerate(cases):
        deadline = completed + (_timeout(case) or float("inf"))
        paths = [result_path(directory, ordinal, rank) for rank in range(ranks)]
        while True:
            now = time.monotonic()
            exit_code = process.poll()
            missing = [rank for rank, path in enumerate(paths) if not path.is_file()]
            if not missing:
                break
            if exit_code is not None:
                raise RuntimeError(f"torchrun exited with {exit_code}. Missing EP ranks {missing}")
            if now >= deadline:
                raise TimeoutError(f"EP case {case} timed out. Missing EP ranks {missing}")
            time.sleep(0.02)

        records = [json.loads(path.read_text(encoding="utf-8")) for path in paths]
        _, verdict, _, detail, clean, _ = records[0]
        for name, status, successes, reason, reusable, finished in records:
            if not completed <= finished <= deadline:
                raise TimeoutError(f"EP case {case} completed outside its deadline")
            if name == case and status == "fail":
                outcomes[case] = status, reason
                raise RuntimeError(reason)
            if (name, status, reusable) != (case, verdict, clean):
                raise ValueError(f"EP ranks disagree on the result for {case}")
            if not (
                (status == "pass" and successes > 0 and clean)
                or (status == "skip" and successes == 0 and reason)
            ):
                raise ValueError(f"Missing EP execution evidence for {case}")
        completed = max(record[-1] for record in records)
        outcomes[case] = verdict, detail
        if not clean:
            return f"EP case {case} cannot reuse the process group: {detail}"

    while (exit_code := process.poll()) is None:
        if time.monotonic() >= completed + SHUTDOWN_TIMEOUT_S:
            raise TimeoutError("EP shutdown timed out")
        time.sleep(0.02)
    if exit_code:
        raise RuntimeError(f"EP shutdown exited with {exit_code}")


def _run_worker(directory, cases, ranks, outcomes, grace=KILL_GRACE_S):
    command = _worker_command(ranks, directory, cases)
    env = _worker_env(cases)
    supervisor = [sys.executable, __file__, str(grace), str(os.getpid()), *command]
    with (directory / "stdout.txt").open("x", encoding="utf-8") as output:
        started = time.monotonic()
        # pylint: disable-next=consider-using-with
        process = subprocess.Popen(
            supervisor, env=env, stdout=output, stderr=subprocess.STDOUT, start_new_session=True
        )
        try:
            return _wait_cases(process, directory, cases, ranks, started, outcomes)
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=grace + 3)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=3)
                    raise


def _launch_cases(cases, ranks, *, keep_log):
    outcomes = {}
    shutdown_error = None
    with TemporaryDirectory(prefix="nvte-ep-session-") as tmp:
        directory = Path(tmp)
        try:
            error = _run_worker(directory, cases, ranks, outcomes)
        except (OSError, TypeError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
            error = shutdown_error = str(exc)
        log = directory / "stdout.txt"
        output = log.read_text(encoding="utf-8", errors="replace") if log.exists() else ""

    if keep_log and output:
        destination = Path("stdout_ep_session.txt")
        try:
            with TemporaryDirectory(prefix=".ep-log-", dir=destination.parent) as tmp:
                staged = Path(tmp) / destination.name
                staged.write_text(output, encoding="utf-8")
                staged.replace(destination)
            output = f"EP worker log ({destination})\n" + "\n".join(output.splitlines()[-40:])
        except OSError as exc:
            error = shutdown_error = f"{error or ''}\nCould not retain EP session log: {exc}"

    failed_case = next((case for case, (status, _) in outcomes.items() if status == "fail"), None)
    if failed_case is not None:
        _, reason = outcomes[failed_case]
        if shutdown_error and shutdown_error != reason:
            reason = f"{reason}\n{shutdown_error}"
        outcomes[failed_case] = "fail", f"{reason}\n{output}"

    unfinished = [case for case in cases if case not in outcomes]
    if unfinished:
        detail = f"{error}\nUNFINISHED EP cases: {', '.join(unfinished)}\n{output}"
        outcomes.update(dict.fromkeys(unfinished, ("fail", detail)))
    elif shutdown_error and failed_case is None:
        outcomes[cases[-1]] = "fail", f"{shutdown_error}\n{output}"
    return outcomes


def _preflight():
    if "PYTEST_XDIST_WORKER" in os.environ:
        pytest.fail("EP GPU launches must run serially. Disable pytest-xdist with -n 0.")
    visible, devices = _visible_devices()
    ranks = _rank_count(visible)
    selected = devices[:ranks]
    if any(major < 9 for major, _ in selected):
        pytest.skip("NCCL EP requires SM 90 or newer on all selected GPUs")
    if not all(_has_nvlink(uuid) for _, uuid in selected):
        pytest.skip("NCCL EP requires active NVLink on the selected GPUs")
    return ranks


@pytest.fixture(scope="session")
def ep_outcomes(request):
    """Run only selected items of this parametrized test after collection completes."""
    selected = (
        item.callspec.params["case"]
        for item in request.session.items
        if getattr(item, "function", None) is test_multi_process_ep
    )
    cases = list(dict.fromkeys(selected))
    ranks = _preflight()
    if cases == [CLASSIC]:
        _check_classic_pg()
    outcomes = {}
    overlap = [case for case in cases if is_overlap(case)]
    if overlap:
        try:
            _check_overlap(ranks)
        except (pytest.skip.Exception, pytest.fail.Exception) as exc:
            status = "skip" if isinstance(exc, pytest.skip.Exception) else "fail"
            outcomes.update(dict.fromkeys(overlap, (status, str(exc))))
            cases = [case for case in cases if case not in outcomes]
    if cases:
        keep_log = os.environ.get("NVTE_TEST_EP_DIRECT") != "1" or os.environ.get("KEEP_EP_LOGS")
        outcomes.update(_launch_cases(cases, ranks, keep_log=keep_log))
    return outcomes


def _selected_cases():
    return [CLASSIC] if os.environ.get("NVTE_TEST_EP_CLASSIC_PG") == "1" else list(CASES)[1:]


@pytest.mark.parametrize("case", _selected_cases())
def test_multi_process_ep(case, ep_outcomes):
    """Report one named EP pass from the invocation's shared session."""
    status, detail = ep_outcomes[case]
    if status == "skip":
        pytest.skip(detail)
    if status == "fail":
        pytest.fail(detail, pytrace=False)


if __name__ == "__main__":
    sys.exit(_supervise(sys.argv[3:], float(sys.argv[1]), int(sys.argv[2])))
