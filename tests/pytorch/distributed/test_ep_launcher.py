# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.
"""CPU checks for the shared distributed EP test session."""

from contextlib import nullcontext
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
from threading import Timer
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import pytest

import ep_session
import test_ep as ep


@pytest.mark.parametrize(
    "cases,expected",
    [
        (["eager", "default", "eager", "overlap"], ["eager", "default"]),
        (["overlap"], []),
        (["classic_pg"], ["classic_pg"]),
    ],
)
def test_selected_cases(monkeypatch, cases, expected):
    monkeypatch.setattr(ep, "_visible_devices", lambda: (5, [(10, str(i)) for i in range(5)]))
    monkeypatch.setenv("NVTE_TEST_EP_NUM_RANKS", "4")
    monkeypatch.setattr(ep, "_has_nvlink", lambda uuid: uuid != "4")
    monkeypatch.setattr(ep, "_probe", lambda *_: subprocess.CompletedProcess([], 0, "0", ""))
    monkeypatch.setattr(ep, "_check_classic_pg", lambda: None)
    launch = Mock(return_value={})
    monkeypatch.setattr(ep, "_launch_cases", launch)
    items = []
    for case in cases:
        spec = SimpleNamespace(params={"case": case})
        items.append(SimpleNamespace(function=ep.test_multi_process_ep, callspec=spec))
    results = ep.ep_outcomes.__wrapped__(SimpleNamespace(session=SimpleNamespace(items=items)))
    assert [call.args for call in launch.call_args_list] == ([(expected, 4)] if expected else [])
    if "overlap" in cases:
        assert results["overlap"][0] == "skip"
    if cases == ["classic_pg"]:
        monkeypatch.setenv("NVTE_TEST_EP_CLASSIC_PG", "1")
        assert ep._selected_cases() == cases
        assert ep._worker_env(cases)["TORCH_DIST_USE_NCCL2"] == "0"


def test_wrapper(monkeypatch):
    monkeypatch.setenv("PATH", f"{Path(sys.executable).parent}:{os.environ['PATH']}")
    monkeypatch.setenv("NVTE_TEST_EP_CLASSIC_PG", "0")
    args = ["bash", str(ep.WORKER.with_name("run_test_ep.sh")), "--collect-only", "-k", "dtypes"]
    result = subprocess.run(args, capture_output=True, text=True, timeout=30, check=True)
    assert "test_multi_process_ep[dtypes]" in result.stdout and "deselected" in result.stdout


@pytest.mark.parametrize("keep", [False, True])
def test_log_safety(monkeypatch, tmp_path, keep):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(ep, "_worker_command", lambda *_: ["/missing-ep-worker"])
    victim = tmp_path / "victim"
    victim.write_text("original", encoding="utf-8")
    log = tmp_path / "stdout_ep_session.txt"
    log.symlink_to(victim)
    result = ep._launch_cases(["default"], 4, keep_log=keep)
    assert result["default"][0] == "fail"
    assert victim.read_text(encoding="utf-8") == "original"
    assert log.is_symlink() != keep
    assert ("missing-ep-worker" in log.read_text(encoding="utf-8")) == keep


@pytest.mark.parametrize(
    "later_cases", [pytest.param(["eager"], id="middle"), pytest.param([], id="last")]
)
def test_confirmed_failure(monkeypatch, later_cases):
    """Preserve recorded verdicts when a worker aborts the session."""
    reason = "EP cleanup failed: synthetic rank failure"
    cases = ["default", "fused", *later_cases]

    def run_worker(directory, selected, ranks, outcomes):
        started = time.monotonic()
        records = [
            ["default", "pass", 1, "", True, time.monotonic()],
            ["fused", "fail", 0, reason, False, time.monotonic()],
        ]
        for rank in range(ranks):
            for ordinal, record in enumerate(records):
                path = ep_session.result_path(directory, ordinal, rank)
                path.write_text(json.dumps(record), encoding="utf-8")
        (directory / "stdout.txt").write_text("Worker traceback\n", encoding="utf-8")
        with subprocess.Popen([sys.executable, "-c", "raise SystemExit(1)"]) as process:
            process.wait(timeout=5)
            ep._wait_cases(process, directory, selected, ranks, started, outcomes)

    monkeypatch.setattr(ep, "_run_worker", run_worker)
    results = ep._launch_cases(cases, 2, keep_log=False)
    assert results["default"] == ("pass", "")
    status, detail = results["fused"]
    assert (status, detail.splitlines()[0]) == ("fail", reason)
    assert "UNFINISHED" not in detail
    assert "Worker traceback" in detail
    assert list(results) == cases
    if later_cases:
        status, detail = results["eager"]
        assert status == "fail"
        assert detail.splitlines()[:2] == [reason, "UNFINISHED EP cases: eager"]


class _CPUCase(unittest.TestCase):
    __test__ = False
    bootstrap = "none"
    count = 0

    @classmethod
    def clear(cls):
        cls.bootstrap = "none"

    @classmethod
    def finalize(cls):
        cls.bootstrap = "none"
        if cls.fault == "cleanup" and cls.count == 2:
            raise RuntimeError("finalize failed")

    def test_case(self):
        import torch
        import torch.distributed as dist

        cls = type(self)
        cls.count += 1
        self.assertEqual(cls.bootstrap, "none")
        self.assertIs(dist.group.WORLD, cls.group)
        self.assertTrue(torch.equal(torch.get_rng_state(), cls.rng))
        self.assertEqual(os.environ.pop("NCCL_EP_DISPATCH_SMS"), "7")
        self.assertEqual(os.environ.get("NVTE_MOE_OVERLAP"), "1" if cls.count == 2 else None)
        self.assertEqual(
            os.environ.get("NVTE_EP_COMM_SMS"), "12,20,24,16" if cls.count == 2 else None
        )
        torch.rand(1)
        cls.bootstrap = "complete"
        if cls.count == 2:
            with self.subTest():
                self.skipTest("skipped subtest")
            if cls.fault == "skip":
                self.skipTest("all skipped")
            if cls.fault == "uncertain":
                cls.bootstrap = "attempted"
                self.skipTest("uncertain bootstrap")
            if cls.fault == "missing":
                os._exit(7)
            if cls.fault == "failure" and dist.get_rank() == 0:
                self.fail("failure after skipped subtest")
            with self.subTest():
                self.assertTrue(True)
        os.write(sys.stdout.fileno(), f"EP CPU rank {dist.get_rank()} PID {os.getpid()}\n".encode())


def _cpu_main():
    import torch
    import torch.distributed as dist

    dist.init_process_group("gloo")
    cls = _CPUCase
    cls.directory, cls.fault = Path(sys.argv[1]), os.environ["EP_CPU_FAULT"]
    cls.group, cls.rng = dist.group.WORLD, torch.get_rng_state()
    active = lambda: cls.bootstrap == "complete"
    clean = ep_session.run_cases(
        cls.directory, sys.argv[2:], (cls,), cls, lambda: None, cls.finalize, active, cuda=False
    )
    if clean:
        dist.destroy_process_group()
    return clean


@pytest.fixture
def cpu_worker(tmp_path, monkeypatch):
    dist = pytest.importorskip("torch.distributed")
    if not dist.is_gloo_available():
        pytest.skip("Gloo unavailable")
    monkeypatch.setattr(ep, "WORKER", Path(__file__).resolve())
    monkeypatch.setattr(ep, "_timeout", lambda _: 90)
    monkeypatch.setenv("NCCL_EP_DISPATCH_SMS", "7")
    monkeypatch.setenv("NVTE_MOE_OVERLAP", "1")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    for name in ("NVTE_EP_TEST_FILTER", "NVTE_EP_COMM_SMS"):
        monkeypatch.delenv(name, raising=False)


@pytest.mark.parametrize("fault", ["", "skip", "uncertain", "failure", "missing", "cleanup"])
@pytest.mark.usefixtures("cpu_worker")
def test_real_cpu_session(monkeypatch, tmp_path, fault):
    monkeypatch.setenv("EP_CPU_FAULT", fault)
    cases = ["default", "overlap_split", "default"]
    broken = fault in ("failure", "missing", "cleanup")
    match = "EP ranks disagree|EP cleanup failed|Missing EP ranks"
    outcomes = {}
    with pytest.raises(RuntimeError, match=match) if broken else nullcontext():
        ep._run_worker(tmp_path, cases, 4, outcomes, grace=1)
    assert outcomes["default"][0] == "pass"
    if not broken:
        assert outcomes["overlap_split"][0] == ("skip" if fault else "pass")
    elif fault != "missing":
        status, reason = outcomes["overlap_split"]
        assert status == "fail"
        assert reason.startswith("EP cleanup failed" if fault == "cleanup" else "EP ranks disagree")
    output = (tmp_path / "stdout.txt").read_text(encoding="utf-8")
    diagnostic = {"cleanup": "finalize failed", "failure": "failure after skipped subtest"}
    if fault in diagnostic:
        assert diagnostic[fault] in output
    if broken or fault == "uncertain":
        assert "EP case 2" not in output
    else:
        for rank in range(4):
            marker = f"EP CPU rank {rank} PID "
            pids = [line.split(marker)[1] for line in output.splitlines() if marker in line]
            assert len(pids) == (2 if fault == "skip" else 3) and len(set(pids)) == 1


@pytest.mark.parametrize("interrupt", [False, True])
def test_owned_cleanup(tmp_path, monkeypatch, interrupt):
    monkeypatch.setattr(ep, "_timeout", lambda _: 2)
    code = (
        "import os, signal, time\n"
        "if os.fork() == 0:\n"
        "    os.setsid()\n"
        "    signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
        "    print(os.getpid(), flush=True)\n"
        "time.sleep(60)\n"
    )
    monkeypatch.setattr(ep, "_worker_command", lambda *_: [sys.executable, "-c", code])
    with subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"]) as unrelated:
        timer = Timer(1, os.kill, (os.getpid(), signal.SIGINT))
        started = time.monotonic()
        try:
            if interrupt:
                timer.start()
            with pytest.raises(KeyboardInterrupt if interrupt else TimeoutError):
                ep._run_worker(tmp_path, ["default"], 1, {}, grace=0.5)
            assert time.monotonic() - started < 8
            pid = int((tmp_path / "stdout.txt").read_text(encoding="utf-8").splitlines()[0])
            assert not Path(f"/proc/{pid}").exists()
            assert unrelated.poll() is None
        finally:
            timer.cancel()
            unrelated.terminate()
            unrelated.wait(timeout=3)


def test_delayed_poll(tmp_path, monkeypatch):
    monkeypatch.setattr(ep, "_timeout", lambda _: 10)
    monkeypatch.setattr(ep.time, "monotonic", lambda: 100)
    process = SimpleNamespace(poll=lambda: 0)
    cases = ["default", "eager"]
    for ordinal, case in enumerate(cases):
        path = ep_session.result_path(tmp_path, ordinal, 0)
        path.write_text(json.dumps([case, "pass", 1, "", True, 5 + 10 * ordinal]), encoding="utf-8")
    ep._wait_cases(process, tmp_path, cases, 1, 0, {})
    path.write_text(json.dumps(["eager", "pass", 1, "", True, 16]), encoding="utf-8")
    outcomes = {}
    with pytest.raises(TimeoutError, match="completed outside"):
        ep._wait_cases(process, tmp_path, cases, 1, 0, outcomes)
    assert outcomes == {"default": ("pass", "")}
    monkeypatch.setattr(ep, "_timeout", lambda _: 0)
    ep._wait_cases(process, tmp_path, cases, 1, 0, {})


if __name__ == "__main__":
    ep_session.worker_main(_cpu_main)
