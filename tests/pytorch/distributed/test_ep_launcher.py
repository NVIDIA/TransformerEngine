# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.
"""CPU-only checks for the distributed EP parent and its process supervision."""

import json
import os
import shlex
import signal
import subprocess
import sys
import time
from pathlib import Path
from textwrap import dedent

import pytest

import test_ep as ep

PARENT = Path(ep.__file__).resolve()
WRAPPER = PARENT.with_name("run_test_ep.sh")
FLAGS = (
    "NVTE_EP_ZERO_COPY",
    "NVTE_EP_EAGER",
    "NVTE_EP_OVERFLOW",
    "NVTE_EP_MXFP8_PASS",
    "NVTE_EP_FUSED_PREPARE_DISPATCH",
    "NVTE_EP_OVERLAP",
)
PASS_SUMMARY = "Ran 2 tests in 0.1s\n\nOK (skipped=1)"


@pytest.fixture(name="fake_runtime")
def _fake_runtime(tmp_path, monkeypatch):
    """Use importable CPU stand-ins in the actual probe and torchrun subprocesses."""
    for name in list(os.environ):
        if name.startswith(("NVTE_EP_", "NVTE_TEST_EP_", "PYTEST_XDIST_")) or name in (
            "KEEP_EP_LOGS",
            "TEST_TIMEOUT_S",
            "NCCL_EP_JIT_CACHE_DIR",
            "NVTE_MOE_OVERLAP",
            "PYTEST_ADDOPTS",
        ):
            monkeypatch.delenv(name)
    monkeypatch.setenv("PYTEST_DISABLE_PLUGIN_AUTOLOAD", "1")
    monkeypatch.setenv("PYTHONPATH", str(tmp_path) + os.pathsep + os.environ.get("PYTHONPATH", ""))
    monkeypatch.setenv("PATH", str(tmp_path) + os.pathsep + os.environ["PATH"])
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "7,1,3,5")
    monkeypatch.chdir(tmp_path)
    python = tmp_path / "python3"
    python.write_text(f'#!/bin/bash\nexec {shlex.quote(sys.executable)} "$@"\n', encoding="utf-8")
    python.chmod(0o755)
    torch = tmp_path / "torch"
    (torch / "distributed").mkdir(parents=True)
    (torch / "__init__.py").write_text(
        "import os, types\n"
        "from pathlib import Path\n"
        "visible = os.environ['CUDA_VISIBLE_DEVICES'].split(',')\n"
        "def count():\n"
        "    Path('cuda-probed').touch()\n"
        "    return len(visible)\n"
        "cuda = types.SimpleNamespace(device_count=count, get_device_properties=lambda i:\n"
        "    types.SimpleNamespace(major=int(os.getenv('FAKE_SM', '9')), uuid=visible[i]))\n",
        encoding="utf-8",
    )
    launcher = rf"""
    import json
    import os
    import sys
    from pathlib import Path

    keys = [k for k in os.environ if k.startswith(('NVTE_EP_', 'NCCL_EP_'))]
    keys += ['CUDA_VISIBLE_DEVICES', 'TORCH_DIST_USE_NCCL2']
    print(json.dumps([sys.executable, sys.argv[1:], {{k: os.getenv(k) for k in keys}}]))
    assert Path(os.environ['NCCL_EP_JIT_CACHE_DIR']).is_dir()
    options = dict(arg[2:].split('=', 1) for arg in sys.argv[1:] if '=' in arg)
    assert options['tee'] == '3' and options['max-restarts'] == '0'
    rank_outputs = json.loads(os.getenv('FAKE_RANK_OUTPUTS', '{{}}'))
    default = os.getenv('FAKE_SUMMARY', {PASS_SUMMARY!r})
    shared = os.getenv('FAKE_SHARED_OUTPUT')
    for run_id in os.getenv('FAKE_RUN_IDS', 'fake_run_id').split():
        attempt = Path(options['log-dir']) / run_id / 'attempt_0'
        for rank in range(int(options['nproc-per-node'])):
            streams = rank_outputs.get(str(rank), {{'stdout': default, 'stderr': ''}})
            rank_dir = attempt / str(rank)
            rank_dir.mkdir(parents=True)
            for stream, output in streams.items():
                (rank_dir / (stream + '.log')).write_text(output + '\n')
                if shared is None and output:
                    lines = [f'[default{{rank}}]:{{line}}' for line in output.splitlines()]
                    print('\n'.join(lines))
    if shared is not None:
        print(shared)
    sys.exit(int(os.getenv('FAKE_EXIT', '0')))
    """
    (torch / "distributed" / "run.py").write_text(dedent(launcher), encoding="utf-8")
    overlap = tmp_path / "transformer_engine" / "pytorch"
    overlap.mkdir(parents=True)
    (overlap.parent / "__init__.py").touch()
    (overlap / "ep.py").write_text(
        "import os\n"
        "from pathlib import Path\n"
        "with Path('overlap-probes').open('a') as f: f.write('probe\\n')\n"
        "def _moe_overlap_available():\n"
        "    return int(os.getenv('FAKE_OVERLAP', '0'))\n",
        encoding="utf-8",
    )
    smi = tmp_path / "nvidia-smi"
    smi.write_text(
        "#!/bin/bash\n"
        'echo "$4" >> nvlink-probes\n'
        'if [[ "$4" == "${FAKE_NO_NVLINK:-}" ]]; then\n'
        '    echo "NVLink is not supported"; exit 1\n'
        "fi\n"
        'echo "Link 0: 40 GB/s"\n',
        encoding="utf-8",
    )
    smi.chmod(0o755)
    return tmp_path


def _pytest(*args, wrapper=False):
    command = ["bash", str(WRAPPER)] if wrapper else [sys.executable, "-m", "pytest", str(PARENT)]
    return subprocess.run(
        [*command, "-q", "-rs", *args],
        capture_output=True,
        text=True,
        check=False,
        timeout=20,
    )


def _log(tmp_path, name):
    return tmp_path / f"stdout_ep_{name}.txt"


def _successful(result):
    assert result.returncode == 0, result.stdout + result.stderr
    return result.stdout


def test_collection_is_lazy_and_classic_is_exclusive(fake_runtime, monkeypatch):
    """Collect all IDs without probing, and collect only classic in classic mode."""
    output = _successful(_pytest("--collect-only"))
    assert "18 tests collected" in output
    cases = [line for line in output.splitlines() if "::test_multi_process_ep[" in line]
    overflow = next(i for i, line in enumerate(cases) if line.endswith("[overflow]"))
    assert cases[overflow + 1].endswith("[dtypes]")
    assert "::test_multi_process_ep[fused_mxfp8]" in output
    assert "::test_multi_process_ep[overlap_sm_env]" in output
    assert "classic_pg" not in output
    monkeypatch.setenv("NVTE_TEST_EP_CLASSIC_PG", "1")
    output = _successful(_pytest("--collect-only"))
    assert "1 test collected" in output
    assert "::test_multi_process_ep[classic_pg]" in output
    assert not (fake_runtime / "cuda-probed").exists()


def test_ordinary_matrix(fake_runtime, monkeypatch):
    """Exercise all ordinary launches against the interpreter and effective worker env."""
    for flag in FLAGS:
        monkeypatch.setenv(flag, "inherited")
    monkeypatch.setenv("NVTE_EP_TEST_FILTER", "test_selected")
    monkeypatch.setenv("NVTE_EP_DTYPE_PASS", "inherited")
    monkeypatch.setenv("NVTE_EP_MAX_TOKEN_DTYPE", "float16")
    monkeypatch.setenv("NVTE_EP_HIDDEN_DIM", "1536")
    monkeypatch.setenv("TORCH_DIST_USE_NCCL2", "1")
    monkeypatch.setenv("NVTE_MOE_OVERLAP", "1")
    monkeypatch.setenv("FAKE_OVERLAP", "broken")
    output = _successful(_pytest("-s", "-k", "not overlap"))
    assert "11 passed" in output
    assert output.count("timeout=180s") == 11
    assert not (fake_runtime / "overlap-probes").exists()
    expected = {
        "default": "000000",
        "zero_copy": "100000",
        "eager": "010000",
        "overflow": "001000",
        "dtypes": "000000",
        "mxfp8": "000100",
        "mxfp8_zero_copy": "100100",
        "mxfp8_eager": "010100",
        "fused": "000010",
        "fused_overflow": "001010",
        "fused_mxfp8": "000110",
    }
    for name, flags in expected.items():
        executable, args, env = json.loads(_log(fake_runtime, name).read_text().splitlines()[0])
        assert executable == sys.executable
        assert args[:4] == ["--standalone", "--nnodes=1", "--nproc-per-node=4", "--max-restarts=0"]
        assert args[4].startswith("--log-dir=")
        assert not Path(args[4].split("=", 1)[1]).exists()
        assert args[5:] == ["--tee=3", str(ep.WORKER)]
        assert "".join(env[flag] for flag in FLAGS) == flags
        assert env["NVTE_EP_DTYPE_PASS"] == ("1" if name == "dtypes" else "0")
        assert env["NVTE_EP_MAX_TOKEN_DTYPE"] == ("float32" if name == "dtypes" else "bfloat16")
        assert env["NVTE_EP_TEST_FILTER"] == "test_selected"
        assert env["NVTE_EP_HIDDEN_DIM"] == "1536"
        assert env["TORCH_DIST_USE_NCCL2"] == "1"
        assert env["CUDA_VISIBLE_DEVICES"] == "7,1,3,5"
        assert env["NCCL_EP_JIT_CACHE_DIR"] == str(
            fake_runtime / f"nccl_ep_jit_cache_{os.getuid()}"
        )
    assert (fake_runtime / "nvlink-probes").read_text().splitlines() == [
        "GPU-7",
        "GPU-1",
        "GPU-3",
        "GPU-5",
    ]


def test_overlap_matrix(fake_runtime, monkeypatch):
    """Verify case overrides, the timeout floor, and probe reuse across selected cases."""
    monkeypatch.setenv("FAKE_OVERLAP", "1")
    monkeypatch.setenv("NVTE_EP_DTYPE_PASS", "1")
    monkeypatch.setenv("NVTE_EP_MAX_TOKEN_DTYPE", "float32")
    monkeypatch.setenv("NVTE_EP_TEST_FILTER", "test_custom")
    monkeypatch.setenv("NVTE_TEST_EP_TIMEOUT_S", "42")
    monkeypatch.setenv("NCCL_EP_JIT_CACHE_DIR", str(fake_runtime / "custom-cache"))
    output = _successful(_pytest("-s", "-k", "overlap"))
    assert "7 passed" in output
    assert output.count("timeout=600s") == 7
    assert (fake_runtime / "overlap-probes").read_text().splitlines() == ["probe"]
    expected = {
        "overlap": ("000101", {}),
        "overlap_eager": ("010101", {}),
        "overlap_overflow": ("001101", {}),
        "overlap_split": (
            "000101",
            {"NVTE_EP_OVERLAP_CONFIG": "256", "NVTE_EP_COMM_SMS": "12,20,24,16"},
        ),
        "overlap_h1536": (
            "000101",
            {"NVTE_EP_OVERLAP_CONFIG": "1024", "NVTE_EP_HIDDEN_DIM": "1536"},
        ),
        "overlap_deterministic": (
            "000101",
            {"NVTE_EP_DETERMINISTIC": "1", "NVTE_EP_TEST_FILTER": "test_moe_overlap_op_bitwise"},
        ),
        "overlap_sm_env": (
            "000101",
            {
                "NCCL_EP_DISPATCH_SMS": "16",
                "NVTE_EP_TEST_FILTER": "test_moe_overlap_rejects_sm_env",
            },
        ),
    }
    for name, (flags, overrides) in expected.items():
        _, _, env = json.loads(_log(fake_runtime, name).read_text().splitlines()[0])
        assert "".join(env[flag] for flag in FLAGS) == flags
        assert env["NVTE_EP_DTYPE_PASS"] == "0"
        assert env["NVTE_EP_MAX_TOKEN_DTYPE"] == "bfloat16"
        assert env["NCCL_EP_JIT_CACHE_DIR"] == str(fake_runtime / "custom-cache")
        for key, value in {"NVTE_EP_TEST_FILTER": "test_custom", **overrides}.items():
            assert env[key] == value
    output = _successful(_pytest("-s", "-k", "overlap_sm_env", wrapper=True))
    assert "1 passed" in output
    assert "timeout=600s" in output
    assert not _log(fake_runtime, "overlap_sm_env").exists()


@pytest.mark.parametrize(
    "setting,requested,exit_code,diagnostic",
    [
        ("0", "1", 0, "1 skipped"),
        ("broken", "0", 0, "1 skipped"),
        ("broken", "2", 1, "Overlap availability probe failed"),
    ],
)
def test_overlap_probe_policy(fake_runtime, monkeypatch, setting, requested, exit_code, diagnostic):
    """A successful negative probe skips, and a requested broken probe fails."""
    monkeypatch.setenv("FAKE_OVERLAP", setting)
    monkeypatch.setenv("NVTE_MOE_OVERLAP", requested)
    result = _pytest("-k", "overlap_eager")
    assert result.returncode == exit_code
    assert diagnostic in result.stdout
    assert (fake_runtime / "overlap-probes").read_text() == "probe\n"
    assert not list(fake_runtime.glob("stdout_ep_*.txt"))


def test_classic_probe_policy(fake_runtime, monkeypatch):
    """Skip a missing header and launch with classic when present."""
    monkeypatch.setenv("NVTE_TEST_EP_CLASSIC_PG", "1")
    monkeypatch.setenv("NVTE_EP_DTYPE_PASS", "1")
    monkeypatch.setenv("NVTE_EP_MAX_TOKEN_DTYPE", "float32")
    monkeypatch.setenv("TORCH_DIST_USE_NCCL2", "1")
    assert "has no classic ProcessGroupNCCL" in _successful(_pytest())
    header = fake_runtime / "torch/include/torch/csrc/distributed/c10d/ProcessGroupNCCL.hpp"
    header.parent.mkdir(parents=True)
    header.touch()
    assert "1 passed" in _successful(_pytest())
    _, _, env = json.loads(_log(fake_runtime, "classic_pg").read_text().splitlines()[0])
    assert env["TORCH_DIST_USE_NCCL2"] == "0"
    assert "".join(env[flag] for flag in FLAGS) == "000000"
    assert env["NVTE_EP_DTYPE_PASS"] == "0"
    assert env["NVTE_EP_MAX_TOKEN_DTYPE"] == "bfloat16"
    assert not (fake_runtime / "overlap-probes").exists()


def test_classic_probe_error(monkeypatch, tmp_path):
    """Report an import error from the classic ProcessGroupNCCL header probe subprocess."""
    (tmp_path / "torch.py").write_text("raise RuntimeError('broken classic import')\n")
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    with pytest.raises(AssertionError, match="broken classic import"):
        ep._check_classic_pg()


@pytest.mark.parametrize(
    "overrides,exit_code,diagnostic",
    [
        ({"NVTE_TEST_EP_NUM_RANKS": "8"}, 1, "between 4 and 4"),
        ({"NVTE_TEST_EP_NUM_RANKS": "3"}, 1, "between 4 and 4"),
        ({"NVTE_TEST_EP_NUM_RANKS": "invalid"}, 1, "must be an integer"),
        ({"CUDA_VISIBLE_DEVICES": "2,4"}, 0, "found 2"),
        ({"FAKE_SM": "8"}, 0, "requires SM 90"),
        ({"FAKE_NO_NVLINK": "GPU-3"}, 0, "requires active NVLink"),
        ({"PYTEST_XDIST_WORKER": "gw0"}, 1, "must run serially"),
    ],
)
def test_preflight_stops_unsupported_launches(
    fake_runtime, monkeypatch, overrides, exit_code, diagnostic
):
    """Check that masked ranks, unsupported hardware and xdist never reach torchrun."""
    for key, value in overrides.items():
        monkeypatch.setenv(key, value)
    result = _pytest("-k", "default")
    assert result.returncode == exit_code
    assert diagnostic in result.stdout
    assert not _log(fake_runtime, "default").exists()
    if "PYTEST_XDIST_WORKER" in overrides:
        assert not (fake_runtime / "cuda-probed").exists()


def test_rank_cap(fake_runtime, monkeypatch):
    """Cap a valid nine-device rank request at eight."""
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1,2,3,4,5,6,7,8")
    monkeypatch.setenv("NVTE_TEST_EP_NUM_RANKS", "9")
    _successful(_pytest("-k", "default"))
    _, args, _ = json.loads(_log(fake_runtime, "default").read_text().splitlines()[0])
    assert "--nproc-per-node=8" in args
    assert "GPU-8" not in (fake_runtime / "nvlink-probes").read_text()


def test_wrapper_forwarding(fake_runtime, monkeypatch):
    """Select one case through the wrapper and exercise direct timeout and retention policies."""
    monkeypatch.setenv("NVTE_EP_TEST_FILTER", "test_from_wrapper")
    monkeypatch.setenv("NVTE_TEST_EP_TIMEOUT_S", "731")
    output = _successful(_pytest("-k", "mxfp8_eager", wrapper=True))
    assert "1 passed" in output and "timeout=120s" in output
    assert not list(fake_runtime.glob("stdout_ep_*.txt"))
    monkeypatch.setenv("TEST_TIMEOUT_S", "807")
    monkeypatch.setenv("KEEP_EP_LOGS", "1")
    output = _successful(_pytest("-k", "mxfp8_eager", wrapper=True))
    assert "timeout=807s" in output
    _, _, env = json.loads(_log(fake_runtime, "mxfp8_eager").read_text().splitlines()[0])
    assert env["NVTE_EP_TEST_FILTER"] == "test_from_wrapper"
    assert list(fake_runtime.glob("stdout_ep_*.txt")) == [_log(fake_runtime, "mxfp8_eager")]


def test_wrapper_failure_removes_log(fake_runtime, monkeypatch):
    """Display the full worker output before the direct run deletes its log."""
    worker_output = "\n".join(
        ["[rank0]:RuntimeError: synthetic worker error"]
        + [f"torchrun shutdown message {i}" for i in range(60)]
    )
    monkeypatch.setenv("FAKE_EXIT", "2")
    monkeypatch.setenv("FAKE_SHARED_OUTPUT", worker_output)
    result = _pytest("-k", "default", wrapper=True)
    assert result.returncode == 1
    assert worker_output in result.stdout, result.stdout + result.stderr
    assert "torchrun exited with 2\nEP worker log" in result.stdout
    assert not _log(fake_runtime, "default").exists()


@pytest.mark.parametrize(
    "returncode,summary,diagnostic",
    [
        (7, PASS_SUMMARY, "exited with 7"),
        (124, "EP worker timed out", "exited with 124"),
        (0, "Ran 2 tests in 0.1s\nOK (skipped=2)", "No EP worker tests executed"),
        (
            0,
            "setUpClass (TestEP) ... skipped 'unsupported'\nRan 0 tests in 0.1s\nOK (skipped=1)",
            "No EP worker tests executed",
        ),
        (
            0,
            "setUpClass (TestEP) ... skipped\nRan 0 tests in 0.1s\nOK (skipped=1)",
            "No EP worker tests executed",
        ),
    ],
)
def test_worker_outcomes(fake_runtime, monkeypatch, returncode, summary, diagnostic):
    """Drive pytest through actual worker output and verify failed or skipped outcomes."""
    monkeypatch.setenv("FAKE_EXIT", str(returncode))
    monkeypatch.setenv("FAKE_SUMMARY", summary)
    result = _pytest("-k", "default")
    is_skip = diagnostic == "No EP worker tests executed"
    assert result.returncode == (0 if is_skip else 1)
    assert diagnostic in result.stdout
    assert ("1 skipped" if is_skip else "1 failed") in result.stdout
    assert _log(fake_runtime, "default").exists()


def test_interleaved_worker_output(fake_runtime, monkeypatch):
    """Use each rank's result even when the diagnostic log has collided summaries."""
    shared = (
        "Ran 50 tests in 6.291sRan 50 tests in 6.288s\n\n"
        "OKOK (skipped=32) (skipped=32)\n\n"
        "Ran 50 tests in 6.287sRan 50 tests in 6.287s\n\n"
        "OKOK (skipped=32)"
    )
    monkeypatch.setenv("FAKE_SHARED_OUTPUT", shared)
    monkeypatch.setenv("FAKE_SUMMARY", "Ran 50 tests in 6.287s\n\nOK (skipped=32)")
    assert "1 passed" in _successful(_pytest("-k", "default"))
    assert shared in _log(fake_runtime, "default").read_text()


def test_class_skips_with_executed_tests(fake_runtime, monkeypatch):
    """Count executed tests when unittest prints class skips without descriptions."""
    class_skip = "setUpClass (TestEP) ... skipped\n"
    monkeypatch.setenv("FAKE_SUMMARY", f"{class_skip}Ran 0 tests in 0.1s\nOK (skipped=1)")
    monkeypatch.setenv(
        "FAKE_RANK_OUTPUTS",
        json.dumps(
            {"2": {"stdout": f"{class_skip}Ran 2 tests in 0.1s\nOK (skipped=2)", "stderr": ""}}
        ),
    )
    assert "1 passed" in _successful(_pytest("-k", "default"))
    assert _log(fake_runtime, "default").exists()


@pytest.mark.parametrize("run_ids", ["", "fake_run_id another_run_id"], ids=["empty", "ambiguous"])
def test_bad_rank_log_directory(fake_runtime, monkeypatch, run_ids):
    """Require exactly one torchrun attempt directory."""
    monkeypatch.setenv("FAKE_RUN_IDS", run_ids)
    result = _pytest("-k", "default")
    assert result.returncode == 1
    assert "1 failed" in result.stdout
    assert "Missing or ambiguous torchrun rank logs" in result.stdout
    assert _log(fake_runtime, "default").exists()


@pytest.mark.parametrize(
    "streams,diagnostic",
    [
        ({}, "Missing log for EP rank 2"),
        ({"stdout": "worker started", "stderr": ""}, "malformed unittest summary"),
        (
            {"stdout": "Ran 2 tests in 0.1s\nOK (skipped=x)", "stderr": ""},
            "malformed unittest summary",
        ),
        (
            {"stdout": "Ran 2 tests in 0.1s\nOK (skipped=5)", "stderr": ""},
            "malformed unittest summary",
        ),
        (
            {"stdout": "Ran 2 tests in 0.1s\nOK (skipped=1, expected failures=1)", "stderr": ""},
            "malformed unittest summary",
        ),
        ({"stdout": f"{PASS_SUMMARY}\n{PASS_SUMMARY}", "stderr": ""}, "malformed unittest summary"),
        ({"stdout": f"FAILED (failures=1)\n{PASS_SUMMARY}", "stderr": ""}, "FAILED (failures=1)"),
        (
            {"stdout": f"[rank2]:FAILED (failures=1)\n{PASS_SUMMARY}", "stderr": ""},
            "[rank2]:FAILED (failures=1)",
        ),
        ({"stdout": PASS_SUMMARY, "stderr": "Traceback (most recent call last):"}, "Traceback"),
        (
            {"stdout": PASS_SUMMARY, "stderr": "[rank2]:Traceback (most recent call last):"},
            "[rank2]:Traceback (most recent call last):",
        ),
    ],
)
def test_bad_rank_outcome(fake_runtime, monkeypatch, streams, diagnostic):
    """Fail for one missing, malformed or failed rank even when the others completed."""
    monkeypatch.setenv("FAKE_RANK_OUTPUTS", json.dumps({"2": streams}))
    monkeypatch.setenv("FAKE_SHARED_OUTPUT", "combined torchrun output")
    result = _pytest("-k", "default")
    assert result.returncode == 1
    assert "1 failed" in result.stdout
    assert "EP rank 2" in result.stdout
    assert diagnostic in result.stdout
    assert _log(fake_runtime, "default").exists()


@pytest.fixture(name="stubborn_child")
def _stubborn_child(tmp_path):
    """Create a stand-in for a separately sessioned rank that ignores TERM."""
    ready = tmp_path / "rank.pid"
    child_code = (
        "import os, signal, sys, time; from pathlib import Path\n"
        "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
        "Path(sys.argv[1]).write_text(str(os.getpid()))\n"
        "time.sleep(60)"
    )
    worker_code = (
        "import subprocess, sys, time; from pathlib import Path\n"
        f"subprocess.Popen([sys.executable, '-c', {child_code!r}, sys.argv[1]],"
        " start_new_session=True)\n"
        "while not Path(sys.argv[1]).exists(): time.sleep(0.01)\n"
        "sys.exit(7) if sys.argv[2] == 'exit' else time.sleep(60)"
    )
    with subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(60)", str(ep.WORKER)],
        start_new_session=True,
    ) as unrelated:
        try:
            yield ready, worker_code, unrelated
        finally:
            if ready.exists() and ready.read_text():
                try:
                    os.kill(int(ready.read_text()), signal.SIGKILL)
                except ProcessLookupError:
                    pass
            unrelated.kill()
            unrelated.wait(timeout=2)


@pytest.mark.parametrize("mode,status", [("exit", 7), ("timeout", 124), ("interrupt", 130)])
def test_supervisor_reaps_descendants(stubborn_child, tmp_path, mode, status):
    """Exercise exit, timeout, and interruption with a real rank and unrelated process."""
    ready, worker_code, unrelated = stubborn_child
    command = [sys.executable, "-c", worker_code, str(ready), mode]
    log = tmp_path / "worker.log"
    if mode == "interrupt":
        caller = (
            f"import sys; sys.path.insert(0, {str(PARENT.parent)!r})\n"
            "from test_ep import _run_worker\n"
            "import os; from pathlib import Path\n"
            f"try: _run_worker({command!r}, os.environ, 10, Path({str(log)!r}), grace=0.2)\n"
            "except KeyboardInterrupt: sys.exit(130)"
        )
        with subprocess.Popen([sys.executable, "-c", caller]) as launcher:
            try:
                for _ in range(400):
                    if ready.exists() and ready.read_text():
                        break
                    time.sleep(0.01)
                else:
                    pytest.fail("Synthetic rank never started")
                launcher.send_signal(signal.SIGINT)
                assert launcher.wait(timeout=5) == status
            finally:
                if launcher.poll() is None:
                    launcher.kill()
    else:
        assert ep._run_worker(command, os.environ, 2, log, grace=0.2) == status
    if mode != "exit":
        expected = "EP worker timed out" if mode == "timeout" else "EP launcher interrupted"
        assert expected in log.read_text()
    with pytest.raises(ProcessLookupError):
        os.kill(int(ready.read_text()), 0)
    assert unrelated.poll() is None
