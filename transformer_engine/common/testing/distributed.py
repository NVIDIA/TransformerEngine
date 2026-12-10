# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.
"""Distributed execution context for a rank spawned by the benchmarkable harness."""

from __future__ import annotations

import json
import os
import pathlib
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from typing import NamedTuple

from .decorator import MODE_BENCHMARK

#: Characters kept from the end of each of a rank's captured streams.
_OUTPUT_TAIL_CHARS = 4000
_POLL_INTERVAL_S = 0.05
_KILL_GRACE_S = 10.0

#: Set by the harness on each rank it spawns, to the test function whose points it runs.
LAUNCH_ENV = "NVTE_BENCHMARK_DIST_LAUNCH"
#: Set on each spawned rank to the file it reports the progress of its points to.
PROGRESS_ENV = "NVTE_BENCHMARK_DIST_PROGRESS"


class Launch(NamedTuple):
    """The launch a spawned rank belongs to."""

    function_key: str
    rank: int
    world_size: int
    coordinator_addr: str
    coordinator_port: int
    progress_path: str


def launch() -> Launch | None:
    """This rank's launch, or ``None`` when the harness did not spawn this process."""
    key = os.environ.get(LAUNCH_ENV)
    if key is None:
        return None
    return Launch(
        key,
        int(os.environ["RANK"]),
        int(os.environ["WORLD_SIZE"]),
        os.environ["MASTER_ADDR"],
        int(os.environ["MASTER_PORT"]),
        os.environ[PROGRESS_ENV],
    )


def function_key(item) -> str:
    """The test function ``item`` is a parameter value of: its node ID without parameters."""
    return f"{item.parent.nodeid}::{getattr(item, 'originalname', item.name)}"


def write_progress(path, nodeid, event, outcome=None, reason="", records=None) -> None:
    """Append one line about a point to a rank's progress file, which the parent reads while
    the rank runs."""
    line = {
        "nodeid": nodeid,
        "event": event,
        "time": time.time(),
        "outcome": outcome,
        "reason": reason[-_OUTPUT_TAIL_CHARS:],
        "records": records or [],
    }
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(line) + "\n")


def _primary_address() -> str:
    """This host's outward-facing address, falling back to loopback."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
            probe.connect(("8.8.8.8", 80))
            return probe.getsockname()[0]
    except OSError:
        return "127.0.0.1"


def _free_port() -> int:
    """A port the OS picks and has just confirmed free."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(("", 0))
        return probe.getsockname()[1]


def _child_command(nodeids_path, settings, report_dir) -> list[str]:
    """Build the pytest invocation one rank runs: exactly the points listed in
    ``nodeids_path``, in order."""
    cmd = [
        sys.executable,
        "-m",
        "pytest",
        # A file rather than arguments, so no number of points can exceed the argv limit.
        f"@{nodeids_path}",
        "-q",
        # Ranks run concurrently against one cache directory otherwise.
        "-p",
        "no:cacheprovider",
        # A failed point can leave collectives unmatched or the device unusable, so a rank
        # stops there and the parent relaunches what remains.
        "--maxfail=1",
        # The parent applies the test's xfail marks to the outcome the ranks report.
        "--runxfail",
    ]
    if settings["mode"] == MODE_BENCHMARK:
        cmd += [
            "--nvte-benchmark",
            "--nvte-benchmark-iterations",
            str(settings["iterations"]),
            "--nvte-benchmark-warmup",
            str(settings["warmup"]),
            "--nvte-benchmark-inner-iterations",
            str(settings["inner_iterations"]),
            "--nvte-benchmark-min-run-time",
            str(settings["min_run_time"]),
            "--nvte-benchmark-report-dir",
            str(report_dir),
        ]
        if settings["no_reference"]:
            cmd.append("--nvte-benchmark-no-reference")
    return cmd


def _child_env(parent_env, rank_index, world, endpoint, key, progress_path) -> dict[str, str]:
    """Build a rank's environment: the launch marker and progress file, plus the standard
    ``env://`` names."""
    address, port = endpoint
    env = dict(parent_env)
    env[LAUNCH_ENV] = key
    env[PROGRESS_ENV] = str(progress_path)
    env["MASTER_ADDR"] = address
    env["MASTER_PORT"] = str(port)
    env["RANK"] = str(rank_index)
    env["WORLD_SIZE"] = str(world)
    env["LOCAL_RANK"] = str(rank_index)
    env["LOCAL_WORLD_SIZE"] = str(world)
    return env


def _harvest(procs, results) -> None:
    """Record the outcome of every rank that has exited."""
    for index, proc in enumerate(procs):
        if index not in results and proc.poll() is not None:
            results[index] = proc.returncode


def _stop_remaining(procs, results) -> set[int]:
    """Stop ranks still running, returning their indices: ``terminate``, then ``kill``
    after a grace period."""
    pending = [i for i in range(len(procs)) if i not in results]
    for index in pending:
        procs[index].terminate()
    for index in pending:
        proc = procs[index]
        try:
            proc.wait(timeout=_KILL_GRACE_S)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        results[index] = proc.returncode
    return set(pending)


class _RankProgress:
    """What the parent has read so far of one rank's progress file."""

    def __init__(self, path):
        self.path = path
        self._offset = 0
        #: Lines read so far; the launch moves on whenever every rank's count grows.
        self.lines = 0
        #: Each finished point's finish line, and the order the points finished in.
        self.finished = {}
        self.order = []
        #: The point this rank started last, while it has not finished it.
        self.current = None

    def update(self) -> None:
        """Read the lines the rank has completed since the last call."""
        if not self.path.exists():
            return
        with self.path.open("rb") as handle:
            handle.seek(self._offset)
            data = handle.read()
        # A line still being written has no newline yet; it is read once complete.
        complete = data[: data.rfind(b"\n") + 1]
        self._offset += len(complete)
        for raw in complete.splitlines():
            line = json.loads(raw)
            self.lines += 1
            if line["event"] == "start":
                self.current = line["nodeid"]
            else:
                self.finished[line["nodeid"]] = line
                self.order.append(line["nodeid"])
                self.current = None


def _disagrees(nodeid, progress) -> bool:
    """Whether ranks that finished ``nodeid`` report different outcomes for it."""
    return (
        len({rank.finished[nodeid]["outcome"] for rank in progress if nodeid in rank.finished}) > 1
    )


def _supervise(procs, results, progress, timeout) -> tuple[str | None, set[int]]:
    """Wait for every rank, stopping them all once one fails, the ranks disagree on a point,
    or ``timeout`` passes without every rank moving on; return why the launch stopped, or
    ``None``, alongside the ranks the harness stopped."""
    deadline = time.monotonic() + timeout
    steps = 0
    stop = None
    while len(results) < len(procs):
        _harvest(procs, results)
        for rank in progress:
            rank.update()
        finished = [line for rank in progress for line in rank.finished.values()]
        if any(returncode != 0 for returncode in results.values()):
            stop = "exit"
        elif any(line["outcome"] == "failed" for line in finished):
            # Stop now rather than when the rank exits: its peers may be blocked in a
            # collective the failed point never reached.
            stop = "failed"
        elif any(_disagrees(line["nodeid"], progress) for line in finished):
            stop = "diverged"
        elif min(rank.lines for rank in progress) > steps:
            steps = min(rank.lines for rank in progress)
            deadline = time.monotonic() + timeout
        elif time.monotonic() > deadline:
            stop = "timeout"
        if stop is not None:
            break
        time.sleep(_POLL_INTERVAL_S)
    stopped = _stop_remaining(procs, results)
    for rank in progress:
        rank.update()
    return stop, stopped


def _rank_output(log_dir, index) -> str:
    """One rank's captured streams, bounded to the last ``_OUTPUT_TAIL_CHARS`` of each."""
    text = []
    for stream in ("stdout", "stderr"):
        path = log_dir / f"rank{index}.{stream}"
        body = path.read_text(errors="replace") if path.exists() else ""
        text.append(f"\n--- rank {index} {stream} (last {_OUTPUT_TAIL_CHARS} chars) ---\n")
        text.append(body[-_OUTPUT_TAIL_CHARS:])
    return "".join(text)


class PointResult(NamedTuple):
    """How one point of a launch ended: ``passed``, ``skipped`` or ``failed``; ``elsewhere``
    when it belongs to another launch; ``unfinished`` when it must be launched again."""

    outcome: str
    reason: str
    records: list


def _outcomes(nodeid, progress) -> str:
    """Each rank's outcome for ``nodeid``, as one phrase."""
    return ", ".join(
        (
            f"rank {i} {rank.finished[nodeid]['outcome']}"
            if nodeid in rank.finished
            else f"rank {i} did not finish it"
        )
        for i, rank in enumerate(progress)
    )


def _culprit(nodeids, progress, stop, stop_message) -> tuple[str | None, str]:
    """The point a failed launch is blamed on, and why, or ``None`` when no point is."""
    for nodeid in nodeids:
        lines = [rank.finished.get(nodeid) for rank in progress]
        failed = [(i, line) for i, line in enumerate(lines) if line and line["outcome"] == "failed"]
        if failed:
            details = "".join(f"\n--- rank {i} ---\n{line['reason']}" for i, line in failed)
            return nodeid, f"This point failed ({_outcomes(nodeid, progress)}).{details}"
    for nodeid in nodeids:
        if _disagrees(nodeid, progress):
            return (
                nodeid,
                (
                    f"The ranks disagreed on this point ({_outcomes(nodeid, progress)}). A"
                    " collective test must reach the same outcome on every rank, so a CaseSkip"
                    " must fire on every rank or none."
                ),
            )
    if stop in ("exit", "timeout"):
        stuck = {rank.current for rank in progress if rank.current is not None}
        for nodeid in nodeids:
            if nodeid in stuck:
                return nodeid, stop_message
    return None, ""


def _after(nodeid, culprit, progress) -> bool:
    """Whether some rank finished ``nodeid`` after ``culprit``, when its collectives may have
    paired with another point's."""
    return any(
        nodeid in rank.finished
        and culprit in rank.finished
        and rank.order.index(nodeid) > rank.order.index(culprit)
        for rank in progress
    )


def _resolve(nodeids, progress, stop, stop_message, world, output) -> dict[str, PointResult]:
    """Decide how each point of a finished launch ended. ``nodeids[0]`` is the launch's trigger."""
    unfinished = PointResult("unfinished", "", [])
    if stop is not None and not any(rank.lines for rank in progress):
        # Nothing ran, so nothing is known about any one point: a single point is blamed,
        # and a batch is retried with its trigger alone.
        if len(nodeids) == 1:
            return {nodeids[0]: PointResult("failed", stop_message + output, [])}
        return dict.fromkeys(nodeids, unfinished)

    culprit, reason = _culprit(nodeids, progress, stop, stop_message)
    results = {}
    for nodeid in nodeids:
        lines = [rank.finished.get(nodeid) for rank in progress]
        if nodeid == culprit:
            results[nodeid] = PointResult("failed", reason + output, [])
        elif culprit is not None and _after(nodeid, culprit, progress):
            results[nodeid] = unfinished
        elif all(lines) and len({line["outcome"] for line in lines}) == 1:
            outcome = lines[0]["outcome"]
            records = [record for line in lines for record in line["records"]]
            results[nodeid] = PointResult(outcome, lines[0]["reason"], records)
        elif stop is None:
            missing = [i for i, line in enumerate(lines) if line is None]
            results[nodeid] = PointResult(
                "failed", f"rank(s) {missing} exited without running this point.{output}", []
            )
        else:
            results[nodeid] = unfinished

    trigger = nodeids[0]
    if stop is not None and culprit is None:
        results[trigger] = PointResult(
            "failed", f"The launch failed outside any of its points. {stop_message}{output}", []
        )
    elif results[trigger].outcome == "elsewhere":
        results[trigger] = PointResult(
            "failed",
            f"This point was launched on {world} rank(s), but each rank built its Case without"
            " dist_init or with another num_gpus. Neither may depend on the process that builds"
            f" the Case.{output}",
            [],
        )
    return results


def _copy_traces(results, report_root, report_dir) -> None:
    """Copy the kernel traces of every passed point's records into ``report_dir``, where the
    records' paths point."""
    for result in results.values():
        if result.outcome != "passed":
            continue
        for record in result.records:
            if record.get("kernel_trace"):
                target = report_dir / record["kernel_trace"]
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(report_root / f"rank{record['rank']}" / record["kernel_trace"], target)


def run_across_ranks(items, case, settings) -> dict[str, PointResult]:
    """Run ``items``, points of one test function, in one launch across ``case.num_gpus``
    ranks, and return how each ended, by node ID. ``items[0]`` is the point the launch is for.

    Each rank is one pytest session over the listed points.
    """
    nodeids = [item.nodeid for item in items]
    world = case.num_gpus
    with tempfile.TemporaryDirectory(prefix=f"nvte-benchmark-{os.getpid()}-") as workdir:
        work = pathlib.Path(workdir)
        reports = work / "reports"
        reports.mkdir()
        (work / "nodeids.txt").write_text("\n".join(nodeids) + "\n", encoding="utf-8")
        endpoint = (_primary_address(), _free_port())
        progress = [_RankProgress(work / f"rank{index}.progress") for index in range(world)]
        procs, streams, results = [], [], {}
        try:
            for index in range(world):
                # Files, not pipes: nothing drains a running rank.
                out = (work / f"rank{index}.stdout").open("w", encoding="utf-8")
                err = (work / f"rank{index}.stderr").open("w", encoding="utf-8")
                streams += [out, err]
                procs.append(
                    subprocess.Popen(  # pylint: disable=consider-using-with
                        _child_command(work / "nodeids.txt", settings, reports / f"rank{index}"),
                        env=_child_env(
                            os.environ,
                            index,
                            world,
                            endpoint,
                            function_key(items[0]),
                            progress[index].path,
                        ),
                        cwd=str(items[0].config.rootpath),
                        stdout=out,
                        stderr=err,
                    )
                )
            stop, stopped = _supervise(procs, results, progress, case.timeout)
        finally:
            for proc in procs:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait()
            for stream in streams:
                stream.close()
        if stop == "timeout":
            stop_message = (
                f"Distributed test hit its {case.timeout:g}s per-point budget with rank(s)"
                f" {sorted(stopped)} still running."
            )
        else:
            failed = [i for i, rc in sorted(results.items()) if rc != 0 and i not in stopped]
            stop_message = f"rank(s) {failed} exited with code(s) {[results[i] for i in failed]}."
        # Every rank's output either way: the rank that exits first is often not the one that
        # explains why, and a hang names no culprit at all.
        output = "".join(_rank_output(work, index) for index in sorted(results))
        outcome = _resolve(nodeids, progress, stop, stop_message, world, output)
        if settings["mode"] == MODE_BENCHMARK:
            _copy_traces(outcome, reports, settings["report_dir"])
        return outcome
