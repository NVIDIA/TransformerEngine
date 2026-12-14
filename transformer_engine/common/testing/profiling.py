# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.
"""In-process CUPTI kernel capture for benchmark points."""

from __future__ import annotations

import bisect
from collections import defaultdict
import contextlib
import ctypes
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import statistics
import subprocess
from typing import NamedTuple

#: Set in its target process by nsys (``CUDA_INJECTION64_PATH``) and by ncu.
EXTERNAL_PROFILER_ENV = ("CUDA_INJECTION64_PATH", "NV_NSIGHT_INJECTION_TRANSPORT_TYPE")

_BUFFER_BYTES = 8 << 20
#: Longest trace filename stem kept verbatim; filesystems cap a name at 255 bytes.
_MAX_STEM = 200


def external_profiler_attached() -> bool:
    """Whether an external CUDA profiler such as nsys or ncu is running this process."""
    return any(name in os.environ for name in EXTERNAL_PROFILER_ENV)


def cupti_available() -> bool:
    """Whether cupti-python is installed, checked without importing it."""
    return importlib.util.find_spec("cupti") is not None


class KernelLaunch(NamedTuple):
    """One kernel launch attributed to a call of the function under test."""

    name: str
    start_ns: int
    duration_ns: int
    call: int
    device: int
    stream: int
    grid: tuple[int, int, int]
    block: tuple[int, int, int]


# Filled by CUPTI's buffer-completed callback, which may run on a CUPTI thread.
_kernel_records: list[tuple] = []
_launch_starts: dict[int, int] = {}
_callbacks_registered = False


def _cupti():
    from cupti import cupti  # pylint: disable=import-outside-toplevel

    return cupti


def _buffer_requested():
    return _BUFFER_BYTES, 0


def _buffer_completed(activities) -> None:
    # Copied out at once: the records live in a buffer CUPTI reclaims after this returns.
    kernel_kind = _cupti().ActivityKind.CONCURRENT_KERNEL
    for record in activities:
        if record.kind == kernel_kind:
            _kernel_records.append(
                (
                    record.name,
                    record.start,
                    record.end,
                    record.correlation_id,
                    record.device_id,
                    record.stream_id,
                    (record.grid_x, record.grid_y, record.grid_z),
                    (record.block_x, record.block_y, record.block_z),
                )
            )
        else:
            _launch_starts[record.correlation_id] = record.start


def _dropped_records() -> int:
    dropped = ctypes.c_size_t(0)
    _cupti().activity_get_num_dropped_records(0, 0, ctypes.addressof(dropped))
    return dropped.value


class KernelCapture:
    """Trace kernels with CUPTI, attributing each to the ``window`` that launched it.

    A kernel belongs to a window when the API call that launched it started inside the
    window, on any host thread, so launches from autograd or other dispatch threads count.
    """

    def __init__(self) -> None:
        global _callbacks_registered  # pylint: disable=global-statement
        cupti = _cupti()
        if not _callbacks_registered:
            cupti.activity_register_callbacks(_buffer_requested, _buffer_completed)
            _callbacks_registered = True
        _kernel_records.clear()
        _launch_starts.clear()
        self._kinds = [
            cupti.ActivityKind.CONCURRENT_KERNEL,
            cupti.ActivityKind.RUNTIME,
            cupti.ActivityKind.DRIVER,
        ]
        self._windows: list[tuple[int, int]] = []
        self._dropped_before = _dropped_records()
        self._tracing = True
        for kind in self._kinds:
            cupti.activity_enable(kind)

    def __enter__(self) -> KernelCapture:
        return self

    def __exit__(self, *exc_info) -> None:
        self._stop()

    @contextlib.contextmanager
    def window(self):
        """Mark one call: kernels launched while the block runs are attributed to it."""
        cupti = _cupti()
        start = cupti.get_timestamp()
        try:
            yield
        finally:
            self._windows.append((start, cupti.get_timestamp()))

    def _stop(self) -> None:
        if not self._tracing:
            return
        self._tracing = False
        cupti = _cupti()
        cupti.activity_flush_all(1)
        for kind in self._kinds:
            cupti.activity_disable(kind)

    def finish(self) -> list[KernelLaunch]:
        """Stop tracing and return the attributed launches, ordered by start time."""
        self._stop()
        dropped = _dropped_records() - self._dropped_before
        if dropped:
            raise RuntimeError(
                f"CUPTI dropped {dropped} activity record(s), so the captured kernels are"
                " incomplete."
            )
        starts = [start for start, _ in self._windows]
        attributed = []
        for record in _kernel_records:
            launched = _launch_starts.get(record[3])
            if launched is None:
                continue
            call = bisect.bisect_right(starts, launched) - 1
            if call >= 0 and launched < self._windows[call][1]:
                attributed.append((call, record))
        _kernel_records.clear()
        _launch_starts.clear()
        names = _demangle({record[0] for _, record in attributed})
        launches = [
            KernelLaunch(names[name], start, end - start, call, device, stream, grid, block)
            for call, (name, start, end, _, device, stream, grid, block) in attributed
        ]
        return sorted(launches, key=lambda launch: launch.start_ns)


def _demangle(names: set[str]) -> dict[str, str]:
    """Demangle kernel names with ``c++filt``, keeping them mangled if it is unavailable."""
    ordered = sorted(names)
    try:
        result = subprocess.run(
            ["c++filt"], input="\n".join(ordered), capture_output=True, text=True, check=True
        )
    except (OSError, subprocess.CalledProcessError):
        return {name: name for name in ordered}
    demangled = result.stdout.splitlines()
    if len(demangled) != len(ordered):
        return {name: name for name in ordered}
    return dict(zip(ordered, demangled))


def kernel_stats(launches: list[KernelLaunch], calls: int) -> dict[str, dict]:
    """Per kernel name: geomean duration, launch count, and launches per call."""
    durations = defaultdict(list)
    for launch in launches:
        # A zero duration is below the timer's resolution; geomean needs positive values.
        durations[launch.name].append(max(launch.duration_ns, 1) / 1.0e6)
    return {
        name: {
            "geomean_ms": statistics.geometric_mean(values),
            "launches": len(values),
            "launches_per_call": len(values) / calls,
        }
        for name, values in sorted(durations.items())
    }


def trace_filename(case_id: str, variant: str, rank: int | None) -> str:
    """A single, filesystem-safe file name for one record's trace."""
    stem = re.sub(r"[^A-Za-z0-9._-]", "_", case_id)
    # Replacing characters or truncating can map two case_ids onto one stem.
    if stem != case_id or len(stem) > _MAX_STEM:
        digest = hashlib.sha1(case_id.encode()).hexdigest()[:12]
        stem = f"{stem[:_MAX_STEM - 13]}-{digest}"
    suffix = "" if rank is None else f".rank{rank}"
    return f"{stem}.{variant}{suffix}.trace.json"


def write_trace(path: Path, launches: list[KernelLaunch]) -> None:
    """Write launches as a Chrome trace, which Perfetto opens."""
    events = [
        {
            "name": launch.name,
            "ph": "X",
            "ts": launch.start_ns / 1.0e3,
            "dur": launch.duration_ns / 1.0e3,
            "pid": launch.device,
            "tid": launch.stream,
            "args": {"call": launch.call, "grid": list(launch.grid), "block": list(launch.block)},
        }
        for launch in launches
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump({"traceEvents": events, "displayTimeUnit": "ns"}, handle)
