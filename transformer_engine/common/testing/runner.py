# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.
"""Case-execution engine: drives a Case's setup/evaluate/reference/verify cycle."""

from __future__ import annotations

import os
import time
from typing import Any

from .case import Case, CaseSkip, axis_value
from .device import profiler_start, profiler_stop, synchronize
from .distributed import launch
from .profiling import (
    KernelCapture,
    external_profiler_attached,
    kernel_stats,
    trace_filename,
    write_trace,
)
from .timing import TIMING_METHOD, WallClockSampler, timing_stats


def _framework_for(pyfuncitem) -> str:
    """Infer the report's framework label from the test's location under tests/."""
    path = str(pyfuncitem.path)
    if f"{os.sep}jax{os.sep}" in path or path.endswith(f"{os.sep}jax"):
        return "jax"
    return "pytorch"


def run_correctness(case: Case, dist_state: Any = None) -> None:
    """Run one setup/evaluate/reference/verify cycle with no timing."""
    if case.reference is None:
        # Still synchronized: this is the only place an async CUDA fault in
        # ``evaluate`` becomes an error attributable to this test.
        _with_state(case, dist_state, lambda state: synchronize(case.evaluate(state)))
    else:
        _verify_once(case, dist_state)


SETUP_RETURNED_DIST_STATE = (
    "setup returned the dist_init state itself. setup must return a new object that"
    ' references it, e.g. `return {**state, "x": ...}`, so the harness can drop each'
    " setup's state without dropping the process group."
)


def _with_state(case, dist_state, body):
    """Run ``body`` on a state fresh from ``setup``, then tear that state down and drop it."""
    state = case.setup(dist_state)
    try:
        if dist_state is not None and state is dist_state:
            raise RuntimeError(SETUP_RETURNED_DIST_STATE)
        return body(state)
    except CaseSkip as exc:
        raise RuntimeError(
            f"CaseSkip raised after setup() returned: {exc}. Only setup() may skip."
        ) from exc
    finally:
        if case.teardown is not None:
            case.teardown(state)
        del state


def _synchronized(output):
    """Wait for ``output`` and return it."""
    synchronize(output)
    return output


def _verify_once(case, dist_state) -> None:
    """Evaluate and run the reference, each on a state of its own, and compare them before
    the reference's state is torn down."""
    actual = _with_state(case, dist_state, lambda state: _synchronized(case.evaluate(state)))
    _with_state(
        case, dist_state, lambda state: case.verify(actual, _synchronized(case.reference(state)))
    )


def run_benchmark_point(case, settings, pyfuncitem, profile_now, dist_state=None) -> list[dict]:
    """Gate once on correctness, then time evaluate and optionally reference, and profile
    them right after if ``profile_now``."""
    precondition_verified = False
    if case.reference is not None:
        _verify_once(case, dist_state)
        precondition_verified = True

    variants = [("evaluation", case.evaluate)]
    if case.reference is not None and case.time_reference and not settings["no_reference"]:
        variants.insert(0, ("reference", case.reference))

    # A case with a teardown cannot be batched: inner iterations are submitted back to back,
    # with no chance to set up a fresh state for each.
    batchable = case.batchable and case.teardown is None
    inner = settings["inner_iterations"] if batchable else 1
    records = [
        _time_variant(
            case,
            settings,
            pyfuncitem,
            name,
            function,
            inner,
            batchable,
            precondition_verified,
            dist_state,
        )
        for name, function in variants
    ]
    if profile_now:
        profile_point(case, settings, records, dist_state)
    return records


def _each_call(case, dist_state, body):
    """Return ``body(run)``, where ``run(call)`` returns ``call(state)`` on a ready state.

    Without a teardown, every call shares one state set up for the whole of ``body``. With
    one, each call gets a state of its own, torn down after the call.
    """
    if case.teardown is None:
        return _with_state(case, dist_state, lambda state: body(lambda call: call(state)))
    return body(lambda call: _with_state(case, dist_state, lambda state: _ready(call, state)))


def _ready(call, state):
    """Run ``call`` once the device work of ``setup``, and of the last teardown, is done."""
    synchronize()
    return call(state)


def _time_variant(
    case,
    settings,
    pyfuncitem,
    variant,
    function,
    inner,
    batchable,
    precondition_verified,
    dist_state,
):
    """Warm up, then time ``function``, and return its record."""
    record = _base_record(pyfuncitem, variant, precondition_verified)
    samples_ms = _each_call(
        case, dist_state, lambda run: _sample(case, settings, function, inner, run)
    )
    stats = timing_stats(samples_ms)
    record.update(
        {
            "status": "completed",
            "warmup_iterations": settings["warmup"],
            "iterations": len(samples_ms),
            "inner_iterations": inner,
            "batchable": batchable,
            "timing_method": TIMING_METHOD,
            "samples_ms": samples_ms,
            "timing": stats,
            # bytes_moved/flops describe ``evaluate``; the reference almost always moves
            # a different amount, so it gets no derived metrics.
            "metrics": _metrics(case, stats["median_ms"]) if variant == "evaluation" else {},
        }
    )
    return record


def _sample(case, settings, function, inner, run) -> list[float]:
    """Warm up, then take the timed samples, making each call through ``run``."""
    for _ in range(settings["warmup"]):
        run(lambda state: synchronize(function(state)))
    synchronize()
    sampler = WallClockSampler(inner)

    def timed(state):
        # Align ranks outside the measured interval.
        if case.barrier is not None:
            case.barrier(state)
        return sampler(function, state)

    # The range lets an external profiler (nsys --capture-range=cudaProfilerApi) capture
    # exactly the timed iterations; with none attached it does nothing.
    profiler_start()
    samples_ms = []
    start = time.perf_counter()
    while (
        len(samples_ms) < settings["iterations"]
        or time.perf_counter() - start < settings["min_run_time"]
    ):
        samples_ms.append(run(timed))
    synchronize()
    profiler_stop()
    return samples_ms


def profile_point(case, settings, records, dist_state=None) -> None:
    """Profile each timed variant of a point in a pass of its own, adding its kernels to its
    record."""
    if external_profiler_attached():
        # In-process CUPTI cannot run under nsys or ncu; they capture the timed loop's
        # profiler range instead.
        for record in records:
            record.update(profiler="external", kernels=None, kernel_trace=None)
        return
    functions = {"evaluation": case.evaluate, "reference": case.reference}
    for record in records:
        record.update(
            _kernel_fields(case, settings, record, functions[record["variant"]], dist_state)
        )


def _kernel_fields(case, settings, record, function, dist_state) -> dict:
    """Profile ``function`` and describe the kernels it launched for ``record``."""
    inner = record["inner_iterations"]
    launches = _profile_variant(case, settings, function, inner, dist_state)
    if not launches:
        raise RuntimeError(
            f"{record['node_id']}: profiling the {record['variant']} variant captured no GPU"
            " kernel launched by it."
        )
    trace = f"profiles/{trace_filename(record['case_id'], record['variant'], record['rank'])}"
    write_trace(settings["report_dir"] / trace, launches)
    return {
        "profiler": "cupti",
        "kernels": kernel_stats(launches, settings["iterations"] * inner),
        "kernel_trace": trace,
    }


def _profile_variant(case, settings, function, inner, dist_state) -> list:
    """Repeat the timed loop under CUPTI, attributing to each call the kernels it launched."""
    with KernelCapture() as capture:

        def profiled(state):
            if case.barrier is not None:
                case.barrier(state)
                synchronize()
            with capture.window():
                output = None
                for _ in range(inner):
                    output = function(state)
                synchronize(output)

        _each_call(
            case, dist_state, lambda run: [run(profiled) for _ in range(settings["iterations"])]
        )
        return capture.finish()


def _metrics(case, median_ms):
    """Derive bandwidth and FLOPs metrics from the median timing, when available."""
    metrics = {}
    if median_ms > 0:
        if case.bytes_moved is not None:
            metrics["bandwidth_GBps"] = case.bytes_moved / (median_ms / 1.0e3) / 1.0e9
        if case.flops is not None:
            metrics["tflops"] = case.flops / (median_ms / 1.0e3) / 1.0e12
    return metrics


def _base_record(pyfuncitem, variant, precondition_verified):
    """Build the record fields that are known before timing runs."""
    params = {name: axis_value(v) for name, v in pyfuncitem.callspec.params.items()}
    # world_size is workload identity and rides in params; rank is a separate field.
    current = launch()
    world = None if current is None else current.world_size
    if world is not None:
        declared = params.get("world_size")
        if declared is not None and declared != world:
            raise ValueError(
                f"{pyfuncitem.nodeid} parametrizes world_size={declared} but is running on"
                f" {world} ranks, so its case_id would not describe what ran."
            )
        params["world_size"] = world
    return {
        "schema_version": "benchmark_record/v1",
        "status": "pending",
        "variant": variant,
        "framework": _framework_for(pyfuncitem),
        "case_id": case_id_for(pyfuncitem, params),
        "component": pyfuncitem.module.__name__.rsplit(".", maxsplit=1)[-1],
        "operation": pyfuncitem.originalname,
        "params": params,
        "node_id": pyfuncitem.nodeid,
        "rank": None if current is None else current.rank,
        "world_size": world,
        "precondition_verified": precondition_verified,
        # Filled by profile_point once the point's process has finished all its timing.
        "profiler": None,
        "kernels": None,
        "kernel_trace": None,
        "tags": [],
        "unit_test": pyfuncitem.nodeid,
        "source": pyfuncitem.module.__name__,
        "regression_threshold": None,
    }


def case_id_for(pyfuncitem, params) -> str:
    """Build a record's stable identity from its module, class, test function and sorted axes."""
    axes = ".".join(f"{name}{axis_value(params[name])}" for name in sorted(params))
    scope = [pyfuncitem.module.__name__]
    if pyfuncitem.cls is not None:
        scope.append(pyfuncitem.cls.__qualname__)
    return ".".join(scope + [pyfuncitem.originalname, axes])
