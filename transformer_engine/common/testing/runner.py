# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.
"""Case-execution engine: drives a Case's setup/evaluate/reference/verify cycle."""

from __future__ import annotations

import os
import time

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


def run_correctness(case: Case) -> None:
    """Run one setup/evaluate/reference/verify cycle with no timing."""
    current = launch()
    state = (
        case.dist_init(
            current.rank, current.world_size, current.coordinator_addr, current.coordinator_port
        )
        if case.dist_init is not None
        else None
    )
    try:
        state = case.setup(state)
        try:
            if case.reference is None:
                # Still synchronized: this is the only place an async CUDA fault in
                # ``evaluate`` becomes an error attributable to this test.
                synchronize(case.evaluate(state))
            else:
                _verify_once(case, state)
        except CaseSkip as exc:
            raise RuntimeError(
                f"CaseSkip raised after setup() returned: {exc}. Only setup() may skip."
            ) from exc
    finally:
        if case.dist_clean is not None:
            case.dist_clean(state)


def _verify_once(case, state) -> None:
    """Evaluate once and check it against the reference."""
    actual = case.evaluate(state)
    # ``synchronize(actual)`` must precede ``reset(state)``: ``actual`` may alias
    # ``state``, so an eager ``reset`` would race with in-flight ``evaluate`` work.
    # ``reset`` must precede ``reference`` so it sees unmutated state.
    synchronize(actual)
    if case.reset is not None:
        case.reset(state)
    expected = case.reference(state)
    synchronize(expected)
    case.verify(actual, expected)


def run_benchmark_point(case, settings, pyfuncitem, profile_now) -> list[dict]:
    """Gate once on correctness, then time evaluate and optionally reference, and profile
    them right after if ``profile_now``."""
    current = launch()
    state = (
        case.dist_init(
            current.rank, current.world_size, current.coordinator_addr, current.coordinator_port
        )
        if case.dist_init is not None
        else None
    )
    try:
        precondition_verified = False
        if case.reference is not None:
            # The gate owns this setup; _time_variant does its own. Without a reference
            # there is nothing to gate, so no setup happens here at all.
            state = case.setup(state)
            try:
                _verify_once(case, state)
            except CaseSkip as exc:
                raise RuntimeError(
                    f"CaseSkip raised after setup() returned: {exc}. Only setup() may skip."
                ) from exc
            precondition_verified = True
            # Release the gate's test data before _time_variant calls setup() again.
            if case.reset is not None:
                case.reset(state)

        variants = [("evaluation", case.evaluate)]
        if case.reference is not None and case.time_reference and not settings["no_reference"]:
            variants.insert(0, ("reference", case.reference))

        # A case needing reset between calls cannot be batched: inner iterations are
        # submitted back to back with no chance to reset, so timings would average over
        # drifting state.
        batchable = case.batchable and case.reset is None
        inner = settings["inner_iterations"] if batchable else 1
        records = []
        for name, function in variants:
            record, state = _time_variant(
                case,
                settings,
                pyfuncitem,
                name,
                function,
                inner,
                batchable,
                precondition_verified,
                state,
            )
            records.append(record)
        if profile_now:
            state = profile_point(case, settings, records, state)
        return records
    finally:
        if case.dist_clean is not None:
            case.dist_clean(state)


def _time_variant(
    case,
    settings,
    pyfuncitem,
    variant,
    function,
    inner,
    batchable,
    precondition_verified,
    state,
):
    """Warm up, then time ``function``, and return its record alongside the state."""
    record = _base_record(pyfuncitem, variant, precondition_verified)
    state = case.setup(state)
    for _ in range(settings["warmup"]):
        output = function(state)
        synchronize(output)
        if case.reset is not None:
            case.reset(state)
    synchronize()

    # The range lets an external profiler (nsys --capture-range=cudaProfilerApi) capture
    # exactly the timed iterations; with none attached it does nothing.
    profiler_start()
    sampler = WallClockSampler(inner)
    samples_ms = []
    start = time.perf_counter()
    while (
        len(samples_ms) < settings["iterations"]
        or time.perf_counter() - start < settings["min_run_time"]
    ):
        # Align ranks outside the measured interval.
        if case.barrier is not None:
            case.barrier(state)
        samples_ms.append(sampler(function, state))
        if case.reset is not None:
            case.reset(state)
            # Finish any device work reset enqueued before the next sample starts its clock.
            synchronize()
    synchronize()
    profiler_stop()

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
    return record, state


def profile_point(case, settings, records, state=None):
    """Profile each timed variant of a point in a pass of its own, adding its kernels to its
    record, and return the state."""
    if external_profiler_attached():
        # In-process CUPTI cannot run under nsys or ncu; they capture the timed loop's
        # profiler range instead.
        for record in records:
            record.update(profiler="external", kernels=None, kernel_trace=None)
        return state
    functions = {"evaluation": case.evaluate, "reference": case.reference}
    for record in records:
        state = case.setup(state)
        record.update(_kernel_fields(case, settings, record, functions[record["variant"]], state))
    return state


def _kernel_fields(case, settings, record, function, state) -> dict:
    """Profile ``function`` and describe the kernels it launched for ``record``."""
    inner = record["inner_iterations"]
    launches = _profile_variant(case, settings, function, inner, state)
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


def _profile_variant(case, settings, function, inner, state) -> list:
    """Repeat the timed loop under CUPTI, attributing to each call the kernels it launched."""
    with KernelCapture() as capture:
        for _ in range(settings["iterations"]):
            if case.barrier is not None:
                case.barrier(state)
                synchronize()
            with capture.window():
                output = None
                for _ in range(inner):
                    output = function(state)
                synchronize(output)
            if case.reset is not None:
                case.reset(state)
                synchronize()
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
