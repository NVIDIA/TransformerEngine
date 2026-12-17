# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.
"""Case environments and rank results for the distributed EP tests."""

import gc
import json
import os
import sys
import time
import traceback
import unittest

_FLAGS = "ZERO_COPY EAGER OVERFLOW MXFP8_PASS FUSED_PREPARE_DISPATCH OVERLAP DTYPE_PASS".split()
CLASSIC = "classic_pg"


def _case(*flags, **overrides):
    env = {f"NVTE_EP_{flag}": str(int(flag in flags)) for flag in _FLAGS}
    env["NVTE_EP_MAX_TOKEN_DTYPE"] = "bfloat16"
    env.update(overrides)
    return env


def _overlap(*flags, **overrides):
    return _case("MXFP8_PASS", "OVERLAP", *flags, **overrides)


CASES = {
    CLASSIC: _case(TORCH_DIST_USE_NCCL2="0"),
    "default": _case(),
    "zero_copy": _case("ZERO_COPY"),
    "eager": _case("EAGER"),
    "overflow": _case("OVERFLOW"),
    "dtypes": _case("DTYPE_PASS", NVTE_EP_MAX_TOKEN_DTYPE="float32"),
    "mxfp8": _case("MXFP8_PASS"),
    "mxfp8_zero_copy": _case("MXFP8_PASS", "ZERO_COPY"),
    "mxfp8_eager": _case("MXFP8_PASS", "EAGER"),
    "fused": _case("FUSED_PREPARE_DISPATCH"),
    "fused_overflow": _case("FUSED_PREPARE_DISPATCH", "OVERFLOW"),
    "fused_mxfp8": _case("FUSED_PREPARE_DISPATCH", "MXFP8_PASS"),
    "overlap": _overlap(),
    "overlap_eager": _overlap("EAGER"),
    "overlap_overflow": _overlap("OVERFLOW"),
    "overlap_split": _overlap(NVTE_EP_OVERLAP_CONFIG="256", NVTE_EP_COMM_SMS="12,20,24,16"),
    "overlap_h1536": _overlap(NVTE_EP_OVERLAP_CONFIG="1024", NVTE_EP_HIDDEN_DIM="1536"),
    "overlap_deterministic": _overlap(
        NVTE_EP_DETERMINISTIC="1", NVTE_EP_TEST_FILTER="test_moe_overlap_op_bitwise"
    ),
    "overlap_sm_env": _overlap(
        NCCL_EP_DISPATCH_SMS="16", NVTE_EP_TEST_FILTER="test_moe_overlap_rejects_sm_env"
    ),
}
_OWNED = set().union(*CASES.values(), {"NVTE_MOE_OVERLAP"}) - {"TORCH_DIST_USE_NCCL2"}


def is_overlap(case):
    return CASES[case]["NVTE_EP_OVERLAP"] == "1"


def _restore_env(env):
    for key, value in env.items():
        if value is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = value


class _CaseResult(unittest.TextTestResult):
    successful = 0

    def addSuccess(self, test):
        super().addSuccess(test)
        self.successful += 1

    def addSubTest(self, test, subtest, err):
        super().addSubTest(test, subtest, err)
        self.successful += err is None


def _run_suite(classes):
    loader = unittest.TestLoader()
    prefix = os.environ.get("NVTE_EP_TEST_FILTER")
    loader.testMethodPrefix = prefix or "test"
    suite = unittest.TestSuite(loader.loadTestsFromTestCase(cls) for cls in classes)
    result = unittest.TextTestRunner(stream=sys.stdout, verbosity=2, resultclass=_CaseResult).run(
        suite
    )
    if not result.wasSuccessful():
        return "fail", result.successful, "EP unittest failure"
    if result.successful:
        return "pass", result.successful, ""
    if result.skipped:
        return "skip", 0, result.skipped[0][1] or "All EP tests skipped"
    if prefix and prefix != "test" and result.testsRun == 0:
        return "skip", 0, f"No EP tests match {prefix!r}"
    return "fail", 0, "Missing EP test execution evidence"


def result_path(directory, ordinal, rank):
    return directory / f"{ordinal}-{rank}.json"


def run_cases(directory, names, classes, fixture, configure, finalize, active, *, cuda):
    """Run fresh suites on the initialized process groups."""
    import torch
    import torch.distributed as dist

    original = {key: os.environ.get(key) for key in _OWNED}
    rng = torch.get_rng_state()
    cuda_rng = torch.cuda.get_rng_state() if cuda else None
    deterministic = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    control = dist.new_group(backend="gloo")
    rank = dist.get_rank()
    health = [None] * dist.get_world_size()

    for ordinal, case in enumerate(names):
        print(f"EP case {ordinal} [{case}]", flush=True)
        _restore_env(original)
        os.environ.update(CASES[case])
        if not is_overlap(case):
            os.environ.pop("NVTE_MOE_OVERLAP", None)
        torch.set_rng_state(rng)
        torch.use_deterministic_algorithms(deterministic, warn_only=warn_only)
        if cuda:
            torch.cuda.set_rng_state(cuda_rng)
        configure()
        status, successes, reason = _run_suite(classes)
        bootstrap = fixture.bootstrap
        if (bootstrap != "attempted" and active() != (bootstrap == "complete")) or (
            status == "pass" and bootstrap != "complete"
        ):
            status, reason = "fail", "EP activity disagrees with bootstrap state"
        clean = status != "fail" and bootstrap != "attempted"
        if clean:
            gc.collect()
            if cuda:
                torch.cuda.synchronize()
        dist.all_gather_object(health, (status, bootstrap), group=control)
        if any(peer != health[0] for peer in health):
            status, reason, clean = "fail", "EP ranks disagree on outcome or bootstrap", False
        if clean:
            try:
                if bootstrap == "complete":
                    finalize()
                if active():
                    raise RuntimeError("EP remains active after cleanup")
                fixture.clear()
            except Exception as exc:  # pylint: disable=broad-exception-caught
                traceback.print_exc()
                status, reason, clean = "fail", f"EP cleanup failed: {exc}", False

        path = result_path(directory, ordinal, rank)
        staged = path.with_suffix(".tmp")
        staged.write_text(
            json.dumps([case, status, successes, reason, clean, time.monotonic()]), encoding="utf-8"
        )
        staged.replace(path)
        if status == "fail":
            print(reason, file=sys.stderr, flush=True)
            return False
        dist.barrier(group=control)
        if not clean:
            return False

    dist.destroy_process_group(control)
    return True


def worker_main(main):
    """Exit unhealthy ranks without running native atexit callbacks."""
    try:
        if main():
            return
    except BaseException:  # pylint: disable=broad-exception-caught
        traceback.print_exc()
    try:
        sys.stdout.flush()
        sys.stderr.flush()
    finally:
        os._exit(1)
