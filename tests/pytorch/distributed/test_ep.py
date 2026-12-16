# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.
"""Pytest driver — spawns run_ep.py under torchrun and asserts the suite passed."""

import os
import re
import subprocess
from pathlib import Path

import pytest
import torch

TEST_ROOT = Path(__file__).parent.resolve()
WORKER = TEST_ROOT / "run_ep.py"
LAUNCHER = TEST_ROOT / "run_test_ep.sh"


def _launcher_budget_s(per_pass_s: int) -> int:
    """Return the timeout budget for the selected passes, in seconds."""
    proc = subprocess.run(
        ["bash", str(LAUNCHER)],
        env={**os.environ, "TEST_TIMEOUT_S": str(per_pass_s), "NVTE_TEST_EP_PRINT_BUDGET": "1"},
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    assert proc.returncode == 0, f"EP launcher budget probe failed (rc={proc.returncode})"
    match = re.search(r"^EP_TEST_BUDGET_S=(\d+)$", proc.stdout, re.MULTILINE)
    assert match, "EP launcher did not report its budget"
    budget = int(match.group(1))
    if budget == 0:
        lines = proc.stdout.strip().splitlines()
        pytest.skip(lines[0] if lines else "the EP launcher skipped itself")
    return budget


@pytest.mark.skipif(torch.cuda.device_count() < 4, reason="EP requires >= 4 GPUs")
def test_multi_process_ep():
    """Launch the EP unit-test suite across all visible GPUs.

    Per-pass timeout stays short so a hang on any rank surfaces fast; the outer
    pytest budget is the sum of the per-pass timeouts the launcher selects.
    """
    per_pass_s = int(os.environ.get("NVTE_TEST_EP_TIMEOUT_S", "180"))
    outer_s = _launcher_budget_s(per_pass_s) + 60
    proc = subprocess.run(
        ["bash", str(LAUNCHER)],
        env={**os.environ, "KEEP_EP_LOGS": "1", "TEST_TIMEOUT_S": str(per_pass_s)},
        timeout=outer_s,
        check=False,
    )
    assert proc.returncode == 0, f"EP test suite failed (rc={proc.returncode})"
