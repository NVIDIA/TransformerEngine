# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.
"""The cuDNN floor must reject older runtimes and stay consistent across its declarations.

``MIN_CUDNN_VERSION`` is one of three copies of the same number: the C++ build asserts
against ``kMinCudnnVersion`` in ``cudnn_min_version.h`` and the CMake configure step
rejects old headers using a literal in ``cuDNN.cmake``. CI always runs a recent cuDNN,
so neither the runtime rejection nor the agreement between those copies is otherwise
exercised.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Tuple

import pytest

from transformer_engine.common import (
    MIN_CUDNN_VERSION,
    check_cudnn_version,
    decode_cudnn_version,
)

_ROOT = Path(__file__).resolve().parents[2]
_HEADER = _ROOT / "transformer_engine" / "common" / "cudnn_min_version.h"
_CMAKE = _ROOT / "transformer_engine" / "common" / "cmake" / "cuDNN.cmake"


def _encode(version: Tuple[int, int, int]) -> int:
    """Encode (major, minor, patch) the way cudnnGetVersion() reports it."""
    major, minor, patch = version
    return major * (1000 if major < 9 else 10000) + minor * 100 + patch


@pytest.mark.parametrize("version", ((8, 9, 7), (9, 12, 0), (9, 18, 0)))
def test_check_cudnn_version_rejects_older_runtimes(version):
    with pytest.raises(RuntimeError, match="requires cuDNN"):
        check_cudnn_version(_encode(version))


@pytest.mark.parametrize("version", (MIN_CUDNN_VERSION, (9, 19, 0), (10, 0, 0)))
def test_check_cudnn_version_accepts_supported_runtimes(version):
    check_cudnn_version(_encode(version))


@pytest.mark.parametrize("version", ((8, 9, 7), (9, 18, 1), (9, 27, 0)))
def test_decode_cudnn_version_round_trips(version):
    assert decode_cudnn_version(_encode(version)) == version


@pytest.mark.skipif(not _HEADER.is_file(), reason="Source tree is not available.")
def test_header_floor_matches_python_floor():
    match = re.search(r"kMinCudnnVersion\s*=\s*(\d+)", _HEADER.read_text())
    assert match is not None, f"Could not find kMinCudnnVersion in {_HEADER}."
    assert decode_cudnn_version(int(match.group(1))) == MIN_CUDNN_VERSION


@pytest.mark.skipif(not _CMAKE.is_file(), reason="Source tree is not available.")
def test_cmake_floor_matches_python_floor():
    match = re.search(r"CUDNN_VERSION\s+VERSION_LESS\s+\"([\d.]+)\"", _CMAKE.read_text())
    assert match is not None, f"Could not find the version guard in {_CMAKE}."
    assert tuple(int(part) for part in match.group(1).split(".")) == MIN_CUDNN_VERSION
