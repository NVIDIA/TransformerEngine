# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Smoke tests for CUDA wheel discovery without requiring an installed toolkit."""

import importlib.util
import os
from pathlib import Path
import sys
from unittest.mock import Mock, call

import pytest

_ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(name="wheel_environment")
def _wheel_environment(tmp_path, monkeypatch):
    """Isolate the current purelib from a second Python package location."""
    overlay = tmp_path / "overlay"
    overlay.mkdir()
    base = tmp_path / "project"
    base.mkdir()

    # Load the actual common module using its existing build-time guard.
    monkeypatch.setenv("NVTE_PROJECT_BUILDING", "1")
    monkeypatch.setenv("NVTE_RELEASE_BUILD", "0")
    spec = importlib.util.spec_from_file_location(
        "_te_common_under_test", _ROOT / "transformer_engine" / "common" / "__init__.py"
    )
    common = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(common)

    # Constrain metadata resolution to this test's interpreter search roots.
    monkeypatch.setattr(sys, "path", [str(overlay), str(base)])
    monkeypatch.setattr(common.sysconfig, "get_path", lambda name: str(overlay))
    monkeypatch.setattr(common.platform, "system", lambda: "Linux")
    load = Mock()
    monkeypatch.setattr(common.ctypes, "CDLL", load)
    return common, overlay, base, load


def _install(root, dist_name, files):
    """Write a minimal installed wheel's metadata and file records."""
    dist_info = root / (dist_name.replace("-", "_") + "-1.0.dist-info")
    dist_info.mkdir()
    (dist_info / "METADATA").write_text(f"Name: {dist_name}\nVersion: 1.0\n", encoding="utf-8")
    rows = []
    for relative in files:
        file = root / relative
        file.parent.mkdir(parents=True, exist_ok=True)
        file.touch()
        rows.append(f"{relative},,\n")
    (dist_info / "RECORD").write_text("".join(rows), encoding="utf-8")


@pytest.mark.parametrize(
    "name,distribution,filenames",
    [
        (
            "cudnn",
            "nvidia-cudnn-cu13",
            (
                "nvidia/cu13/cudnn/lib/libcudnn.so.9",
                "nvidia/cu13/cudnn/lib/libcudnn_graph.so.9",
            ),
        ),
        ("curand", "nvidia-curand", ("nvidia/cu13/lib/libcurand.so.10",)),
        ("nvrtc", "nvidia-cuda-nvrtc-cu12", ("nvidia/cuda_nvrtc/lib/libnvrtc.so.12",)),
    ],
)
def test_find_versioned_libraries_in_wheel_outside_purelib(
    wheel_environment, name, distribution, filenames
):
    """Load libraries listed in the base environment wheel."""
    common, _, base, load = wheel_environment
    _install(base, distribution, filenames)

    found, handles = common._load_cuda_library_from_python(name, strict=True)

    assert found and len(handles) == len(filenames)
    assert load.call_args_list == [
        call(os.fspath(base / filename), mode=common.ctypes.RTLD_GLOBAL) for filename in filenames
    ]


def test_existing_purelib_selection_is_unchanged(wheel_environment):
    """Prefer the overlay when it contains a matching library."""
    common, overlay, base, load = wheel_environment
    preferred = "nvidia/cu13/cudnn/lib/libcudnn.so.9"
    other_layout = "nvidia/cudnn/lib/libcudnn.so.9"
    _install(base, "nvidia-cudnn-cu13", (preferred,))
    for filename in (preferred, other_layout):
        path = overlay / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()

    found, handles = common._load_cuda_library_from_python("cudnn", strict=True)

    assert found and len(handles) == 1
    load.assert_called_once_with(os.fspath(overlay / preferred), mode=common.ctypes.RTLD_GLOBAL)


def test_missing_wheel_preserves_not_found_and_strict_error(wheel_environment):
    """Preserve optional and required lookup behavior."""
    common, _, _, load = wheel_environment
    assert common._load_cuda_library_from_python("curand") == (False, [])
    with pytest.raises(RuntimeError, match="curand shared object not found"):
        common._load_cuda_library_from_python("curand", strict=True)
    load.assert_not_called()


def test_non_linux_does_not_change_wheel_fallback(wheel_environment, monkeypatch):
    """Limit metadata fallback to Linux."""
    common, _, base, load = wheel_environment
    monkeypatch.setattr(common.platform, "system", lambda: "Windows")
    _install(base, "nvidia-cudnn-cu13", ("nvidia/cu13/cudnn/lib/libcudnn.dll.9",))
    assert common._load_cuda_library_from_python("cudnn") == (False, [])
    load.assert_not_called()


def test_files_not_recorded_by_the_wheel_are_skipped(wheel_environment):
    """Ignore unrecorded shared objects."""
    common, _, base, load = wheel_environment
    _install(base, "nvidia-cudnn-cu13", ("nvidia/cu13/cudnn/lib/libcudnn.so.9",))
    unrecorded = base / "nvidia/cu13/cudnn/lib/libcudnn_graph.so.9"
    unrecorded.touch()
    found, handles = common._load_cuda_library_from_python("cudnn", strict=True)
    assert found and len(handles) == 1
    load.assert_called_once_with(
        os.fspath(base / "nvidia/cu13/cudnn/lib/libcudnn.so.9"), mode=common.ctypes.RTLD_GLOBAL
    )


def test_missing_recorded_files_do_not_mask_next_installed_wheel(wheel_environment):
    """Skip stale records and try the next distribution."""
    common, _, base, load = wheel_environment
    target = "nvidia/cu13/lib/libcurand.so.10"
    fallback = "nvidia/curand/lib/libcurand.so.10"
    _install(base, "nvidia-curand", (target,))
    (base / target).unlink()
    _install(base, "nvidia-curand-cu12", (fallback,))
    found, handles = common._load_cuda_library_from_python("curand", strict=True)
    assert found and len(handles) == 1
    load.assert_called_once_with(os.fspath(base / fallback), mode=common.ctypes.RTLD_GLOBAL)
