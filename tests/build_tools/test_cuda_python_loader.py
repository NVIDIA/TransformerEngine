# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Tests for the discovery of CUDA libraries installed as Python packages."""

import sys

import pytest

import transformer_engine.common as te_common


@pytest.fixture
def envs(monkeypatch, tmp_path):
    """An overlay environment (`purelib`) and a project environment on `sys.path`."""
    overlay, project = tmp_path / "overlay", tmp_path / "project"
    overlay.mkdir()
    project.mkdir()
    monkeypatch.setattr(te_common.sysconfig, "get_path", lambda name: str(overlay))
    monkeypatch.setattr(te_common.ctypes, "CDLL", lambda path, mode: path)
    monkeypatch.setattr(sys, "path", [str(overlay), str(project)])
    te_common._load_cuda_library_from_python.cache_clear()
    yield overlay, project
    te_common._load_cuda_library_from_python.cache_clear()


def _add_library(env, path):
    library = env / "nvidia" / path
    library.parent.mkdir(parents=True)
    library.touch()
    return str(library)


@pytest.mark.parametrize(
    "lib_name,path",
    [
        ("cudnn", "cu13/cudnn/lib/libcudnn.so.9"),
        ("curand", "cu13/lib/libcurand.so.10"),
        ("cudnn", "cudnn/lib/libcudnn.so.9"),
        ("nvrtc", "cuda_nvrtc/lib/libnvrtc.so.12"),
    ],
)
def test_finds_library_outside_purelib(envs, lib_name, path):
    overlay, project = envs
    (overlay / "nvidia" / "other").mkdir(parents=True)
    library = _add_library(project, path)
    assert te_common._load_cuda_library_from_python(lib_name) == (True, [library])


def test_regular_nvidia_package_does_not_hide_library(envs):
    overlay, project = envs
    (overlay / "nvidia").mkdir()
    (overlay / "nvidia" / "__init__.py").touch()
    library = _add_library(project, "cudnn/lib/libcudnn.so.9")
    assert te_common._load_cuda_library_from_python("cudnn") == (True, [library])


def test_prefers_purelib(envs):
    overlay, project = envs
    _add_library(project, "cu13/cudnn/lib/libcudnn.so.9")
    library = _add_library(overlay, "cudnn/lib/libcudnn.so.9")
    assert te_common._load_cuda_library_from_python("cudnn") == (True, [library])


def test_missing_library(envs):
    assert te_common._load_cuda_library_from_python("cudnn") == (False, [])
    with pytest.raises(RuntimeError, match="cudnn shared object not found"):
        te_common._load_cuda_library_from_python("cudnn", strict=True)
