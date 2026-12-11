# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

import importlib.util
import subprocess
from pathlib import Path

import pytest


def _load_setup_module():
    setup_path = Path(__file__).resolve().parents[2] / "setup.py"
    spec = importlib.util.spec_from_file_location("te_setup_under_test", setup_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _git(cwd: Path, *args: str) -> str:
    return subprocess.check_output(
        ["git", "-C", str(cwd), *args],
        stderr=subprocess.DEVNULL,
        text=True,
    ).strip()


def _init_nccl_ep_git_repo(root: Path) -> Path:
    nccl_root = root / "3rdparty" / "nccl-extensions"
    nccl_ep = nccl_root / "nccl_ep"
    nccl_ep.mkdir(parents=True)
    (nccl_ep / "Makefile").write_text("all:\n\t@true\n")
    (nccl_ep / "nccl_ep.cc").write_text("int nccl_ep_version() { return 1; }\n")
    _git(nccl_root, "init")
    _git(nccl_root, "config", "user.name", "Test User")
    _git(nccl_root, "config", "user.email", "test@example.com")
    _git(nccl_root, "add", ".")
    _git(nccl_root, "commit", "-m", "initial")
    return nccl_root


@pytest.fixture
def setup_mod(monkeypatch, tmp_path):
    monkeypatch.setenv("NVTE_CUDA_ARCHS", "90")
    monkeypatch.setenv("NVTE_FRAMEWORK", "none")
    mod = _load_setup_module()
    monkeypatch.setattr(mod, "current_file_path", tmp_path)
    monkeypatch.setattr(mod, "cuda_archs", lambda: "90")
    monkeypatch.setattr(mod, "cuda_home_path", lambda: None)
    monkeypatch.setattr(mod, "nvcc_path", lambda: None)
    monkeypatch.setattr(mod, "_discover_nccl_home", lambda: "/fake/nccl")
    monkeypatch.setattr(mod, "get_bolt_build_flags", lambda: ([], []))
    monkeypatch.setattr(mod, "get_max_jobs_for_parallel_build", lambda: 2)
    monkeypatch.setenv("CXX", "c++")
    return mod


def _install_fake_make(monkeypatch, nccl_root: Path):
    calls: list[list[str]] = []
    shared_lib = nccl_root / "build" / "lib" / "libnccl_ep.so"

    def fake_check_call(cmd, cwd=None, env=None):
        calls.append(list(cmd))
        if "clean" in cmd and shared_lib.exists():
            shared_lib.unlink()
        elif "lib" in cmd:
            shared_lib.parent.mkdir(parents=True, exist_ok=True)
            shared_lib.write_bytes(b"fake-so")

    monkeypatch.setattr(subprocess, "check_call", fake_check_call)
    return calls, shared_lib


def test_rebuilds_when_submodule_commit_changes(setup_mod, monkeypatch, tmp_path):
    nccl_root = _init_nccl_ep_git_repo(tmp_path)
    calls, shared_lib = _install_fake_make(monkeypatch, nccl_root)

    # First build builds libnccl_ep.so and writes the stamp with submodule_rev.
    assert setup_mod.build_nccl_ep_submodule() == "/fake/nccl"
    assert shared_lib.exists()
    assert len(calls) == 1
    assert "lib" in calls[0]

    # Second build at the same revision skips make completely.
    assert setup_mod.build_nccl_ep_submodule() == "/fake/nccl"
    assert len(calls) == 1

    # Bump the submodule to a new commit; rebuild must clean and rebuild.
    (nccl_root / "nccl_ep" / "nccl_ep.cc").write_text("int nccl_ep_version() { return 2; }\n")
    _git(nccl_root, "add", "nccl_ep/nccl_ep.cc")
    _git(nccl_root, "commit", "-m", "bump nccl_ep")

    assert setup_mod.build_nccl_ep_submodule() == "/fake/nccl"
    assert len(calls) == 3
    assert calls[1] == ["make", "-C", "nccl_ep", "clean"]
    assert calls[2] == ["make", "-j2", "-C", "nccl_ep", "lib"]

    # Another build at the new commit skips again.
    assert setup_mod.build_nccl_ep_submodule() == "/fake/nccl"
    assert len(calls) == 3


def test_rebuilds_when_submodule_has_uncommitted_edits(setup_mod, monkeypatch, tmp_path):
    nccl_root = _init_nccl_ep_git_repo(tmp_path)
    calls, _ = _install_fake_make(monkeypatch, nccl_root)

    setup_mod.build_nccl_ep_submodule()
    assert len(calls) == 1

    # Local uncommitted change under nccl_ep must trigger clean + rebuild.
    (nccl_root / "nccl_ep" / "nccl_ep.cc").write_text("int nccl_ep_version() { return 99; }\n")
    setup_mod.build_nccl_ep_submodule()
    assert len(calls) == 3
    assert calls[1] == ["make", "-C", "nccl_ep", "clean"]
    assert calls[2] == ["make", "-j2", "-C", "nccl_ep", "lib"]

    # Unchanged dirty tree does not rebuild redundantly.
    setup_mod.build_nccl_ep_submodule()
    assert len(calls) == 3


def test_rebuilds_from_legacy_stamp_without_submodule_rev(setup_mod, monkeypatch, tmp_path):
    nccl_root = _init_nccl_ep_git_repo(tmp_path)
    calls, shared_lib = _install_fake_make(monkeypatch, nccl_root)

    # Simulate an existing build created before submodule_rev was added to the stamp.
    shared_lib.parent.mkdir(parents=True, exist_ok=True)
    shared_lib.write_bytes(b"stale-so")
    stamp = nccl_root / "build" / "lib" / "libnccl_ep.gencode"
    stamp.write_text(
        "\n".join(
            (
                "gencode=-gencode=arch=compute_90,code=sm_90",
                "cxx=c++",
                "bolt_cxx_flags=",
                "bolt_linker_flags=",
            )
        )
    )

    setup_mod.build_nccl_ep_submodule()
    assert len(calls) == 2
    assert calls[0] == ["make", "-C", "nccl_ep", "clean"]
    assert calls[1] == ["make", "-j2", "-C", "nccl_ep", "lib"]
    assert "submodule_rev=git:" in stamp.read_text()


def test_non_git_source_tree_falls_back_to_source_digest(setup_mod, monkeypatch, tmp_path):
    nccl_root = tmp_path / "3rdparty" / "nccl-extensions"
    nccl_ep = nccl_root / "nccl_ep"
    nccl_ep.mkdir(parents=True)
    (nccl_ep / "Makefile").write_text("all:\n\t@true\n")
    (nccl_ep / "nccl_ep.cc").write_text("int nccl_ep_version() { return 1; }\n")
    calls, _ = _install_fake_make(monkeypatch, nccl_root)

    setup_mod.build_nccl_ep_submodule()
    assert len(calls) == 1
    stamp = nccl_root / "build" / "lib" / "libnccl_ep.gencode"
    assert "submodule_rev=files:" in stamp.read_text()

    # Unchanged non-git tree skips rebuild.
    setup_mod.build_nccl_ep_submodule()
    assert len(calls) == 1

    # Editing a file in the non-git tree triggers clean + rebuild.
    (nccl_ep / "nccl_ep.cc").write_text("int nccl_ep_version() { return 2; }\n")
    setup_mod.build_nccl_ep_submodule()
    assert len(calls) == 3
    assert calls[1] == ["make", "-C", "nccl_ep", "clean"]
    assert calls[2] == ["make", "-j2", "-C", "nccl_ep", "lib"]
