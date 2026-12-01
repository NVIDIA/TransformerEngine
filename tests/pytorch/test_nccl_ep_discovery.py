# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

import pytest

import transformer_engine


def _hide_packaged_library(monkeypatch):
    def _missing_library(_):
        raise FileNotFoundError

    monkeypatch.setattr(
        transformer_engine.common,
        "_get_shared_object_file",
        _missing_library,
    )


def test_nccl_ep_library_found_from_home(monkeypatch, tmp_path):
    home = tmp_path / "nccl_ep"
    library_dir = home / "lib"
    library_dir.mkdir(parents=True)
    (library_dir / "libnccl_ep.so.0.1").touch()

    monkeypatch.setenv("NCCL_EP_HOME", str(home))
    _hide_packaged_library(monkeypatch)
    monkeypatch.setattr(transformer_engine, "find_library", lambda _: None)

    assert transformer_engine._nccl_ep_library_installed()


def test_nccl_ep_library_found_in_package(monkeypatch, tmp_path):
    library = tmp_path / "libnccl_ep.so"
    library.touch()

    monkeypatch.delenv("NCCL_EP_HOME", raising=False)
    monkeypatch.setattr(
        transformer_engine.common,
        "_get_shared_object_file",
        lambda _: library,
    )
    monkeypatch.setattr(transformer_engine, "find_library", lambda _: None)

    assert transformer_engine._nccl_ep_library_installed()


def test_nccl_ep_library_found_by_dynamic_loader(monkeypatch):
    monkeypatch.delenv("NCCL_EP_HOME", raising=False)
    _hide_packaged_library(monkeypatch)
    monkeypatch.setattr(transformer_engine, "find_library", lambda _: "libnccl_ep.so.0")

    assert transformer_engine._nccl_ep_library_installed()


def test_nccl_ep_library_not_found(monkeypatch):
    monkeypatch.delenv("NCCL_EP_HOME", raising=False)
    _hide_packaged_library(monkeypatch)
    monkeypatch.setattr(transformer_engine, "find_library", lambda _: None)

    assert not transformer_engine._nccl_ep_library_installed()


@pytest.mark.parametrize("value,expected", [(None, False), ("0", False), ("1", True)])
def test_moe_overlap_toggle(monkeypatch, value, expected):
    from transformer_engine.pytorch import ep

    monkeypatch.setattr(ep.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(ep, "get_device_compute_capability", lambda: (10, 0))
    monkeypatch.setattr(ep, "cutedsl_backend_built", lambda: True)
    monkeypatch.setenv("NVTE_ENABLE_CUTEDSL_BACKEND", "1")
    if value is None:
        monkeypatch.delenv("NVTE_MOE_OVERLAP", raising=False)
    else:
        monkeypatch.setenv("NVTE_MOE_OVERLAP", value)
    assert ep._moe_overlap_available() is expected


def test_moe_overlap_rejects_unsupported_alignment(monkeypatch):
    import torch
    from transformer_engine.pytorch.ep import EpConfig
    from transformer_engine.pytorch.ops.fused import moe_overlap

    monkeypatch.setattr(moe_overlap.FusedMoE, "is_supported", classmethod(lambda cls: True))
    config = EpConfig(
        top_k=2,
        hidden_dim=1024,
        num_local_experts=4,
        max_tokens_per_rank=256,
        recv_capacity_per_rank=1024,
        ep_group=None,
        alignment=128,
    )
    reason = moe_overlap._moe_overlap_unsupported_reason(
        config, 1024, params_dtype=torch.bfloat16, glu_interleave_size=32
    )
    assert reason is not None and "alignment" in reason
