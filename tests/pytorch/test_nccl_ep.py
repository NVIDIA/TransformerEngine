# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""CPU checks of the NCCL EP library discovery, the MoE overlap toggle and the FusedMoE support
rules."""

import sys

import pytest

import transformer_engine
from transformer_engine.common.recipe import (
    DelayedScaling,
    Float8CurrentScaling,
    Format,
    MXFP8BlockScaling,
)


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

    queries = []
    monkeypatch.setattr(ep.torch.cuda, "is_available", lambda: queries.append("cuda") or True)
    monkeypatch.setattr(
        ep, "get_device_compute_capability", lambda: queries.append("capability") or (10, 0)
    )
    monkeypatch.setattr(ep, "ep_gemm_backends_registered", lambda: True)
    if value is None:
        monkeypatch.delenv("NVTE_MOE_OVERLAP", raising=False)
    else:
        monkeypatch.setenv("NVTE_MOE_OVERLAP", value)
    assert ep._moe_overlap_available() is expected
    # Without the opt-in, no CUDA or device query runs.
    assert bool(queries) is expected


@pytest.mark.parametrize(
    "arch,expected",
    [((9, 0), False), ((10, 0), True), ((10, 3), True), ((10, 7), True)],
)
def test_moe_overlap_arch(monkeypatch, arch, expected):
    from transformer_engine.pytorch import ep

    monkeypatch.setattr(ep.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(ep, "get_device_compute_capability", lambda: arch)
    monkeypatch.setattr(ep, "ep_gemm_backends_registered", lambda: True)
    monkeypatch.setenv("NVTE_MOE_OVERLAP", "1")
    assert ep._moe_overlap_available() is expected


def test_moe_overlap_needs_registered_cutedsl_backends(monkeypatch):
    from transformer_engine.pytorch import ep

    monkeypatch.setattr(ep.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(ep, "get_device_compute_capability", lambda: (10, 0))
    monkeypatch.setattr(ep, "ep_gemm_backends_registered", lambda: False)
    monkeypatch.setenv("NVTE_MOE_OVERLAP", "1")
    assert ep._moe_overlap_available() is False


def test_ep_backend_registration_reports_import_failure(monkeypatch):
    cutedsl = pytest.importorskip("transformer_engine.common.CuTeDSL")
    monkeypatch.setitem(sys.modules, "transformer_engine.common.CuTeDSL.ep_gemm", None)
    core_registered, ep_registered = cutedsl.register_cutedsl_backends()
    assert core_registered is True
    assert ep_registered is False


@pytest.mark.parametrize(
    "group_deterministic,strict,expected",
    [
        (True, True, "runs"),  # deterministic group runs even under strict determinism
        (False, False, "silent"),  # no determinism requested
        (False, "warn", "warns"),  # requested, warn-only -> warn and run
        (False, True, "raises"),  # requested, strict -> raise
    ],
)
def test_moe_overlap_deterministic_check(monkeypatch, group_deterministic, strict, expected):
    import torch
    from transformer_engine.pytorch.ops.fused import moe_overlap

    monkeypatch.setattr(moe_overlap, "_group_deterministic", lambda: group_deterministic)
    monkeypatch.setenv("NVTE_ALLOW_NONDETERMINISTIC_ALGO", "1")
    enabled = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    torch.use_deterministic_algorithms(strict is not False, warn_only=strict == "warn")
    try:
        if expected == "raises":
            with pytest.raises(RuntimeError, match="deterministic"):
                moe_overlap._check_deterministic()
        elif expected == "warns":
            with pytest.warns(UserWarning, match="deterministic"):
                moe_overlap._check_deterministic()
        else:
            moe_overlap._check_deterministic()
    finally:
        torch.use_deterministic_algorithms(enabled, warn_only=warn_only)


@pytest.mark.parametrize(
    "enabled,outcome",
    [
        ("0", "silent"),
        ("1", "warns"),
    ],
)
def test_fuse_moe_overlap_ops_unsupported_system(monkeypatch, enabled, outcome):
    from transformer_engine.pytorch.ops.fused import moe_overlap

    monkeypatch.setattr(moe_overlap, "_WINDOW", (object,) * 5)
    monkeypatch.setattr(moe_overlap, "_warned_unsupported_reasons", set())
    monkeypatch.setattr(
        moe_overlap,
        "_window_unsupported_reason",
        lambda *args, **kwargs: "needs SM 10.0, 10.3 or 10.7",
    )
    monkeypatch.setenv("NVTE_MOE_OVERLAP", enabled)
    ops = [object() for _ in range(5)]
    if outcome == "warns":
        with pytest.warns(UserWarning, match="FusedMoE is not supported"):
            assert moe_overlap.fuse_moe_overlap_ops(ops) == ops
    else:
        assert moe_overlap.fuse_moe_overlap_ops(ops) == ops


def _overlap_ep_config(**overrides):
    from transformer_engine.pytorch.ep import EpConfig

    fields = dict(
        top_k=2,
        hidden_dim=1024,
        num_local_experts=4,
        max_tokens_per_rank=256,
        recv_capacity_per_rank=1024,
        ep_group=None,
        alignment=256,
    )
    fields.update(overrides)
    return EpConfig(**fields)


# The MXFP8 EP transport that an MXFP8 FusedMoE needs.
_MXFP8_TRANSPORT = {
    "dispatch_fwd_quant_recipe": MXFP8BlockScaling(),
    "combine_bwd_quant_recipe": MXFP8BlockScaling(),
}


@pytest.mark.parametrize(
    "config_overrides,reason_overrides,expected",
    [
        ({}, {}, None),
        ({"zero_copy": True}, {}, "zero-copy"),
        ({}, {"num_groups": 2}, "the GroupedLinear has 2 experts, the EP config 4"),
        ({"recv_capacity_per_rank": 1152}, {}, "recv_capacity_per_rank must be a multiple of 256"),
        ({"alignment": 128}, {}, "alignment"),
        ({}, {"bias": True}, "biases are not supported"),
        ({}, {"single_grouped_weight": False}, "single_grouped_weight=True"),
        ({}, {"activation": "ScaledGeGLU"}, "SwiGLU"),
        ({}, {"glu_interleave_size": 16}, "glu_interleave_size 32"),
        ({}, {"glu_interleave_size": None}, None),
        (
            {},
            {"glu_interleave_size": None, "ffn_hidden_size": 192},
            "ffn_hidden_size to be a multiple of 128",
        ),
        (_MXFP8_TRANSPORT, {"recipe": MXFP8BlockScaling()}, None),
        (
            _MXFP8_TRANSPORT,
            {"recipe": MXFP8BlockScaling(), "glu_interleave_size": None},
            None,
        ),
        # An unset transport recipe is BF16, which the MXFP8 GEMMs cannot take.
        ({}, {"recipe": MXFP8BlockScaling()}, "dispatch_fwd_quant_recipe"),
        (
            {"dispatch_fwd_quant_recipe": Float8CurrentScaling()},
            {"recipe": MXFP8BlockScaling()},
            "dispatch_fwd_quant_recipe",
        ),
        (
            {**_MXFP8_TRANSPORT, "combine_bwd_quant_recipe": Float8CurrentScaling()},
            {"recipe": MXFP8BlockScaling()},
            "combine_bwd_quant_recipe",
        ),
        ({}, {"recipe": DelayedScaling()}, "other than MXFP8BlockScaling"),
        ({}, {"recipe": MXFP8BlockScaling(fp8_format=Format.HYBRID)}, "E4M3"),
        (
            {**_MXFP8_TRANSPORT, "hidden_dim": 768},
            {"recipe": MXFP8BlockScaling()},
            "multiple of 512",
        ),
        (
            {"dispatch_fwd_quant_recipe": MXFP8BlockScaling()},
            {},
            "BF16 FusedMoE cannot use a quantized EP transport recipe",
        ),
        ({"combine_chunk_hidden": 512}, {}, None),
        ({"combine_chunk_hidden": 257}, {}, "combine_chunk_hidden (257)"),
        ({"combine_chunk_hidden": 2048}, {}, "combine_chunk_hidden (2048)"),
        ({"combine_chunk_hidden": 1024, "hidden_dim": 1536}, {}, None),
        ({"combine_chunk_hidden": 768, "hidden_dim": 1536}, {}, "combine_chunk_hidden (768)"),
    ],
)
def test_moe_overlap_unsupported_reason(monkeypatch, config_overrides, reason_overrides, expected):
    """A window FusedMoE cannot run names the unsupported setting; a supported one has no reason."""
    import torch
    from transformer_engine.pytorch.ops.fused import moe_overlap

    monkeypatch.setattr(moe_overlap.FusedMoE, "is_supported", classmethod(lambda cls: True))
    kwargs = dict(
        ffn_hidden_size=1024,
        num_groups=4,
        params_dtype=torch.bfloat16,
        glu_interleave_size=32,
        single_grouped_weight=True,
    )
    kwargs.update(reason_overrides)
    reason = moe_overlap._moe_overlap_unsupported_reason(
        _overlap_ep_config(**config_overrides), **kwargs
    )
    if expected is None:
        assert reason is None
    else:
        assert reason is not None and expected in reason


def test_ep_bootstrap_rejects_negative_budgets():
    """Negative SM budgets are rejected before the EP group is touched."""
    from transformer_engine.pytorch import ep

    with pytest.raises(ValueError, match="negative"):
        ep.ep_bootstrap(
            None,
            num_experts=8,
            max_tokens_per_rank=64,
            hidden_dim=512,
            num_topk=2,
            sm_config=ep.EpSmConfig(dispatch_fwd_num_sms=-1),
        )


def test_ep_bootstrap_rejects_zero_recv_capacity():
    """An explicit zero receive capacity is rejected, not taken as eager mode."""
    from transformer_engine.pytorch import ep

    with pytest.raises(ValueError, match="positive"):
        ep.ep_bootstrap(
            None,
            num_experts=8,
            max_tokens_per_rank=64,
            hidden_dim=512,
            num_topk=2,
            recv_capacity_per_rank=0,
        )


def test_ep_config_rejects_negative_combine_chunk():
    with pytest.raises(ValueError, match="combine_chunk_hidden"):
        _overlap_ep_config(combine_chunk_hidden=-256)


def test_grouped_main_grad_view_requires_contiguous():
    import torch
    from transformer_engine.pytorch.ops._common import view_main_grad_as_grouped_buffer

    strided = torch.zeros(48)[::2]
    with pytest.raises(RuntimeError, match="contiguous"):
        view_main_grad_as_grouped_buffer(strided, 2, (3, 4))
    flat = torch.zeros(24)
    view = view_main_grad_as_grouped_buffer(flat, 2, (3, 4))
    assert view.shape == (2, 3, 4) and view.data_ptr() == flat.data_ptr()


def test_moe_overlap_distributed_weight_gating(monkeypatch):
    """FusedMoE allows both FC1 and FC2 distributed, but rejects mixed distributed/plain."""
    import types
    import torch
    from transformer_engine.pytorch.ops.basic import ScaledSwiGLU
    from transformer_engine.pytorch.ops.fused import moe_overlap

    monkeypatch.setattr(moe_overlap.FusedMoE, "is_supported", classmethod(lambda cls: True))
    cfg = _overlap_ep_config()
    buf = object()

    class _DistTensor(torch.Tensor):
        is_distributed_weight = True

    def _make_fc(out_f, in_f, *, dist):
        w = torch.empty(out_f, in_f, dtype=torch.bfloat16)
        if dist:
            w = w.as_subclass(_DistTensor)
        return types.SimpleNamespace(
            weight=w,
            num_groups=4,
            out_features=out_f,
            in_features=in_f,
            has_bias=False,
            single_grouped_weight=True,
            _extra_input_channels=(0,),
            _get_weight_tensors=lambda: [w],
        )

    dispatch = types.SimpleNamespace(
        config=cfg,
        buffer=buf,
        _extra_output_channels=(0, 1),
        _extra_output_to_caller=(False, False),
    )
    combine = types.SimpleNamespace(config=cfg, buffer=buf)
    act = ScaledSwiGLU(glu_interleave_size=32)
    act._extra_input_channels = (1,)

    fc1_dist = _make_fc(2048, 1024, dist=True)
    fc2_dist = _make_fc(1024, 1024, dist=True)
    fc2_plain = _make_fc(1024, 1024, dist=False)

    assert (
        moe_overlap._window_unsupported_reason(dispatch, fc1_dist, act, fc2_dist, combine) is None
    )
    reason = moe_overlap._window_unsupported_reason(dispatch, fc1_dist, act, fc2_plain, combine)
    assert reason is not None and "both use distributed weights" in reason


def test_moe_overlap_materialize_distributed_weight_validation(monkeypatch):
    """_materialize_distributed_weight rejects malformed materialized outputs."""
    import types
    import torch
    from transformer_engine.pytorch.ops.fused import moe_overlap
    from transformer_engine.pytorch.tensor.grouped_tensor import GroupedTensor

    fc_op = types.SimpleNamespace(
        weight=torch.empty(2, 4, dtype=torch.bfloat16),
        num_groups=2,
        out_features=4,
        in_features=8,
    )

    # Wrong list length (2 tensors instead of 1)
    monkeypatch.setattr(
        moe_overlap,
        "materialize_weight_for_forward",
        lambda _w: [torch.empty(4, 8), torch.empty(4, 8)],
    )
    with pytest.raises(RuntimeError, match="expected 1 GroupedTensor"):
        moe_overlap._materialize_distributed_weight(fc_op, for_backward=False, label="FC1")

    # Non-GroupedTensor
    monkeypatch.setattr(
        moe_overlap, "materialize_weight_for_forward", lambda _w: [torch.empty(8, 8)]
    )
    with pytest.raises(RuntimeError, match="must materialize a GroupedTensor"):
        moe_overlap._materialize_distributed_weight(fc_op, for_backward=False, label="FC1")

    # Wrong num_tensors / shape
    bad_gt = GroupedTensor.make_grouped_tensor_from_rowwise_data(
        num_tensors=1,
        tensor_shape=(4, 8),
        rowwise_data=torch.empty(32, dtype=torch.bfloat16),
        dtype=torch.bfloat16,
    )
    monkeypatch.setattr(moe_overlap, "materialize_weight_for_backward", lambda _w: [bad_gt])
    with pytest.raises(RuntimeError, match="must materialize a GroupedTensor"):
        moe_overlap._materialize_distributed_weight(fc_op, for_backward=True, label="FC2")
