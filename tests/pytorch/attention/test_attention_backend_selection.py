# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Focused FA4 eligibility and backend-cache regressions."""

from unittest.mock import Mock
from types import SimpleNamespace

import pytest
import torch
from packaging.version import Version as PkgVersion
from transformer_engine.common import recipe

from transformer_engine.pytorch import DotProductAttention
from transformer_engine.pytorch.attention.dot_product_attention import (
    backends as dpa_backends,
    dot_product_attention as dpa_module,
    utils as dpa_utils,
)


@pytest.fixture(autouse=True)
def isolated_backends(monkeypatch):
    for name, value in (
        ("NVTE_ALLOW_NONDETERMINISTIC_ALGO", "0"),
        ("NVTE_FLASH_ATTN", "1"),
        ("NVTE_FLASH_ATTN_V2", "0"),
        ("NVTE_FLASH_ATTN_V3", "0"),
        ("NVTE_FLASH_ATTN_V4", "1"),
        ("NVTE_FUSED_ATTN", "0"),
        ("NVTE_UNFUSED_ATTN", "1"),
    ):
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(
        dpa_module,
        "_attention_backends",
        {
            **dpa_module._attention_backends,
            "attention_params": None,
            "backend_selection_requires_update": True,
        },
    )
    monkeypatch.setattr(dpa_module, "_thd_policy_backend_cache", [])


@pytest.mark.parametrize(
    "capability,training,backward,deterministic,head_dims,unfused,expect_flash",
    [
        pytest.param((12, 0), True, True, True, (128, 128), True, False, id="sm120-training"),
        pytest.param((12, 0), False, True, True, (128, 128), True, False, id="sm120-eval-backward"),
        pytest.param((12, 1), False, True, True, (128, 128), True, False, id="sm121-eval-backward"),
        pytest.param((12, 0), False, False, True, (128, 128), True, True, id="forward-only"),
        pytest.param((12, 0), True, True, False, (128, 128), True, True, id="nondeterministic"),
        pytest.param((12, 0), True, True, True, (128, 128), False, False, id="no-fallback"),
        pytest.param((10, 0), True, True, True, (128, 128), True, True, id="sm100-d128"),
        pytest.param((10, 0), True, True, True, (256, 256), True, False, id="sm100-d256"),
    ],
)
def test_fa4_deterministic_backend_selection(
    monkeypatch, capability, training, backward, deterministic, head_dims, unfused, expect_flash
):
    monkeypatch.setenv("NVTE_UNFUSED_ATTN", str(int(unfused)))
    monkeypatch.setattr(dpa_utils, "get_device_compute_capability", lambda device: capability)
    monkeypatch.setattr(dpa_utils, "get_cudnn_version", lambda: (9, 26, 0))
    monkeypatch.setattr(dpa_utils.FlashAttentionUtils, "v4_is_installed", True)
    monkeypatch.setattr(dpa_utils.FlashAttentionUtils, "fa4_version", PkgVersion("4.0.0b33"))
    monkeypatch.setattr(dpa_utils.FlashAttentionUtils, "v4_validate_head_dims", None)
    params = dpa_utils.AttentionParams(
        device=torch.device("cuda:0"),
        qkv_dtype=torch.bfloat16,
        qkv_layout="bshd_bshd_bshd",
        head_dim_qk=head_dims[0],
        head_dim_v=head_dims[1],
        attn_mask_type="causal",
        window_size=(-1, 0),
        deterministic=deterministic,
        is_training=training,
        requires_backward=backward,
    )
    flash, version, fused, _, selected_unfused, available = dpa_utils.get_attention_backend(params)
    assert bool(flash) is expect_flash
    assert version == (dpa_utils.FlashAttentionUtils.fa4_version if expect_flash else None)
    assert not fused
    assert bool(selected_unfused) is (unfused and not expect_flash)
    assert available == [expect_flash, False, unfused]


@pytest.mark.parametrize("is_training", (False, True))
@pytest.mark.parametrize("requires_backward", (False, True))
def test_fused_backend_backward_requirement(monkeypatch, is_training, requires_backward):
    """Pass the autograd requirement to the fused backend independently of training."""
    monkeypatch.setenv("NVTE_FUSED_ATTN", "1")
    monkeypatch.setenv("NVTE_FLASH_ATTN", "0")
    probe = Mock(return_value=(dpa_utils.FusedAttnBackend.F16.value, ""))
    monkeypatch.setattr(dpa_utils, "_get_fused_attn_backend", probe)
    params = dpa_utils.AttentionParams(
        device=torch.device("cuda:0"),
        qkv_dtype=torch.bfloat16,
        qkv_layout="bshd_bshd_bshd",
        num_heads=4,
        num_gqa_groups=4,
        head_dim_qk=64,
        head_dim_v=64,
        deterministic=False,
        is_training=is_training,
        requires_backward=requires_backward,
    )
    _, _, fused, _, _, _ = dpa_utils.get_attention_backend(params)
    assert fused
    probe.assert_called_once()
    assert probe.call_args.kwargs["is_training"] is is_training
    assert probe.call_args.kwargs["requires_backward"] is requires_backward


@pytest.mark.parametrize("grad_target", ("bias", "softmax_offset"))
def test_backward_requirement_with_frozen_qkv(monkeypatch, grad_target):
    """Bias and sink parameters still need backward support when Q/K/V are frozen."""
    selector = Mock(return_value=(False, None, False, None, True, [False, False, True]))
    monkeypatch.setattr(dpa_utils, "get_attention_backend", selector)
    attention = (
        DotProductAttention(
            num_attention_heads=4,
            kv_channels=64,
            qkv_format="bshd",
            attn_mask_type="no_mask",
            softmax_type="learnable" if grad_target == "softmax_offset" else "vanilla",
        )
        .cuda()
        .eval()
    )
    qkv = [torch.randn(2, 128, 4, 64, device="cuda", dtype=torch.bfloat16) for _ in range(3)]
    kwargs = {}
    if grad_target == "bias":
        kwargs = {
            "core_attention_bias_type": "post_scale_bias",
            "core_attention_bias": torch.zeros(
                1, 4, 128, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True
            ),
        }
    output = attention(*qkv, **kwargs)
    assert output.requires_grad
    assert selector.call_args.args[0].requires_backward


@pytest.mark.parametrize("dtype", (torch.float16, torch.bfloat16))
@pytest.mark.skipif(
    torch.cuda.get_device_capability() < (9, 0),
    reason="Deterministic fused attention backward requires SM90 or later",
)
def test_fused_eval_backward_after_forward_only(monkeypatch, dtype):
    """Evaluation with autograd must retain numerical parity after a cached inference call."""
    monkeypatch.setenv("NVTE_FUSED_ATTN", "1")
    monkeypatch.setenv("NVTE_FLASH_ATTN", "0")
    qkv = [
        torch.randn(2, 128, 4, 64, device="cuda", dtype=dtype, requires_grad=True) for _ in range(3)
    ]
    attention = (
        DotProductAttention(
            num_attention_heads=4,
            kv_channels=64,
            qkv_format="bshd",
            attn_mask_type="no_mask",
            attention_dropout=0.125,
        )
        .cuda()
        .eval()
    )
    with torch.no_grad():
        inference = attention(*qkv)
    output = attention(*qkv)
    assert dpa_module._attention_backends["use_fused_attention"]
    torch.testing.assert_close(output, inference)
    refs = [tensor.detach().float().requires_grad_() for tensor in qkv]
    qr, kr, vr = [tensor.transpose(1, 2) for tensor in refs]
    reference = (torch.softmax(qr @ kr.transpose(-1, -2) / 8, dim=-1) @ vr).transpose(1, 2)
    reference = reference.reshape_as(output)
    gradient = torch.randn_like(output)
    output.backward(gradient)
    reference.backward(gradient.float())
    rtol, atol = (2e-2, 1e-2) if dtype == torch.bfloat16 else (3e-3, 2e-3)
    torch.testing.assert_close(output.float(), reference, rtol=rtol, atol=atol)
    for actual, ref in zip(qkv, refs):
        torch.testing.assert_close(actual.grad.float(), ref.grad, rtol=rtol, atol=atol)


@pytest.mark.parametrize("capability", ((12, 0), (12, 1), (12, 9)))
@pytest.mark.parametrize("case", ("fp8", "kv_cache", "mla", "thd_packed"))
def test_sm12x_fused_backend_restrictions(monkeypatch, capability, case):
    """SM121 and other SM12x variants must retain the SM120 backend restrictions."""
    monkeypatch.setenv("NVTE_FUSED_ATTN", "1")
    monkeypatch.setenv("NVTE_FLASH_ATTN", "0")
    monkeypatch.setattr(dpa_utils, "get_device_compute_capability", lambda _device: capability)
    monkeypatch.setattr(dpa_utils, "get_cudnn_version", lambda: (9, 27, 0))
    probe = Mock(return_value=(dpa_utils.FusedAttnBackend.F16.value, ""))
    monkeypatch.setattr(dpa_utils, "_get_fused_attn_backend", probe)
    options = dict(
        device=torch.device("cuda:0"),
        qkv_dtype=torch.bfloat16,
        qkv_layout="bshd_bshd_bshd",
        num_heads=4,
        num_gqa_groups=4,
        head_dim_qk=64,
        head_dim_v=64,
        deterministic=False,
    )
    if case == "fp8":
        options.update(fp8=True, fp8_meta={"recipe": recipe.DelayedScaling(fp8_dpa=True)})
    elif case == "kv_cache":
        options.update(inference_params=SimpleNamespace(is_paged=False), is_training=False)
    elif case == "mla":
        options.update(head_dim_qk=192, head_dim_v=128)
    else:
        options.update(
            qkv_layout="t3hd",
            attn_mask_type="padding",
            num_tokens_q=128,
            num_tokens_kv=128,
        )
    result = dpa_utils.get_attention_backend(dpa_utils.AttentionParams(**options))
    assert not result[2]
    probe.assert_not_called()


@pytest.mark.parametrize(
    "capability,head_dim,dropout,training,backward,expected",
    [
        ((12, 0), 192, 0.1, True, True, True),
        ((12, 0), 224, 0.1, True, True, False),
        ((12, 0), 256, 0.1, True, True, False),
        ((12, 0), 256, 0.0, True, True, True),
        ((12, 0), 256, 0.1, True, False, True),
        ((12, 0), 256, 0.1, False, True, True),
        ((12, 1), 192, 0.1, True, True, True),
        ((12, 1), 256, 0.1, True, True, False),
        ((8, 0), 256, 0.1, True, True, True),
        ((9, 0), 256, 0.1, True, True, True),
        ((10, 0), 256, 0.1, True, True, True),
    ],
)
def test_fa2_sm12x_large_head_dropout_selection(
    monkeypatch, capability, head_dim, dropout, training, backward, expected
):
    monkeypatch.setenv("NVTE_FLASH_ATTN_V2", "1")
    monkeypatch.setenv("NVTE_FLASH_ATTN_V4", "0")
    monkeypatch.setenv("NVTE_ALLOW_NONDETERMINISTIC_ALGO", "1")
    monkeypatch.setattr(dpa_utils, "get_device_compute_capability", lambda device: capability)
    monkeypatch.setattr(dpa_utils.FlashAttentionUtils, "is_installed", True)
    params = dpa_utils.AttentionParams(
        device=torch.device("cuda:0"),
        qkv_dtype=torch.bfloat16,
        qkv_layout="bshd_bshd_bshd",
        head_dim_qk=head_dim,
        head_dim_v=head_dim,
        attn_mask_type="causal",
        attention_dropout=dropout,
        is_training=training,
        requires_backward=backward,
        deterministic=False,
    )
    flash, _, fused, _, unfused, available = dpa_utils.get_attention_backend(params)
    assert bool(flash) is expected
    assert not fused
    assert bool(unfused) is (not expected)
    assert bool(available[0]) is expected


@pytest.mark.parametrize("head_dim", [224, 256])
def test_sm12x_large_head_dropout_uses_correct_fallback(monkeypatch, head_dim):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 12:
        pytest.skip("Requires an SM12x GPU")
    if not dpa_utils.FlashAttentionUtils.is_installed:
        pytest.skip("Requires FlashAttention 2")
    monkeypatch.setenv("NVTE_FLASH_ATTN_V2", "1")
    monkeypatch.setenv("NVTE_FLASH_ATTN_V4", "0")
    monkeypatch.setenv("NVTE_ALLOW_NONDETERMINISTIC_ALGO", "1")
    inputs = [
        torch.randn(1, 128, 4, head_dim, device="cuda", dtype=torch.bfloat16) for _ in range(3)
    ]
    upstream = torch.randn(1, 128, 4 * head_dim, device="cuda", dtype=torch.bfloat16)
    results = []
    for allow_flash in (False, True):
        monkeypatch.setenv("NVTE_FLASH_ATTN", str(int(allow_flash)))
        dpa_module._attention_backends["backend_selection_requires_update"] = True
        qkv = [x.detach().clone().requires_grad_() for x in inputs]
        attention = DotProductAttention(
            num_attention_heads=4,
            kv_channels=head_dim,
            qkv_format="bshd",
            attn_mask_type="causal",
            attention_dropout=0.1,
        ).cuda()
        torch.cuda.manual_seed(1234)
        output = attention(*qkv)
        output.backward(upstream)
        assert dpa_module._attention_backends["use_unfused_attention"]
        results.append((output.detach(), *(x.grad for x in qkv)))
    for observed, reference in zip(results[1], results[0]):
        assert torch.isfinite(observed).all()
        torch.testing.assert_close(observed, reference, atol=0, rtol=0)


@pytest.mark.parametrize(
    "version,backward,expect_flash",
    [
        pytest.param("4.0.0b30", False, False, id="b30-forward"),
        pytest.param("4.0.0b31", False, True, id="b31-forward"),
        pytest.param("4.0.0b32", True, False, id="b32-backward"),
        pytest.param("4.0.0b33", True, True, id="b33-backward"),
    ],
)
@pytest.mark.parametrize("path", ["compact", "padding", "all-gather"])
def test_fa4_d256_seqused_backend_selection(monkeypatch, version, backward, expect_flash, path):
    """FA4 D=256 eligibility follows seqused_q/k forward/backward support."""
    monkeypatch.setenv("NVTE_ALLOW_NONDETERMINISTIC_ALGO", "1")
    monkeypatch.setattr(dpa_utils, "get_device_compute_capability", lambda device: (10, 0))
    monkeypatch.setattr(dpa_utils, "get_cudnn_version", lambda: (9, 26, 0))
    monkeypatch.setattr(dpa_utils.FlashAttentionUtils, "v4_is_installed", True)
    monkeypatch.setattr(dpa_utils.FlashAttentionUtils, "fa4_version", PkgVersion(version))
    monkeypatch.setattr(dpa_utils.FlashAttentionUtils, "v4_validate_head_dims", None)
    params = dpa_utils.AttentionParams(
        device=torch.device("cuda:0"),
        qkv_dtype=torch.bfloat16,
        qkv_layout="thd_thd_thd",
        head_dim_qk=256,
        head_dim_v=256,
        attn_mask_type="padding_causal",
        pad_between_seqs=path == "padding",
        context_parallel=path == "all-gather",
        cp_comm_type="all_gather" if path == "all-gather" else "p2p",
        deterministic=False,
        requires_backward=backward,
    )
    flash, selected_version, _, _, _, available = dpa_utils.get_attention_backend(params)
    expected = path == "compact" or expect_flash
    assert bool(flash) is expected
    assert selected_version == (dpa_utils.FlashAttentionUtils.fa4_version if expected else None)
    assert bool(available[0]) is expected


@pytest.mark.parametrize(
    "capability, qkv_format, comm_type, fused_fallback, expect_fa2",
    [
        pytest.param((9, 0), "thd", "all_gather", True, False, id="hopper-fused-fallback"),
        pytest.param((12, 0), "thd", "all_gather", False, False, id="sm120-no-fallback"),
        pytest.param((9, 0), "bshd", "all_gather", False, True, id="dense-all-gather"),
        pytest.param((12, 0), "thd", "p2p", False, True, id="packed-p2p"),
    ],
)
def test_fa2_cp_all_gather_selection(
    monkeypatch, capability, qkv_format, comm_type, fused_fallback, expect_fa2
):
    monkeypatch.setenv("NVTE_ALLOW_NONDETERMINISTIC_ALGO", "1")
    monkeypatch.setenv("NVTE_FLASH_ATTN_V2", "1")
    monkeypatch.setenv("NVTE_FLASH_ATTN_V4", "0")
    monkeypatch.setenv("NVTE_FUSED_ATTN", str(int(fused_fallback)))
    monkeypatch.setattr(dpa_utils, "get_device_compute_capability", lambda device: capability)
    monkeypatch.setattr(dpa_utils, "get_cudnn_version", lambda: (9, 28, 0))
    monkeypatch.setattr(dpa_utils.FlashAttentionUtils, "is_installed", True)
    monkeypatch.setattr(
        dpa_utils,
        "_get_fused_attn_backend",
        Mock(return_value=(dpa_utils.FusedAttnBackend.F16.value, "")),
    )
    params = dpa_utils.AttentionParams(
        device=torch.device("cuda:0"),
        qkv_dtype=torch.bfloat16,
        qkv_layout=f"{qkv_format}_{qkv_format}_{qkv_format}",
        num_heads=8,
        num_gqa_groups=8,
        head_dim_qk=64,
        head_dim_v=64,
        attn_mask_type="padding_causal" if qkv_format == "thd" else "causal",
        window_size=(-1, 0),
        context_parallel=True,
        cp_comm_type=comm_type,
        cp_size=2,
        deterministic=False,
    )
    flash, _, fused, _, unfused, available = dpa_utils.get_attention_backend(params)
    assert bool(flash) is expect_fa2
    assert bool(available[0]) is expect_fa2
    assert bool(fused) is fused_fallback
    assert not unfused


@pytest.mark.parametrize(
    "version,head_dim_qk,head_dim_v,expected",
    [
        pytest.param("4.0.0b33", 64, 64, True, id="fits"),
        pytest.param("4.0.0b33", 256, 256, False, id="oversized"),
        pytest.param("4.0.0b33", 192, 216, False, id="padding-overflow"),
        pytest.param("4.0.0b41", 256, 256, False, id="last-legacy-release"),
        pytest.param("4.0.0b42", 256, 256, True, id="planner-fits"),
    ],
)
def test_fa4_sm12x_forward_shared_memory(monkeypatch, version, head_dim_qk, head_dim_v, expected):
    monkeypatch.setattr(dpa_utils, "get_device_compute_capability", lambda device: (12, 0))
    monkeypatch.setattr(dpa_utils.FlashAttentionUtils, "v4_is_installed", True)
    monkeypatch.setattr(dpa_utils.FlashAttentionUtils, "fa4_version", PkgVersion(version))
    monkeypatch.setattr(dpa_utils.FlashAttentionUtils, "v4_validate_head_dims", None)
    params = dpa_utils.AttentionParams(
        device=torch.device("cuda:0"),
        qkv_dtype=torch.bfloat16,
        qkv_layout="bshd_bshd_bshd",
        batch_size=2,
        num_heads=8,
        num_gqa_groups=8,
        head_dim_qk=head_dim_qk,
        head_dim_v=head_dim_v,
        max_seqlen_q=32,
        max_seqlen_kv=32,
        attn_mask_type="no_mask",
        is_training=False,
        requires_backward=False,
    )
    flash, _, _, _, unfused, available = dpa_utils.get_attention_backend(params)
    assert bool(flash) is expected
    assert bool(available[0]) is expected
    assert bool(unfused) is (not expected)


@pytest.mark.parametrize(
    "capability,layout,mask,padded,backward,kv_heads,cp,expected",
    [
        pytest.param((12, 0), "thd", "padding", False, True, 4, False, False, id="compact-gqa"),
        pytest.param((12, 0), "thd", "padding", True, True, 4, False, False, id="padded-gqa"),
        pytest.param((12, 1), "thd", "padding", False, True, 1, False, False, id="sm121-mqa"),
        pytest.param((12, 0), "bshd", "padding", False, True, 4, False, False, id="bshd-varlen"),
        pytest.param((12, 0), "thd", "padding", True, False, 4, False, True, id="forward-only"),
        pytest.param((12, 0), "thd", "padding", True, True, 8, False, True, id="mha"),
        pytest.param((12, 0), "bshd", "causal", False, True, 4, False, True, id="fixed-length"),
        pytest.param((12, 0), "bshd", "causal", False, True, 4, True, True, id="fixed-length-cp"),
        pytest.param((10, 0), "thd", "padding", True, True, 4, False, True, id="sm100"),
    ],
)
def test_fa4_sm12x_varlen_gqa_backend_selection(
    monkeypatch, capability, layout, mask, padded, backward, kv_heads, cp, expected
):
    """Reject only FA4 varlen grouped-query backward on SM12x."""
    monkeypatch.setattr(dpa_utils, "get_device_compute_capability", lambda device: capability)
    monkeypatch.setattr(dpa_utils, "get_cudnn_version", lambda: (9, 29, 0))
    monkeypatch.setattr(dpa_utils.FlashAttentionUtils, "v4_is_installed", True)
    monkeypatch.setattr(dpa_utils.FlashAttentionUtils, "fa4_version", PkgVersion("4.0.0b33"))
    monkeypatch.setattr(dpa_utils.FlashAttentionUtils, "v4_validate_head_dims", None)
    params = dpa_utils.AttentionParams(
        device=torch.device("cuda:0"),
        qkv_dtype=torch.bfloat16,
        qkv_layout="_".join([layout] * 3),
        batch_size=2,
        num_heads=8,
        num_gqa_groups=kv_heads,
        head_dim_qk=64,
        head_dim_v=64,
        max_seqlen_q=32,
        max_seqlen_kv=32,
        num_tokens_q=48,
        num_tokens_kv=48,
        attn_mask_type=mask,
        pad_between_seqs=padded,
        context_parallel=cp,
        cp_size=2 if cp else 1,
        deterministic=False,
        is_training=False,
        requires_backward=backward,
    )
    flash, _, _, _, _, available = dpa_utils.get_attention_backend(params)
    assert bool(flash) is expected
    assert bool(available[0]) is expected


@pytest.mark.parametrize(
    "capability, version, expected",
    [
        ((12, 0), (9, 27, 0), False),
        ((12, 0), (9, 28, 0), True),
        ((12, 1), (9, 27, 0), False),
        ((12, 1), (9, 28, 0), True),
        ((8, 9), (9, 28, 0), False),
    ],
)
def test_sm12x_fused_kv_cache_version_policy(monkeypatch, capability, version, expected):
    from transformer_engine.pytorch.attention.inference import InferenceParams

    monkeypatch.setenv("NVTE_FUSED_ATTN", "1")
    monkeypatch.setenv("NVTE_ALLOW_NONDETERMINISTIC_ALGO", "1")
    monkeypatch.setattr(dpa_utils, "get_device_compute_capability", lambda device: capability)
    monkeypatch.setattr(dpa_utils, "get_cudnn_version", lambda: version)
    monkeypatch.setattr(
        dpa_utils,
        "_get_fused_attn_backend",
        lambda **kwargs: (dpa_utils.FusedAttnBackend.F16.value, ""),
    )
    inference = InferenceParams(
        max_batch_size=1,
        max_sequence_length=128,
        num_heads_kv=4,
        head_dim_k=128,
        dtype=torch.bfloat16,
    )
    params = dpa_utils.AttentionParams(
        device=torch.device("cuda", 0),
        qkv_dtype=torch.bfloat16,
        qkv_layout="bshd_bshd_bshd",
        num_heads=4,
        num_gqa_groups=4,
        head_dim_qk=128,
        head_dim_v=128,
        attn_mask_type="causal",
        is_training=False,
        requires_backward=False,
        inference_params=inference,
    )
    flash, _, fused, _, _, _ = dpa_utils.get_attention_backend(params)
    assert not flash
    assert bool(fused) is expected


@pytest.mark.parametrize("changed_field", ["device", "requires_backward"])
def test_thd_backend_cache_tracks_execution_context(monkeypatch, changed_field):
    selector = Mock(return_value=(False, None, False, None, True, [False, False, True]))
    monkeypatch.setattr(dpa_utils, "get_attention_backend", selector)
    policy = {
        "sequence_ids": torch.tensor([0]),
        "mask_type": "causal",
        "window_size": (-1, 0),
        "bottom_right_diagonal": True,
    }
    params = {"device": torch.device("cuda:0"), "requires_backward": False}
    select = dpa_module._get_thd_policy_attention_backend
    select(policy, params, False)
    select(policy, params, False)
    assert selector.call_count == 1
    changed = {
        **params,
        changed_field: torch.device("cuda:1") if changed_field == "device" else True,
    }
    select(policy, changed, False)
    assert selector.call_count == 2
    select(policy, params, False)
    assert selector.call_count == 2


@pytest.mark.parametrize(
    "capability, version, overrides, expected",
    [
        pytest.param((12, 0), (9, 26, 0), {}, "unfused", id="sm120-compact-learnable"),
        pytest.param(
            (12, 0),
            (9, 29, 0),
            {"softmax_type": "off-by-one"},
            "unfused",
            id="sm120-compact-off-by-one",
        ),
        pytest.param((12, 0), (9, 29, 0), {"batch_size": 1}, "unfused", id="sm120-compact-batch-1"),
        pytest.param(
            (12, 0),
            (9, 29, 0),
            {"batch_size": 1, "pad_between_seqs": True},
            None,
            id="sm120-padded-batch-1",
        ),
        pytest.param(
            (12, 0), (9, 29, 0), {"requires_backward": False}, "fused", id="sm120-forward-only"
        ),
        pytest.param((12, 0), (9, 29, 0), {"softmax_type": "vanilla"}, "fused", id="sm120-vanilla"),
        pytest.param((12, 0), (9, 25, 1), {}, "fused", id="sm120-before-regression"),
        pytest.param((12, 1), (9, 29, 0), {}, "unfused", id="sm121-single-device"),
        pytest.param(
            (12, 1),
            (9, 25, 1),
            dict(batch_size=1, context_parallel=True, cp_comm_type="a2a", cp_size=2, cp_size_a2a=2),
            None,
            id="sm121-cp",
        ),
    ],
)
def test_sm12x_thd_sink_backend_selection(monkeypatch, capability, version, overrides, expected):
    monkeypatch.setenv("NVTE_FLASH_ATTN", "0")
    monkeypatch.setenv("NVTE_FUSED_ATTN", "1")
    monkeypatch.setenv("NVTE_ALLOW_NONDETERMINISTIC_ALGO", "1")
    monkeypatch.setattr(dpa_utils, "get_device_compute_capability", lambda device: capability)
    monkeypatch.setattr(dpa_utils, "get_cudnn_version", lambda: version)
    monkeypatch.setattr(
        dpa_utils,
        "_get_fused_attn_backend",
        lambda **kwargs: (dpa_utils.FusedAttnBackend.F16.value, ""),
    )
    options = dict(
        device=torch.device("cuda:0"),
        qkv_layout="thd_thd_thd",
        attn_mask_type="padding_causal",
        num_heads=8,
        num_gqa_groups=8,
        batch_size=2,
        softmax_type="learnable",
        requires_backward=True,
        is_training=False,
    )
    options.update(overrides)
    flash, _, fused, _, unfused, _ = dpa_utils.get_attention_backend(
        dpa_utils.AttentionParams(**options)
    )
    assert not flash
    assert bool(fused) is (expected == "fused")
    assert bool(unfused) is (expected == "unfused")


def _sm12x_attention():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 12:
        pytest.skip("Requires an SM12x GPU")
    if not dpa_utils.FlashAttentionUtils.v4_is_installed:
        pytest.skip("Requires FlashAttention 4")
    qkv = [
        torch.randn(2, 128, 8, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        for _ in range(3)
    ]
    attention = DotProductAttention(
        num_attention_heads=8,
        kv_channels=128,
        qkv_format="bshd",
        attn_mask_type="causal",
        attention_dropout=0.0,
    ).cuda()
    return attention, qkv


def test_fa4_eval_backward_after_forward_only():
    """Changing grad eligibility in eval mode must invalidate the scalar cache."""
    attention, qkv = _sm12x_attention()
    attention.eval()
    with torch.no_grad():
        attention(*qkv)
    assert dpa_module._attention_backends["use_flash_attention"]
    output = attention(*qkv)
    output.float().square().mean().backward()
    assert dpa_module._attention_backends["use_unfused_attention"]
    assert torch.isfinite(output).all()
    assert all(t.grad is not None and torch.isfinite(t.grad).all() for t in qkv)
    attention(*(t.detach() for t in qkv))
    assert dpa_module._attention_backends["use_flash_attention"]


def test_fa4_cached_selection_from_other_device(monkeypatch):
    """A seeded other-device selection must not bypass the real SM12x backward guard."""
    attention, qkv = _sm12x_attention()
    # Obtain an FA4 selection as on SM100, running forward only on the available GPU.
    # This simulates the other architecture's cache entry; no second GPU is required.
    with monkeypatch.context() as context:
        context.setattr(dpa_utils, "get_device_compute_capability", lambda device=None: (10, 0))
        attention(*qkv)
    assert dpa_module._attention_backends["use_flash_attention"]
    cached = dpa_module._attention_backends["attention_params"]
    cached.device = torch.device("cuda", qkv[0].device.index + 1)
    selector = Mock(wraps=dpa_utils.get_attention_backend)
    monkeypatch.setattr(dpa_utils, "get_attention_backend", selector)
    output = attention(*qkv)
    output.float().square().mean().backward()
    assert selector.call_count == 1
    assert selector.call_args.args[0].device == qkv[0].device
    assert dpa_module._attention_backends["use_unfused_attention"]
    assert all(t.grad is not None and torch.isfinite(t.grad).all() for t in qkv)


def _fa4_normalized_kwargs(kwargs):
    received = {}
    dpa_backends._fa4_with_none_window_sentinel(received.update)(**kwargs)
    return received


@pytest.mark.parametrize(
    "sent,expected",
    [
        ({"window_size": (-1, 0)}, {"window_size": (None, 0)}),
        ({"window_size": (511, -1)}, {"window_size": (511, None)}),
        # Other negative offsets are not the -1 sentinel.
        ({"window_size": (7, -8)}, {"window_size": (7, -8)}),
        (
            {"window_size_left": -1, "window_size_right": 0},
            {"window_size_left": None, "window_size_right": 0},
        ),
        (
            {"window_size_left": 0, "window_size_right": -1},
            {"window_size_left": 0, "window_size_right": None},
        ),
        (
            {"window_size_left": 7, "window_size_right": -8},
            {"window_size_left": 7, "window_size_right": -8},
        ),
    ],
)
def test_fa4_window_sentinel_normalization(sent, expected):
    """Convert only TE's -1 sentinel for both FA4 window argument forms."""
    assert _fa4_normalized_kwargs(sent) == expected


@pytest.mark.parametrize(
    "capability, num_splits, version, expected",
    [
        ((9, 0), 2, "4.0.0b33", False),
        ((10, 0), 2, "4.0.0b33", True),
        ((10, 3), 2, "4.0.0b33", True),
        ((11, 0), 2, "4.0.0b33", True),
        ((12, 0), 1, "4.0.0b33", True),
        ((12, 0), 2, "4.0.0b33", False),
        ((12, 1), 2, "4.0.0b35", False),
        ((12, 0), 0, "4.0.0b33", False),
        ((12, 0), 0, "4.0.0b35", True),
        ((12, 0), 2, "4.0.0b35", False),
    ],
)
def test_fa4_split_kv_backend_selection(monkeypatch, capability, num_splits, version, expected):
    """Check explicit and automatic splits across FA4 capabilities."""
    monkeypatch.setenv("NVTE_ALLOW_NONDETERMINISTIC_ALGO", "1")
    monkeypatch.setattr(dpa_utils, "get_device_compute_capability", lambda device: capability)
    monkeypatch.setattr(dpa_utils, "get_cudnn_version", lambda: (9, 28, 0))
    monkeypatch.setattr(dpa_utils.FlashAttentionUtils, "v4_is_installed", True)
    monkeypatch.setattr(dpa_utils.FlashAttentionUtils, "fa4_version", PkgVersion(version))
    monkeypatch.setattr(dpa_utils.FlashAttentionUtils, "v4_validate_head_dims", None)
    params = dpa_utils.AttentionParams(
        device=torch.device("cuda:0"),
        qkv_dtype=torch.bfloat16,
        qkv_layout="bshd_bshd_bshd",
        head_dim_qk=128,
        head_dim_v=128,
        attn_mask_type="causal",
        window_size=(-1, 0),
        num_splits=num_splits,
        deterministic=False,
        is_training=False,
        requires_backward=False,
    )
    flash, _, fused, _, unfused, available = dpa_utils.get_attention_backend(params)
    assert bool(flash) is expected
    assert not fused
    assert not unfused
    assert available == [expected, False, num_splits == 1]
