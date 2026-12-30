# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Sink attention tests. Run the distributed cases from the repository root with

torchrun --standalone --nproc_per_node=2 -m pytest tests/pytorch/attention/test_attention_cp_p2p_softmax_offset.py
"""

import os
from dataclasses import replace

import pytest
import torch
import torch.distributed as dist

from transformer_engine.common.recipe import DelayedScaling
from transformer_engine.pytorch import DotProductAttention
from transformer_engine.pytorch.attention.dot_product_attention import (
    context_parallel as cp,
)
from transformer_engine.pytorch.attention.dot_product_attention import (
    dot_product_attention as dpa,
)
from transformer_engine.pytorch.attention.dot_product_attention import utils

_OFFSETS = [-100, -8, -1, 0, 1, 4, 6, 12]


@pytest.fixture(autouse=True)
def _isolate_backends(monkeypatch):
    """Keep backend availability and the DPA cache independent of other tests."""
    monkeypatch.setenv("NVTE_ALLOW_NONDETERMINISTIC_ALGO", "1")
    monkeypatch.setenv("NVTE_FLASH_ATTN", "1")
    monkeypatch.setenv("NVTE_FUSED_ATTN", "1")
    monkeypatch.setenv("NVTE_UNFUSED_ATTN", "1")
    monkeypatch.setattr(
        dpa, "_attention_backends", dict(dpa._attention_backends, attention_params=None)
    )


@pytest.mark.parametrize("softmax_type", ["off-by-one", "learnable"])
@pytest.mark.parametrize(
    "mode,deterministic,fp8,expected",
    [
        ("p2p", False, False, True),
        ("p2p", True, False, False),
        ("p2p", False, True, False),
        ("all_gather", False, False, False),
        ("a2a+p2p", False, False, False),
    ],
)
def test_sink_backend(monkeypatch, softmax_type, mode, deterministic, fp8, expected):
    """Only the ordinary non-deterministic F16 P2P path gains support."""
    if fp8:
        # Exercise the P2P guard even on devices without native FP8 sinks.
        monkeypatch.setattr(utils, "get_device_compute_capability", lambda device: (10, 0))
        monkeypatch.setattr(utils, "get_cudnn_version", lambda: (9, 26, 0))
        monkeypatch.setattr(
            utils,
            "_get_fused_attn_backend",
            lambda **kwargs: (utils.FusedAttnBackend.FP8.value, ""),
        )
    params = utils.AttentionParams(
        qkv_layout="bshd_bshd_bshd",
        context_parallel=True,
        cp_comm_type=mode,
        cp_size=2,
        softmax_type=softmax_type,
        deterministic=deterministic,
        fp8=fp8,
        fp8_meta={"recipe": DelayedScaling(fp8_dpa=True)} if fp8 else None,
    )
    flash, _, fused, _, unfused, available = utils.get_attention_backend(params)
    assert not flash and not unfused
    assert bool(fused) is expected
    assert available == [False, expected, False]


def test_p2p_without_native_sink(monkeypatch):
    """P2P can use cuDNN plans that only support vanilla softmax."""

    def vanilla_only(**kwargs):
        if kwargs["softmax_type"] == utils.SoftmaxType["vanilla"]:
            return utils.FusedAttnBackend.F16.value, ""
        return utils.FusedAttnBackend.No_Backend.value, "No native attention sink"

    monkeypatch.setattr(utils, "_get_fused_attn_backend", vanilla_only)
    params = utils.AttentionParams(
        qkv_layout="sbhd_sbhd_sbhd",
        context_parallel=True,
        cp_size=2,
        attn_mask_type="causal",
        softmax_type="learnable",
    )
    assert utils.get_attention_backend(params)[2]
    params.cp_comm_type = "a2a"
    assert not utils.get_attention_backend(params)[2]


def test_fully_masked_sink():
    """A row with no real keys has probability one on the zero-valued sink."""
    lse = torch.tensor([[[-torch.inf], [-torch.inf]]])
    out = torch.full((1, 1, 2, 4), torch.nan)
    alpha = torch.tensor([-100.0, 100.0])
    cp._p2p_apply_softmax_offset(out, lse, alpha, "bshd", None, None)
    torch.testing.assert_close(lse.flatten(), alpha)
    torch.testing.assert_close(out, torch.zeros_like(out))


@pytest.mark.parametrize("packed", [False, True])
def test_thd_sink_padding(packed):
    """Exercise both cuDNN statistics layouts, including unwritten gaps and a padded tail."""
    device = "cuda"
    cu = torch.tensor([0, 3, 8], device=device, dtype=torch.int32)
    padded = torch.tensor([0, 4, 12], device=device, dtype=torch.int32)
    valid = torch.tensor([0, 1, 2, 4, 5, 6, 7, 8], device=device)
    generator = torch.Generator(device=device).manual_seed(17)
    scores = torch.randn(8, 4, 5, generator=generator, device=device)
    values = torch.randn(8, 4, 5, 8, generator=generator, device=device)
    alpha = torch.tensor([-100.0, -2.0, 1.0, 9.0], device=device, requires_grad=True)
    weights = torch.cat((scores, alpha[None, :, None].expand(8, -1, -1)), dim=-1).softmax(-1)
    expected = (weights[..., :-1, None] * values).sum(-2)
    dout = torch.randn(16, 4, 8, generator=generator, device=device)
    expected.backward(dout[valid])

    out = torch.full_like(dout, torch.nan)
    out[valid] = (scores.softmax(-1).unsqueeze(-1) * values).sum(-2)
    stats = scores.logsumexp(-1).T
    if packed:
        lse = torch.full((4, 16), torch.nan, device=device)
        lse[:, valid] = stats
    else:
        lse = torch.full((2, 4, 8), torch.nan, device=device)
        lse[0, :, :3], lse[1, :, :5] = stats[:, :3], stats[:, 3:]
    cp._p2p_apply_softmax_offset(out, lse, alpha.detach(), "thd", cu, padded)
    torch.testing.assert_close(out, torch.zeros_like(out).index_copy_(0, valid, expected))
    grad = cp._p2p_softmax_offset_grad(out, dout, lse, alpha.detach(), "thd", padded)
    torch.testing.assert_close(grad, alpha.grad)


@pytest.fixture(name="cp_stream", scope="module")
def _cp_stream():
    """Use one NCCL group for the full two-rank matrix."""
    if int(os.environ.get("WORLD_SIZE", "1")) != 2:
        pytest.skip("Launch with torchrun --nproc_per_node=2 -m pytest.")
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl", device_id=torch.device("cuda", torch.cuda.current_device()))
    try:
        yield torch.cuda.Stream()
    finally:
        dist.destroy_process_group()


def _run_attention(inputs, options, metadata, stream=None):
    parallel = {}
    if stream is not None:
        parallel = {"cp_group": dist.group.WORLD, "cp_global_ranks": [0, 1], "cp_stream": stream}
    attention = DotProductAttention(**options, **parallel)
    if options["softmax_type"] == "learnable":
        with torch.no_grad():
            attention.softmax_offset.copy_(torch.tensor(_OFFSETS, device="cuda"))
    q, k, v, dout = inputs
    q, k, v = (x.detach().requires_grad_() for x in (q, k, v))
    out = attention(q, k, v, **metadata)
    if options["return_max_logit"]:
        out, max_logit = out
    out.backward(dout.flatten(-2))
    results = {"out": out.detach(), "dq": q.grad, "dk": k.grad, "dv": v.grad}
    if options["softmax_type"] == "learnable":
        results["d_offset"] = attention.softmax_offset.grad
    if options["return_max_logit"]:
        results["max_logit"] = max_logit
    return results


def _check_cp_attention(
    stream,
    monkeypatch,
    dtype,
    groups,
    layout,
    mask,
    softmax,
    mode="p2p",
    max_logit=False,
    cross=False,
):
    monkeypatch.setenv("NVTE_FLASH_ATTN", "0")
    monkeypatch.setenv("NVTE_UNFUSED_ATTN", "0")
    rank = dist.get_rank()
    options = {
        "num_attention_heads": 8,
        "kv_channels": 64,
        "num_gqa_groups": groups,
        "qkv_format": layout,
        "attn_mask_type": mask,
        "softmax_type": softmax,
        "cp_comm_type": mode,
        "return_max_logit": max_logit,
    }
    generator = torch.Generator(device="cuda").manual_seed(2541)
    dense = [
        torch.randn(2, 256, heads, 64, device="cuda", generator=generator).to(dtype)
        for heads in (8, groups, groups, 8)
    ]
    if max_logit and softmax == "off-by-one":
        # The zero sink must beat even the largest (negative) real score.
        dense[0].fill_(1)
        dense[1].fill_(-0.625)
    metadata = {}
    if "padding" in mask:
        positions = torch.arange(256, device="cuda")
        q_padding = positions >= torch.tensor([[211], [93]], device="cuda")
        kv_padding = q_padding
        if cross:
            options["attention_type"] = "cross"
            kv_padding = positions >= torch.tensor([[0], [17]], device="cuda")
            metadata["attention_mask"] = (q_padding[:, None, None], kv_padding[:, None, None])
        else:
            cu = torch.tensor([0, 211, 304], device="cuda", dtype=torch.int32)
            metadata = {"cu_seqlens_q": cu, "cu_seqlens_kv": cu}
    dense_metadata = metadata.copy()

    def pack(x):
        return torch.cat((x[0], x[1, :128]))

    if layout == "thd":
        if torch.cuda.get_device_capability() < (9, 0):
            pytest.skip("THD FusedAttention requires SM90 or later.")
        padded = torch.tensor([0, 256, 384], device="cuda", dtype=torch.int32)
        metadata.update(
            cu_seqlens_q_padded=padded,
            cu_seqlens_kv_padded=padded,
            max_seqlen_q=256,
            max_seqlen_kv=256,
        )
        inputs = [pack(x) for x in dense]
        indices = cp.get_thd_partitioned_indices(padded, 384, 2, rank)
        seq_dim = 0
    else:
        inputs = dense if layout == "bshd" else [x.transpose(0, 1).contiguous() for x in dense]
        chunks = torch.arange(256, device="cuda").chunk(4)
        indices = torch.cat((chunks[rank], chunks[3 - rank]))
        seq_dim = layout.index("s")

    def partition(x):
        return x.index_select(seq_dim, indices)

    actual = _run_attention([partition(x) for x in inputs], options, metadata, stream)
    if "padding" in mask:
        # A valid query with no keys also has zero output and gradient.
        q_padding = q_padding | kv_padding.all(dim=-1, keepdim=True)
        for name, padding in (
            ("out", q_padding),
            ("dq", q_padding),
            ("dk", kv_padding),
            ("dv", kv_padding),
        ):
            if layout == "thd":
                padding = pack(padding)
            elif layout == "sbhd":
                padding = padding.T
            assert torch.count_nonzero(actual[name][partition(padding)]) == 0
    params = dpa._attention_backends["attention_params"]
    native_params = replace(
        params,
        context_parallel=False,
        cp_size=1,
        num_tokens_q=params.num_tokens_q * 2,
        num_tokens_kv=params.num_tokens_kv * 2,
    )
    if softmax == "learnable":
        offsets = [torch.empty_like(actual["d_offset"]) for _ in range(2)]
        dist.all_gather(offsets, actual["d_offset"])
        torch.testing.assert_close(offsets[0], offsets[1], atol=0, rtol=0)

    # Unfused attention cannot consume inter-sequence gaps. Repack the full
    # dense reference after backward so padding gradients are checked as well.
    with monkeypatch.context() as patch:
        patch.setenv("NVTE_FUSED_ATTN", "0")
        patch.setenv("NVTE_UNFUSED_ATTN", "1")
        fp32 = _run_attention(
            [x.float() for x in (dense if layout == "thd" else inputs)],
            dict(options, qkv_format="bshd") if layout == "thd" else options,
            dense_metadata,
        )
    if max_logit:
        # Unfused computes max(QK) before appending the sink. cuDNN includes it.
        alpha = _OFFSETS if softmax == "learnable" else 0.0
        fp32["max_logit"] = torch.maximum(fp32["max_logit"], fp32["max_logit"].new_tensor(alpha))

    def compare(backend, reference):
        eps = torch.finfo(dtype).eps
        for name, result in actual.items():
            expected = reference[name]
            if name in ("out", "dq", "dk", "dv"):
                if layout == "thd" and backend == "unfused":
                    expected = pack(expected)
                expected = partition(expected)
                # Bound error across the whole tensor as well as at each element.
                error = torch.linalg.vector_norm(result.float() - expected.float())
                assert error <= eps * torch.linalg.vector_norm(expected.float()), (name, backend)
            # The offset sums dot products with the saved low-precision output.
            # Comparing two independently rounded outputs compounds the error.
            tol = (4 if name == "d_offset" and backend == "fused" else 3) * eps
            torch.testing.assert_close(
                result.float(),
                expected.float(),
                atol=tol,
                rtol=tol,
                msg=lambda msg, key=name, ref=backend: f"{key} vs {ref} on rank {rank}: {msg}",
            )

    compare("unfused", fp32)
    # Some cuDNN versions support the vanilla ring tiles but no native sink.
    if utils.get_attention_backend(native_params)[2]:
        compare("fused", _run_attention(inputs, options, metadata))


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("groups", [8, 2])
@pytest.mark.parametrize("softmax", ["learnable", "off-by-one"])
@pytest.mark.parametrize(
    "layout,mask",
    [
        (layout, mask)
        for layout in ("bshd", "sbhd", "thd")
        for mask in ("causal", "no_mask", "padding", "padding_causal")
        if layout != "thd" or "padding" in mask
    ],
)
def test_p2p_sink_attention(cp_stream, monkeypatch, dtype, groups, softmax, layout, mask):
    """Compare each rank's output and gradients with two full-sequence backends."""
    _check_cp_attention(cp_stream, monkeypatch, dtype, groups, layout, mask, softmax)


@pytest.mark.parametrize("softmax", ["learnable", "off-by-one"])
def test_p2p_sink_empty_kv(cp_stream, monkeypatch, softmax):
    """Cover both a globally empty KV sequence and one with keys on a single rank."""
    _check_cp_attention(
        cp_stream, monkeypatch, torch.bfloat16, 2, "bshd", "padding", softmax, cross=True
    )


@pytest.mark.parametrize(
    "mode,softmax,max_logit",
    [
        ("p2p", "vanilla", False),
        ("a2a", "learnable", False),
        ("p2p", "learnable", True),
        ("p2p", "off-by-one", True),
    ],
)
def test_cp_regressions(cp_stream, monkeypatch, mode, softmax, max_logit):
    """Check vanilla P2P, learnable A2A and the cuDNN per-head maximum."""
    _check_cp_attention(
        cp_stream, monkeypatch, torch.bfloat16, 2, "bshd", "causal", softmax, mode, max_logit
    )
