# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# See LICENSE for license information.

"""Validate V900 MegaMoE independently of grouped GEMMs and swizzled scales."""

import os
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.nn.functional as F

import transformer_engine.pytorch as te
from transformer_engine.pytorch.utils import is_ppu_device


pytestmark = pytest.mark.skipif(
    not is_ppu_device() or torch.cuda.get_device_capability() != (9, 0), reason="requires V900"
)


def _decode(x, column=False):
    q = te.MXFP8Quantizer(te.DType.kFloat8E4M3, rowwise=not column, columnwise=column)
    q.optimize_for_gemm = False
    t = q(x.contiguous())
    m, n = x.shape
    if column:
        data = t._columnwise_data
        scales = t._columnwise_scale_inv[: m // 32, :n].repeat_interleave(32, 0)
    else:
        data = t._rowwise_data
        scales = t._rowwise_scale_inv[:m, : n // 32].repeat_interleave(32, 1)
    return data.view(torch.float8_e4m3fn).float() * torch.exp2(scales.float() - 127)


@torch.no_grad()
def _reference(x, ids, probs, w1, w2, dy, limit=None):
    # Keep independent FP32 slot buffers. In wgrad, the reduction axis changes
    # and both operands have to be requantized down the token dimension.
    out = x.new_zeros((*ids.shape, x.size(1)), dtype=torch.float32)
    dx = torch.zeros_like(out)
    dp = torch.zeros_like(probs)
    dw1, dw2 = ([torch.zeros_like(w) for w in weights] for weights in (w1, w2))
    for expert, (a, b) in enumerate(zip(w1, w2)):
        rows, slots = torch.where(ids == expert)
        count = rows.numel()
        if not count:
            continue
        pad = (-count) % 128
        src = F.pad(x[rows], (0, 0, 0, pad))
        score = F.pad(probs[rows, slots], (0, pad))[:, None]
        grad = F.pad(dy[rows], (0, 0, 0, pad))
        z = (_decode(src) @ _decode(a).T).bfloat16()
        g, u = z.float().chunk(2, dim=1)
        if limit is not None:
            live = torch.cat((g <= limit, u.abs() <= limit), 1)
            g, u = g.clamp(max=limit), u.clamp(-limit, limit)
        s = g.sigmoid()
        act = g * s * u
        y = (act * score).bfloat16()
        fwd = (_decode(y) @ _decode(b).T).bfloat16()
        out[rows, slots] = fwd[:count].float()
        dh = (_decode(grad) @ _decode(b, True)).bfloat16().float()
        dp[rows, slots] = (dh * act).sum(1)[:count]
        da = dh * score
        dz = torch.cat((da * u * s * (1 + g * (1 - s)), da * (g * s)), 1).bfloat16()
        if limit is not None:
            dz.masked_fill_(~live, 0)
        ds = (_decode(dz) @ _decode(a, True)).bfloat16()
        dx[rows, slots] = ds[:count].float()
        dw2[expert] = (_decode(grad, True).T @ _decode(y, True)).bfloat16()
        dw1[expert] = (_decode(dz, True).T @ _decode(src, True)).bfloat16()
    return (out.sum(1).bfloat16(), dx.sum(1).bfloat16(), dp, *dw1, *dw2)


@pytest.mark.parametrize("tokens,hidden,width", [(513, 512, 256), (97, 256, 512), (1, 128, 128)])
@pytest.mark.parametrize("limit", [None, 0.5])
def test_v900_mxfp8_mega_moe(tokens, hidden, width, limit):
    rng = torch.Generator(device="cuda").manual_seed(422)

    def sample(m, n, scale=1.0):
        return (torch.randn(m, n, device="cuda", generator=rng) * scale).bfloat16().requires_grad_()

    x = sample(tokens, hidden)
    dy = sample(tokens, hidden)
    # Repeated routes, zero scores, dropped slots and an empty last expert.
    ids = torch.randint(-1, 3, (tokens, 3), device="cuda", dtype=torch.int32, generator=rng)
    ids[0, :].fill_(-1 if tokens == 1 else 1)
    prob = torch.rand(tokens, 3, device="cuda", generator=rng)
    prob[0, 0] = 0
    prob.requires_grad_()
    w1 = [sample(2 * width, hidden, hidden**-0.5) for _ in range(4)]
    w2 = [sample(hidden, width, width**-0.5) for _ in range(4)]
    ref = _reference(x, ids, prob, w1, w2, dy, limit)
    out = te.mxfp8_mega_moe(x, ids, prob, w1, w2, clamp_value=limit)
    grads = torch.autograd.grad(out, (x, prob, *w1, *w2), dy)
    for i, (got, expected) in enumerate(zip((out, *grads), ref)):
        assert got.dtype == expected.dtype and got.shape == expected.shape
        if not torch.count_nonzero(expected):
            assert not torch.count_nonzero(got)
        else:
            error = (got.float() - expected.float()).norm() / expected.float().norm()
            assert error < 0.012, (i, error.item())
    with torch.no_grad():
        torch.testing.assert_close(
            te.mxfp8_mega_moe(x, ids, prob, w1, w2, clamp_value=limit), out, atol=0, rtol=0
        )


def test_v900_tirx_peer_pack():
    """The peer bulk load consumes four 32-word stripes per warp."""
    pytest.importorskip("cuda.bindings")
    from transformer_engine.pytorch._mega_moe_mx_rtc import stage_source

    bits = torch.randint(-32768, 32768, (4096, 5120), dtype=torch.int16, device="cuda")
    src = bits.view(torch.bfloat16)
    dst = torch.empty_like(src)
    stage_source(dst, src)
    expected = bits.view(torch.int32).view(-1, 32, 4).transpose(1, 2)
    assert torch.equal(dst.view(torch.int32).view_as(expected), expected)


@pytest.fixture(scope="module")
def ep8_group():
    """Share one rendezvous and communicator across the two torchrun cases."""
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    dist.init_process_group("nccl", device_id=device)
    try:
        yield rank, device
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(os.getenv("WORLD_SIZE") != "8", reason="launch with torchrun on one V900 node")
def test_v900_two_stage_ep8(monkeypatch, ep8_group):
    """Check the opt-in path, skipped and repeated slots and collective fallback."""
    from transformer_engine.pytorch import _mega_moe_mx_two_stage as two_stage

    monkeypatch.delenv("NVTE_MOE_MX_SOURCE", raising=False)

    rank, device = ep8_group
    torch.manual_seed(41000 + rank)

    def sample(m, n, scale=1.0):
        return (torch.randn(m, n, device=device) * scale).bfloat16().requires_grad_()

    x = sample(4096, 5120)
    w1 = sample(4608, 5120, 5120**-0.5)
    w2 = sample(5120, 2304, 2304**-0.5)
    ids = torch.rand(4096, 8, device=device).argsort(1)[:, :6].int()
    ids[::13, 1] = ids[::13, 0]
    ids[::17, 3] = -1
    scores = torch.rand(4096, 6, device=device).softmax(1)
    scores[::11, 0] = 0
    scores.requires_grad_()
    dy = torch.randn_like(x)
    dy[:, ::89] *= 32
    dy[:, 32:64] = 0

    def forward(enabled, expected):
        monkeypatch.setenv("NVTE_MOE_MX_FUSION", "two" if enabled else "0")
        y = te.mxfp8_mega_moe(
            x, ids, scores, [w1], [w2], ep_group=dist.group.WORLD, clamp_value=10.0
        )
        assert (type(y.grad_fn).__name__ == "MXTwoStageBackward") == expected
        return y

    def step(enabled):
        y = forward(enabled, enabled)
        return (y.detach(), *torch.autograd.grad(y, (x, scores, w1, w2), dy))

    ref = step(False)
    # Keep the four symbols recognized by the MegaMoE training profiler.
    with patch.object(two_stage, "launch", wraps=two_stage.launch) as launch:
        got = step(True)
    names = [call.args[0] for call in launch.call_args_list]
    assert [name for name in names if name.startswith("nvte_mega_moe_")] == [
        "nvte_mega_moe_fwd_pull",
        "nvte_mega_moe_fwd_scatter",
        "nvte_mega_moe_dgrad_pull",
        "nvte_mega_moe_dgrad_scatter",
    ]
    for actual, expected in zip(got[:-1], ref[:-1]):
        assert torch.equal(actual, expected)
    # Source dY has been row-quantized before column packing for dW2.
    error = (got[-1].float() - ref[-1].float()).norm() / ref[-1].float().norm()
    assert error < 1e-3, error.item()
    with torch.no_grad():
        checkpoint_output = te.mxfp8_mega_moe(
            x, ids, scores, [w1], [w2], ep_group=dist.group.WORLD, clamp_value=10.0
        )
        assert torch.equal(checkpoint_output, ref[0])
    assert torch.equal(forward(rank != 0, False), ref[0])
    # Only six owners receive anything. All eight ranks must fall back.
    ids.copy_(torch.arange(6, device=device))
    assert torch.isfinite(forward(True, False)).all()


@pytest.mark.parametrize(
    "heights,cols",
    [
        ([128], 128),
        ([0, 128, 0, 384, 256, 0], 512),
        ([128, 0] * 16, 256),
        # Exactly 5 and 20 Mi elements exercise the two larger V900 tiles.
        ([128, 0, 896], 5120),
        ([384, 0, 3712], 5120),
    ],
)
def test_expert_quantize_transpose(heights, cols, monkeypatch):
    """Compare every output byte, including per-expert scale-panel order."""
    import transformer_engine_torch as tex
    from transformer_engine.pytorch import _mega_moe_mx as mx

    splits = torch.tensor(heights, device="cuda", dtype=torch.int64)
    x = torch.randn(sum(heights), cols, device="cuda", dtype=torch.bfloat16)
    x[:32, :32] = 0
    x[32, :8] = torch.tensor(
        [-0.0, -448.0, 448.0, 450.0, 224.0, 0.002, float("nan"), float("inf")],
        device=x.device,
    )
    x[64:96, 64:96] = 2.0**-125
    # Isolate the E4M3 maximum and the next BF16 value in separate 32x32 blocks.
    x[96:128, :32] = 448.0
    x[96:128, 32:64] = 450.0
    monkeypatch.setenv("NVTE_V900_MX_GROUP_QUANTIZE", "0")
    ref = mx._quantize(x, splits, columnwise=True)
    row, col, sr, sc = tex._v900_mxfp8_quantize_transpose(x, splits)
    expected = torch.cat(
        [part.T.contiguous().flatten() for part in ref.columnwise_data.view_as(x).split(heights)]
    )
    assert torch.equal(row, ref.rowwise_data)
    assert torch.equal(sr, ref.scale_inv)
    assert torch.equal(col, expected)
    assert torch.equal(sc, ref.columnwise_scale_inv)


def test_mx_training_quantize_transpose_toggle(monkeypatch):
    """The same inputs must give identical fprop, dgrad, dP and expert wgrad."""
    from transformer_engine.pytorch import _mega_moe_mx as mx

    torch.manual_seed(107)
    tokens, hidden, width = 777, 512, 256

    def sample(m, n):
        return (torch.randn(m, n, device="cuda") * 0.05).bfloat16().requires_grad_()

    x, grad = sample(tokens, hidden), sample(tokens, hidden)
    ids = torch.randint(-1, 3, (tokens, 2), device="cuda", dtype=torch.int32)
    probs = torch.rand(tokens, 2, device="cuda", requires_grad=True)
    w1 = [sample(2 * width, hidden) for _ in range(4)]
    w2 = [sample(hidden, width) for _ in range(4)]

    def run(enabled):
        monkeypatch.setenv("NVTE_MOE_MX_QUANT_TRANSPOSE", str(int(enabled)))
        shape = torch.full((4,), 128, dtype=torch.int64, device="cuda")
        assert mx._use_fused_mx(x[:512], width, shape) == enabled
        out = te.mxfp8_mega_moe(x, ids, probs, w1, w2)
        return (out, *torch.autograd.grad(out, (x, probs, *w1, *w2), grad))

    monkeypatch.setenv("NVTE_V900_MX_GROUP_QUANTIZE", "0")
    reference = run(False)
    monkeypatch.setenv("NVTE_V900_MX_GROUP_QUANTIZE", "1")
    for result in (run(False), run(True)):
        for actual, expected in zip(result, reference):
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@pytest.mark.parametrize("groups,m,n", [(2, 128, 512), (6, 512, 256), (32, 128, 128)])
def test_v900_mx_weight_list(groups, m, n):
    """Discrete, non-adjacent input tensors must keep their individual scale boundaries."""
    import transformer_engine_torch as tex
    from transformer_engine.pytorch import _mega_moe_mx as mx

    weights = [torch.randn(m, n, dtype=torch.bfloat16, device="cuda") for _ in range(groups)]
    weights.reverse()
    weights[0][0, :5] = torch.tensor([0.0, -0.0, 448, -450, float("inf")], device="cuda")
    row, col, sr, sc = tex._v900_mxfp8_multi_quantize(weights)
    ref = mx._weights(weights, True)
    for i, w in enumerate(ref):
        assert torch.equal(row.view(groups, m, n)[i], w._rowwise_data)
        assert torch.equal(col.view(groups, n, m)[i], w._columnwise_data.T)
        assert torch.equal(sr.view(groups, -1)[i], w._rowwise_scale_inv.flatten())
        assert torch.equal(sc.view(groups, -1)[i], w._columnwise_scale_inv.flatten())


def test_v900_mx_weight_list_guards():
    import transformer_engine_torch as tex
    from transformer_engine.pytorch import _mega_moe_mx as mx

    x = torch.empty((128, 256), dtype=torch.bfloat16, device="cuda")
    for invalid in ([x, x.T], [x, x.float()], [x] * 33, [x, x[:, :128]]):
        assert not mx._use_weight_list(invalid)
        with pytest.raises(RuntimeError):
            tex._v900_mxfp8_multi_quantize(invalid)


@pytest.mark.skipif(os.getenv("WORLD_SIZE") != "8", reason="launch with torchrun on one V900 node")
def test_v900_mx_source_ep8(monkeypatch, ep8_group):
    """Verify six local experts, FP32 wgrad and collective source-layout fallback."""
    rank, device = ep8_group
    torch.manual_seed(410 + rank)
    monkeypatch.setenv("NVTE_V900_MAIN_GRAD", "1")
    monkeypatch.setenv("NVTE_MOE_EP8_FUSED", "1")
    local = 6

    def sample(m, n):
        return torch.randn(m, n, dtype=torch.bfloat16, device=device)

    x = sample(4096, 5120).requires_grad_()
    dy = sample(4096, 5120)
    ids = torch.rand(4096, 48, device=device).topk(6).indices.int()
    probs = torch.rand(4096, 6, device=device).softmax(-1).requires_grad_()
    weights = [
        torch.nn.Parameter(0.012 * sample(n, k))
        for n, k in [(4608, 5120), (5120, 2304)]
        for _ in range(local)
    ]

    def step(enabled, source, expected):
        monkeypatch.setenv("NVTE_MOE_MX_FUSION", "two" if enabled else "0")
        monkeypatch.setenv("NVTE_MOE_MX_SOURCE", "1" if source else "0")
        for w in weights:
            w.main_grad = torch.zeros_like(w, dtype=torch.float32)
            w.grad_added_to_main_grad = False
            w.grad = None
        x.grad = probs.grad = None
        y = te.mxfp8_mega_moe(
            x,
            ids,
            probs,
            weights[:local],
            weights[local:],
            ep_group=dist.group.WORLD,
            clamp_value=10.0,
        )
        assert type(y.grad_fn).__name__ == expected
        y.backward(dy)
        assert all(w.grad_added_to_main_grad for w in weights)
        return (y.detach(), x.grad, probs.grad, *(w.main_grad for w in weights))

    ref = step(False, False, "_MXTrainBackward")
    got = step(True, True, "MXSourceTrainBackward")
    # One disagreeing rank must make every owner use ordinary RTC.
    fallback = step(True, rank != 7, "_MXTrainBackward")
    for i, (actual, expected, ordinary) in enumerate(zip(got, ref, fallback, strict=True)):
        assert torch.equal(ordinary, expected)
        if i < 3:
            assert torch.equal(actual, expected)
        else:
            error = (actual - expected).norm() / expected.norm().clamp_min(1e-30)
            assert error < 1e-3, (i, error.item())
