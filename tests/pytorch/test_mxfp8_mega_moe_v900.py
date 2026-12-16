# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# See LICENSE for license information.

"""Validate V900 MegaMoE independently of grouped GEMMs and swizzled scales."""

import pytest
import torch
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
