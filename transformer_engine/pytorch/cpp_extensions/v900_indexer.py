# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# See LICENSE for license information.
"""V900 SBHD hard selection. The differentiable sparse loss uses the original Q/K/W."""

import torch
import triton
import triton.language as tl


@triton.jit
def _weighted_relu_sum(dots, weights, output, N: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    key = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    # Reproduce PyTorch's non-contiguous 32-element FP32 reduction, including
    # the four accumulators. A different tree or an FMA can change Top-K ties.
    a = tl.full((BLOCK,), 0.0, tl.float32)
    b = tl.full((BLOCK,), 0.0, tl.float32)
    c = tl.full((BLOCK,), 0.0, tl.float32)
    d = tl.full((BLOCK,), 0.0, tl.float32)
    for j in tl.static_range(8):
        h = row * 32 + j * 4
        p = dots + h * N + key
        a += tl.maximum(tl.load(p), 0.0) * tl.load(weights + h)
        b += tl.maximum(tl.load(p + N), 0.0) * tl.load(weights + h + 1)
        c += tl.maximum(tl.load(p + 2 * N), 0.0) * tl.load(weights + h + 2)
        d += tl.maximum(tl.load(p + 3 * N), 0.0) * tl.load(weights + h + 3)
    tl.store(output + row * N + key, ((a + b) + c) + d)


def reduce_scores(dots, weights):
    rows, _, n = dots.shape
    result = dots.new_empty((rows, n))
    _weighted_relu_sum[(rows, n // 256)](
        dots, weights.contiguous(), result, n, 256, num_warps=4, enable_fp_fusion=False
    )
    return result


@triton.jit
def _stable_positions(scores, chosen, output, N: tl.constexpr, K: tl.constexpr):
    row = tl.program_id(0)
    ids = tl.load(chosen + row * K + tl.arange(0, K))
    p = scores + row * N
    # DeepSelect allows any member of a tie. Rebuild the same stable set
    # as descending stable argsort, including padding holes in Reindex.
    cutoff = tl.min(tl.load(p + ids), 0)
    idx = tl.arange(0, N)
    x = tl.load(p + idx)
    gt = (x > cutoff).to(tl.int32)
    eq = (x == cutoff).to(tl.int32)
    ties = K - tl.sum(gt, 0)
    keep = (gt != 0) | ((eq != 0) & (tl.cumsum(eq, 0) <= ties))
    rank = tl.cumsum(keep.to(tl.int32), 0) - 1
    tl.store(output + row * K + rank, tl.where(tl.abs(x) < float("inf"), idx, -1), keep)


def select(scores, k):
    import deep_select

    n = scores.size(-1)
    flat = scores.contiguous().view(-1, n)
    end = torch.full((flat.size(0),), n, device=flat.device, dtype=torch.int32)
    _, ids = deep_select.topk(flat, k, end=end, indices_type=torch.int32, return_value=False)
    result = torch.empty_like(ids)
    _stable_positions[(flat.size(0),)](flat, ids, result, n, k, num_warps=8)
    return result.view(*scores.shape[:-1], k)
