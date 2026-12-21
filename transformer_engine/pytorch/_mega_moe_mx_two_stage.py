# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# See LICENSE for license information.

"""Two-stage MXFP8 dispatch and combine for V900 EP8 training."""

import torch
import transformer_engine_torch as tex

from ._mega_moe_mx import _weights
from ._mega_moe_mx_rtc import launch
from ._mega_moe_peer import _workspace
from ._mega_moe_train import _activation_grad, _save_activation
from ._mega_moe_train_route import return_grad


_HIDDEN = 5120
_WIDTH = 2304
_BATCH = 2048


def _row(q):
    return q._rowwise_data, q._rowwise_scale_inv


def _column(tensor, scales=None, *, tiles=0, offsets=0):
    """Pack columns in K-major order, decoding the dispatched MXFP8 dY if needed."""
    m, n = tensor.shape
    values = tensor.new_empty((n, m), dtype=torch.uint8)
    sf = tensor.new_empty((n, m // 32), dtype=torch.uint8)
    launch(
        "mx_pack_col" if scales is None else "mx_pack_dy_col",
        input=tensor,
        tiles=tiles,
        offsets=offsets,
        data=values,
        sa=sf,
        sb=0 if scales is None else scales,
        rows=m,
        k=n,
    )
    if isinstance(tiles, torch.Tensor):
        return values.flatten(), sf.flatten()
    return values, sf


def _first(plan, route, packed, peers, weight, *, backward=False, tiles=None):
    """Dispatch X or dY, then overlap the tail with FC1 or dH."""
    m, h = route.numel(), _HIDDEN
    n = _WIDTH if backward else 2 * _WIDTH
    b, sb = weight
    out = packed.new_empty((m, n))
    a = packed.new_empty((m, h), dtype=torch.uint8)
    sa = a.new_empty((m, h // 32))
    # Only prefetch complete 256-row panels. Two extra warps per CTA
    # publish the remaining 2048-row batches to the TMA producer.
    prefix = (m // 256 * 3 // 4) * 256
    params = dict(
        peers=peers,
        route=route,
        input=0 if backward or tiles is not None else packed,
        tiles=0 if tiles is None else tiles,
        data=a,
        sa=sa,
        sb=sb,
        out=out,
        rows=m,
        cap=plan.cap,
        prefix=prefix,
        batch=_BATCH,
        rank=plan.group.rank(),
    )
    if prefix:
        launch("mx_prep_dy" if backward or tiles is not None else "mx_prep_x", **params)
    ready = route.new_zeros(((m - prefix + _BATCH - 1) // _BATCH,), dtype=torch.int32)
    launch(
        (
            "nvte_mega_moe_dgrad_pull"
            if backward
            else ("nvte_mega_moe_fwd_pull_mx" if tiles is not None else "nvte_mega_moe_fwd_pull")
        ),
        **params,
        ready=ready,
        maps=[(a, m, h, 256), (b, b.numel() // h, h, 128)],
        threads=352,
    )
    return (out, (a, sa)) if backward or tiles is not None else out


def _second(plan, route, x, peers, weight, *, backward=False, tiles=None, splits=None):
    """Project directly into source slots. The caller barriers before combine."""
    m, k = x.shape
    b, sb = weight
    destinations = torch.empty_like(route)
    if tiles is not None:
        a, col, sa, cs = tex._v900_mxfp8_quantize_transpose(x, splits)
    else:
        a, sa = _row(_weights([x], False)[0])
    launch(
        "mx_pointer",
        peers=peers,
        route=route,
        cap=plan.cap,
        rank=plan.group.rank(),
        out=destinations,
        rows=m,
        grid=128,
        threads=128,
    )
    launch(
        "nvte_mega_moe_dgrad_scatter" if backward else "nvte_mega_moe_fwd_scatter",
        sa=sa,
        sb=sb,
        out=destinations,
        tiles=0 if tiles is None else tiles,
        rows=m,
        threads=288,
        maps=[(a, m, k, 256), (b, b.numel() // k, k, 128)],
    )
    if tiles is not None:
        return col, cs


def _stage_dy(state, plan, dy):
    h = dy.size(1)
    peers = state.buffers(plan.group, ((1 + plan.topk) * plan.cap, h), dy)
    local = peers[plan.group.rank()]
    slots = local[plan.cap :].view(plan.cap, plan.topk, h)
    state.handle.barrier(channel=0)
    # The value bytes and padded scale rows fit in the BF16 input region.
    dy = dy.contiguous()
    if dy.data_ptr() % 16:
        dy = dy.clone()
    launch("mx_source_dy", input=dy, data=local, cap=plan.cap, grid=128)
    if plan.dropped:
        slots.zero_()
    state.handle.barrier(channel=1)
    return peers, slots


def _wgrad(name, activation, grad, w):
    """The 720 FC1 and 360 FC2 tiles fit exactly six and three waves of 120 CTAs."""
    a, sa = grad
    b, sb = activation
    m, k = a.shape
    out = torch.empty_like(w)
    launch(
        name,
        sa=sa,
        sb=sb,
        out=out,
        k=k,
        grid=120,
        threads=288,
        maps=[(a, m, k, 256), (b, b.size(0), k, 128)],
    )
    return out


class MXTwoStage(torch.autograd.Function):
    """Specialized for 4096 BF16 source tokens, Top-6, one expert per rank."""

    @staticmethod
    def forward(ctx, x, probs, peer, clamp, w1, w2):
        plan, route, _, _, prob, (peers, slots), _, _ = peer
        packed = x.new_empty((route.numel(), _HIDDEN))
        qw1, qw2 = _weights((w1, w2), False)
        z = _first(plan, route, packed, peers, _row(qw1))
        y = x.new_empty((route.numel(), _WIDTH))
        _save_activation(z, prob, None, y, clamp_value=clamp)
        _second(plan, route, y, peers, _row(qw2))
        _workspace(plan.group).handle.barrier(channel=2)
        ctx.plan, ctx.clamp = plan, clamp
        ctx.save_for_backward(packed, z, y, prob, route, w1, w2)
        return tex.mega_moe_combine(slots)

    @staticmethod
    def backward(ctx, dy):
        x, z, y, prob, route, w1, w2 = ctx.saved_tensors
        plan = ctx.plan
        state = _workspace(plan.group)
        with state.lock:
            peers, slots = _stage_dy(state, plan, dy)
            if not hasattr(state, "mx_aux"):
                state.mx_aux = torch.cuda.Stream(device=x.device)
            aux, cur = state.mx_aux, torch.cuda.current_stream(x.device)
            # Pack the two wgrad inputs alongside dH and dX. Generate
            # K-major weights directly from their saved BF16 masters.
            aux.wait_stream(cur)
            with torch.cuda.stream(aux):
                yq = _column(y)
                xq = _column(x)
                for tensor in (y, x):
                    tensor.record_stream(aux)
            dh, routed = _first(plan, route, x, peers, _column(w2), backward=True)
            dz, dp = torch.empty_like(z), torch.empty_like(prob)
            _activation_grad[(dh.size(0),)](
                dh, z, prob, None, dz, dp, _WIDTH, 4096, LIMIT=ctx.clamp
            )
            _second(plan, route, dz, peers, _column(w1), backward=True)
            cur.wait_stream(aux)
            aux.wait_stream(cur)
            with torch.cuda.stream(aux):
                state.handle.barrier(channel=2)
                dp_out = return_grad(dp, route, plan)
                dp_out.record_stream(cur)
            # Pack both gradients while the auxiliary stream returns dP.
            # The two long reductions can then issue back to back.
            dzq = _column(dz)
            dyq = _column(*routed)
            dw1 = _wgrad("mx_dw1", xq, dzq, w1)
            dw2 = _wgrad("mx_dw2", yq, dyq, w2)
            # Keep the auxiliary allocations alive through the last NT
            # GEMM and wait for peer writes before reducing the slots.
            aux.wait_stream(cur)
            cur.wait_stream(aux)
            dx = tex.mega_moe_combine(slots)
            state.done.record(cur)
        return dx, dp_out, None, None, dw1, dw2


class MXSourceTrain(torch.autograd.Function):
    """Two-stage EP8. Pull E4M3 + E8M0 X/dY, write BF16 FC2/dX to peer slots."""

    @staticmethod
    def forward(ctx, x, probs, peer, clamp, *weights):
        plan, route, tiles, offsets, prob, (peers, slots), _, _ = peer
        splits = offsets.diff().long()
        e = len(weights) // 2
        a, t1, s, s1 = tex._v900_mxfp8_multi_quantize(weights[:e])
        z, (qx, sx) = _first(plan, route, x, peers, (a, s), tiles=tiles)
        y = x.new_empty((route.numel(), _WIDTH))
        _save_activation(z, prob, None, y, clamp_value=clamp)
        b, t2, sb, s2 = tex._v900_mxfp8_multi_quantize(weights[e:])
        cy, sy = _second(plan, route, y, peers, (b, sb), tiles=tiles, splits=splits)
        _workspace(plan.group).handle.barrier(channel=2)
        ctx.plan, ctx.clamp, ctx.e = plan, clamp, e
        ctx.save_for_backward(
            qx, sx, z, cy, sy, prob, route, tiles, offsets, splits, t1, s1, t2, s2, *weights
        )
        return tex.mega_moe_combine(slots)

    @staticmethod
    def backward(ctx, dy):
        from ._mega_moe_mx import _wgrad as grouped_dw

        qx, sx, z, cy, sy, prob, route, tiles, offsets, splits, t1, s1, t2, s2, *w = (
            ctx.saved_tensors
        )
        plan = ctx.plan
        state = _workspace(plan.group)
        with state.lock:
            peers, slots = _stage_dy(state, plan, dy)
            if not hasattr(state, "mx_aux"):
                state.mx_aux = torch.cuda.Stream(device=dy.device)
            aux, cur = state.mx_aux, torch.cuda.current_stream(dy.device)
            aux.wait_stream(cur)
            with torch.cuda.stream(aux):
                cx, csx = _column(qx, sx, tiles=tiles, offsets=offsets)
            dh, (g, sg) = _first(plan, route, z, peers, (t2, s2), backward=True, tiles=tiles)
            aux.wait_stream(cur)
            with torch.cuda.stream(aux):
                cg, csg = _column(g, sg, tiles=tiles, offsets=offsets)
            dz, dp = torch.empty_like(z), torch.empty_like(prob)
            _activation_grad[(dh.size(0),)](
                dh, z, prob, None, dz, dp, _WIDTH, 4096, LIMIT=ctx.clamp
            )
            cdz, sdz = _second(
                plan, route, dz, peers, (t1, s1), backward=True, tiles=tiles, splits=splits
            )
            cur.wait_stream(aux)
            aux.wait_stream(cur)
            with torch.cuda.stream(aux):
                state.handle.barrier(channel=2)
                dp_out = return_grad(dp, route, plan)
                dp_out.record_stream(cur)
            # Consume the auxiliary column buffers on the main stream before
            # reusing them. Both source operands are grouped by destination expert.
            dw1 = grouped_dw(cx, cdz, w[: ctx.e], splits, csx, sdz)
            dw2 = grouped_dw(cy, cg, w[ctx.e :], splits, sy, csg)
            aux.wait_stream(cur)
            cur.wait_stream(aux)
            dx = tex.mega_moe_combine(slots)
            state.done.record(cur)
        return dx, dp_out, None, None, *dw1, *dw2
