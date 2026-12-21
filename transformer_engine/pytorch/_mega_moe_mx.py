# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# See LICENSE for license information.

"""V900 MXFP8 expert projections. Routing, activations and gradients stay in BF16/FP32."""

import os
from contextlib import nullcontext

import torch
import triton
import triton.language as tl
import transformer_engine_torch as tex

from . import _mega_moe_peer
from ._mega_moe_peer import _workspace
from ._mega_moe_routing import redispatch
from ._mega_moe_train import _activation_grad, _save_activation, _stage
from ._mega_moe_train_route import _peer, prepare, return_grad
from .cpp_extensions import v900_gemm
from .cpp_extensions.gemm import general_grouped_gemm_for_grouped_tensor as grouped_gemm
from .mega_moe import _pack, _restore
from .tensor.mxfp8_tensor import MXFP8Quantizer
from .tensor.storage.grouped_tensor_storage import GroupedTensorStorage


@triton.jit
def _transfer(route, values, peers, cap, H: tl.constexpr, TOPK: tl.constexpr,
              PULL: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    key = tl.load(route + row)
    valid = key >= 0
    slot = key & 0xFFFFFFFF
    peer = _peer(peers, tl.where(valid, key >> 32, 0).to(tl.int32))
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    local = values + row.to(tl.int64) * H + col
    if PULL:
        src = peer + (slot // TOPK) * H + col
        v = tl.load(src, valid & (col < H), 0.0)
        tl.store(local, v, col < H)
    else:
        dst = peer + (slot + cap) * H + col
        tl.store(dst, tl.load(local, col < H, 0.0), valid & (col < H))


def _transfer_rows(route, values, peers, plan, pull):
    rows, hidden = values.shape
    if rows:
        _transfer[(rows, triton.cdiv(hidden, 1024))](
            route, values, tuple(peers), plan.cap, hidden, plan.topk, pull, 1024
        )


def _quantize(x, splits, *, rowwise=True, columnwise=False):
    q = MXFP8Quantizer(tex.DType.kFloat8E4M3, rowwise=rowwise, columnwise=columnwise)
    q.optimize_for_gemm = True
    return tex.group_quantize(x, q, splits.numel(), splits)


def _weights(weights, save_columns):
    # Generate both orientations while the BF16 weight tile is resident.
    # Only the columnwise representation survives until dgrad.
    q = MXFP8Quantizer(tex.DType.kFloat8E4M3, rowwise=True, columnwise=save_columns)
    q.optimize_for_gemm = True
    return q.multi_quantize(weights)


def _use_weight_list(weights):
    # A single dense operand already has its own optimized quantizer.
    return (
        os.getenv("NVTE_MOE_MX_MULTI_WEIGHT", "1") != "0"
        and hasattr(tex, "_v900_mxfp8_multi_quantize")
        and 1 < len(weights) <= 32
        and weights[0].numel() * len(weights) <= 2147483647
        and weights[0].size(0) <= 65535 * 32
        and all(
            w.is_contiguous()
            and w.data_ptr() % 16 == 0
            and w.dtype == torch.bfloat16
            and w.shape == weights[0].shape
            and w.device == weights[0].device
            for w in weights
        )
    )


def _linear(x, weights, splits, *, backward=False):
    if isinstance(weights, GroupedTensorStorage):
        # Both orientations have contiguous K. The dgrad weight is already transposed.
        width = weights.logical_shape[0] // weights.num_tensors
        rows = x.logical_shape[0]
        layout = "TN"
    else:
        width = weights[0].size(int(backward))
        rows = x.rowwise_data.numel() // weights[0].size(int(not backward))
        weights = list(weights)
        layout = "NN" if backward else "TN"
    out = torch.empty((rows, width), dtype=torch.bfloat16, device=splits.device)
    storage = GroupedTensorStorage(
        out.shape, out.dtype, num_tensors=splits.numel(), data=out.flatten(), first_dims=splits
    )
    grouped_gemm(weights, x, storage, layout=layout)
    return out


def _weight_storage(weights, data, scales, *, transposed=False):
    n, k = weights[0].shape
    if transposed:
        n, k = k, n
    return v900_gemm.mx_storage(data, scales, len(weights), (len(weights) * n, k))


def _forward_project(x, weights, splits, training, fused, batch_weights, saved):
    if batch_weights:
        data, col, scales, col_scales = tex._v900_mxfp8_multi_quantize(weights)
        saved.extend((col, col_scales))
        q = _weight_storage(weights, data, scales)
        return _project(x, q, splits, fused)
    q = _weights(weights, training)
    result = _project(x, q, splits, fused)
    if training:
        for weight in q:
            weight.update_usage(rowwise_usage=False)
        saved.extend(q)
    return result


def _use_fused_mx(x, width, splits):
    # Both routing paths pad each expert to a full scale panel.
    return (
        os.getenv("NVTE_MOE_MX_QUANT_TRANSPOSE", "1") != "0"
        and hasattr(tex, "_v900_mxfp8_quantize_transpose")
        and x.dtype == torch.bfloat16
        and x.is_contiguous()
        and x.data_ptr() % 16 == 0
        and splits.dtype == torch.int64
        and 0 < splits.numel() <= 32
        and splits.is_contiguous()
        and x.size(1) % 128 == width % 128 == x.size(0) % 128 == 0
        and 0 < x.size(0) <= 65535 * 32
        and x.size(0) * max(2 * width, x.size(1)) <= 2147483647
        and v900_gemm.is_enabled(x.device)
    )


def _mx_storage(data, scales, splits, width, *, transposed=False):
    # A transposed expert is a regular rowwise matrix with a variable last
    # dimension. Never expose this layout as TE's columnwise_data.
    rows = data.numel() // width
    return v900_gemm.mx_storage(
        data,
        scales,
        splits.numel(),
        (width, rows) if transposed else (rows, width),
        first_dims=None if transposed else splits,
        last_dims=splits if transposed else None,
    )


def _project(x, weights, splits, fused, *, backward=False):
    """Project now and keep only the operand needed for the pending weight gradient."""
    if fused:
        data, saved, scales, saved_scales = tex._v900_mxfp8_quantize_transpose(x, splits)
        q = _mx_storage(data, scales, splits, x.size(1))
    else:
        q = _quantize(x, splits, columnwise=backward)
        saved, saved_scales = (q if backward else x), None
    return _linear(q, weights, splits, backward=backward), saved, saved_scales


def _wgrad(x, grad, weights, splits, x_scales=None, grad_scales=None):
    accumulate = all(v900_gemm.has_main_grad(w) for w in weights)
    outputs = [
        w.main_grad if accumulate else torch.empty_like(w, memory_format=torch.contiguous_format)
        for w in weights
    ]
    if x_scales is not None:
        n, k = weights[0].shape
        xt = _mx_storage(x, x_scales, splits, k, transposed=True)
        gt = _mx_storage(grad, grad_scales, splits, n, transposed=True)
        grouped_gemm(xt, gt, outputs, layout="TN", accumulate=accumulate)
    else:
        xq = _quantize(x, splits, rowwise=False, columnwise=True)
        grouped_gemm(xq, grad, outputs, layout="NT", accumulate=accumulate)
    return [v900_gemm.mark_accumulated(w) for w in weights] if accumulate else outputs


def _pad_routes(x, prob, offsets):
    # Each expert starts a fresh 128-row scale panel. Keep the inverse mapping
    # for the source rows and never include padding in returned values or dP.
    counts = offsets.diff().long()
    splits = (counts + 127) // 128 * 128
    starts = splits.cumsum(0) - splits
    gap = torch.repeat_interleave(starts - offsets[:-1], counts, output_size=x.size(0))
    live = torch.arange(x.size(0), device=x.device) + gap
    rows = int(splits.sum())
    packed = x.new_zeros((rows, x.size(1))).index_copy_(0, live, x)
    prob = prob.new_zeros(rows).index_copy_(0, live, prob)
    return packed, prob, splits, live


class _MXTrain(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, ids, probs, group, peer_route, clamp_value, *weights):
        ctx.clamp_value = clamp_value
        experts = len(weights) // 2
        w1, w2 = weights[:experts], weights[experts:]
        width = w2[0].size(1)
        if peer_route is not None:
            plan, route, _, offsets, prob, staged, _, _ = peer_route
            peers, slots = staged
            splits = offsets.diff().long()
            packed = x.new_empty((route.numel(), x.size(1)))
            _transfer_rows(route, packed, peers, plan, True)
            order = None
        else:
            local, prob, offsets, order, plan = _pack(
                x, ids, probs, experts, "" if group is None else group.group_name
            )
            packed, prob, splits, route = _pad_routes(local, prob, offsets)

        cached = []
        xs = ys = None
        ctx.batch_weights = False
        if packed.size(0):
            training = any(ctx.needs_input_grad)
            fused = training and _use_fused_mx(packed, width, splits)
            ctx.batch_weights = fused and _use_weight_list(w1) and _use_weight_list(w2)
            z, packed, xs = _forward_project(
                packed, w1, splits, training, fused, ctx.batch_weights, cached
            )
            y = x.new_empty((z.size(0), width))
            _save_activation(z, prob, None, y, clamp_value=clamp_value)
            result, y, ys = _forward_project(
                y, w2, splits, training, fused, ctx.batch_weights, cached
            )
        else:
            z, y, result = x.new_empty((0, 2 * width)), x.new_empty((0, width)), packed
        ctx.plan, ctx.experts, ctx.peer = plan, experts, peer_route is not None
        ctx.save_for_backward(packed, xs, z, y, ys, prob, splits, route, order, *weights, *cached)
        if ctx.peer:
            _transfer_rows(route, result, peers, plan, False)
            _workspace(group).handle.barrier(channel=2)
        else:
            slots = _restore(result.index_select(0, route), order, plan)
        return tex.mega_moe_combine(slots)

    @staticmethod
    def backward(ctx, dy):
        x, xs, z, y, ys, prob, splits, route, order, *weights = ctx.saved_tensors
        fused = xs is not None
        plan, e = ctx.plan, ctx.experts
        w1, w2 = weights[:e], weights[e : 2 * e]
        if ctx.batch_weights:
            t1, s1, t2, s2 = weights[2 * e :]
            qw1 = _weight_storage(w1, t1, s1, transposed=True)
            qw2 = _weight_storage(w2, t2, s2, transposed=True)
        else:
            qw1, qw2 = weights[2 * e : 3 * e], weights[3 * e :]
        state = _workspace(plan.group) if ctx.peer else None
        routed = z.new_empty((z.size(0), w1[0].size(1)))
        with state.lock if ctx.peer else nullcontext():
            if ctx.peer:
                peers, slots = _stage(state, plan.group, dy, plan.cap, plan.topk, plan.dropped)
                _transfer_rows(route, routed, peers, plan, True)
            else:
                expanded = dy.unsqueeze(1).expand(-1, plan.topk, -1)
                received = redispatch(expanded, plan).index_select(0, order)
                routed.zero_().index_copy_(0, route, received)
            dz, dp = torch.empty_like(z), torch.empty_like(prob)
            if z.size(0):
                dh, dyq, dys = _project(routed, qw2, splits, fused, backward=True)
                width = w2[0].size(1)
                _activation_grad[(z.size(0),)](
                    dh,
                    z,
                    prob,
                    None,
                    dz,
                    dp,
                    width,
                    triton.next_power_of_2(width),
                    LIMIT=ctx.clamp_value,
                )
                result, dzq, dzs = _project(dz, qw1, splits, fused, backward=True)
            else:
                result = routed
            if ctx.peer:
                _transfer_rows(route, result, peers, plan, False)
                state.handle.barrier(channel=2)
            else:
                slots = _restore(result.index_select(0, route), order, plan)
            dx = tex.mega_moe_combine(slots)
            if ctx.peer:
                state.done.record(torch.cuda.current_stream(x.device))
        if z.size(0):
            dw2 = _wgrad(y, dyq, w2, splits, ys, dys)
            dw1 = _wgrad(x, dzq, w1, splits, xs, dzs)
        else:
            dw1, dw2 = ([torch.zeros_like(w) for w in ws] for ws in (w1, w2))
        dp = (
            return_grad(dp, route, plan)
            if ctx.peer
            else _restore(dp.index_select(0, route), order, plan)
        )
        return dx, None, dp, None, None, None, *dw1, *dw2


def mx_forward(x, ids, probs, w1, w2, group, clamp_value=None):
    if group is not None and group.size() in (8, 16) and _mega_moe_peer._peer_supported(group, x.device):
        state = _workspace(group)
        if state.training_supported:
            aligned = all(w.is_contiguous() and w.data_ptr() % 16 == 0 for w in (*w1, *w2))
            with state.lock:
                if state.fused is not None:
                    torch.cuda.current_stream(x.device).wait_event(state.done)
                # Only advertise the alternate source layout. The existing
                # routing collective must agree before any rank uses it.
                # Include the no-grad forward of checkpointed training.
                source_mx = os.getenv("NVTE_MOE_MX_SOURCE") == "1"
                two_stage = (
                    os.getenv("NVTE_MOE_MX_FUSION") == "two"
                    and group.size() == 8
                    and (len(w1) == 1 or (source_mx and len(w1) == 6))
                    and x.shape == (4096, 5120)
                    and x.is_contiguous()
                    and x.data_ptr() % 16 == 0
                    and ids.size(1) == 6
                    and w2[0].size(1) == 2304
                    and clamp_value == 10.0
                )
                if two_stage and source_mx:
                    two_stage = 2
                with torch.no_grad():
                    peer = prepare(
                        x, ids, probs, len(w1), w2[0].size(1), aligned, group, two_stage=two_stage
                    )
                if peer is not None:
                    try:
                        if peer[0].two_stage == 2:
                            from ._mega_moe_mx_two_stage import MXSourceTrain

                            return MXSourceTrain.apply(x, probs, peer, clamp_value, *w1, *w2)
                        if peer[0].two_stage:
                            from ._mega_moe_mx_two_stage import MXTwoStage

                            return MXTwoStage.apply(x, probs, peer, clamp_value, w1[0], w2[0])
                        return _MXTrain.apply(x, ids, probs, group, peer, clamp_value, *w1, *w2)
                    finally:
                        state.done.record(torch.cuda.current_stream(x.device))
    return _MXTrain.apply(x, ids, probs, group, None, clamp_value, *w1, *w2)
