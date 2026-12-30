# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Triton kernels that pack the tensors of a context-parallel A2A into one send buffer.

They serve the A2A backward that follows a P2P forward (``use_p2p_fwd_a2a_bwd``). The kernels copy
16-bit values, so the received tensors keep every bit, including the FP32 softmax LSE.
"""

import triton
import triton.language as tl


# Shape and stride arguments are plain run-time integers: Triton would otherwise compile another
# kernel for each of them that is 1 and for each change in their divisibility by 16.
_SHAPE = ("S", "B", "H", "CP")
_STRIDES = tuple(f"stride_{tensor}_{dim}" for tensor in ("q", "k", "v", "o", "do") for dim in "sbh")
_STRIDES += ("stride_lse_b", "stride_lse_h", "stride_lse_s")


@triton.jit(do_not_specialize=_SHAPE + _STRIDES)
def cp_pack_tensors_for_a2a(
    Q,
    K,
    V,
    O,
    DO,
    LSE,
    SEND_BUFFER,
    S,
    B,
    H,
    CP,
    stride_q_s,
    stride_q_b,
    stride_q_h,
    stride_k_s,
    stride_k_b,
    stride_k_h,
    stride_v_s,
    stride_v_b,
    stride_v_h,
    stride_o_s,
    stride_o_b,
    stride_o_h,
    stride_do_s,
    stride_do_b,
    stride_do_h,
    stride_lse_b,
    stride_lse_h,
    stride_lse_s,
    D_QK: tl.constexpr,
    D_V: tl.constexpr,
    BEFORE_ATTN: tl.constexpr,
    D_PACKED: tl.constexpr,
    BLOCK_D: tl.constexpr,
    INDEX64: tl.constexpr,
):
    """Pack the tensors of this CP rank into an A2A send buffer of shape ``[CP, S, B, H, D_PACKED]``.

    The leading dimension is the destination CP rank. Each program packs one ``(rank, s, b, h)``
    entry: the head dimensions of Q, K and V, then, when ``BEFORE_ATTN``, those of O and dO and the
    FP32 LSE as two 16-bit halves. Tensors are viewed as 16-bit integers; Q, K, V, O and dO are
    ``[s, b, h, d]`` with a contiguous head dimension, and the LSE is ``[b, h, s]``.

    When ``BEFORE_ATTN``, the tensors hold the two sequence chunks of this rank (``S`` tokens) and
    ``CP * H`` heads, and rank ``r`` receives heads ``[r * H, (r + 1) * H)``. Otherwise they hold the
    whole sequence (``2 * CP`` chunks of ``S // 2`` tokens) in sequence order and ``H`` heads, and
    rank ``r`` receives chunks ``r`` and ``2 * CP - 1 - r``.
    """
    pid = tl.program_id(0)
    if INDEX64:
        pid = pid.to(tl.int64)
    d = tl.arange(0, BLOCK_D)
    h = pid % H
    b = pid // H % B
    s = pid // (H * B) % S
    rank = pid // (H * B * S)
    if BEFORE_ATTN:
        source_s = s
        source_h = rank * H + h
    else:
        chunk = S // 2
        source_s = tl.where(s < chunk, rank * chunk + s, (2 * CP - 1 - rank) * chunk + s - chunk)
        source_h = h
    values = tl.load(
        Q + source_s * stride_q_s + b * stride_q_b + source_h * stride_q_h + d, d < D_QK, other=0
    )
    values += tl.load(
        K + source_s * stride_k_s + b * stride_k_b + source_h * stride_k_h + d - D_QK,
        (d >= D_QK) & (d < (2 * D_QK)),
        other=0,
    )
    values += tl.load(
        V + source_s * stride_v_s + b * stride_v_b + source_h * stride_v_h + d - (2 * D_QK),
        (d >= (2 * D_QK)) & (d < (2 * D_QK + D_V)),
        other=0,
    )
    if BEFORE_ATTN:
        values += tl.load(
            O
            + source_s * stride_o_s
            + b * stride_o_b
            + source_h * stride_o_h
            + d
            - (2 * D_QK + D_V),
            (d >= (2 * D_QK + D_V)) & (d < (2 * D_QK + 2 * D_V)),
            other=0,
        )
        values += tl.load(
            DO
            + source_s * stride_do_s
            + b * stride_do_b
            + source_h * stride_do_h
            + d
            - (2 * D_QK + 2 * D_V),
            (d >= (2 * D_QK + 2 * D_V)) & (d < (2 * D_QK + 3 * D_V)),
            other=0,
        )
        lse = tl.load(
            LSE + b * stride_lse_b + source_h * stride_lse_h + source_s * stride_lse_s
        ).to(tl.uint32)
        lse_halves = tl.where(d == (2 * D_QK + 3 * D_V), lse & 65535, lse >> 16).to(tl.int16)
        values += tl.where(
            (d >= (2 * D_QK + 3 * D_V)) & (d < (2 * D_QK + 3 * D_V + 2)), lse_halves, 0
        )
    tl.store(SEND_BUFFER + pid * D_PACKED + d, values, d < D_PACKED)


@triton.jit(do_not_specialize=_SHAPE)
def cp_unpack_tensors_for_a2a(
    RECV_BUFFER,
    Q,
    K,
    V,
    O,
    DO,
    LSE,
    S,
    B,
    H,
    CP,
    D_QK: tl.constexpr,
    D_V: tl.constexpr,
    BEFORE_ATTN: tl.constexpr,
    D_PACKED: tl.constexpr,
    BLOCK_D: tl.constexpr,
    INDEX64: tl.constexpr,
):
    """Unpack an A2A receive buffer of ``cp_pack_tensors_for_a2a`` into contiguous tensors.

    The leading dimension of the buffer is the source CP rank. When ``BEFORE_ATTN``, the outputs
    are Q, K, V, O and dO of shape ``[CP * S, B, H, d]`` in sequence order and the LSE of shape
    ``[B, H, CP * S]``. Each source rank sends its two sequence chunks of Q, O and dO, and the K and
    V chunks of the next rank in the P2P ring, which the P2P forward leaves on it. Otherwise the
    outputs are dQ, dK and dV of shape ``[S, B, CP * H, d]``.
    """
    pid = tl.program_id(0)
    if INDEX64:
        pid = pid.to(tl.int64)
    d = tl.arange(0, BLOCK_D)
    h = pid % H
    b = pid // H % B
    s = pid // (H * B) % S
    rank = pid // (H * B * S)
    values = tl.load(RECV_BUFFER + pid * D_PACKED + d, d < D_PACKED, other=0)
    if BEFORE_ATTN:
        chunk = S // 2
        kv_rank = (rank + 1) % CP
        target_s = tl.where(s < chunk, rank * chunk + s, (2 * CP - 1 - rank) * chunk + s - chunk)
        kv_s = tl.where(s < chunk, kv_rank * chunk + s, (2 * CP - 1 - kv_rank) * chunk + s - chunk)
        index = (target_s * B + b) * H + h
        kv_index = (kv_s * B + b) * H + h
    else:
        index = (s * B + b) * (CP * H) + rank * H + h
        kv_index = index
    tl.store(Q + index * D_QK + d, values, d < D_QK)
    tl.store(K + kv_index * D_QK + d - D_QK, values, (d >= D_QK) & (d < (2 * D_QK)))
    tl.store(
        V + kv_index * D_V + d - (2 * D_QK), values, (d >= (2 * D_QK)) & (d < (2 * D_QK + D_V))
    )
    if BEFORE_ATTN:
        tl.store(
            O + index * D_V + d - (2 * D_QK + D_V),
            values,
            (d >= (2 * D_QK + D_V)) & (d < (2 * D_QK + 2 * D_V)),
        )
        tl.store(
            DO + index * D_V + d - (2 * D_QK + 2 * D_V),
            values,
            (d >= (2 * D_QK + 2 * D_V)) & (d < (2 * D_QK + 3 * D_V)),
        )
        tl.store(
            LSE + 2 * ((b * H + h) * S * CP + target_s) + d - (2 * D_QK + 3 * D_V),
            values,
            (d >= (2 * D_QK + 3 * D_V)) & (d < (2 * D_QK + 3 * D_V + 2)),
        )
