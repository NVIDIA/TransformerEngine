# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Bit-preserving packing between balanced sequence and head partitions."""

import triton
import triton.language as tl


# The shape arguments are plain run-time integers: Triton would otherwise compile one more kernel for
# each of them that is 1 and for each change in their divisibility by 16.
_SHAPE = ("S", "B", "H", "CP")
_STRIDES = tuple(f"{tensor}{axis}" for tensor in "QKVODL" for axis in range(3))


@triton.jit(do_not_specialize=_SHAPE + _STRIDES)
def _pack_cp_tensors(
    Q,
    K,
    V,
    O,
    DO,
    LSE,
    WIRE,
    S,
    B,
    H,
    CP,
    Q0,
    Q1,
    Q2,
    K0,
    K1,
    K2,
    V0,
    V1,
    V2,
    O0,
    O1,
    O2,
    D0,
    D1,
    D2,
    L0,
    L1,
    L2,
    DQ: tl.constexpr,
    DV: tl.constexpr,
    FORWARD: tl.constexpr,
    W: tl.constexpr,
    BLOCK: tl.constexpr,
    INDEX64: tl.constexpr,
):
    # One program packs one wire row: the W values of one (peer, token, batch, head). The shape is a
    # runtime argument, so a new sequence length or batch size reuses the compiled kernel.
    row = tl.program_id(0)
    if INDEX64:
        row = row.to(tl.int64)
    f = tl.arange(0, BLOCK)
    h = row % H
    b = row // H % B
    s = row // (H * B) % S
    peer = row // (H * B * S)
    if FORWARD:
        source_s = s
        source_h = peer * H + h
    else:
        half = S // 2
        source_s = tl.where(s < half, peer * half + s, (2 * CP - 1 - peer) * half + s - half)
        source_h = h
    bits = tl.load(Q + source_s * Q0 + b * Q1 + source_h * Q2 + f, f < DQ, other=0)
    bits += tl.load(
        K + source_s * K0 + b * K1 + source_h * K2 + f - DQ,
        (f >= DQ) & (f < (2 * DQ)),
        other=0,
    )
    bits += tl.load(
        V + source_s * V0 + b * V1 + source_h * V2 + f - (2 * DQ),
        (f >= (2 * DQ)) & (f < (2 * DQ + DV)),
        other=0,
    )
    if FORWARD:
        bits += tl.load(
            O + source_s * O0 + b * O1 + source_h * O2 + f - (2 * DQ + DV),
            (f >= (2 * DQ + DV)) & (f < (2 * DQ + 2 * DV)),
            other=0,
        )
        bits += tl.load(
            DO + source_s * D0 + b * D1 + source_h * D2 + f - (2 * DQ + 2 * DV),
            (f >= (2 * DQ + 2 * DV)) & (f < (2 * DQ + 3 * DV)),
            other=0,
        )
        lse = tl.load(LSE + b * L0 + source_h * L1 + source_s * L2).to(tl.uint32)
        halves = tl.where(f == (2 * DQ + 3 * DV), lse & 65535, lse >> 16).to(tl.int16)
        bits += tl.where((f >= (2 * DQ + 3 * DV)) & (f < (2 * DQ + 3 * DV + 2)), halves, 0)
    tl.store(WIRE + row * W + f, bits, f < W)


@triton.jit(do_not_specialize=_SHAPE)
def _unpack_cp_tensors(
    WIRE,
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
    DQ: tl.constexpr,
    DV: tl.constexpr,
    FORWARD: tl.constexpr,
    W: tl.constexpr,
    BLOCK: tl.constexpr,
    INDEX64: tl.constexpr,
):
    # One program unpacks one wire row; see _pack_cp_tensors.
    wire_row = tl.program_id(0)
    if INDEX64:
        wire_row = wire_row.to(tl.int64)
    f = tl.arange(0, BLOCK)
    h = wire_row % H
    b = wire_row // H % B
    s = wire_row // (H * B) % S
    peer = wire_row // (H * B * S)
    bits = tl.load(WIRE + wire_row * W + f, f < W, other=0)
    if FORWARD:
        half = S // 2
        kv_owner = (peer + 1) % CP
        target_s = tl.where(s < half, peer * half + s, (2 * CP - 1 - peer) * half + s - half)
        kv_s = tl.where(s < half, kv_owner * half + s, (2 * CP - 1 - kv_owner) * half + s - half)
        row = (target_s * B + b) * H + h
        kv_row = (kv_s * B + b) * H + h
    else:
        row = (s * B + b) * (CP * H) + peer * H + h
        kv_row = row
    tl.store(Q + row * DQ + f, bits, f < DQ)
    tl.store(K + kv_row * DQ + f - DQ, bits, (f >= DQ) & (f < (2 * DQ)))
    tl.store(V + kv_row * DV + f - (2 * DQ), bits, (f >= (2 * DQ)) & (f < (2 * DQ + DV)))
    if FORWARD:
        tl.store(
            O + row * DV + f - (2 * DQ + DV),
            bits,
            (f >= (2 * DQ + DV)) & (f < (2 * DQ + 2 * DV)),
        )
        tl.store(
            DO + row * DV + f - (2 * DQ + 2 * DV),
            bits,
            (f >= (2 * DQ + 2 * DV)) & (f < (2 * DQ + 3 * DV)),
        )
        tl.store(
            LSE + 2 * ((b * H + h) * S * CP + target_s) + f - (2 * DQ + 3 * DV),
            bits,
            (f >= (2 * DQ + 3 * DV)) & (f < (2 * DQ + 3 * DV + 2)),
        )
