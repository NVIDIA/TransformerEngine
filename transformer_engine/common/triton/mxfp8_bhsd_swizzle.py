# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Triton kernels that permute MXFP8 attention scales to BHSD and swizzle them for the GEMM.

Each kernel reads the SBHD/BSHD scales and writes the GEMM-swizzled BHSD layout directly, for up
to ``MAX_TENSORS`` tensors (query, key, value) in one 1D launch.
"""

import triton
import triton.language as tl

MAX_TENSORS = 3

# Rowwise vectorization modes (selected per tensor at launch time).
ROWWISE_MODE_U8 = tl.constexpr(0)
ROWWISE_MODE_I32 = tl.constexpr(1)
ROWWISE_MODE_U16_DR6 = tl.constexpr(2)
ROWWISE_MODE_U16_DR2 = tl.constexpr(3)
ROWWISE_MODE_I32_DR6_PAIR = tl.constexpr(4)


@triton.jit
def _rowwise_tile_u8(
    src, dst_w, H, S, DR, KP, ss, sb, sh, pid, HB: tl.constexpr, BLOCK_KT: tl.constexpr
):
    # Rowwise scales: matrix [B*H*S, KP] (row (b*H + h)*S + s), swizzled in 128x4 tiles.
    # Pre-swizzle the sequence index on load so transposed stores write 128 contiguous int32 words
    # (512 B) per tile along axis 1.
    n_hb = tl.cdiv(H, HB)
    n_st = S // 128
    hb = pid % n_hb
    st = (pid // n_hb) % n_st
    b = pid // (n_hb * n_st)
    w = tl.arange(0, 128)
    si = (w % 4) * 32 + (w // 4)
    j = tl.arange(0, HB * BLOCK_KT)
    h = hb * HB + j // BLOCK_KT
    kt = j % BLOCK_KT
    s = st * 128 + si
    base = s[:, None] * ss + b * sb + (h * sh)[None, :]
    ok = ((h < H) & (kt < KP // 4))[None, :]
    word = tl.zeros((128, HB * BLOCK_KT), dtype=tl.int32)
    for c in tl.static_range(4):
        k = kt * 4 + c
        v = tl.load(src + base + k[None, :], mask=ok & (k < DR)[None, :], other=0)
        word = word | (v.to(tl.int32) << (8 * c))
    wt = tl.trans(word)
    tile = (b * H + h) * n_st + st
    off = (tile * (KP // 4) + kt)[:, None] * 128 + w[None, :]
    tl.store(dst_w + off, wt, mask=((h < H) & (kt < KP // 4))[:, None])


@triton.jit
def _rowwise_tile_i32(src_i32, dst_w, H, S, ss4, sb4, sh4, pid, HB: tl.constexpr, K: tl.constexpr):
    # Fast path when DR == KP == 4*K (e.g. D = 128, 256, 512) and source is 4-byte aligned.
    # Loads 32-bit packed scale words directly (zero byte shifts/masks) and transposes so stores
    # are unit-stride along w = 0..127.
    n_hb = tl.cdiv(H, HB)
    n_st = S // 128
    hb = pid % n_hb
    st = (pid // n_hb) % n_st
    b = pid // (n_hb * n_st)
    w = tl.arange(0, 128)
    si = (w % 4) * 32 + (w // 4)
    j = tl.arange(0, HB * K)
    h = hb * HB + j // K
    kt = j % K
    s = st * 128 + si
    row = s[:, None] * ss4 + b * sb4 + (h * sh4 + kt)[None, :]
    word = tl.load(src_i32 + row, mask=(h < H)[None, :], other=0)
    wt = tl.trans(word)
    tile = (b * H + h) * n_st + st
    off = (tile * K + kt)[:, None] * 128 + w[None, :]
    tl.store(dst_w + off, wt, mask=(h < H)[:, None])


@triton.jit
def _rowwise_tile_dr6_pair(src_i32, dst_w, H, S, ss4, sb4, pid, HP: tl.constexpr):
    # Fast path when DR == 6 (D = 192, KP = 8), H is even, and source is contiguous & 4B-aligned.
    # Each pair of adjacent heads (2*p, 2*p+1) is 12 bytes = 3 contiguous int32 words, halving
    # load instructions relative to uint16 loads and transposing once per destination tile half.
    n_hp = tl.cdiv(H // 2, HP)
    n_st = S // 128
    hp_b = pid % n_hp
    st = (pid // n_hp) % n_st
    b = pid // (n_hp * n_st)
    w = tl.arange(0, 128)
    si = (w % 4) * 32 + (w // 4)
    pp = tl.arange(0, HP)
    h0 = (hp_b * HP + pp) * 2
    s = st * 128 + si
    base = s[:, None] * ss4 + b * sb4 + (hp_b * (HP * 3) + pp * 3)[None, :]
    ok = (h0 < H)[None, :]
    w0 = tl.load(src_i32 + base, mask=ok, other=0)
    w1 = tl.load(src_i32 + base + 1, mask=ok, other=0)
    w2 = tl.load(src_i32 + base + 2, mask=ok, other=0)
    lo = tl.join(w0, ((w1 >> 16) & 0xFFFF) | (w2 << 16)).reshape(128, 2 * HP)
    hi = tl.join(w1 & 0xFFFF, (w2 >> 16) & 0xFFFF).reshape(128, 2 * HP)
    j = tl.arange(0, 2 * HP)
    h = hp_b * (2 * HP) + j
    tile = (b * H + h) * n_st + st
    ok_t = (h < H)[:, None]
    tl.store(dst_w + (tile * 2)[:, None] * 128 + w[None, :], tl.trans(lo), mask=ok_t)
    tl.store(dst_w + (tile * 2 + 1)[:, None] * 128 + w[None, :], tl.trans(hi), mask=ok_t)


@triton.jit
def _rowwise_tile_u16_dr6(src_u16, dst_w, H, S, ss2, sb2, sh2, pid, HB: tl.constexpr):
    # 2-byte fast path when DR == 6 (D = 192, KP = 8) for odd H or strided/2B-aligned tensors.
    n_hb = tl.cdiv(H, HB)
    n_st = S // 128
    hb = pid % n_hb
    st = (pid // n_hb) % n_st
    b = pid // (n_hb * n_st)
    w = tl.arange(0, 128)
    si = (w % 4) * 32 + (w // 4)
    hh = tl.arange(0, HB)
    h = hb * HB + hh
    s = st * 128 + si
    base = s[:, None] * ss2 + b * sb2 + (h * sh2)[None, :]
    ok = (h < H)[None, :]
    u0 = tl.load(src_u16 + base, mask=ok, other=0).to(tl.int32)
    u1 = tl.load(src_u16 + base + 1, mask=ok, other=0).to(tl.int32)
    u2 = tl.load(src_u16 + base + 2, mask=ok, other=0).to(tl.int32)
    lo = (u0 & 0xFFFF) | ((u1 & 0xFFFF) << 16)
    hi = u2 & 0xFFFF
    tile = (b * H + h) * n_st + st
    ok_t = (h < H)[:, None]
    tl.store(dst_w + (tile * 2)[:, None] * 128 + w[None, :], tl.trans(lo), mask=ok_t)
    tl.store(dst_w + (tile * 2 + 1)[:, None] * 128 + w[None, :], tl.trans(hi), mask=ok_t)


@triton.jit
def _rowwise_tile_u16_dr2(src_u16, dst_w, H, S, ss2, sb2, sh2, pid, HB: tl.constexpr):
    # Fast path when DR == 2 (D = 64, KP = 4) and source is 2-byte aligned.
    n_hb = tl.cdiv(H, HB)
    n_st = S // 128
    hb = pid % n_hb
    st = (pid // n_hb) % n_st
    b = pid // (n_hb * n_st)
    w = tl.arange(0, 128)
    si = (w % 4) * 32 + (w // 4)
    hh = tl.arange(0, HB)
    h = hb * HB + hh
    s = st * 128 + si
    base = s[:, None] * ss2 + b * sb2 + (h * sh2)[None, :]
    ok = (h < H)[None, :]
    u0 = tl.load(src_u16 + base, mask=ok, other=0).to(tl.int32)
    tile = (b * H + h) * n_st + st
    tl.store(dst_w + tile[:, None] * 128 + w[None, :], tl.trans(u0 & 0xFFFF), mask=(h < H)[:, None])


@triton.jit
def _columnwise_tile(
    src, dst_w, H, SC, D, MC, ss, sb, sh, nt, mb, MB: tl.constexpr, SC_DIV4: tl.constexpr
):
    # Columnwise scales: matrix [B*H*SC, NP] (row mc = (b*H + h)*SC + sc), swizzled as the
    # transposed [NP, MC] operand in 128x4 tiles. Word w of tile (nt, q) holds rows
    # mc = 4*q .. 4*q+3 at column n = nt*128 + (w % 4) * 32 + w // 4.
    w = tl.arange(0, 128)
    n = nt * 128 + (w % 4) * 32 + w // 4
    q = mb * MB + tl.arange(0, MB)
    mc0 = q * 4
    if SC_DIV4:
        # When S is a multiple of 128, SC = S // 32 is a multiple of 4 so all four rows in a
        # group share the same (b, h) and advance only along sc by +ss.
        bh0 = mc0 // SC
        row0 = (mc0 % SC) * ss + (bh0 // H) * sb + (bh0 % H) * sh
        row1 = row0 + ss
        row2 = row0 + 2 * ss
        row3 = row0 + 3 * ss
    else:
        mc1 = mc0 + 1
        mc2 = mc0 + 2
        mc3 = mc0 + 3
        bh0 = mc0 // SC
        row0 = (mc0 % SC) * ss + (bh0 // H) * sb + (bh0 % H) * sh
        bh1 = mc1 // SC
        row1 = (mc1 % SC) * ss + (bh1 // H) * sb + (bh1 % H) * sh
        bh2 = mc2 // SC
        row2 = (mc2 % SC) * ss + (bh2 // H) * sb + (bh2 % H) * sh
        bh3 = mc3 // SC
        row3 = (mc3 % SC) * ss + (bh3 // H) * sb + (bh3 % H) * sh
    m = (n < D)[None, :]
    v0 = tl.load(src + row0[:, None] + n[None, :], mask=(mc0 < MC)[:, None] & m, other=0)
    v1 = tl.load(src + row1[:, None] + n[None, :], mask=(mc0 + 1 < MC)[:, None] & m, other=0)
    v2 = tl.load(src + row2[:, None] + n[None, :], mask=(mc0 + 2 < MC)[:, None] & m, other=0)
    v3 = tl.load(src + row3[:, None] + n[None, :], mask=(mc0 + 3 < MC)[:, None] & m, other=0)
    word = (
        v0.to(tl.int32) | (v1.to(tl.int32) << 8) | (v2.to(tl.int32) << 16) | (v3.to(tl.int32) << 24)
    )
    off = (nt * (MC // 4) + q)[:, None] * 128 + w[None, :]
    tl.store(dst_w + off, word, mask=(q < MC // 4)[:, None])


@triton.jit
def rowwise_bhsd_swizzle_kernel(
    s0, d0, h0, sq0, ss0, sb0, sh0, t0,
    s1, d1, h1, sq1, ss1, sb1, sh1, t1,
    s2, d2, h2, sq2, ss2, sb2, sh2, t2,
    HB: tl.constexpr,
    MODE: tl.constexpr,
    K: tl.constexpr,
):  # fmt: skip
    """Homogeneous 1D rowwise kernel (single tile body, zero empty CTAs)."""
    pid = tl.program_id(0)
    if pid < t0:
        s, d, H, sq, ss, sb, sh, lp = s0, d0, h0, sq0, ss0, sb0, sh0, pid
    elif pid < t0 + t1:
        s, d, H, sq, ss, sb, sh, lp = s1, d1, h1, sq1, ss1, sb1, sh1, pid - t0
    else:
        s, d, H, sq, ss, sb, sh, lp = s2, d2, h2, sq2, ss2, sb2, sh2, pid - t0 - t1

    if MODE == ROWWISE_MODE_I32:
        _rowwise_tile_i32(s, d, H, sq, ss, sb, sh, lp, HB, K)
    elif MODE == ROWWISE_MODE_I32_DR6_PAIR:
        _rowwise_tile_dr6_pair(s, d, H, sq, ss, sb, lp, HB)
    elif MODE == ROWWISE_MODE_U16_DR6:
        _rowwise_tile_u16_dr6(s, d, H, sq, ss, sb, sh, lp, HB)
    else:
        _rowwise_tile_u16_dr2(s, d, H, sq, ss, sb, sh, lp, HB)


@triton.jit
def rowwise_bhsd_swizzle_u8_kernel(
    s0, d0, h0, sq0, dr0, kp0, ss0, sb0, sh0, t0,
    s1, d1, h1, sq1, dr1, kp1, ss1, sb1, sh1, t1,
    s2, d2, h2, sq2, dr2, kp2, ss2, sb2, sh2, t2,
    HB: tl.constexpr,
    BLOCK_KT: tl.constexpr,
):  # fmt: skip
    """Generic 1D rowwise byte-load kernel for arbitrary DR or unaligned/strided views."""
    pid = tl.program_id(0)
    if pid < t0:
        s, d, H, sq, dr, kp, ss, sb, sh, lp = (s0, d0, h0, sq0, dr0, kp0, ss0, sb0, sh0, pid)
    elif pid < t0 + t1:
        s, d, H, sq, dr, kp, ss, sb, sh, lp = (s1, d1, h1, sq1, dr1, kp1, ss1, sb1, sh1, pid - t0)
    else:
        s, d, H, sq, dr, kp, ss, sb, sh, lp = (
            s2,
            d2,
            h2,
            sq2,
            dr2,
            kp2,
            ss2,
            sb2,
            sh2,
            pid - t0 - t1,
        )
    _rowwise_tile_u8(s, d, H, sq, dr, kp, ss, sb, sh, lp, HB, BLOCK_KT)


@triton.jit
def rowwise_bhsd_swizzle_mixed_kernel(
    s0, d0, h0, sq0, dr0, kp0, ss0, sb0, sh0, t0,
    s1, d1, h1, sq1, dr1, kp1, ss1, sb1, sh1, t1,
    s2, d2, h2, sq2, dr2, kp2, ss2, sb2, sh2, t2,
    HB: tl.constexpr,
    BLOCK_KT: tl.constexpr,
    M0: tl.constexpr,
    M1: tl.constexpr,
    M2: tl.constexpr,
    K0: tl.constexpr,
    K1: tl.constexpr,
    K2: tl.constexpr,
):  # fmt: skip
    """Heterogeneous 1D rowwise kernel for mixed head dims (e.g. Q/K=192, V=128)."""
    pid = tl.program_id(0)
    if pid < t0:
        if M0 == ROWWISE_MODE_I32:
            _rowwise_tile_i32(s0, d0, h0, sq0, ss0, sb0, sh0, pid, HB, K0)
        elif M0 == ROWWISE_MODE_I32_DR6_PAIR:
            _rowwise_tile_dr6_pair(s0, d0, h0, sq0, ss0, sb0, pid, HB)
        elif M0 == ROWWISE_MODE_U16_DR6:
            _rowwise_tile_u16_dr6(s0, d0, h0, sq0, ss0, sb0, sh0, pid, HB)
        elif M0 == ROWWISE_MODE_U16_DR2:
            _rowwise_tile_u16_dr2(s0, d0, h0, sq0, ss0, sb0, sh0, pid, HB)
        else:
            _rowwise_tile_u8(s0, d0, h0, sq0, dr0, kp0, ss0, sb0, sh0, pid, HB, BLOCK_KT)
    elif pid < t0 + t1:
        lp = pid - t0
        if M1 == ROWWISE_MODE_I32:
            _rowwise_tile_i32(s1, d1, h1, sq1, ss1, sb1, sh1, lp, HB, K1)
        elif M1 == ROWWISE_MODE_I32_DR6_PAIR:
            _rowwise_tile_dr6_pair(s1, d1, h1, sq1, ss1, sb1, lp, HB)
        elif M1 == ROWWISE_MODE_U16_DR6:
            _rowwise_tile_u16_dr6(s1, d1, h1, sq1, ss1, sb1, sh1, lp, HB)
        elif M1 == ROWWISE_MODE_U16_DR2:
            _rowwise_tile_u16_dr2(s1, d1, h1, sq1, ss1, sb1, sh1, lp, HB)
        else:
            _rowwise_tile_u8(s1, d1, h1, sq1, dr1, kp1, ss1, sb1, sh1, lp, HB, BLOCK_KT)
    else:
        lp = pid - t0 - t1
        if M2 == ROWWISE_MODE_I32:
            _rowwise_tile_i32(s2, d2, h2, sq2, ss2, sb2, sh2, lp, HB, K2)
        elif M2 == ROWWISE_MODE_I32_DR6_PAIR:
            _rowwise_tile_dr6_pair(s2, d2, h2, sq2, ss2, sb2, lp, HB)
        elif M2 == ROWWISE_MODE_U16_DR6:
            _rowwise_tile_u16_dr6(s2, d2, h2, sq2, ss2, sb2, sh2, lp, HB)
        elif M2 == ROWWISE_MODE_U16_DR2:
            _rowwise_tile_u16_dr2(s2, d2, h2, sq2, ss2, sb2, sh2, lp, HB)
        else:
            _rowwise_tile_u8(s2, d2, h2, sq2, dr2, kp2, ss2, sb2, sh2, lp, HB, BLOCK_KT)


@triton.jit
def columnwise_bhsd_swizzle_kernel(
    s0, d0, h0, sc0, dd0, mc0, ss0, sb0, sh0, mb0, t0,
    s1, d1, h1, sc1, dd1, mc1, ss1, sb1, sh1, mb1, t1,
    s2, d2, h2, sc2, dd2, mc2, ss2, sb2, sh2, mb2, _t2,
    MB: tl.constexpr,
    SC_DIV4: tl.constexpr,
):  # fmt: skip
    """1D unified columnwise kernel for up to three tensors: SBHD/BSHD -> swizzled BHSD.

    Selects the active tensor parameters before entering a single tile body (avoiding 3x code
    duplication and empty CTAs), traverses mb fastest for contiguous destination writes, and
    hoists (b, h) index math when SC is a multiple of 4.
    """
    pid = tl.program_id(0)
    if pid < t0:
        s, d, H, SC, D, MC, ss, sb, sh, mb, lp = (
            s0,
            d0,
            h0,
            sc0,
            dd0,
            mc0,
            ss0,
            sb0,
            sh0,
            mb0,
            pid,
        )
    elif pid < t0 + t1:
        s, d, H, SC, D, MC, ss, sb, sh, mb, lp = (
            s1,
            d1,
            h1,
            sc1,
            dd1,
            mc1,
            ss1,
            sb1,
            sh1,
            mb1,
            pid - t0,
        )
    else:
        s, d, H, SC, D, MC, ss, sb, sh, mb, lp = (
            s2,
            d2,
            h2,
            sc2,
            dd2,
            mc2,
            ss2,
            sb2,
            sh2,
            mb2,
            pid - t0 - t1,
        )
    _columnwise_tile(s, d, H, SC, D, MC, ss, sb, sh, lp // mb, lp % mb, MB, SC_DIV4)
