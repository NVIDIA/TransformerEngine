# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""PyTorch wrapper for the fused BHSD permute + GEMM swizzle of MXFP8 attention scales."""

from typing import List

import torch
import triton

from transformer_engine.common.triton.mxfp8_bhsd_swizzle import (
    MAX_TENSORS,
    ROWWISE_MODE_I32,
    ROWWISE_MODE_I32_DR6_PAIR,
    ROWWISE_MODE_U8,
    ROWWISE_MODE_U16_DR2,
    ROWWISE_MODE_U16_DR6,
    columnwise_bhsd_swizzle_kernel,
    rowwise_bhsd_swizzle_kernel,
    rowwise_bhsd_swizzle_mixed_kernel,
    rowwise_bhsd_swizzle_u8_kernel,
)

_MODE_I32 = ROWWISE_MODE_I32.value
_MODE_I32_DR6_PAIR = ROWWISE_MODE_I32_DR6_PAIR.value
_MODE_U8 = ROWWISE_MODE_U8.value
_MODE_U16_DR2 = ROWWISE_MODE_U16_DR2.value
_MODE_U16_DR6 = ROWWISE_MODE_U16_DR6.value

# Heads (or head pairs for DR=6) per rowwise program and 4-row groups per columnwise program.
_ROWWISE_HEADS = 16
_ROWWISE_HEAD_PAIRS = 16
_COLUMNWISE_GROUPS = 4


def _align(x: int, a: int) -> int:
    return (x + a - 1) // a * a


def _dims(scale: torch.Tensor, src_format: str):
    """(B, S, H, D, stride_s, stride_b, stride_h) of a 4D SBHD/BSHD scale tensor."""
    if src_format == "sbhd":
        S, B, H, D = scale.shape
        ss, sb, sh, _ = scale.stride()
    else:
        B, S, H, D = scale.shape
        sb, ss, sh, _ = scale.stride()
    return B, S, H, D, ss, sb, sh


def _select_rowwise_mode(
    rs: torch.Tensor, B: int, H: int, DR: int, KP: int, ss: int, sb: int, sh: int
):
    """Select the widest safe vectorized load mode for a rowwise scale tensor."""
    ptr = rs.data_ptr()
    if (
        DR == KP
        and DR % 4 == 0
        and sh == DR
        and (DR // 4) in (1, 2, 4, 8)
        and ptr % 4 == 0
        and ss % 4 == 0
        and (B == 1 or sb % 4 == 0)
    ):
        return _MODE_I32
    if (
        DR == 6
        and H % 2 == 0
        and rs.is_contiguous()
        and ptr % 4 == 0
        and ss % 4 == 0
        and (B == 1 or sb % 4 == 0)
    ):
        return _MODE_I32_DR6_PAIR
    if DR in (2, 6) and sh == DR and ptr % 2 == 0 and ss % 2 == 0 and (B == 1 or sb % 2 == 0):
        return _MODE_U16_DR6 if DR == 6 else _MODE_U16_DR2
    return _MODE_U8


def can_fuse_transpose_swizzle(fp8_tensors: List, src_format: str) -> bool:
    """Whether :func:`fused_transpose_swizzle` supports these tensors.

    Requires at most three tensors with 4D uint8 scales that are contiguous in the last
    dimension, and sequence lengths that are multiples of 128.
    """
    if src_format not in ("bshd", "sbhd") or not 0 < len(fp8_tensors) <= MAX_TENSORS:
        return False
    for t in fp8_tensors:
        for scale in (t._rowwise_scale_inv, t._columnwise_scale_inv):
            if scale is None:
                continue
            if scale.dim() != 4 or scale.dtype != torch.uint8 or scale.stride(-1) != 1:
                return False
        if t._rowwise_scale_inv is not None:
            if _dims(t._rowwise_scale_inv, src_format)[1] % 128 != 0:
                return False
        if t._columnwise_scale_inv is not None:
            B, SC, H, *_ = _dims(t._columnwise_scale_inv, src_format)
            if (B * H * SC) % 4 != 0:
                return False
    return any(
        t._rowwise_scale_inv is not None or t._columnwise_scale_inv is not None for t in fp8_tensors
    )


def fused_transpose_swizzle(fp8_tensors: List, src_format: str) -> None:
    """Permute MXFP8 scales from ``src_format`` to BHSD and swizzle them for the GEMM.

    Byte-identical to ``multi_tensor_transpose_to_bhsd`` followed by
    ``multi_tensor_swizzle_scales_for_gemm_unchecked_`` (see ``mxfp8_transpose_swizzle``), with
    one kernel per direction instead of two. The scales of all tensors go to one buffer.
    Modifies the tensors in place; check :func:`can_fuse_transpose_swizzle` first.
    """
    rows, cols, total = [], [], 0
    for t in fp8_tensors:
        rs = t._rowwise_scale_inv
        if rs is not None:
            B, S, H, DR, ss, sb, sh = _dims(rs, src_format)
            KP = _align(DR, 4)
            mode = _select_rowwise_mode(rs, B, H, DR, KP, ss, sb, sh)
            k_i32 = DR // 4 if mode == _MODE_I32 else 1
            rows.append((t, rs, B, S, H, DR, KP, ss, sb, sh, mode, k_i32))
        cs = t._columnwise_scale_inv
        if cs is not None:
            B, SC, H, D, ss, sb, sh = _dims(cs, src_format)
            NP = _align(D, 128)
            MC = B * H * SC
            cols.append((t, cs, SC, H, D, NP, MC, ss, sb, sh))

    # Order rowwise slots canonically so permutations of mixed head dims (e.g. 192/128) reuse one
    # compiled Triton specialization.
    rows.sort(key=lambda item: (item[10], item[11], item[5]))
    for idx, item in enumerate(rows):
        B, S, H, KP = item[2], item[3], item[4], item[6]
        rows[idx] = (item[0], item[1], total, *item[2:])
        total += B * H * S * KP
    for idx, item in enumerate(cols):
        MC, NP = item[6], item[5]
        cols[idx] = (item[0], item[1], total, *item[2:])
        total += MC * NP

    device = (rows or cols)[0][1].device
    buf = torch.empty(total, dtype=torch.uint8, device=device)
    buf_i32 = buf.view(torch.int32)

    # Rowwise launch: 1D grid with a single active tile body for homogeneous modes.
    if rows:
        row_args, row_modes, total_row_programs, max_kp = [], [], 0, 4
        for t, rs, off, B, S, H, DR, KP, ss, sb, sh, mode, k_i32 in rows:
            out = buf[off : off + B * H * S * KP]
            if mode == _MODE_I32:
                src_view = rs.view(torch.int32)
                ss_v, sb_v, sh_v = ss // 4, sb // 4, sh // 4
                programs = B * triton.cdiv(H, _ROWWISE_HEADS) * (S // 128)
            elif mode == _MODE_I32_DR6_PAIR:
                src_view = rs.view(-1).view(torch.int32)
                ss_v, sb_v, sh_v = ss // 4, sb // 4, sh // 4
                programs = B * triton.cdiv(H // 2, _ROWWISE_HEAD_PAIRS) * (S // 128)
            elif mode in (_MODE_U16_DR6, _MODE_U16_DR2):
                src_view = rs.view(torch.uint16)
                ss_v, sb_v, sh_v = ss // 2, sb // 2, sh // 2
                programs = B * triton.cdiv(H, _ROWWISE_HEADS) * (S // 128)
            else:
                src_view = rs
                ss_v, sb_v, sh_v = ss, sb, sh
                programs = B * triton.cdiv(H, _ROWWISE_HEADS) * (S // 128)
            row_args.append(
                (src_view, out.view(torch.int32), H, S, DR, KP, ss_v, sb_v, sh_v, programs)
            )
            row_modes.append((mode, k_i32))
            total_row_programs += programs
            max_kp = max(max_kp, KP)
            t._rowwise_scale_inv = out.view(B * H * S, KP)

        mode_k_set = set(row_modes)
        block_kt = triton.next_power_of_2(max_kp // 4)
        dummy_src = buf[:4].view(row_args[0][0].dtype)
        dummy_row = (dummy_src, buf_i32, 1, 128, 0, 4, 0, 0, 0, 0)
        if len(mode_k_set) == 1 and row_modes[0][0] != _MODE_U8:
            only_mode = row_modes[0][0]
            row_args += [dummy_row] * (MAX_TENSORS - len(row_args))
            flat = []
            for src_v, dst_v, H, S, _DR, _KP, ss_v, sb_v, sh_v, progs in row_args:
                flat.extend((src_v, dst_v, H, S, ss_v, sb_v, sh_v, progs))
            rowwise_bhsd_swizzle_kernel[(total_row_programs,)](
                *flat,
                HB=_ROWWISE_HEAD_PAIRS if only_mode == _MODE_I32_DR6_PAIR else _ROWWISE_HEADS,
                MODE=only_mode,
                K=row_modes[0][1],
            )
        elif mode_k_set == {(_MODE_U8, 1)}:
            row_args += [dummy_row] * (MAX_TENSORS - len(row_args))
            rowwise_bhsd_swizzle_u8_kernel[(total_row_programs,)](
                *[a for args in row_args for a in args],
                HB=_ROWWISE_HEADS,
                BLOCK_KT=block_kt,
            )
        else:
            u8_dummy = (buf, buf_i32, 1, 128, 0, 4, 0, 0, 0, 0)
            row_args += [u8_dummy] * (MAX_TENSORS - len(row_args))
            row_modes += [(_MODE_U8, 1)] * (MAX_TENSORS - len(row_modes))
            rowwise_bhsd_swizzle_mixed_kernel[(total_row_programs,)](
                *[a for args in row_args for a in args],
                HB=_ROWWISE_HEADS,
                BLOCK_KT=block_kt,
                M0=row_modes[0][0],
                M1=row_modes[1][0],
                M2=row_modes[2][0],
                K0=row_modes[0][1],
                K1=row_modes[1][1],
                K2=row_modes[2][1],
            )

    # Columnwise launch: 1D unified grid (t0 + t1 + t2) traversing mb fastest.
    if cols:
        col_args, col_programs, all_sc_div4 = [], 0, True
        for t, cs, off, SC, H, D, NP, MC, ss, sb, sh in cols:
            out = buf[off : off + MC * NP]
            n_tiles = NP // 128
            mb_blocks = triton.cdiv(MC // 4, _COLUMNWISE_GROUPS)
            programs = n_tiles * mb_blocks
            col_args.append(
                (cs, out.view(torch.int32), H, SC, D, MC, ss, sb, sh, mb_blocks, programs)
            )
            all_sc_div4 = all_sc_div4 and (SC % 4 == 0)
            col_programs += programs
            t._columnwise_scale_inv = out.view(MC, NP)
        col_args += [(buf, buf_i32, 1, 1, 0, 4, 0, 0, 0, 1, 0)] * (MAX_TENSORS - len(col_args))
        columnwise_bhsd_swizzle_kernel[(col_programs,)](
            *[a for args in col_args for a in args],
            MB=_COLUMNWISE_GROUPS,
            SC_DIV4=all_sc_div4,
        )

    for t in fp8_tensors:
        t._with_gemm_swizzled_scales = True
