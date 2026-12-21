# Copyright (c) 2026, Alibaba Group.
# SPDX-License-Identifier: Apache-2.0
"""Conversion of TE MXFP8 (E8M0, 1x32) scales into DeepGEMM's FP32 form.

TE stores scale inverses as padded ``uint8`` E8M0 tensors:

* rowwise:    ``[round_up(rows, 128), round_up(k / 32, 4)]``
* columnwise: ``[round_up(rows / 32, 4), round_up(k, 128)]``

DeepGEMM accepts unpacked FP32 scales of shape ``[rows, ceil(k / 32)]`` whose
values are exact powers of two, and performs the UE8M0 packing itself. Feeding
it FP32 avoids duplicating the packing/transpose logic and keeps the adapter
correct across DeepGEMM revisions.
"""

import torch

MXFP8_BLOCK = 32


def _to_fp32_pow2(sf_u8: torch.Tensor) -> torch.Tensor:
    # E8M0: value = 2 ** (byte - 127); 0xFF is NaN and is left as inf.
    return torch.pow(2.0, sf_u8.to(torch.int32).to(torch.float32) - 127.0)


def unswizzle_128x4(sf_u8: torch.Tensor, rows: int, k: int) -> torch.Tensor:
    """Invert TE's cuBLAS 128x4 scale swizzle (mirrors TE's reference recipe).

    The swizzled buffer is a permutation of a ``[round_up(rows,128),
    round_up(k_blocks,4)]`` tile viewed as ``[m_tiles, k_tiles, 32, 4, 4]``.
    """
    k_blocks = (k + MXFP8_BLOCK - 1) // MXFP8_BLOCK
    rounded_m = ((rows + 127) // 128) * 128
    rounded_k = ((k_blocks + 3) // 4) * 4
    if sf_u8.numel() != rounded_m * rounded_k:
        raise ValueError(
            f"swizzled scale buffer has {sf_u8.numel()} elements, expected {rounded_m * rounded_k}"
        )
    tmp = sf_u8.reshape(rounded_m // 128, rounded_k // 4, 32, 4, 4)
    tmp = tmp.permute(0, 3, 2, 1, 4)
    return tmp.reshape(rounded_m, rounded_k)[:rows, :k_blocks]


def columnwise_scales_to_compact(sf_u8: torch.Tensor, rows: int, k: int, swizzled: bool) -> torch.Tensor:
    """Squeeze TE columnwise E8M0 scales to ``[rows / 32, k]`` uint8.

    TE stores columnwise scales as ``[round_up(rows / 32, 4), round_up(k, 128)]``.
    When swizzled, the buffer is permuted as ``[k_tiles, m_tiles, 32, 4, 4]``
    where the 128-aligned axis is the feature axis (``k``); the inverse gathers
    each ``(32-row block, feature)`` pair back to row-major order.
    """
    n_blocks = (rows + MXFP8_BLOCK - 1) // MXFP8_BLOCK
    padded_blocks = ((n_blocks + 3) // 4) * 4
    padded_k = ((k + 127) // 128) * 128
    if sf_u8 is None or sf_u8.dim() != 2:
        raise ValueError("MXFP8 columnwise scales must be a 2-D uint8 tensor")
    if sf_u8.dtype != torch.uint8:
        raise ValueError(f"expected uint8 E8M0 scales, got {sf_u8.dtype}")
    if sf_u8.shape[0] < padded_blocks or sf_u8.shape[1] < padded_k:
        raise ValueError(
            f"columnwise scale tensor {tuple(sf_u8.shape)} too small for "
            f"padded_blocks={padded_blocks}, padded_k={padded_k}"
        )
    if swizzled:
        k_pad, m_pad = sf_u8.shape[0], sf_u8.shape[1]
        if k_pad % 4 != 0 or m_pad % 128 != 0:
            raise ValueError(
                f"swizzled columnwise scales must be [multiple of 4, multiple of 128], "
                f"got {tuple(sf_u8.shape)}"
            )
        tiles = sf_u8.reshape(m_pad // 128, k_pad // 4, 32, 4, 4)
        compact = tiles.permute(1, 4, 0, 3, 2).reshape(k_pad, m_pad)
    else:
        compact = sf_u8
    if compact.shape[0] < n_blocks or compact.shape[1] < k:
        raise ValueError(
            f"compact columnwise scales {tuple(compact.shape)} too small for "
            f"n_blocks={n_blocks}, k={k}"
        )
    return compact[:n_blocks, :k].contiguous()


def packed_scales_int32(sf_u8: torch.Tensor, rows: int, k: int, swizzled: bool) -> torch.Tensor:
    """Convert TE E8M0 scales to DeepGEMM's packed int32, MN-major layout.

    Output: ``[rows, ceil(k/128)]`` int32 with strides ``(1, align(rows,4))``.
    Four consecutive 32-element blocks are packed little-endian into one int32,
    which is exactly TE's byte order after unswizzling.
    """
    k_blocks = (k + MXFP8_BLOCK - 1) // MXFP8_BLOCK
    if swizzled:
        sf_u8 = unswizzle_128x4(sf_u8, rows, k)
    padded_k = ((k_blocks + 3) // 4) * 4
    if sf_u8.shape[0] < rows or sf_u8.shape[1] < padded_k:
        padded = torch.zeros((rows, padded_k), dtype=torch.uint8, device=sf_u8.device)
        copy_rows = min(rows, sf_u8.shape[0])
        copy_k = min(padded_k, sf_u8.shape[1])
        padded[:copy_rows, :copy_k] = sf_u8[:copy_rows, :copy_k]
        sf_u8 = padded
    else:
        sf_u8 = sf_u8[:rows, :padded_k].contiguous()

    packed = sf_u8.view(torch.int32)  # [rows, padded_k / 4]
    align_rows = ((rows + 3) // 4) * 4
    buf = torch.zeros((packed.shape[1], align_rows), dtype=torch.int32, device=sf_u8.device)
    buf[:, :rows] = packed.t()
    return buf.t()[:rows]


def _round_up(value: int, multiple: int) -> int:
    return ((value + multiple - 1) // multiple) * multiple


def _prepacked_rowwise_block(
    sf_u8: torch.Tensor, padded_rows: int, padded_kb: int, swizzled: bool
):
    """TE rowwise E8M0 block -> DeepGEMM-for-sail prepacked UE8M0 int32.

    DeepGEMM-for-sail's prepacked layout is TE's 128x4 swizzle with four
    consecutive ``d4`` bytes viewed as one little-endian int32
    (``[tile_m][tile_k][b][a]`` int32), so swizzled scales are a pure view.
    Compact scales need only one permutation + copy for the whole block.
    """
    if sf_u8.dtype != torch.uint8 or not sf_u8.is_contiguous():
        return None
    if (
        padded_rows <= 0
        or padded_rows % 128 != 0
        or padded_kb <= 0
        or padded_kb % 4 != 0
    ):
        return None
    if sf_u8.numel() != padded_rows * padded_kb or sf_u8.storage_offset() % 4 != 0:
        return None
    packed_cols = padded_kb // 4
    if swizzled:
        return sf_u8.reshape(-1).view(torch.int32).view(padded_rows, packed_cols)
    tiles = sf_u8.reshape(padded_rows // 128, 4, 32, packed_cols, 4)
    swizzled_bytes = tiles.permute(0, 3, 2, 1, 4).contiguous()
    return swizzled_bytes.reshape(-1).view(torch.int32).view(padded_rows, packed_cols)


def _prepacked_columnwise_block(
    sf_u8: torch.Tensor, padded_blocks: int, padded_k: int, swizzled: bool
):
    """TE columnwise E8M0 block -> DeepGEMM-for-sail prepacked int32.

    The columnwise scale grid is ``[row_blocks, K]``; transposed it is a
    ``[K, row_blocks]`` rowwise grid, so the prepacked shell shape is
    ``[padded_k, padded_blocks / 4]`` int32.
    """
    if sf_u8.dtype != torch.uint8 or not sf_u8.is_contiguous():
        return None
    if (
        padded_blocks <= 0
        or padded_blocks % 4 != 0
        or padded_k <= 0
        or padded_k % 128 != 0
    ):
        return None
    if sf_u8.numel() != padded_blocks * padded_k or sf_u8.storage_offset() % 4 != 0:
        return None
    packed_cols = padded_blocks // 4
    if swizzled:
        return sf_u8.reshape(-1).view(torch.int32).view(padded_k, packed_cols)
    tiles = sf_u8.reshape(packed_cols, 4, padded_k // 128, 4, 32)
    swizzled_bytes = tiles.permute(2, 0, 4, 3, 1).contiguous()
    return swizzled_bytes.reshape(-1).view(torch.int32).view(padded_k, packed_cols)


def grouped_activation_rowwise_prepacked(sf_flat, rows, k, swizzled):
    """Prepacked rowwise scales for flat grouped activations ``[sum(rows), K]``."""
    if sf_flat.dtype != torch.uint8 or not sf_flat.is_contiguous() or not rows:
        return None
    if any(r % 128 != 0 for r in rows):
        return None
    kb_pad = _round_up((k + MXFP8_BLOCK - 1) // MXFP8_BLOCK, 4)
    total_rows = sum(rows)
    if total_rows <= 0 or sf_flat.numel() != total_rows * kb_pad:
        return None
    return _prepacked_rowwise_block(sf_flat.reshape(-1), total_rows, kb_pad, swizzled)


def grouped_weights_rowwise_prepacked(sf_flat, rows, k, swizzled):
    """Prepacked rowwise scales for grouped weights ``[G, N, K]``."""
    if sf_flat.dtype != torch.uint8 or not sf_flat.is_contiguous() or not rows:
        return None
    if any(r != rows[0] for r in rows):
        return None
    kb_pad = _round_up((k + MXFP8_BLOCK - 1) // MXFP8_BLOCK, 4)
    padded_rows = _round_up(rows[0], 128)
    groups = len(rows)
    if padded_rows <= 0 or sf_flat.numel() != groups * padded_rows * kb_pad:
        return None
    flat = _prepacked_rowwise_block(
        sf_flat.reshape(-1), groups * padded_rows, kb_pad, swizzled
    )
    if flat is None:
        return None
    return flat.view(groups, padded_rows, kb_pad // 4)


def grouped_weights_columnwise_prepacked(sf_flat, rows, k, swizzled):
    """Prepacked columnwise scales for grouped weights ``[G, K, N]``."""
    if sf_flat.dtype != torch.uint8 or not sf_flat.is_contiguous() or not rows:
        return None
    if any(r != rows[0] for r in rows):
        return None
    padded_blocks = _round_up((rows[0] + MXFP8_BLOCK - 1) // MXFP8_BLOCK, 4)
    padded_k = _round_up(k, 128)
    groups = len(rows)
    if padded_k <= 0 or sf_flat.numel() != groups * padded_blocks * padded_k:
        return None
    packed_cols = padded_blocks // 4
    if swizzled:
        return sf_flat.reshape(-1).view(torch.int32).view(groups, padded_k, packed_cols)
    tiles = sf_flat.reshape(groups, packed_cols, 4, padded_k // 128, 4, 32)
    swizzled_bytes = tiles.permute(0, 3, 1, 5, 4, 2).contiguous()
    return swizzled_bytes.reshape(-1).view(torch.int32).view(
        groups, padded_k, packed_cols
    )


def _grouped_columnwise_swizzled_to_global(sf_flat, rows, padded_k):
    cols_tiles = padded_k // 128
    chunks = []
    offset = 0
    total_row_tiles = 0
    for r in rows:
        row_tiles = r // 128
        chunk_numel = row_tiles * cols_tiles * 512
        if row_tiles <= 0 or offset + chunk_numel > sf_flat.numel():
            return None
        chunks.append(
            sf_flat[offset: offset + chunk_numel].view(cols_tiles, row_tiles, 512)
        )
        offset += chunk_numel
        total_row_tiles += row_tiles
    if offset != sf_flat.numel() or total_row_tiles <= 0:
        return None
    if len(chunks) == 1:
        return chunks[0].reshape(-1)
    out = torch.empty(
        (cols_tiles, total_row_tiles, 512),
        dtype=sf_flat.dtype,
        device=sf_flat.device,
    )
    pos = 0
    for chunk in chunks:
        row_tiles = chunk.shape[1]
        out[:, pos: pos + row_tiles, :] = chunk
        pos += row_tiles
    return out.reshape(-1)


def grouped_activation_columnwise_prepacked(sf_flat, rows, k, swizzled):
    """Prepacked columnwise scales for flat grouped activations ``[sum(rows), K]``."""
    if sf_flat.dtype != torch.uint8 or not sf_flat.is_contiguous() or not rows:
        return None
    if any(r % 128 != 0 for r in rows):
        return None
    total_rows = sum(rows)
    if total_rows <= 0:
        return None
    row_blocks = total_rows // MXFP8_BLOCK
    padded_k = _round_up(k, 128)
    if padded_k <= 0 or sf_flat.numel() != row_blocks * padded_k:
        return None
    if swizzled and len(rows) > 1 and padded_k > 128:
        # Each group's swizzle restarts per tensor (col_tile outer, row_tile
        # inner); regroup row tiles per col_tile into the global layout.
        flat = _grouped_columnwise_swizzled_to_global(
            sf_flat.reshape(-1), rows, padded_k
        )
        if flat is None:
            return None
        return flat.view(torch.int32).view(padded_k, row_blocks // 4)
    return _prepacked_columnwise_block(
        sf_flat.reshape(-1), row_blocks, padded_k, swizzled
    )


def grouped_activation_columnwise_prepacked_parts(parts, rows, k):
    """Merge per-tensor columnwise prepacked scales into the global layout."""
    if not parts or len(parts) != len(rows):
        return None
    if any(p is None or p.dtype != torch.int32 for p in parts):
        return None
    padded_k = _round_up(k, 128)
    total_row_tiles = 0
    flat_parts = []
    for part, r in zip(parts, rows):
        if r % 128 != 0:
            return None
        row_tiles = r // 128
        if part.numel() != padded_k * row_tiles:
            return None
        flat_parts.append(part.view(torch.uint8).reshape(-1))
        total_row_tiles += row_tiles
    if total_row_tiles <= 0:
        return None
    flat = torch.cat(flat_parts)
    if len(parts) == 1:
        out = flat
    else:
        out = _grouped_columnwise_swizzled_to_global(flat, rows, padded_k)
        if out is None:
            return None
    return out.view(torch.int32).view(padded_k, total_row_tiles)


def dense_rowwise_prepacked(sf_u8, rows, k, swizzled):
    """Prepacked rowwise scales for a dense MXFP8 operand ``[rows, K]``."""
    if (
        sf_u8 is None
        or sf_u8.dtype != torch.uint8
        or not sf_u8.is_contiguous()
    ):
        return None
    kb_pad = _round_up((k + MXFP8_BLOCK - 1) // MXFP8_BLOCK, 4)
    padded_rows = _round_up(rows, 128)
    if padded_rows <= 0 or kb_pad <= 0 or sf_u8.numel() != padded_rows * kb_pad:
        return None
    return _prepacked_rowwise_block(
        sf_u8.reshape(-1), padded_rows, kb_pad, swizzled
    )


def dense_columnwise_prepacked(sf_u8, rows, k, swizzled):
    """Prepacked columnwise scales for the transposed view of ``[rows, K]``.

    DeepGEMM sees the operand as ``[K, rows]`` with K32 scale blocks along
    ``rows``, so the shell shape is ``[align(K, 128), ceil(rows / 128)]``.
    """
    if (
        sf_u8 is None
        or sf_u8.dtype != torch.uint8
        or not sf_u8.is_contiguous()
    ):
        return None
    padded_blocks = _round_up(
        (rows + MXFP8_BLOCK - 1) // MXFP8_BLOCK, 4
    )
    padded_k = _round_up(k, 128)
    if (
        padded_blocks <= 0
        or padded_k <= 0
        or sf_u8.numel() != padded_blocks * padded_k
    ):
        return None
    return _prepacked_columnwise_block(
        sf_u8.reshape(-1), padded_blocks, padded_k, swizzled
    )


def rowwise_scales_to_fp32(sf_u8: torch.Tensor, rows: int, k: int) -> torch.Tensor:
    """Slice TE rowwise E8M0 scales to ``[rows, k / 32]`` FP32."""
    k_blocks = (k + MXFP8_BLOCK - 1) // MXFP8_BLOCK
    if sf_u8 is None or sf_u8.dim() != 2:
        raise ValueError("MXFP8 rowwise scales must be a 2-D uint8 tensor")
    if sf_u8.dtype != torch.uint8:
        raise ValueError(f"expected uint8 E8M0 scales, got {sf_u8.dtype}")
    if sf_u8.shape[0] < rows or sf_u8.shape[1] < k_blocks:
        raise ValueError(
            f"scale tensor {tuple(sf_u8.shape)} too small for rows={rows}, k_blocks={k_blocks}"
        )
    return _to_fp32_pow2(sf_u8[:rows, :k_blocks]).contiguous()


def columnwise_scales_to_fp32(sf_u8: torch.Tensor, rows: int, k: int) -> torch.Tensor:
    """Expand TE columnwise E8M0 scales to ``[rows, k / 32]`` FP32.

    Columnwise scales hold one value per ``(32 rows, 128 k)`` tile. Expanding
    repeats each value along both axes, which matches DeepGEMM's broadcast
    semantics for ``gran_mn > 1`` inputs.
    """
    k_blocks = (k + MXFP8_BLOCK - 1) // MXFP8_BLOCK
    if sf_u8 is None or sf_u8.dim() != 2:
        raise ValueError("MXFP8 columnwise scales must be a 2-D uint8 tensor")
    if sf_u8.dtype != torch.uint8:
        raise ValueError(f"expected uint8 E8M0 scales, got {sf_u8.dtype}")
    row_blocks = (rows + MXFP8_BLOCK - 1) // MXFP8_BLOCK
    k_groups = (k + 127) // 128
    if sf_u8.shape[0] < row_blocks or sf_u8.shape[1] < k_groups:
        raise ValueError(
            f"scale tensor {tuple(sf_u8.shape)} too small for row_blocks={row_blocks}, "
            f"k_groups={k_groups}"
        )
    vals = _to_fp32_pow2(sf_u8[:row_blocks, :k_groups])
    vals = vals.repeat_interleave(MXFP8_BLOCK, dim=0)[:rows]
    vals = vals.repeat_interleave(128, dim=1)[:, :k_blocks]
    return vals.contiguous()
