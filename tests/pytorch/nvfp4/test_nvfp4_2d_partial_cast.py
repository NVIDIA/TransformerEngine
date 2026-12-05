# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Single-GPU tests for the NVFP4 2D partial cast used to cast master-weight shards.

Casting a tensor shard by shard into slices of one packed FP4 buffer must give the same
bytes as casting the whole tensor at once. The kernel writes each pair of adjacent elements
as one whole byte, so it rejects an odd width or an odd shard start, where a byte would hold
elements of two rows or of two shards.
"""

from typing import List, Tuple

import pytest
import torch

import transformer_engine.pytorch as te
import transformer_engine_torch as tex

nvfp4_available, reason_for_no_nvfp4 = te.is_nvfp4_available(return_reason=True)

# The NVFP4 partial-cast API is only compiled with CUDA 12.8+ and only runs on Blackwell.
if torch.version.cuda is None or tuple(map(int, torch.version.cuda.split(".")[:2])) < (12, 8):
    nvfp4_available, reason_for_no_nvfp4 = False, "NVFP4 partial cast requires a CUDA 12.8+ build."
pytestmark = pytest.mark.skipif(not nvfp4_available, reason=reason_for_no_nvfp4)

BLOCK_LEN = 16


def _scales(master: torch.Tensor, h: int, w: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Per-tile decode scales and the global encode scale for the whole tensor."""
    tile_shape = ((h + BLOCK_LEN - 1) // BLOCK_LEN, (w + BLOCK_LEN - 1) // BLOCK_LEN)
    block_amax = torch.zeros(tile_shape, dtype=torch.float32, device=master.device)
    tex.nvfp4_2d_compute_partial_amax(master.view(-1), block_amax, h, w, 0, BLOCK_LEN)
    global_amax = block_amax.amax().view(1)
    per_block_scale = torch.empty_like(block_amax)
    tex.nvfp4_compute_per_block_scale(block_amax, per_block_scale, global_amax)
    global_scale = torch.empty_like(global_amax)
    tex.nvfp4_compute_global_scale(global_amax, global_scale)
    return per_block_scale, global_scale


def _partial_cast(
    master: torch.Tensor,
    out: torch.Tensor,
    scale: torch.Tensor,
    global_scale: torch.Tensor,
    h: int,
    w: int,
    start: int,
    end: int,
) -> None:
    """Cast master elements [start, end) into the bytes of ``out`` that hold them."""
    tex.nvfp4_2d_partial_cast(
        master.view(-1)[start:end],
        out[start // 2 : (end + 1) // 2],
        scale,
        global_scale,
        h,
        w,
        start,
        BLOCK_LEN,
    )


@pytest.mark.parametrize(
    "shape, boundaries",
    [
        # Width a multiple of the tile size, shards split mid-row and mid-tile.
        ((64, 96), [0, 1000, 2050, 4096, 6144]),
        # Width not a multiple of the tile size (unaligned kernel path).
        ((48, 40), [0, 18, 640, 1202, 1920]),
        ((33, 34), [0, 34, 36, 568, 1122]),
        # Single short shard in the middle of the tensor.
        ((32, 64), [0, 130, 132, 2048]),
    ],
)
def test_sharded_partial_cast_matches_full(shape: Tuple[int, int], boundaries: List[int]):
    h, w = shape
    assert boundaries[0] == 0 and boundaries[-1] == h * w
    torch.manual_seed(0)
    master = torch.randn(shape, dtype=torch.float32, device="cuda")
    scale, global_scale = _scales(master, h, w)

    reference = torch.zeros(h * w // 2, dtype=torch.uint8, device="cuda")
    _partial_cast(master, reference, scale, global_scale, h, w, 0, h * w)

    sharded = torch.zeros_like(reference)
    for start, end in zip(boundaries[:-1], boundaries[1:]):
        _partial_cast(master, sharded, scale, global_scale, h, w, start, end)

    torch.testing.assert_close(sharded, reference, atol=0, rtol=0)


@pytest.mark.parametrize(
    "shape, start, end, match",
    [
        ((2, 3), 0, 6, "even number of columns"),
        ((64, 17), 0, 64 * 17, "even number of columns"),
        ((1, 16), 1, 7, "even start offset"),
        ((32, 64), 1001, 2048, "even start offset"),
    ],
)
def test_partial_cast_rejects_odd_width_or_offset(
    shape: Tuple[int, int], start: int, end: int, match: str
):
    h, w = shape
    master = torch.randn(shape, dtype=torch.float32, device="cuda")
    tile_shape = ((h + BLOCK_LEN - 1) // BLOCK_LEN, (w + BLOCK_LEN - 1) // BLOCK_LEN)
    scale = torch.ones(tile_shape, dtype=torch.float32, device="cuda")
    global_scale = torch.ones(1, dtype=torch.float32, device="cuda")
    out = torch.zeros((h * w + 1) // 2, dtype=torch.uint8, device="cuda")
    with pytest.raises(RuntimeError, match=match):
        _partial_cast(master, out, scale, global_scale, h, w, start, end)
