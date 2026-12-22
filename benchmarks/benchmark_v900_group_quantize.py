# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# See LICENSE for license information.

"""Compare public grouped MXFP8 quantization on V900, including GPU offset generation.

Capture the generic and optimized dispatch separately and alternate them on the
same stream. Each graph cycles through distinct inputs and output buffers.
For kernel-only timing, pass --precompute-offsets. Times exclude Python and capture.
"""

import argparse
import math
import statistics
from unittest.mock import patch

import transformer_engine.pytorch as te
import transformer_engine_torch as tex
from transformer_engine.pytorch.utils import is_ppu_device
import torch


def benchmark(args, rows, cols, mode):
    """Return paired median times in microseconds and their ratio."""
    if rows <= 0 or cols <= 0 or rows % 128 or cols % 128 or args.groups < 1:
        raise ValueError("Expected positive 128-aligned dimensions and a positive group count.")
    chunks, extra = divmod(rows // 128, args.groups)
    sizes = [128 * (chunks + (i < extra)) for i in range(args.groups)]
    if args.ragged and args.groups > 1:
        sizes[-1] += sizes[0]
        sizes[0] = 0
    splits = torch.tensor(sizes, device="cuda", dtype=torch.int64)
    offsets = None
    if args.precompute_offsets:
        offsets = torch.tensor([0, *sizes], device="cuda", dtype=torch.int64).cumsum(0) * cols
    q = te.MXFP8Quantizer(te.DType.kFloat8E4M3, rowwise=mode != "column", columnwise=mode != "row")
    q.optimize_for_gemm = not args.plain
    # Target a 512 MiB BF16 input set, limiting graph size on tiny problems.
    count = max(2, min(64, math.ceil(512 * 1024**2 / (2 * rows * cols))))
    inputs = [torch.randn(rows, cols, dtype=torch.bfloat16, device="cuda") for _ in range(count)]

    def quantize(x):
        return tex.group_quantize(x, q, args.groups, splits, None, offsets)

    def capture(enabled):
        graph = torch.cuda.CUDAGraph()
        with patch.dict("os.environ", NVTE_V900_MX_GROUP_QUANTIZE=str(enabled)):
            quantize(inputs[0])
            with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
                out = [quantize(x) for x in inputs]
        graph.replay()
        return graph, out

    generic, reference = capture(0)
    candidate, actual = capture(1)
    for ref, got in zip(reference, actual):
        for name in ("rowwise_data", "scale_inv", "columnwise_data", "columnwise_scale_inv"):
            a, b = getattr(ref, name), getattr(got, name)
            if a is not None:
                assert torch.equal(a, b), name
            else:
                assert b is None, name

    graphs = [generic, candidate]
    start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    for _ in range(5):
        for graph in graphs:
            graph.replay()
    samples = [[], []]
    for i in range(args.rounds):
        for index in (i % 2, 1 - i % 2):
            start.record()
            for _ in range(args.replays):
                graphs[index].replay()
            end.record()
            end.synchronize()
            samples[index].append(start.elapsed_time(end) * 1000 / (args.replays * count))
    baseline, optimized = map(statistics.median, samples)
    return baseline, optimized, baseline / optimized


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, nargs="+", default=[2048, 8192, 32768])
    parser.add_argument("--cols", type=int, nargs="+", default=[5120])
    parser.add_argument("--groups", type=int, default=8)
    parser.add_argument(
        "--modes", nargs="+", default=["row", "column", "both"], choices=["row", "column", "both"]
    )
    parser.add_argument("--plain", action="store_true", help="Use unswizzled scales")
    parser.add_argument("--ragged", action="store_true", help="Include an empty expert")
    parser.add_argument("--precompute-offsets", action="store_true")
    parser.add_argument("--rounds", type=int, default=12)
    parser.add_argument("--replays", type=int, default=5)
    args = parser.parse_args()
    if not is_ppu_device() or torch.cuda.get_device_capability() != (9, 0):
        raise RuntimeError("Requires V900")
    torch.manual_seed(123)
    print("rows,cols,groups,mode,swizzled,ragged,precomputed,generic_us,candidate_us,speedup")
    with torch.cuda.stream(torch.cuda.Stream()):
        for cols in args.cols:
            for rows in args.rows:
                for mode in args.modes:
                    base, opt, ratio = benchmark(args, rows, cols, mode)
                    print(
                        f"{rows},{cols},{args.groups},{mode},{int(not args.plain)},"
                        f"{int(args.ragged)},{int(args.precompute_offsets)},"
                        f"{base:.3f},{opt:.3f},{ratio:.3f}",
                        flush=True,
                    )


if __name__ == "__main__":
    main()
