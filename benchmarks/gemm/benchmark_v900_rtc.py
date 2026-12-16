# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# See LICENSE for license information.

"""Replay the historical grouped GEMMs and their ragged-K counterparts on V900.

Run each backend in a fresh process. The check mode uses the original CI
FP32 reference and profiler assertions. The timed modes include list binding,
metadata handling and scale swizzling, but exclude quantization and JIT.
"""

import argparse
import csv
import os
from pathlib import Path
import statistics

from replay_tag import parse_tag, rtc_operand_specs, run_ci_case


def cases():
    source = Path(__file__).with_name("grouped_gemm_rtc_ci_cases.txt")
    tags = [line for line in source.read_text().splitlines() if line.startswith("[TE]")]
    for index in (0, 3, 6, 9):
        # Move this source's token distribution from M into the reduction axis.
        fields = parse_tag(tags[index])[1]
        tags.append(
            "[TE] --format=GroupedGemmRtc,data_type:bf16,groups:{groups},layout:TN,"
            "m:{k},n:{n},k:{m},tile:{tile},accumulate:0,gpu:0".format(**fields)
        )
    return tags


def decode_mxfp8(tensor, columnwise):
    """Expand the original E8M0 scales without using the GEMM swizzle."""
    import torch

    data = tensor._columnwise_data if columnwise else tensor._rowwise_data
    rows, cols = data.shape
    if columnwise:
        scales = tensor._columnwise_scale_inv[: rows // 32, :cols].repeat_interleave(32, 0)
    else:
        scales = tensor._rowwise_scale_inv[:rows, : cols // 32].repeat_interleave(32, 1)
    return data.view(torch.float8_e4m3fn).float() * torch.exp2(scales.float() - 127)


def measure(tag, mode, samples, iters):
    import torch
    import transformer_engine.pytorch as te
    from transformer_engine.pytorch.cpp_extensions.gemm import general_grouped_gemm

    fields = parse_tag(tag)[1]
    original = sum(rtc_operand_specs(fields)[4])
    mx = mode == "mxfp8"
    if mx:
        axis = "k" if fields["layout"] == "TN" else "m"
        sizes = rtc_operand_specs(fields)[4]
        fields[axis] = str([((s + 31) // 32) * 32 for s in sizes])
    layout, aa, bb, dd, splits, single = rtc_operand_specs(fields)
    dtype = torch.bfloat16
    quantize = te.MXFP8Quantizer(te.DType.kFloat8E4M3) if mx else lambda x: x
    a = [quantize(torch.randn(s, device="cuda", dtype=dtype)) for s in aa]
    b = [quantize(torch.randn(s, device="cuda", dtype=dtype)) for s in bb]
    outputs = [(sum(splits), dd[0][1])] if single else dd
    d = [torch.empty(s, device="cuda", dtype=dtype) for s in outputs]

    def run():
        general_grouped_gemm(
            a, b, d, [None] * len(a), dtype, layout=layout, m_splits=splits,
            grad=layout != "TN", single_output=single,
        )

    for _ in range(5):
        run()
    torch.cuda.synchronize()
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as profile:
        run()
        torch.cuda.synchronize()
    kernels = [
        e.name for e in profile.events()
        if e.device_type == torch.autograd.DeviceType.CUDA and e.name.startswith("nvte_grouped_gemm3_")
    ]
    if mode == "cublas":
        assert not kernels, kernels
    else:
        assert len(kernels) == 1 and "_sm90_" in kernels[0], kernels
        assert ("mxfp8" in kernels[0]) == mx
    if not all(torch.isfinite(o).all().item() for o in d):
        raise ValueError(f"non-finite result for {tag}")
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    times = []
    for _ in range(samples):
        start.record()
        for _ in range(iters):
            run()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end) * 1000 / iters)
    us = statistics.median(times)
    flops = sum(2 * m * n * shape[int(layout == "TN")] for (m, n), shape in zip(dd, aa))
    # Keep per-expert reference evaluation outside the timed region.
    max_error = 0.0
    for x, y, actual in zip(a, b, d[0].split(splits) if single else d):
        lhs = decode_mxfp8(y, layout == "NT") if mx else y.float()
        rhs = decode_mxfp8(x, layout != "TN") if mx else x.float()
        reference = (lhs.t() if layout == "NT" else lhs) @ (rhs.t() if layout == "TN" else rhs)
        error = ((actual.float() - reference).norm() / reference.norm().clamp_min(1e-12)).item()
        if not error < 0.004:
            raise AssertionError(f"relative L2 error {error} for {tag}")
        max_error = max(max_error, error)
    return [layout, len(a), original, sum(splits), us, flops / us / 1e6,
            min(times), max(times), kernels[0] if kernels else "cublas", max_error]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("rtc", "cublas", "mxfp8", "check"))
    parser.add_argument("output", type=Path, help="CSV path or check-mode JSON directory")
    parser.add_argument("--samples", type=int, default=7)
    parser.add_argument("--iters", type=int, default=10)
    args = parser.parse_args()
    if min(args.iters, args.samples) < 1:
        parser.error("samples and iters must be positive")
    os.environ.update(
        NVTE_USE_CUTLASS_GROUPED_GEMM="0" if args.mode == "cublas" else "1",
        NVTE_USE_CUTLASS_GROUPED_GEMM_RTC="1",
        NVTE_FORCE_RTC_NO_FALLBACK="0" if args.mode == "cublas" else "1",
    )
    import torch
    from transformer_engine.pytorch.utils import is_grouped_rtc_ppu

    torch.cuda.set_device(0)
    if torch.cuda.get_device_capability() != (9, 0) or not is_grouped_rtc_ppu():
        raise RuntimeError("Select a V900 PPU via CUDA_VISIBLE_DEVICES")
    torch.manual_seed(733)
    if args.mode == "check":
        args.output.mkdir(parents=True, exist_ok=True)
        for i, tag in enumerate(cases(), 1):
            for api in ("ordinary", "grouped_tensor"):
                out = args.output / f"{api}_{i:02}.json"
                run_ci_case(tag, out, 5, args.iters, args.samples, api)
        return
    with args.output.open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["case", "layout", "groups", "original_tokens", "tokens", "median_us",
                         "tflops", "min_us", "max_us", "kernel", "max_relative_l2"])
        for i, tag in enumerate(cases(), 1):
            row = measure(tag, args.mode, args.samples, args.iters)
            writer.writerow([i, *row])
            file.flush()
            print(i, *row, flush=True)


if __name__ == "__main__":
    main()
