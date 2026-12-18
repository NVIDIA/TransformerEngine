# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Kernel-only benchmark of the NVFP4 1D quantize kernels (CUPTI kernel timing, cold L2).

Both sides make the same TE quantize call (set PYTHONPATH=<repo> to use your own build); only TE's
CuTeDSL dispatch switch differs. TE's amax kernels, which run just before the quantize kernel,
are not timed. Writes a CSV.

examples:
  python benchmark_quantize_nvfp4.py
  python benchmark_quantize_nvfp4.py --mode manual --shapes "4096x7168;16384x4096" --impl CUDA
  python benchmark_quantize_nvfp4.py --compare --old CUDA --format html
  python benchmark_quantize_nvfp4.py --math "exact;fast" --rounding "rn;sr"
  python benchmark_quantize_nvfp4.py --scaling row --direction rowwise --mode debug --format raw
"""

import contextlib
import functools
import itertools
import os
import sys

import common

# Same model hidden sizes and token counts as the MXFP8 quantize benchmark.
DEFAULT_N = [2880, 4096, 5120, 7168, 8192]
DEFAULT_M = [1024, 2048, 4096, 8192, 16384, 32768]
DEFAULT_SHAPES = list(itertools.product(DEFAULT_M, DEFAULT_N))
DEBUG_SHAPES = list(itertools.product([1024, 4096], [2880, 4096]))
NVFP4_BLOCK = 16
# The CuTeDSL backend takes flattened dims that are multiples of 32.
NVFP4_ALIGNMENT = 32
# NVFP4 writes rowwise data, plus the transposed data for "both".
DIRECTIONS = {"rowwise": (True, False), "both": (True, True)}
MATHS = ("exact", "fast")  # NVTE_USE_FAST_MATH: bf16 encode coefficient, fused multiply-convert
ROUNDINGS = ("rn", "sr")  # round to nearest, or stochastic rounding
SCALINGS = ("global", "row")  # one global amax, or a per-row amax (row-scaled NVFP4, rowwise)
CONFIG = ["M", "N", "direction", "math", "rounding", "scaling"]


def nvfp4_bytes(m, n, direction):
    """Bytes an NVFP4 quantize moves: the bf16 input, plus packed fp4 data and e4m3 scales out
    per direction (amaxes and scale padding not counted)."""
    return 2 * m * n + sum(DIRECTIONS[direction]) * (m * n // 2 + m * n // NVFP4_BLOCK)


@contextlib.contextmanager
def _fast_math(enabled):
    """NVTE_USE_FAST_MATH as TE's quantize reads it on every call."""
    old = os.environ.get("NVTE_USE_FAST_MATH")
    os.environ["NVTE_USE_FAST_MATH"] = "1" if enabled else "0"
    try:
        yield
    finally:
        if old is None:
            del os.environ["NVTE_USE_FAST_MATH"]
        else:
            os.environ["NVTE_USE_FAST_MATH"] = old


def _te_launcher(tex):
    """Returns setup(x, direction, math, rounding, scaling) -> launch(), running TE's quantize."""
    from transformer_engine.pytorch import NVFP4Quantizer  # pylint: disable=import-outside-toplevel

    def setup(x, direction, math, rounding, scaling):
        rowwise, colwise = DIRECTIONS[direction]
        quantizer = NVFP4Quantizer(
            rowwise=rowwise,
            columnwise=colwise,
            row_scaled_nvfp4=scaling == "row",
            stochastic_rounding=rounding == "sr",
        )
        y = quantizer.make_empty(x.shape, dtype=x.dtype, device=x.device)

        def launch():
            with _fast_math(math == "fast"):
                return tex.quantize(x, quantizer, y, None)

        return launch

    return setup


def run(args, impl):
    """Times the `impl` quantize kernel for every config."""
    # pylint: disable=import-outside-toplevel
    import pandas as pd
    import torch

    setup = _te_launcher(common.load_tex_backend(impl))

    def factory(m, n, direction, math, rounding, scaling):
        x = torch.randn((m, n), dtype=torch.bfloat16, device="cuda")
        return setup(x, direction, math, rounding, scaling)

    configs = [
        (m, n, d, mt, r, sc)
        for (m, n) in args.shape_list
        for d in args.direction
        for mt in args.maths
        for r in args.roundings
        for sc in args.scalings
        if sc == "global" or d == "rowwise"  # row-scaled NVFP4 has no CuTeDSL transpose
    ]
    if not configs:
        sys.exit("No config to run: --scaling row only applies to --direction rowwise")
    factories = (
        (nvfp4_bytes(m, n, d), functools.partial(factory, m, n, d, mt, r, sc))
        for m, n, d, mt, r, sc in configs
    )
    # TE's amax kernels and memsets are not timed, only the quantize kernel.
    keep = common.te_kernels("^quantize_transpose_nvfp4")
    timed = common.time_kernels(factories, args.runs, args.warmup, keep)
    rows = []
    for config, result in zip(configs, timed):
        if result is None:
            continue
        times, kernel, _ = result
        m, n, d = config[:3]
        row = dict(zip(CONFIG, config))
        row.update(common.result_row(times, kernel))
        row["GB/s"] = nvfp4_bytes(m, n, d) / (row["time_us"] * 1e3)
        rows.append(row)
    return pd.DataFrame(rows, columns=CONFIG + common.RESULT_COLUMNS)


def add_arguments(parser):
    """The NVFP4 quantize options."""
    common.add_suite_arguments(parser)
    parser.add_argument("--shapes", metavar='"MxN;..."', help="M, N multiples of 32")
    parser.add_argument(
        "--direction", nargs="+", default=list(DIRECTIONS), choices=list(DIRECTIONS)
    )
    for option, choices, default, what in (
        ("--math", MATHS, "exact", "fast: NVTE_USE_FAST_MATH=1"),
        ("--rounding", ROUNDINGS, "rn", "rn: round to nearest; sr: stochastic"),
        ("--scaling", SCALINGS, "global", "row: row-scaled NVFP4, rowwise only"),
    ):
        parser.add_argument(
            option,
            default=default,
            metavar="all|V;V;...",
            help=f"{what}; all or a ;-separated subset of {';'.join(choices)} (default: {default})",
        )


def parse_arguments(parser, args):
    """Validates the NVFP4 quantize options."""
    common.parse_suite_arguments(parser, args)
    args.maths = common.parse_list(parser, args.math, MATHS, "--math")
    args.roundings = common.parse_list(parser, args.rounding, ROUNDINGS, "--rounding")
    args.scalings = common.parse_list(parser, args.scaling, SCALINGS, "--scaling")
    try:
        if args.mode == "manual":
            args.shape_list = common.parse_shapes(args.shapes, NVFP4_ALIGNMENT)
        else:
            args.shape_list = DEBUG_SHAPES if args.mode == "debug" else DEFAULT_SHAPES
    except ValueError as e:
        parser.error(str(e))


def worker_arguments(args):
    """The NVFP4 quantize options for a compare worker."""
    worker = common.suite_worker_arguments(args)
    worker += ["--direction", *args.direction, "--math", ";".join(args.maths)]
    return worker + ["--rounding", ";".join(args.roundings), "--scaling", ";".join(args.scalings)]


def describe(args):
    """config.txt lines for the benchmarked suite."""
    if args.mode != "default":
        shapes = f"{args.mode}: " + "; ".join(f"{m}x{n}" for m, n in args.shape_list)
    else:
        shapes = (
            f"default suite, M = {', '.join(map(str, DEFAULT_M))}"
            f" x N = {', '.join(map(str, DEFAULT_N))} ({len(DEFAULT_SHAPES)} shapes)"
        )
    return [
        f"mode:       {args.mode}",
        f"shapes:     {shapes}",
        f"directions: {', '.join(args.direction)}",
        f"math:       {', '.join(args.maths)}",
        f"rounding:   {', '.join(args.roundings)}",
        f"scaling:    {', '.join(args.scalings)}",
        "input:      bf16 (TE's amax kernels untimed)",
    ]


def heading(values, _activation):
    """`both · fast math · stochastic rounding` for one chart."""
    parts = [values["direction"]]
    parts.append("fast math" if values.get("math") == "fast" else "exact math")
    if values.get("rounding") == "sr":
        parts.append("stochastic rounding")
    if values.get("scaling") == "row":
        parts.append("row-scaled")
    return " · ".join(parts)


BENCHMARK = common.Benchmark(
    title="NVFP4 quantize kernel benchmark",
    config=CONFIG,
    selectors={
        "direction": "Direction",
        "math": "Math",
        "rounding": "Rounding",
        "scaling": "Scaling",
    },
    x="M",
    split="N",
    add_arguments=add_arguments,
    parse_arguments=parse_arguments,
    worker_arguments=worker_arguments,
    run=run,
    describe=describe,
    heading=heading,
)

if __name__ == "__main__":
    common.main(BENCHMARK, __file__, __doc__)
