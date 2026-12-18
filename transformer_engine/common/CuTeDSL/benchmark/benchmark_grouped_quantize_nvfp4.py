# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Kernel-only benchmark of the grouped row-scaled NVFP4 quantize kernels (CUPTI kernel timing,
cold L2), as tex.group_quantize runs them on an MoE layer's per-expert activations.

A grouped row-scaled NVFP4 quantize runs two kernels: amax (per-row amaxes, and per member and
column for the transposed output; zeroing included) and cast. --stage times either, or both
summed (total); every launch runs both, as TE does, so the cast never sees a cold-L2 input the
amax kernel did not see too.

A group is G members (experts) stacked in a bf16 buffer of M rows of hidden size N; members share
N (row-scaled NVFP4 has no varying last dim). As with CUDA graphs, the buffer is sized ahead of
time and the member sizes are only known on device: with --layout varying_first the members fill
a random 50-100% of the buffer (multiples of 128 rows, some possibly empty) and the kernels skip
the padding rows past them. Member sizes are random but seeded from the shape, so every run and
both sides of --compare see the same group, and GB/s counts only the members' rows.

Both sides make the same TE call (set PYTHONPATH=<repo> to use your own build); only TE's
CuTeDSL dispatch switch differs. Its offset computation is not timed. A TE without the grouped
NVFP4 CuTeDSL kernels runs CUDA (see the kernel column). Writes a CSV.

examples:
  python benchmark_grouped_quantize_nvfp4.py
  python benchmark_grouped_quantize_nvfp4.py --mode manual --shapes "16384x7168" --experts "8;32"
  python benchmark_grouped_quantize_nvfp4.py --compare --old CUDA --format html
  python benchmark_grouped_quantize_nvfp4.py --rht "off;on" --rounding "rn;sr" --stage total
"""

import functools
import itertools
import re
import sys

import common
import benchmark_grouped_quantize_mxfp8 as grouped
import benchmark_quantize_nvfp4 as nvfp4

DEFAULT_N = [2048, 4096, 7168]  # multiples of 128: no 2880
DEBUG_N = [2048, 4096]
LAYOUTS = ("same", "varying_first")
RHTS = ("off", "on")  # columnwise random Hadamard transform before the transposed output
STAGES = ("total", "amax", "cast")
CONFIG = ["M", "N", "experts", "layout", "direction", "math", "rounding", "rht", "swizzle"]
CONFIG += ["stage"]
# CUDA kernels of each stage (CuTeDSL ones are told apart by their class name).
CUDA_AMAX = (
    "^group_fused_amax_zero_graph_safe_kernel$",
    "^group_compute_fused_amax_graph_safe_kernel$",
)
CUDA_CAST = ("^group_row_scaled_cast_nvfp4_graph_safe_kernel$",)
CUTEDSL_AMAX = "GroupAmaxKernel"


def _keep(stage):
    """time_kernels' keep() for one stage."""
    amax, cast = stage in ("amax", "total"), stage in ("cast", "total")
    cuda = re.compile("|".join((CUDA_AMAX if amax else ()) + (CUDA_CAST if cast else ())))

    def keep(name):
        if name.startswith(common.CUTEDSL_PREFIX):
            return amax if CUTEDSL_AMAX in name else cast
        return bool(cuda.search(name))

    return keep


def stage_bytes(numel, direction, stage):
    """Bytes a stage moves: amax reads the bf16 input; cast reads it again and writes packed fp4
    data and e4m3 scales per direction (amaxes and scale padding not counted)."""
    amax = 2 * numel
    cast = 2 * numel + sum(common.DIRECTIONS[direction]) * (numel // 2 + numel // nvfp4.NVFP4_BLOCK)
    return {"amax": amax, "cast": cast, "total": amax + cast}[stage]


def _quantizer(direction, rounding, rht, swizzle):
    from transformer_engine.pytorch import NVFP4Quantizer  # pylint: disable=import-outside-toplevel

    rowwise, colwise = common.DIRECTIONS[direction]
    quantizer = NVFP4Quantizer(
        rowwise=rowwise,
        columnwise=colwise,
        with_rht=rht == "on",
        with_post_rht_amax=rht == "on",
        row_scaled_nvfp4=True,
        stochastic_rounding=rounding == "sr",
    )
    quantizer.optimize_for_gemm = swizzle == "on"
    return quantizer


def _first_dims(group):
    import torch  # pylint: disable=import-outside-toplevel

    return torch.tensor([m for m, _ in group], dtype=torch.int64, device="cuda")


def _te_launcher(tex):
    """Returns setup(x, group, direction, math, rounding, rht, swizzle) -> launch(), running TE's
    grouped quantize, which dispatches to whichever backend `tex` was imported with."""

    def setup(x, group, direction, math_, rounding, rht, swizzle):
        quantizer = _quantizer(direction, rounding, rht, swizzle)
        first = _first_dims(group)

        def launch():
            with nvfp4._fast_math(math_ == "fast"):  # pylint: disable=protected-access
                return tex.group_quantize(x, quantizer, len(group), first)

        return launch

    return setup


def run(args, impl):
    """Times the `impl` grouped quantize kernels for every config and stage."""
    # pylint: disable=import-outside-toplevel
    import pandas as pd
    import torch

    setup = _te_launcher(common.load_tex_backend(impl))

    def factory(m, n, _g, _lay, d, mt, r, rh, sw, grp):
        x = torch.randn((m, n), dtype=torch.bfloat16, device="cuda")
        return setup(x, grp, d, mt, r, rh, sw)

    configs = [
        (m, n, g, lay, d, mt, r, rh, sw, grp)
        for (m, n), g, lay, d, mt, r, rh, sw in itertools.product(
            args.shape_list,
            args.experts_list,
            args.layouts,
            args.direction,
            args.maths,
            args.roundings,
            args.rhts,
            args.swizzles,
        )
        if grouped.valid_group(m, g, lay)
        and (rh == "off" or common.DIRECTIONS[d][1])  # the RHT is on the transposed output
        for grp in [grouped.members(m, n, g, lay)]
    ]
    configs = grouped.without_empty_groups(configs)
    if not configs:
        sys.exit("No config to run: check --shapes/--experts/--layout/--rht/--direction")
    rows = []
    for stage in args.stages:
        # Every launch runs both kernels; the rotation is sized by the distinct bytes they touch.
        factories = (
            (
                stage_bytes(sum(a * b for a, b in c[-1]), c[4], "cast"),
                functools.partial(factory, *c),
            )
            for c in configs
        )
        timed = common.time_kernels(factories, args.runs, args.warmup, _keep(stage))
        for c, result in zip(configs, timed):
            if result is None:
                continue
            times, kernel, _ = result
            row = dict(zip(CONFIG, (*c[:-1], stage)))
            row.update(common.result_row(times, kernel))
            numel = sum(a * b for a, b in c[-1])
            row["GB/s"] = stage_bytes(numel, c[4], stage) / (row["time_us"] * 1e3)
            row["members"] = ";".join(f"{a}x{b}" for a, b in c[-1])
            rows.append(row)
    return pd.DataFrame(rows, columns=CONFIG + common.RESULT_COLUMNS + ["members"])


def add_arguments(parser):
    """The grouped NVFP4 quantize options."""
    common.add_suite_arguments(parser)
    parser.add_argument(
        "--direction", nargs="+", default=list(common.DIRECTIONS), choices=list(common.DIRECTIONS)
    )
    for option, choices, default, what in (
        ("--math", nvfp4.MATHS, "exact", "fast: NVTE_USE_FAST_MATH=1"),
        ("--rounding", nvfp4.ROUNDINGS, "rn", "rn: round to nearest; sr: stochastic"),
        ("--rht", RHTS, "off", "on: columnwise RHT, colwise/both only"),
        ("--stage", STAGES, "all", "kernels timed: amax, cast, or their sum (total)"),
    ):
        parser.add_argument(
            option,
            default=default,
            metavar="all|V;V;...",
            help=f"{what}; all or a ;-separated subset of {';'.join(choices)} (default: {default})",
        )
    common.add_swizzle_argument(parser)
    grouped.add_group_arguments(parser, LAYOUTS, default_layouts=";".join(LAYOUTS))


def parse_arguments(parser, args):
    """Validates the grouped NVFP4 quantize options."""
    common.parse_suite_arguments(parser, args)
    args.maths = common.parse_list(parser, args.math, nvfp4.MATHS, "--math")
    args.roundings = common.parse_list(parser, args.rounding, nvfp4.ROUNDINGS, "--rounding")
    args.rhts = common.parse_list(parser, args.rht, RHTS, "--rht")
    args.stages = common.parse_list(parser, args.stage, STAGES, "--stage")
    args.swizzles = list(common.SWIZZLES) if args.swizzle == "both" else [args.swizzle]
    grouped.parse_group_arguments(parser, args, LAYOUTS, default_n=DEFAULT_N, debug_n=DEBUG_N)
    if any(n % grouped.ROW_BLOCK for _, n in args.shape_list):
        parser.error(f"--shapes: N must be a multiple of {grouped.ROW_BLOCK} for grouped NVFP4")


def worker_arguments(args):
    """The grouped NVFP4 quantize options for a compare worker."""
    worker = common.suite_worker_arguments(args)
    worker += ["--direction", *args.direction, "--math", ";".join(args.maths)]
    worker += ["--rounding", ";".join(args.roundings), "--rht", ";".join(args.rhts)]
    worker += ["--stage", ";".join(args.stages), "--swizzle", args.swizzle]
    return worker + grouped.group_worker_arguments(args)


def describe(args):
    """config.txt lines for the benchmarked suite."""
    return grouped.describe_group(args) + [
        f"directions: {', '.join(args.direction)}",
        f"math:       {', '.join(args.maths)}",
        f"rounding:   {', '.join(args.roundings)}",
        f"rht:        {', '.join(args.rhts)}",
        f"swizzle:    {', '.join(args.swizzles)}",
        f"stages:     {', '.join(args.stages)} (each launch runs amax then cast)",
        "input:      bf16, row-scaled NVFP4 (E4M3 scales)",
    ]


def heading(values, _activation):
    """`total · varying_first · G=8 · both · exact math` for one chart."""
    parts = [values["stage"], values["layout"], f"G={values['experts']}", values["direction"]]
    parts.append("fast math" if values.get("math") == "fast" else "exact math")
    if values.get("rounding") == "sr":
        parts.append("stochastic rounding")
    if values.get("rht") == "on":
        parts.append("RHT")
    if values.get("swizzle") == "on":
        parts.append("swizzled scale")
    return " · ".join(parts)


BENCHMARK = common.Benchmark(
    title="Grouped row-scaled NVFP4 quantize kernel benchmark",
    config=CONFIG,
    selectors={
        "stage": "Kernel",
        "layout": "Layout",
        "experts": "Experts",
        "direction": "Direction",
        "math": "Math",
        "rounding": "Rounding",
        "rht": "RHT",
        "swizzle": "Swizzled Scale",
    },
    x="M",
    split="N",
    add_arguments=add_arguments,
    parse_arguments=parse_arguments,
    worker_arguments=worker_arguments,
    run=run,
    describe=describe,
    heading=heading,
    extra=("members",),
)

if __name__ == "__main__":
    common.main(BENCHMARK, __file__, __doc__)
