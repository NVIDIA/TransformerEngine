# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""MoE block on a capacity-sized expert buffer through TE's PyTorch API, forward + backward.

The step is what Megatron runs with the op fuser and a static receive buffer (HybridEP /
NCCL-EP with moe_expert_rank_capacity_factor), on one GPU (EP = 1):

  router GEMM (FP32) -> fused top-k -> permute with pad into a buffer of `cap` rows
  -> te.ops Sequential(GroupedLinear, ScaledSwiGLU, GroupedLinear) with device split sizes
  and the permuted probs as the activation's scales -> unpermute, then the backward.

The routing is generated (uniform or zipf, s = 1); the router GEMM and top-k run and get
their gradients through a straight-through add, so their cost is in the step. Each expert is
padded to 256 rows. The buffer has cap = roundup(cf * T * k + E * 255, 512) rows: cf = 1 is
the alignment worst case at EP = 1, cf > 1 models an EP rank's receive budget, whose rows
past the last group form the tail.

Modes, in one build (`fix` needs this branch):
  base  ScaledSwiGLU covers every row (TE main): the forward fusion that hands the
        GroupedLinear's groups to the activation is removed while the step is built.
  fix   the grouped activation: rows past the last group are skipped in forward and backward.

Timing: the whole step as one CUDA graph; `b2b` replays back to back (the GPU may run at its
power limit), `gap` sleeps 1.0x the base step between replays (full clock). Modes interleave in
rounds. Correctness first: every output and gradient of `fix` must equal `base` bit for bit.
"""

import argparse
import contextlib
import json
import math
import os
import statistics
import subprocess
import sys
import threading
import time

import numpy as np
import torch

import transformer_engine
import transformer_engine.pytorch as te
import transformer_engine.pytorch.ops as te_ops
import transformer_engine_torch as tex
from transformer_engine.common.recipe import MXFP8BlockScaling
from transformer_engine.pytorch.ops.fuser import OperationFuser
from transformer_engine.pytorch.router import fused_topk_with_score_function

try:
    from transformer_engine.pytorch.ops.fused import ForwardGroupedLinearScaledGLU

    FIX_FUSION = ForwardGroupedLinearScaledGLU.fuse_forward_ops
except ImportError:
    FIX_FUSION = None

MODELS = {"dsv3": (7168, 2048), "q235": (4096, 1536), "q30": (2048, 768)}
ALIGN = 256
BF16 = torch.bfloat16


def roundup(x, m):
    return (x + m - 1) // m * m


@contextlib.contextmanager
def fix_fusion(enabled):
    """Register the grouped-activation forward fusion only while `enabled`."""
    funcs = OperationFuser.forward_fusion_functions
    present = FIX_FUSION is not None and FIX_FUSION in funcs
    if present and not enabled:
        idx = funcs.index(FIX_FUSION)
        funcs.pop(idx)
        try:
            yield
        finally:
            funcs.insert(idx, FIX_FUSION)
    else:
        if enabled and not present:
            raise RuntimeError("this TE build has no ForwardGroupedLinearScaledGLU")
        yield


def gen_routing(T, E, k, kind, rng):
    """Bool routing map [T, E] with k experts per token, and normalized probs on it."""
    if k >= E:
        experts = np.tile(np.arange(E), (T, 1))
    else:
        if kind == "uniform":
            keys = rng.random((T, E))
        elif kind == "zipf":
            w = 1.0 / np.arange(1, E + 1)
            keys = np.log(w[rng.permutation(E)])[None, :] + rng.gumbel(size=(T, E))
        else:
            raise ValueError(kind)
        experts = np.argpartition(-keys, k - 1, axis=1)[:, :k]
    rmap = np.zeros((T, E), dtype=bool)
    rmap[np.arange(T)[:, None], experts] = True
    logits = rng.standard_normal((T, E)).astype(np.float32)
    p = np.exp(logits) * rmap
    p /= p.sum(axis=1, keepdims=True)
    return rmap, p.astype(np.float32)


class Experts:
    """fc1 -> ScaledSwiGLU -> fc2 for one mode, wgrads accumulated into FP32 main_grad."""

    def __init__(self, E, H, F, interleave, dev, seed):
        torch.manual_seed(seed)
        kw = dict(bias=False, device=dev, dtype=BF16, split_alignment=ALIGN)
        self.fc1 = te_ops.GroupedLinear(E, H, 2 * F, accumulate_into_main_grad=True, **kw)
        self.act = te_ops.ScaledSwiGLU(glu_interleave_size=interleave or None)
        self.fc2 = te_ops.GroupedLinear(E, F, H, accumulate_into_main_grad=True, **kw)
        self.seq = te_ops.Sequential(self.fc1, self.act, self.fc2)
        self.weights = [p for p in self.seq.parameters()]
        for w in self.weights:
            w.main_grad = torch.zeros(w.shape, dtype=torch.float32, device=dev)

    def copy_weights_from(self, other):
        with torch.no_grad():
            for w, o in zip(self.weights, other.weights):
                w.copy_(o)

    def zero_main_grad(self):
        for w in self.weights:
            w.main_grad.zero_()

    def op_names(self):
        groups = getattr(self.seq, "_module_groups", None) or []
        names = []
        for g in groups:
            for op, _ in getattr(g, "_forward_ops", []):
                names.append(type(op).__name__)
        return names


class Case:
    """One config's inputs and its step for a given Experts."""

    def __init__(self, a, H, E, T, cf, kind, dev, rng):
        k = a.k
        rmap, p = gen_routing(T, E, k, kind, rng)
        tpe = rmap.sum(axis=0).astype(np.int64)
        padded = (tpe + ALIGN - 1) // ALIGN * ALIGN
        self.n_real = int(padded.sum())
        self.n_tokens_rows = int(tpe.sum())
        self.cap = roundup(int(math.ceil(cf * T * k)) + E * (ALIGN - 1), 2 * ALIGN)
        assert self.n_real <= self.cap
        self.tail_frac = 1.0 - self.n_real / self.cap
        self.pad_rows = self.n_real - self.n_tokens_rows
        self.routing_map = torch.from_numpy(rmap).to(dev)
        self.gen_probs = torch.from_numpy(p).to(dev)
        pad = padded - tpe
        self.pad_offsets = torch.from_numpy(np.concatenate([[0], np.cumsum(pad)[:-1]])).to(dev)
        self.splits = torch.from_numpy(padded).to(dev)
        torch.manual_seed(1234)
        self.x = (torch.rand(T, H, device=dev) * 4 - 2 + 0.1).to(BF16).requires_grad_(True)
        self.wr = ((torch.rand(E, H, device=dev) * 2 - 1) * (3.0 / H) ** 0.5).to(BF16)
        self.wr.requires_grad_(True)
        self.dout = (torch.rand(T, H, device=dev) - 0.5).to(BF16)
        self.k = k
        self.T, self.H, self.E = T, H, E

    def step(self, experts, recipe, backward=True):
        with te.autocast(enabled=recipe is not None, recipe=recipe):
            logits = torch.matmul(self.x.float(), self.wr.float().t())
            rprobs, _ = fused_topk_with_score_function(
                logits, self.k, False, None, None, None, "softmax", None
            )
            # The generated routing, with the router's gradient path (straight through).
            probs = self.gen_probs + (rprobs - rprobs.detach())
            permuted, row_id_map, pprobs = torch.ops.te_moe.permute_mask_map_fwd(
                self.x, self.routing_map, self.cap, probs, self.pad_offsets
            )
            y = experts.seq(permuted, self.splits, pprobs, self.splits)
            out = te.moe_unpermute(
                y, row_id_map, None, self.x.shape, "mask", pad_offsets=self.pad_offsets
            )
        if backward:
            out.backward(self.dout)
        return out

    def clear_grads(self):
        self.x.grad = None
        self.wr.grad = None


def graph_of(fn, warmup=3, before_capture=None):
    """Capture fn on the current stream (main() runs everything on one side stream, so the
    autograd nodes of the leaf tensors were last used on the capture stream).

    before_capture runs after the warmup: it must drop every tensor the warmup left that the
    graph would otherwise update in place (e.g. leaf gradients), so the graph allocates its own
    from its private pool. A graph that writes into a tensor which eager code later frees
    corrupts whatever reuses that memory.
    """
    stream = torch.cuda.current_stream()
    for _ in range(warmup):
        fn()
    if before_capture is not None:
        before_capture()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=stream):
        fn()
    torch.cuda.synchronize()
    return g


class EagerReplay:
    """Stands in for a CUDA graph when the step cannot be captured (timed with host launches)."""

    def __init__(self, fn):
        self.fn = fn

    def replay(self):
        self.fn()


def graph_or_eager(fn, before_capture=None):
    try:
        return graph_of(fn, before_capture=before_capture), True
    except Exception as ex:  # pylint: disable=broad-except
        print(f"[graph capture failed, timing eagerly] {ex!r}"[:400], flush=True)
        torch.cuda.synchronize()
        return EagerReplay(fn), False


def probe_mhz(cycles=200_000):
    a = torch.cuda.Event(enable_timing=True)
    b = torch.cuda.Event(enable_timing=True)
    a.record()
    torch.cuda._sleep(cycles)
    b.record()
    b.synchronize()
    return cycles / (a.elapsed_time(b) * 1e3)


class PowerSampler:
    """NVML power and SM clock samples while active (if pynvml is available)."""

    def __init__(self, dev_index):
        self.ok = False
        try:
            import pynvml  # pylint: disable=import-outside-toplevel

            pynvml.nvmlInit()
            vis = os.environ.get("CUDA_VISIBLE_DEVICES", "")
            idx = int(vis.split(",")[dev_index]) if vis else dev_index
            self.h = pynvml.nvmlDeviceGetHandleByIndex(idx)
            self.nvml = pynvml
            self.ok = True
        except Exception:  # pylint: disable=broad-except
            pass
        self.samples = []
        self._stop = None

    def __enter__(self):
        self.samples = []
        if self.ok:
            self._stop = threading.Event()

            def run():
                while not self._stop.is_set():
                    try:
                        p = self.nvml.nvmlDeviceGetPowerUsage(self.h) / 1000.0
                        c = self.nvml.nvmlDeviceGetClockInfo(self.h, self.nvml.NVML_CLOCK_SM)
                        self.samples.append((p, c))
                    except Exception:  # pylint: disable=broad-except
                        pass
                    time.sleep(0.005)

            self._t = threading.Thread(target=run, daemon=True)
            self._t.start()
        return self

    def __exit__(self, *exc):
        if self.ok:
            self._stop.set()
            self._t.join()

    def summary(self):
        if not self.samples:
            return None, None
        return (
            statistics.median(s[0] for s in self.samples),
            statistics.median(s[1] for s in self.samples),
        )


LAUNCH_COVER_CYCLES = 300_000  # about 0.13 ms at 2.4 GHz: covers the host's graph launch


def time_graph(g, reps, gap_s):
    ev = [
        (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
        for _ in range(reps)
    ]
    for s, e in ev:
        if gap_s:
            torch.cuda.synchronize()
            time.sleep(gap_s)
            # A one-SM spin while the host launches the graph, so the timed window starts with
            # the step's work queued (after an idle gap the launch latency would be timed too).
            torch.cuda._sleep(LAUNCH_COVER_CYCLES)
        s.record()
        g.replay()
        e.record()
    torch.cuda.synchronize()
    return [s.elapsed_time(e) * 1e3 for s, e in ev]


def in_step_clock(g, gap_s, n=5):
    mhz = []
    for _ in range(n):
        if gap_s:
            torch.cuda.synchronize()
            time.sleep(gap_s)
        g.replay()
        mhz.append(probe_mhz())
    return statistics.median(mhz)


def kernel_times(fn):
    """GPU time per kernel class of one eager call."""
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
        fn()
        torch.cuda.synchronize()
    out = {"swiglu": 0.0, "dswiglu": 0.0, "memset": 0.0, "total": 0.0}
    for e in prof.events():
        if e.device_type != torch.autograd.DeviceType.CUDA:
            continue
        us = e.time_range.elapsed_us()
        out["total"] += us
        n = e.name
        if "scaled_gated_forward" in n:
            out["swiglu"] += us
        elif "scaled_gated_backward" in n:
            out["dswiglu"] += us
        elif "Memset" in n or "memset" in n or "FillFunctor" in n:
            out["memset"] += us
    return out


def compare(a, b):
    if a is None or b is None:
        return a is None and b is None, 0.0
    if torch.equal(a, b):
        return True, 0.0
    d = (a.float() - b.float()).abs()
    d = d[torch.isfinite(d)]
    return False, float(d.max()) if d.numel() else float("nan")


def snapshot(case, experts, out):
    t = {"out": out.detach().clone(), "dx": case.x.grad.clone(), "dwr": case.wr.grad.clone()}
    for i, w in enumerate(experts.weights):
        t[f"mg{i}"] = w.main_grad.clone()
    return t


def emit(fh, rec):
    line = json.dumps(rec)
    print(line, flush=True)
    if fh:
        fh.write(line + "\n")
        fh.flush()


def block_configs(a):
    """(precision, path, model, E, T, cf, routing) of the block sweep."""
    out = []
    for precision in a.precisions:
        for path in a.paths:
            for model in a.models:
                for E in a.experts:
                    for T in a.tokens:
                        for cf in a.capacity:
                            for kind in a.routing:
                                if a.k >= E and kind != "uniform":
                                    continue  # every token picks every expert
                                out.append((precision, path, model, E, T, cf, kind))
    return out


def run_block(a, fh, dev):
    """Each config in its own process unless --isolate 0: TE state cached while one config's
    graphs are captured can be invalid for the next config's capture in the same process."""
    if a.isolate:
        if fh:
            fh.close()
        for c in block_configs(a):
            cmd = [
                sys.executable,
                os.path.abspath(__file__),
                "--one",
                json.dumps(c),
                "--k",
                str(a.k),
                "--reps",
                str(a.reps),
                "--rounds",
                str(a.rounds),
                "--gap",
                str(a.gap),
                "--zeroing",
                str(a.zeroing),
                "--eager",
                str(a.eager),
                "--regimes",
                ",".join(a.regimes),
                "--out",
                a.out,
                "--header",
                "0",
            ]
            rc = subprocess.run(cmd, check=False).returncode
            if rc != 0:
                with open(a.out, "a") as f:
                    f.write(json.dumps(dict(kind="error", config=c, error=f"exit {rc}")) + "\n")
        return
    for c in block_configs(a):
        run_one(a, fh, dev, c)


def run_one(a, fh, dev, c):
    precision, path, model, E, T, cf, kind = c
    sampler = PowerSampler(dev.index or 0)
    rng = np.random.default_rng(E * 1_000_003 + T * 31 + int(cf * 100) * 7 + (kind == "zipf"))
    H, F = MODELS[model]
    interleave = 32 if path == "fused" else 0
    recipe = MXFP8BlockScaling() if precision == "mxfp8" else None
    modes = ["base", "fix"] if FIX_FUSION is not None else ["base"]
    exps = {m: Experts(E, H, F, interleave, dev, seed=7) for m in modes}
    for m in modes[1:]:
        exps[m].copy_weights_from(exps["base"])
    case = Case(a, H, E, T, cf, kind, dev, rng)
    cfg = dict(
        model=model,
        H=H,
        F=F,
        E=E,
        T=T,
        k=a.k,
        cf=cf,
        routing=kind,
        precision=precision,
        path=path,
        cap=case.cap,
        real=case.n_real,
        pad=case.pad_rows,
        tail_frac=round(case.tail_frac, 4),
    )
    try:
        run_case(a, fh, dev, case, exps, modes, recipe, cfg, sampler)
    except Exception as ex:  # pylint: disable=broad-except
        emit(fh, dict(cfg, kind="error", error=repr(ex)[:500]))


def run_case(a, fh, dev, case, exps, modes, recipe, cfg, sampler):
    # Correctness: one eager step per mode from zeroed main_grad, bitwise against base.
    snaps = {}
    names = {}
    for m in modes + ["base"]:
        key = m if m not in snaps else "base2"
        with fix_fusion(m == "fix"):
            exps[m].zero_main_grad()
            case.clear_grads()
            out = case.step(exps[m], recipe)
            torch.cuda.synchronize()
            snaps[key] = snapshot(case, exps[m], out)
            names[m] = exps[m].op_names()
    det = all(compare(snaps["base"][t], snaps["base2"][t])[0] for t in snaps["base"])
    check = {}
    if "fix" in snaps:
        for t in snaps["base"]:
            ok, d = compare(snaps["fix"][t], snaps["base"][t])
            check[t] = "MATCH" if ok else f"MISMATCH({d:.3g})"
    finite = all(torch.isfinite(v).all().item() for v in snaps["base"].values())
    emit(
        fh,
        dict(
            cfg,
            kind="check",
            base_deterministic=det,
            base_finite=finite,
            fix_vs_base=(
                ("MATCH" if all(v == "MATCH" for v in check.values()) else check) if check else None
            ),
            ops={m: names[m] for m in modes},
        ),
    )
    del snaps

    # Kernel breakdown of one eager step per mode.
    kt = {}
    for m in modes:
        with fix_fusion(m == "fix"):
            case.clear_grads()
            kt[m] = kernel_times(lambda: case.step(exps[m], recipe))
    emit(
        fh,
        dict(
            cfg,
            kind="kernels",
            **{f"{m}_{k}": round(v, 1) for m in modes for k, v in kt[m].items()},
        ),
    )

    # CUDA graphs of the whole step.
    graphs = {}
    captured = {}
    for m in modes:
        with fix_fusion(m == "fix"):
            case.clear_grads()
            if a.eager:
                graphs[m], captured[m] = EagerReplay(lambda m=m: case.step(exps[m], recipe)), False
            else:
                graphs[m], captured[m] = graph_or_eager(
                    lambda m=m: case.step(exps[m], recipe), before_capture=case.clear_grads
                )
    times = {(m, r): [] for m in modes for r in a.regimes}
    clocks = {}
    power = {}
    base_step = None
    for regime in a.regimes:
        if regime == "gap":
            if base_step is None:
                base_step = statistics.median(time_graph(graphs["base"], a.reps, 0))
            gap_s = a.gap * base_step * 1e-6
        else:
            gap_s = 0.0
        for g in graphs.values():
            time_graph(g, 3, gap_s)  # settle
        for r in range(a.rounds):
            order = modes if r % 2 == 0 else modes[::-1]
            for m in order:
                with sampler:
                    times[(m, regime)] += time_graph(graphs[m], a.reps, gap_s)
                power[(m, regime)] = sampler.summary()
        for m in modes:
            clocks[(m, regime)] = in_step_clock(graphs[m], gap_s)
        if regime == "b2b" and base_step is None:
            base_step = statistics.median(times[("base", "b2b")])
    for regime in a.regimes:
        rec = dict(cfg, kind="time", regime=regime, graph=all(captured.values()))
        for m in modes:
            ts = times[(m, regime)]
            rec[f"{m}_us"] = round(statistics.median(ts), 1)
            rec[f"{m}_p10"] = round(sorted(ts)[len(ts) // 10], 1)
            rec[f"{m}_p90"] = round(sorted(ts)[(9 * len(ts)) // 10], 1)
            rec[f"{m}_mhz"] = round(clocks[(m, regime)])
            pw, nv_mhz = power[(m, regime)]
            rec[f"{m}_watts"] = None if pw is None else round(pw)
            rec[f"{m}_nvml_mhz"] = None if nv_mhz is None else round(nv_mhz)
        if "fix" in modes:
            rec["gain_us"] = round(rec["base_us"] - rec["fix_us"], 1)
            rec["gain_pct"] = round(100.0 * (rec["base_us"] - rec["fix_us"]) / rec["base_us"], 2)
        emit(fh, rec)
    del graphs
    torch.cuda.synchronize()

    # Zeroing the whole buffer: the permute's torch.zeros of x and probs, and the unpermute
    # backward's torch.zeros of the [cap, H] gradient, timed on their own.
    if a.zeroing:

        def zeros():
            torch.zeros(case.cap, case.H, dtype=BF16, device=dev)
            torch.zeros(case.cap, dtype=torch.float32, device=dev)
            torch.zeros(case.cap, case.H, dtype=BF16, device=dev)

        g = graph_of(zeros)
        rec = dict(cfg, kind="zeroing")
        for regime in a.regimes:
            gap_s = a.gap * base_step * 1e-6 if regime == "gap" else 0.0
            ts = time_graph(g, a.reps, gap_s)
            rec[f"{regime}_us"] = round(statistics.median(ts), 1)
        rec["real_rows_share"] = round(case.n_real / case.cap, 4)
        emit(fh, rec)
        del g


def run_kernels(a, fh, dev):
    """SwiGLU and dSwiGLU alone vs the tail fraction: dense over the buffer vs grouped."""
    rng = np.random.default_rng(1)
    for model in a.models:
        H, F = MODELS[model]
        for E in a.experts:
            T = max(a.tokens)
            counts = np.full(E, T * a.k // E)
            padded = (counts + ALIGN - 1) // ALIGN * ALIGN
            real = int(padded.sum())
            for tf in a.tail_fracs:
                cap = roundup(int(real / (1.0 - tf)), ALIGN)
                x = torch.randn(cap, 2 * F, dtype=BF16, device=dev)
                s = torch.rand(cap, dtype=torch.float32, device=dev)
                dy = torch.randn(cap, F, dtype=BF16, device=dev)
                splits = torch.from_numpy(padded).to(dev)
                _, (oo, go) = tex.splits_to_offsets_multi(
                    splits,
                    dev,
                    strides=[F, 2 * F],
                    include_leading_zero=[True, True],
                    dtypes=[torch.int64, torch.int64],
                    bulk_allocate=True,
                    split_alignment=1,
                )
                fns = {
                    "fwd_dense": lambda: tex.scaled_swiglu(x, s, None, 0),
                    "bwd_dense": lambda: tex.scaled_dswiglu(dy, x, s, None, 0, True),
                    "bwd_noprobsgrad_dense": lambda: tex.scaled_dswiglu(dy, x, s, None, 0, False),
                }
                if hasattr(tex, "group_scaled_dswiglu"):
                    fns["fwd_grouped"] = lambda: tex.group_scaled_swiglu(
                        x, s, None, E, first_dims=splits, tensor_offsets=oo
                    )
                    fns["bwd_grouped"] = lambda: tex.group_scaled_dswiglu(
                        dy, x, s, E, first_dims=splits, tensor_offsets=go
                    )
                    fns["bwd_noprobsgrad_grouped"] = lambda: tex.group_scaled_dswiglu(
                        dy, x, s, E, first_dims=splits, tensor_offsets=go, compute_prob_grad=False
                    )
                    a1 = fns["fwd_dense"]()
                    b1 = fns["fwd_grouped"]()
                    a2, a3 = fns["bwd_dense"]()
                    b2, b3 = fns["bwd_grouped"]()
                    ok = (
                        torch.equal(a1[:real], b1[:real])
                        and torch.equal(a2[:real], b2[:real])
                        and torch.equal(a3[:real], b3[:real])
                    )
                else:
                    ok = None
                rec = dict(
                    kind="kernel",
                    model=model,
                    F=F,
                    E=E,
                    cap=cap,
                    real=real,
                    tail_frac=round(1 - real / cap, 4),
                    grouped_matches_dense=ok,
                )
                for name, fn in fns.items():
                    g = graph_of(lambda fn=fn: [fn() for _ in range(10)])
                    for regime in a.regimes:
                        ts = time_graph(g, a.reps, 0.0 if regime == "b2b" else 0.002)
                        rec[f"{name}_{regime}_us"] = round(statistics.median(ts) / 10, 1)
                    del g
                emit(fh, rec)
                del x, s, dy
                torch.cuda.empty_cache()


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    csv = lambda t: lambda s: [t(v) for v in s.split(",")]
    p.add_argument("--models", type=csv(str), default=list(MODELS))
    p.add_argument("--experts", type=csv(int), default=[8, 16, 32])
    p.add_argument("--tokens", type=csv(int), default=[4096, 8192, 16384])
    p.add_argument("--capacity", type=csv(float), default=[1.0, 1.25, 1.5, 2.0])
    p.add_argument("--routing", type=csv(str), default=["uniform", "zipf"])
    p.add_argument("--precisions", type=csv(str), default=["mxfp8", "bf16"])
    p.add_argument(
        "--paths",
        type=csv(str),
        default=["unfused"],
        help="unfused: glu_interleave_size 0; fused: 32 (cuDNN-frontend fusion)",
    )
    p.add_argument("--regimes", type=csv(str), default=["b2b", "gap"])
    p.add_argument("--k", type=int, default=8)
    p.add_argument("--reps", type=int, default=10)
    p.add_argument("--rounds", type=int, default=4)
    p.add_argument("--gap", type=float, default=1.0, help="idle gap, in base steps")
    p.add_argument("--zeroing", type=int, default=1)
    p.add_argument("--kernels", type=int, default=0, help="1: the kernel-level sweep only")
    p.add_argument("--tail-fracs", type=csv(float), default=[0.0, 0.1, 0.2, 0.33, 0.5])
    p.add_argument("--out", default="")
    p.add_argument("--isolate", type=int, default=1, help="1: each block config in its own process")
    p.add_argument("--eager", type=int, default=0, help="1: time eager steps, no CUDA graphs")
    p.add_argument("--one", default="", help="run this one block config (JSON list)")
    p.add_argument("--header", type=int, default=1)
    a = p.parse_args()

    dev = torch.device("cuda", torch.cuda.current_device())
    prop = torch.cuda.get_device_properties(dev)
    from importlib.metadata import version  # pylint: disable=import-outside-toplevel

    def ver(dist):
        try:
            return version(dist)
        except Exception:  # pylint: disable=broad-except
            return "-"

    fe = ver("nvidia-cudnn-frontend")
    hdr = dict(
        kind="header",
        te=transformer_engine.__version__,
        te_path=os.path.dirname(transformer_engine.__file__),
        torch=torch.__version__,
        cuda=torch.version.cuda,
        gpu=prop.name,
        cc=f"{prop.major}.{prop.minor}",
        sms=prop.multi_processor_count,
        cudnn_frontend=fe,
        cutlass_dsl=ver("nvidia-cutlass-dsl"),
        fix_available=FIX_FUSION is not None,
        nvte={k: v for k, v in os.environ.items() if k.startswith("NVTE_")},
        args=vars(a),
        cuda_visible=os.environ.get("CUDA_VISIBLE_DEVICES"),
    )
    fh = open(a.out, "a") if a.out else None
    if a.header:
        emit(fh, hdr)
    # Everything on one side stream: CUDA graphs capture on it, and eager steps that ran on the
    # default stream would leave the autograd nodes of the leaf tensors tied to it.
    with torch.cuda.stream(torch.cuda.Stream()):
        if a.one:
            run_one(a, fh, dev, json.loads(a.one))
        elif a.kernels:
            run_kernels(a, fh, dev)
        else:
            run_block(a, fh, dev)
    if fh and not fh.closed:
        fh.close()


if __name__ == "__main__":
    sys.exit(main())
