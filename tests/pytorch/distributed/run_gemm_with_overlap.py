#!/usr/bin/python3

# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

import os
import sys
import socket
import warnings
import subprocess
import argparse
import operator
from functools import partial, reduce

import torch
import torch.distributed as dist
from torch.distributed.elastic.multiprocessing.errors import record

import transformer_engine.pytorch as te
from transformer_engine.pytorch import (
    Float8Quantizer,
    MXFP8Quantizer,
    NVFP4Quantizer,
)
import transformer_engine.pytorch.cpp_extensions as tex
from transformer_engine.pytorch.cpp_extensions.gemm import get_cublas_workspace_size_bytes

warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

torch_dtypes = {
    "fp32": torch.float32,
    "fp16": torch.float16,
    "bf16": torch.bfloat16,
}

nvte_comm_types = {
    "rs": tex.CommOverlapType.RS,
    "ag": tex.CommOverlapType.AG,
}


def _mapped_argtype(opt, typemap):
    if str(opt).lower() not in typemap.keys():
        raise TypeError(f"Unrecognized option! Please choose from: {typemap.keys()}")
    return typemap[str(opt).lower()]


def _parse_args(argv=None, namespace=None):
    parser = argparse.ArgumentParser(description="Test comm+GEMM overlap with Userbuffers.")
    parser.add_argument("-b", "--batch-size", type=int, default=2, help="Input batch size.")
    parser.add_argument("-s", "--seq-length", type=int, default=1024, help="Input sequence length.")
    parser.add_argument(
        "-n", "--num-heads", type=int, default=16, help="Number of attention heads."
    )
    parser.add_argument(
        "-d", "--head-dim", type=int, default=48, help="Dimension of each attention head."
    )
    parser.add_argument("--seed", type=int, default=42, help="RNG seed.")
    parser.add_argument(
        "--quantization",
        type=str.lower,
        default="none",
        choices=["none", "fp8", "mxfp8", "nvfp4"],
        help="Quantization recipe",
    )
    parser.add_argument(
        "--fp8-output", action="store_true", default=False, help="Get FP8 output from GEMM."
    )
    parser.add_argument(
        "--p2p", action="store_true", default=False, help="Test overlap with P2P comms."
    )
    parser.add_argument(
        "--aggregate",
        action="store_true",
        default=False,
        help="Aggregate 2X chunks for P2P split pipelined all-gather.",
    )
    parser.add_argument(
        "--comm-type",
        type=partial(_mapped_argtype, typemap=nvte_comm_types),
        default=tex.CommOverlapType.AG,
        help="Comm type to overlap.",
    )
    parser.add_argument(
        "--bulk-overlap",
        action="store_true",
        default=False,
        help="Enable bulk AG or RS overlap for a tensor that is not involved in the GEMM compute.",
    )
    parser.add_argument(
        "--check-numerics",
        action="store_true",
        default=False,
        help="Test numerical result against torch.matmul(...)",
    )
    parser.add_argument(
        "--warmup-iters",
        type=int,
        default=0,
        help="Run some warmup iterations of the comm+GEMM overlap before " + "the timing runs.",
    )
    parser.add_argument(
        "--timing-iters",
        type=int,
        default=1,
        help="Benchmark the comm+GEMM overlap as an average of many iterations.",
    )
    parser.add_argument(
        "--clock-speed",
        type=int,
        default=-1,
        help="Set device clock speed to a fixed value via `nvidia-smi`.",
    )
    parser.add_argument(
        "--std", type=float, default=0.023, help="Standard deviation for input and weight tensors."
    )
    parser.add_argument(
        "--tcp-init",
        action="store_true",
        default=False,
        help="Initialize torch.distributed with TcpStore.",
    )
    parser.add_argument(
        "--init-method", type=str, default=None, help="Set the torch.distributed init method."
    )
    parser.add_argument(
        "--use-cuda-graphs", action="store_true", default=False, help="Use CUDA graphs."
    )
    parser.add_argument(
        "--use-cublasmp", action="store_true", default=False, help="Use cuBLASMp backend."
    )
    parser.add_argument(
        "--rtol",
        type=float,
        default=None,
        help=(
            "Override the relative-error tolerance used in the numerical check. "
            "When unset, defaults to 0.125 with a quantized GEMM output and 0.02 otherwise."
        ),
    )
    parser.add_argument(
        "--atol",
        type=float,
        default=None,
        help=(
            "Override the absolute-error tolerance used in the numerical check. "
            "When unset, defaults to 0.0625 with a quantized GEMM output and 0.002 otherwise."
        ),
    )
    parser.add_argument(
        "-v", "--verbose", action="store_true", default=False, help="Verbose info messages."
    )
    opts = parser.parse_args(argv, namespace)

    if opts.bulk_overlap:
        if opts.p2p:
            warnings.warn("Point-2-point comms are not supported with bulk overlap.")
            opts.p2p = False
        if opts.quantization != "none":
            warnings.warn("Bulk overlap is supported in FP8 but only tested in BF16.")
            opts.quantization = "none"
    elif opts.comm_type == tex.CommOverlapType.AG:
        opts.p2p = True

    if opts.fp8_output:
        assert opts.quantization == "fp8", "FP8 output is only supported with FP8 compute."

    return opts


@record
def _main(opts):
    if "OMPI_COMM_WORLD_SIZE" in os.environ:
        # Execution with `mpirun -np N`
        WORLD_RANK = int(os.getenv("OMPI_COMM_WORLD_RANK", "0"))
        WORLD_SIZE = int(os.getenv("OMPI_COMM_WORLD_SIZE", "1"))
        LOCAL_RANK = int(os.getenv("OMPI_COMM_WORLD_LOCAL_RANK", "0"))
        LOCAL_SIZE = int(os.getenv("OMPI_COMM_WORLD_LOCAL_SIZE", "1"))
        opts.tcp_init = True
    else:  # TORCHELASTIC, SLURM, etc...
        WORLD_RANK = int(os.getenv("RANK", "0"))
        WORLD_SIZE = int(os.getenv("WORLD_SIZE", "1"))
        LOCAL_RANK = int(os.getenv("LOCAL_RANK", "0"))
        LOCAL_SIZE = int(os.getenv("LOCAL_WORLD_SIZE", str(torch.cuda.device_count())))

    result = subprocess.run(
        "nvidia-smi -q | grep -m1 CliqueId | awk '{printf $3}'",
        capture_output=True,
        text=True,
        shell=True,
        check=False,
    )

    if result.stdout == "0":  # Extra checks for non-MNNVL platforms
        assert WORLD_SIZE == LOCAL_SIZE
        assert LOCAL_SIZE <= torch.cuda.device_count()

    # Fix clock speed
    torch.cuda.set_device(LOCAL_RANK)
    if opts.clock_speed > 0:
        subprocess.run(
            ["nvidia-smi", "-pm", "ENABLED", "-i", str(LOCAL_RANK)],
            env=os.environ,
            check=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        result = subprocess.run(
            ["nvidia-smi", "-lgc", str(opts.clock_speed), "-i", str(LOCAL_RANK)],
            env=os.environ,
            check=False,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        msg = result.stdout.decode("utf-8").splitlines()[0]
        print(f"[rank:{LOCAL_RANK}] {msg}\n", end="", flush=True)

    # Info printout
    def dist_print(msg, src=None, info=False, error=False, section=False, group=None):
        group = dist.new_group() if group is None else group
        rank = dist.get_rank(group)
        stream = sys.stderr if error else sys.stdout
        if info or opts.verbose:
            if section:
                if rank == (0 if src is None else src):
                    stream.write("\n")
                dist.barrier(group)
            if src is None or rank == src:
                prefix = "[GLOBAL] " if src is not None else f"[rank:{rank}] "
                lines = msg.splitlines()
                msg = "\n".join(
                    [prefix + lines[0]] + [(" " * len(prefix)) + line for line in lines[1:]]
                )
                stream.write(msg + "\n")
            dist.barrier(group)

    # Initialize torch.distributed global process group and get TP group
    dist_init_kwargs = {
        "backend": "nccl",
        "rank": WORLD_RANK,
        "world_size": WORLD_SIZE,
    }
    if opts.tcp_init:
        if opts.init_method is not None:
            assert opts.init_method.startswith("tcp://")
            init_method = opts.init_method
        else:
            MASTER_ADDR = os.getenv("MASTER_ADDR", socket.gethostbyname(socket.gethostname()))
            MASTER_PORT = os.getenv("MASTER_PORT", "1234")
            init_method = f"tcp://{MASTER_ADDR}:{MASTER_PORT}"
        dist_init_kwargs["init_method"] = init_method
    elif opts.init_method is not None:
        assert (
            opts.init_method.startswith("env://")
            or opts.init_method.startswith("file://")
            or opts.init_method.startswith("tcp://")
        )
        dist_init_kwargs["init_method"] = opts.init_method
    dist_init_kwargs["device_id"] = torch.device(f"cuda:{LOCAL_RANK}")
    assert dist.is_nccl_available()
    dist.init_process_group(**dist_init_kwargs)
    tp_group = dist.new_group(
        backend="nccl", pg_options=dist.ProcessGroupNCCL.Options(is_high_priority_stream=True)
    )
    tp_rank = dist.get_rank(tp_group)
    tp_size = dist.get_world_size(tp_group)
    dist_print(
        f"Initialized default NCCL process group with {tp_size} GPUs",
        src=0,
        section=True,
        info=True,
        group=tp_group,
    )

    # Initialize the comm+GEMM overlap context for an (M, N) communication tensor
    # M = sequence * batch
    # N = hidden size
    hidden_size = opts.num_heads * opts.head_dim
    inp_shape = (opts.seq_length, opts.batch_size, hidden_size)
    outer_size = reduce(operator.mul, inp_shape[:-1], 1)
    tp_comm = te.module.base._create_tp_nccl_comm(tp_group)
    comm_gemm_config = {}
    if opts.use_cublasmp:
        if bool(int(os.getenv("UB_SKIPMC", "0"))) or not tex.device_supports_multicast():
            comm_gemm_algo = tex.CommGemmAlgo.DEFAULT
        elif opts.p2p:
            comm_gemm_algo = tex.CommGemmAlgo.SPLIT_P2P
        else:
            comm_gemm_algo = tex.CommGemmAlgo.SPLIT_MULTICAST
        comm_sm_count = 3 if opts.p2p else 16
    elif opts.p2p:
        comm_gemm_algo = tex.CommGemmAlgo.SPLIT_P2P
        comm_sm_count = 1
        comm_gemm_config = {
            "num_max_streams": 3,
            "cga_size": 1,
            "gemm_priority": 0,
            "comm_priority": 0,
            "set_sm_margin": int(opts.comm_type == tex.CommOverlapType.RS),
            "use_ce": 1,
            "aggregate": int(opts.aggregate),
        }
    else:
        comm_gemm_algo = tex.CommGemmAlgo.DEFAULT
        comm_sm_count = 16
        comm_gemm_config = {
            "num_splits": 4,
            "num_max_streams": 3,
            "cga_size": 2,
            "gemm_priority": 0,
            "comm_priority": 0,
            "set_sm_margin": 1,
            "use_ce": 0,
            "rs_overlap_first_gemm": 0,
        }
    ub_obj = tex.CommGemmOverlap(
        tp_comm,
        tp_size,  # Tensor-parallel group size (may be different than LOCAL_SIZE)
        tp_rank,
        opts.use_cublasmp,
        comm_gemm_algo,
        comm_sm_count,
        comm_gemm_config,
        outer_size,
    )

    # Figure out problem sizing:
    # M = sequence * batch
    # N = hidden size
    # K = MLP intermediate size (usually 4x hidden size)
    # P = number of devices for sequence/tensor parallelism
    # NOTE: TE-GEMM is set up to work with a transposed kernels and  non-transposed inputs.
    ffn_hidden_size = 4 * hidden_size
    if opts.bulk_overlap:
        # Bulk overlap weight and input tensors are not relevant so they're globally sized
        local_kernel_t_shape = (ffn_hidden_size, hidden_size)
        local_inp_shape = (outer_size, hidden_size)
        # Bulk overlap comm tensor is distributed for AG overlap only
        if opts.comm_type == tex.CommOverlapType.AG:
            bulk_inp_shape = (outer_size // tp_size, hidden_size)
        else:
            bulk_inp_shape = (outer_size, hidden_size)
    else:
        if opts.comm_type == tex.CommOverlapType.AG:
            # (M/P, N) -> overlapped AG -> (M, N) x (K/P, N)^T = (M, K/P)
            local_kernel_t_shape = (ffn_hidden_size // tp_size, hidden_size)
            local_inp_shape = (outer_size // tp_size, hidden_size)
        else:
            # (M, K/P) x (N, K/P)^T = (M, N) -> overlapped RS -> (M/P, N)
            local_kernel_t_shape = (hidden_size, ffn_hidden_size // tp_size)
            local_inp_shape = (outer_size, ffn_hidden_size // tp_size)

    # Initialize quantizers
    with_quantized_compute = opts.quantization != "none"
    inp_quantizer = None
    ker_quantizer = None
    out_quantizer = None
    bulk_inp_quantizer = None
    if opts.quantization == "fp8":

        def make_fp8_quantizer():
            return Float8Quantizer(
                torch.ones(1, dtype=torch.float, device="cuda"),
                torch.zeros(1, dtype=torch.float, device="cuda"),
                te.DType.kFloat8E4M3,
            )

        inp_quantizer = make_fp8_quantizer()
        ker_quantizer = make_fp8_quantizer()
        if opts.fp8_output:
            out_quantizer = make_fp8_quantizer()
        if opts.bulk_overlap and opts.comm_type == tex.CommOverlapType.RS:
            bulk_inp_quantizer = make_fp8_quantizer()
    elif opts.quantization == "mxfp8":
        fp8_dtype = te.DType.kFloat8E4M3
        inp_quantizer = MXFP8Quantizer(fp8_dtype, columnwise=False)
        ker_quantizer = MXFP8Quantizer(fp8_dtype)
        if opts.bulk_overlap and opts.comm_type == tex.CommOverlapType.RS:
            bulk_inp_quantizer = MXFP8Quantizer(fp8_dtype, columnwise=False)
    elif opts.quantization == "nvfp4":
        # All ranks must share the global scale of the all-gathered input. The reduce-scatter
        # inputs keep their own global scales, which each rank applies to its partial GEMM.
        is_ag = opts.comm_type == tex.CommOverlapType.AG
        inp_quantizer = NVFP4Quantizer(
            columnwise=False,
            with_amax_reduction=is_ag,
            amax_reduction_group=tp_group if is_ag else None,
        )
        ker_quantizer = NVFP4Quantizer()
        if opts.bulk_overlap:
            raise RuntimeError("Bulk overlap is not supported with NVFP4.")

    # Initialize tensors
    torch.manual_seed(opts.seed + tp_rank)
    torch.cuda.manual_seed(opts.seed + tp_rank)
    inp = torch.nn.init.normal_(
        torch.empty(local_inp_shape, dtype=torch.bfloat16, device="cuda"),
        mean=0.0,
        std=opts.std,
    )
    kernel_t = torch.nn.init.normal_(
        torch.empty(local_kernel_t_shape, dtype=torch.bfloat16, device="cuda"),
        mean=0.0,
        std=opts.std,
    )
    bulk_inp = None
    if opts.bulk_overlap:
        bulk_inp = torch.nn.init.normal_(
            torch.empty(bulk_inp_shape, dtype=torch.bfloat16, device="cuda"),
            mean=0.0,
            std=opts.std,
        )

    # Quantize tensors and make sure reference tensors are
    # representable in quantized format
    if with_quantized_compute:
        inp_fp8 = inp_quantizer(inp)
        inp.copy_(inp_fp8)
        kernel_t_fp8 = ker_quantizer(kernel_t)
        kernel_t.copy_(kernel_t_fp8)
        if opts.bulk_overlap and opts.comm_type == tex.CommOverlapType.RS:
            bulk_inp_fp8 = bulk_inp_quantizer(bulk_inp)
            bulk_inp.copy_(bulk_inp_fp8)

    # Gather global tensors
    if opts.bulk_overlap:
        ker_g = torch.transpose(kernel_t, 0, 1)
        inp_g = inp
    else:
        if opts.comm_type == tex.CommOverlapType.AG:
            # AG Kernel: Keep local (K/P, N) for per-rank reference comparison
            ker_g = kernel_t
            # AG Input: (M/P, N) -> gather -> (M, N); full input needed for local GEMM chunk
            inp_g = te.distributed.gather_along_first_dim(inp, tp_group)[0]
        else:
            # RS: Compute local GEMM on each rank, will apply reduce-scatter after
            # RS Kernel: (N, K/P) - keep local
            ker_g = kernel_t
            # RS Input: (M, K/P) - keep local
            inp_g = inp

    if opts.bulk_overlap:
        if opts.comm_type == tex.CommOverlapType.AG:
            ref_g = te.distributed.gather_along_first_dim(bulk_inp, tp_group)[0]
        else:
            # First all-gather all the bulk inputs into a list
            bulk_inp_list = [torch.zeros_like(bulk_inp) for _ in range(tp_size)]
            dist.all_gather(bulk_inp_list, bulk_inp, tp_group)
            # Sum the list together for final global result
            ref_g = torch.stack(bulk_inp_list).sum(dim=0)
    else:
        # For AG: ker_g=kernel_t=(K/P,N), inp_g=(M,N) -> ref_g=(M,K/P) local chunk
        # For RS: ker_g=kernel_t=(N,K/P), inp_g=(M,K/P) -> ref_g=(M,N) partial
        ref_g, *_ = tex.general_gemm(
            ker_g,
            inp_g,
            out_dtype=torch.bfloat16,
        )
        if opts.comm_type == tex.CommOverlapType.RS:
            # Apply non-overlapped reduce-scatter to local reference GEMM output
            # ref_g is currently (M, N) on each rank (partial result from local GEMM)
            # All-gather to collect all (M, N) from all ranks
            ref_rs_list = [torch.zeros_like(ref_g) for _ in range(tp_size)]
            dist.all_gather(ref_rs_list, ref_g, group=tp_group)
            # Stack and sum across ranks to get global result
            ref_global = torch.stack(ref_rs_list, dim=0).sum(dim=0)  # (M, N)
            # Scatter: each rank keeps its portion (M/P, N)
            start_idx = tp_rank * (outer_size // tp_size)
            end_idx = (tp_rank + 1) * (outer_size // tp_size)
            ref_g = ref_global[start_idx:end_idx, :]  # (M/P, N)

    # Set up comm/compute buffers
    gemm_inp = inp_fp8 if with_quantized_compute else inp
    comm_input = None
    rs_out = None
    if opts.bulk_overlap:
        comm_input = bulk_inp
        if opts.comm_type == tex.CommOverlapType.RS:
            rs_out = torch.empty(
                (outer_size // tp_size, hidden_size), dtype=torch.bfloat16, device="cuda"
            )

    # Wrap GEMM ops in condensed functions to make CUDA Graphs easier to use
    def _fp8_gemm():
        return tex.general_gemm(
            kernel_t_fp8,
            gemm_inp,
            out_dtype=torch.float8_e4m3fn if opts.fp8_output else torch.bfloat16,
            quantization_params=out_quantizer,
            ub=ub_obj,
            ub_type=opts.comm_type,
            extra_output=rs_out,
            bulk_overlap=opts.bulk_overlap,
            comm_input=comm_input,
        )

    def _gemm():
        return tex.general_gemm(
            kernel_t,
            gemm_inp,
            out_dtype=torch.bfloat16,
            ub=ub_obj,
            ub_type=opts.comm_type,
            extra_output=rs_out,
            bulk_overlap=opts.bulk_overlap,
            comm_input=comm_input,
        )

    # Trigger GEMM
    total_iters = opts.warmup_iters + opts.timing_iters
    start_events = [torch.cuda.Event(enable_timing=True) for _ in range(total_iters)]
    end_events = [torch.cuda.Event(enable_timing=True) for _ in range(total_iters)]
    torch.cuda.synchronize()

    if opts.use_cuda_graphs:
        gemm = _fp8_gemm if with_quantized_compute else _gemm
        # Run one eager iteration to set up the comm+GEMM context, then trace the CUDA graph
        gemm()
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            all_outputs = gemm()

        # Now replay the CUDA graph in a loop
        for i in range(total_iters):
            start_events[i].record()
            g.replay()
            end_events[i].record()

    else:
        for i in range(total_iters):
            if with_quantized_compute:
                start_events[i].record()
                all_outputs = _fp8_gemm()
                end_events[i].record()
            else:
                start_events[i].record()
                all_outputs = _gemm()
                end_events[i].record()

    torch.cuda.synchronize()
    gpu_times = [
        s.elapsed_time(e)
        for s, e in zip(start_events[opts.warmup_iters :], end_events[opts.warmup_iters :])
    ]

    avg_gpu_time = sum(gpu_times) / opts.timing_iters
    gemm_name = "".join(
        [
            "p2p all-gather + " if opts.comm_type == tex.CommOverlapType.AG else "",
            "GEMM",
            (
                f" + {'p2p ' if opts.p2p else ''}reduce-scatter"
                if opts.comm_type == tex.CommOverlapType.RS
                else ""
            ),
        ]
    )
    timing_info = (
        f"Avg. GPU time for {gemm_name}: {avg_gpu_time} ms "
        + f"({opts.warmup_iters} warmup + {opts.timing_iters} timing runs)"
    )
    dist_print(timing_info, section=True, info=True, group=tp_group)

    # Compare against standard GEMM
    numerics_failed = False
    if opts.check_numerics:
        torch.cuda.synchronize()
        dist.barrier(tp_group)
        if opts.bulk_overlap:
            output_info = ""
            if opts.comm_type == tex.CommOverlapType.AG:
                # Bulk overlap AG output is already gathered
                test_out = ub_obj.gathered_input(comm_input)
            else:
                # Bulk overlap RS output needs to be gathered
                out_local = all_outputs[3]
                output_info += f"rs_output: {list(out_local.shape)} | "
                test_out = te.distributed.gather_along_first_dim(out_local, tp_group)[0]

            ref_out = ref_g
            output_info += f"output: {list(test_out.shape)} | reference: {list(ref_out.shape)}"
            dist_print(
                output_info,
                src=0 if opts.comm_type == tex.CommOverlapType.RS else None,
                section=True,
            )

            test_nonzeros = torch.count_nonzero(test_out)
            ref_nonzeros = torch.count_nonzero(ref_out)
            nonzero_info = (
                f"output nonzeros = {test_nonzeros} " + f"| reference count = {ref_nonzeros}"
            )
            dist_print(nonzero_info, src=0, section=True, group=tp_group)
        else:
            if opts.comm_type == tex.CommOverlapType.AG:
                # AG Output: Keep local (M, K/P) for comparison with local reference
                output = all_outputs[0].dequantize() if opts.fp8_output else all_outputs[0]
                test_out = output
            else:
                # RS Output: Keep local (M/P, N) for comparison with local reference
                output = (
                    all_outputs[0].to(dtype=torch.float32)
                    if not opts.use_cublasmp
                    else (all_outputs[0].dequantize() if opts.fp8_output else all_outputs[0])
                )
                # Don't gather - keep local for comparison with local reduce-scattered reference
                test_out = output

            ref_out = ref_g
            test_nonzeros = torch.count_nonzero(test_out)
            ref_nonzeros = torch.count_nonzero(ref_out)
            nonzero_info = (
                f"output nonzeros = {test_nonzeros} " + f"| reference count = {ref_nonzeros}"
            )

            # Both AG and RS now compare local outputs across all ranks
            dist_print(nonzero_info, section=True, group=tp_group)

            sizing_info = (
                f"input: {list(inp.shape)} " + f"| GEMM1 weights: {list(kernel_t.shape)[::-1]} "
            )
            sizing_info += f"| output: {list(output.shape)}\n"
            dist_print(sizing_info, section=True, group=tp_group)

            # Both AG and RS now compare local outputs; print per-rank
            sizing_info_g = (
                f"input: {list(inp.shape)} | GEMM1 weights: {list(kernel_t.shape)[::-1]} "
            )
            sizing_info_g += (
                f"| output (local): {list(test_out.shape)} | reference (local):"
                f" {list(ref_out.shape)}\n"
            )
            dist_print(sizing_info_g, group=tp_group)

        torch.cuda.synchronize()
        dist.barrier(tp_group)
        diff = torch.abs(test_out - ref_out).flatten()
        m = torch.argmax(diff)
        abs_err = diff[m].item()
        rel_err = abs_err / max(abs(ref_out.flatten()[m].item()), 1e-5)
        # The reference uses the quantized GEMM inputs, but it does not quantize the FP8 GEMM output.
        quantized_output = with_quantized_compute and opts.fp8_output
        rtol = opts.rtol if opts.rtol is not None else (0.125 if quantized_output else 0.02)
        atol = opts.atol if opts.atol is not None else (0.0625 if quantized_output else 0.002)
        if rel_err > rtol and abs_err > atol:
            numerics_failed = True
            numerics_info = (
                "NUMERICAL CHECK FAILED: "
                + f"Outputs not close enough at index {m.item()} "
                + f"with {test_out.flatten()[m].item()} vs {ref_out.flatten()[m].item()} | "
                + f"rel. error = {rel_err} (tol = {rtol}) | "
                + f"abs. error = {abs_err} (tol = {atol})"
            )
        else:
            numerics_info = "NUMERICAL CHECK PASSED: "
            if rel_err <= rtol:
                numerics_info += f"rel. error = {rel_err} (tol = {rtol})" + (
                    " | " if abs_err < atol else ""
                )
            if abs_err <= atol:
                numerics_info += f"abs. error = {abs_err} (tol = {atol})"

        dist_print(numerics_info, section=True, info=True, error=numerics_failed, group=tp_group)

    dist.barrier(tp_group)
    if LOCAL_RANK == 0:
        print("\n", end="", flush=True)

    if opts.use_cuda_graphs:
        # Destroy the CUDA graph before the communicators of the operations it captured
        del g
    torch.cuda.synchronize()
    ub_obj.destroy()
    tex.destroy_nccl_comm(tp_comm)
    dist.destroy_process_group()

    # Reset clock speeds
    if opts.clock_speed > 0:
        subprocess.run(
            ["nvidia-smi", "-pm", "ENABLED", "-i", str(LOCAL_RANK)],
            env=os.environ,
            check=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        result = subprocess.run(
            ["nvidia-smi", "-rgc", "-i", str(LOCAL_RANK)],
            env=os.environ,
            check=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

    return int(numerics_failed)


if __name__ == "__main__":
    sys.exit(_main(_parse_args()))
