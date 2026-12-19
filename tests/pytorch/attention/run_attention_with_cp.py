# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

import copy
import json
import os
import sys
import time
import logging
from contextlib import ExitStack, nullcontext
import torch
import torch.distributed as dist
from transformer_engine.pytorch.attention.dot_product_attention.context_parallel import (
    get_cu_seqlens_on_cp_rank,
    get_thd_partitioned_indices,
)
from transformer_engine.pytorch.attention.dot_product_attention.utils import (
    combine_and_quantize,
    get_thd_padding_mask,
)
from transformer_engine.pytorch import DType
from test_attention_with_cp import (
    model_configs_flash_attn,
    model_configs_fused_attn,
)
from transformer_engine.pytorch import (
    autocast,
    CPLoadBalancingStrategy,
    DotProductAttention,
    Float8Quantizer,
    Float8CurrentScalingQuantizer,
    MXFP8Quantizer,
)
from transformer_engine.common.recipe import (
    DelayedScaling,
    Float8CurrentScaling,
    MXFP8BlockScaling,
    Format,
)
from utils import ModelConfig, compare_and_assert

# Keep benchmark-only workload aliases out of the core correctness suite.
try:
    from benchmark_cp import model_configs_fused_attn as _bench_cfgs_fused_attn

    for _key, _config in _bench_cfgs_fused_attn.items():
        model_configs_fused_attn.setdefault(_key, _config)
        model_configs_flash_attn.setdefault(_key, _config)
except ImportError:
    pass

# Pool mode (NVTE_CP_POOL_PG=1) only: shared CP collective groups, created once
# per pool by run_attention_with_cp_pool.main() and reused across every case in
# that pool. world_size and the rank set don't change per case, so re-creating
# these per call would be wasted NCCL setup (~50-100 ms each). Single-shot
# subprocess mode leaves these None / [] and run_dpa_with_cp creates/destroys
# its own groups inline.
_pool_cp_comm_group = None
_pool_cp_comm_sub_groups: list = []

dtypes = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp8": torch.bfloat16}


def generate_input_shapes(
    qkv_format: str,
    config: ModelConfig,
    world_size: int,
    kernel_backend: str,
    fa_pad_between_seqs: str = "False",
    load_balancing_strategy=CPLoadBalancingStrategy.DUAL_CHUNK_SWAP,
    thd_seqlen_pattern: str = "random",
):
    if qkv_format == "bshd":
        q_input_shape = (
            config.batch_size,
            config.max_seqlen_q,
            config.num_heads,
            config.head_dim_qk,
        )
        k_input_shape = (
            config.batch_size,
            config.max_seqlen_kv,
            config.num_gqa_groups,
            config.head_dim_qk,
        )
        v_input_shape = (
            config.batch_size,
            config.max_seqlen_kv,
            config.num_gqa_groups,
            config.head_dim_v,
        )
        attn_output_shape = (
            config.batch_size,
            config.max_seqlen_q,
            config.num_heads * config.head_dim_v,
        )
        cu_seqlens_q = None
        cu_seqlens_kv = None
        cu_seqlens_q_padded = None
        cu_seqlens_kv_padded = None
    elif qkv_format == "sbhd":
        q_input_shape = (
            config.max_seqlen_q,
            config.batch_size,
            config.num_heads,
            config.head_dim_qk,
        )
        k_input_shape = (
            config.max_seqlen_kv,
            config.batch_size,
            config.num_gqa_groups,
            config.head_dim_qk,
        )
        v_input_shape = (
            config.max_seqlen_kv,
            config.batch_size,
            config.num_gqa_groups,
            config.head_dim_v,
        )
        attn_output_shape = (
            config.max_seqlen_q,
            config.batch_size,
            config.num_heads * config.head_dim_v,
        )
        cu_seqlens_q = None
        cu_seqlens_kv = None
        cu_seqlens_q_padded = None
        cu_seqlens_kv_padded = None
    elif qkv_format == "thd":
        if load_balancing_strategy is CPLoadBalancingStrategy.NO_LOAD_BALANCE:
            assert config.batch_size == 2
            if kernel_backend == "FlashAttention" and fa_pad_between_seqs == "False":
                seqlens_q = torch.tensor(
                    [config.max_seqlen_q - 2, config.max_seqlen_q], dtype=torch.int32
                )
                assert seqlens_q.sum().item() % world_size == 0
                seqlens_q_padded = seqlens_q
            else:
                # Exercise both document padding and a CP chunk boundary inside a document.
                seqlens_q = torch.tensor(
                    [config.max_seqlen_q - 2, config.max_seqlen_q - 1],
                    dtype=torch.int32,
                )
                padded_total = 2 * config.max_seqlen_q
                assert padded_total % world_size == 0
                seqlens_q_padded = torch.tensor(
                    [config.max_seqlen_q - 1, config.max_seqlen_q + 1],
                    dtype=torch.int32,
                )
        else:
            batch_size = config.batch_size
            max_seqlen = config.max_seqlen_q
            if "," in thd_seqlen_pattern:
                explicit_seqlens = [int(length) for length in thd_seqlen_pattern.split(",")]
                if not explicit_seqlens or any(length <= 0 for length in explicit_seqlens):
                    raise ValueError("Explicit THD sequence lengths must all be positive")
                if max(explicit_seqlens) > max_seqlen:
                    raise ValueError(
                        "Explicit THD sequence lengths must not exceed the configured maximum"
                    )
                seqlens_q = torch.tensor(
                    explicit_seqlens,
                    dtype=torch.int32,
                )
                config.batch_size = len(seqlens_q)
                config.max_seqlen_q = int(seqlens_q.max())
                config.max_seqlen_kv = config.max_seqlen_q
            elif thd_seqlen_pattern == "max":
                seqlens_q = torch.full([batch_size], max_seqlen, dtype=torch.int32)
            elif thd_seqlen_pattern == "half":
                seqlens_q = torch.full([batch_size], max_seqlen // 2, dtype=torch.int32)
            elif thd_seqlen_pattern == "linear":
                seqlens_q = torch.linspace(1, max_seqlen, batch_size).to(torch.int32)
            elif thd_seqlen_pattern == "alternating":
                seqlens_q = torch.tensor(
                    [max_seqlen if i % 2 == 0 else max_seqlen // 4 for i in range(batch_size)],
                    dtype=torch.int32,
                )
            elif thd_seqlen_pattern == "random":
                seqlens_q = torch.randint(0, max_seqlen + 1, [batch_size], dtype=torch.int32)
            else:
                raise ValueError(f"Unsupported THD sequence-length pattern: {thd_seqlen_pattern}")
            seqlens_q_padded = (
                (seqlens_q + 2 * world_size - 1) // (world_size * 2) * (world_size * 2)
            )
        cu_seqlens_q_padded = torch.cat(
            [
                torch.zeros([1], dtype=torch.int32),
                seqlens_q_padded.cumsum(0, dtype=torch.int32),
            ]
        ).cuda()
        cu_seqlens_q = torch.clone(cu_seqlens_q_padded)

        # Generate padded data (cu_seqlens_q reflects non-padded lengths, so it
        # differs from cu_seqlens_q_padded) for FusedAttention always, and for
        # FlashAttention only when its test param requests it. DPA auto-detects
        # pad_between_seqs downstream from the cu_seqlens_q vs cu_seqlens_q_padded
        # mismatch.
        if kernel_backend == "FusedAttention" or fa_pad_between_seqs == "True":
            cu_seqlens_q[1:] = seqlens_q.cumsum(0, dtype=torch.int32).cuda()

        # NOTE: In case of Cross-Attention, `cu_seqlens_kv` and `cu_seqlens_kv_padded`
        # will not be the same as `cu_seqlens_q` and `cu_seqlens_q_padded` respectively.
        cu_seqlens_kv = cu_seqlens_q
        cu_seqlens_kv_padded = cu_seqlens_q_padded

        total_tokens = cu_seqlens_q_padded[-1]

        q_input_shape = (
            total_tokens,
            config.num_heads,
            config.head_dim_qk,
        )
        k_input_shape = (
            total_tokens,
            config.num_gqa_groups,
            config.head_dim_qk,
        )
        v_input_shape = (
            total_tokens,
            config.num_gqa_groups,
            config.head_dim_v,
        )
        attn_output_shape = (
            total_tokens,
            config.num_heads * config.head_dim_v,
        )
    else:
        assert False, f"{qkv_format=} is not supported!"

    return (
        q_input_shape,
        k_input_shape,
        v_input_shape,
        attn_output_shape,
        cu_seqlens_q,
        cu_seqlens_kv,
        cu_seqlens_q_padded,
        cu_seqlens_kv_padded,
    )


def get_tols(config, dtype):
    if dtype == "bf16":
        if config.num_heads == config.num_gqa_groups:
            atol = 2.5e-2
            rtol = 2.5e-2
        else:
            atol = 3.5e-2
            rtol = 3.5e-2
        rmse_tol = 0.01
    elif dtype == "fp16":
        atol = 5e-3
        rtol = 5e-3
        rmse_tol = 0.01
    elif dtype == "fp8":
        atol = 5e-1
        rtol = 5e-1
        rmse_tol = 0.15
    else:
        assert False, f"{dtype=} is not supported!"

    return atol, rtol, rmse_tol


def assert_matches_independent_reference(out, q, k, v, config, qkv_format, dtype, softmax_scale):
    """Check the non-CP output against a float64 reference instead of against another run.

    The CP suite compares a context-parallel run with a non-CP run *of the same backend*
    (``tensors_no_cp`` vs ``tensors_cp``). That validates the context-parallel plumbing and nothing
    about the kernel beneath it: any error affecting both sides equally cancels and the comparison
    passes. It is not a theoretical gap -- a backend was found returning an all-zero output while
    two of three ``cp_comm_type`` values reported PASS, because zeros matched zeros. The same
    structure then reported a partial *fix* as a regression, since correcting one side made the two
    disagree.

    This anchors one (batch, head) slice of the non-CP output to an independently computed
    reference, so a systematically wrong kernel cannot cancel itself out. It is a sanity bound, not
    a precision test -- the CP/no-CP comparison already covers precision. It is meant to catch
    catastrophic wrongness: zeros, NaNs, a mask applied in the wrong place.

    float64 rather than float32: torch computes fp32 matmuls in TF32 on Ampere and newer, whose
    significand is 11 bits -- the same as fp16 -- so an fp32 reference cannot judge a bf16 kernel.

    Configurations the reference does not model (fp8, bias, non-vanilla softmax, thd/ragged,
    padding masks) are skipped rather than approximated, so this never fails for a reason it cannot
    explain.
    """
    if qkv_format not in ("bshd", "sbhd"):
        return
    if dtype == "fp8" or config.attn_bias_type != "no_bias" or config.softmax_type != "vanilla":
        return
    # Softcap rescales the scores through tanh before the softmax. Modelling it here would mean
    # duplicating that formula in the reference, which is how a reference starts reimplementing the
    # thing it is supposed to check independently. Skipped instead.
    if getattr(config, "softcap", 0.0):
        return
    if "padding" in config.attn_mask_type:
        return
    if out is None or q is None:
        return
    # DotProductAttention returns [..., h * d_v], i.e. 3D. Restore the head axis from q and v --
    # without this the guard below would return early and the whole check would silently do
    # nothing, which is the failure mode this function exists to catch in the first place.
    if out.dim() == 3:
        out = out.view(*out.shape[:2], q.shape[2], v.shape[-1])
    if out.dim() != 4:
        return

    seq_dim = 1 if qkv_format == "bshd" else 0
    # One (batch, head) slice: the full float64 score matrix would be gigabytes.
    take = (
        lambda t, head: (t[0, :, head] if qkv_format == "bshd" else t[:, 0, head]).detach().double()
    )
    qhead, kvhead = 0, 0  # GQA groups are contiguous, so q head 0 belongs to kv group 0
    qs, ks, vs = take(q, qhead), take(k, kvhead), take(v, kvhead)
    got = take(out, qhead)
    sq, skv = qs.shape[0], ks.shape[0]

    scores = (qs @ ks.transpose(-1, -2)) * softmax_scale
    window = getattr(config, "window_size", None)
    left, right = window if window is not None else (-1, -1)
    if "causal" in config.attn_mask_type:
        right = 0
    # Bottom-right alignment when the lengths differ; identical to top-left when they do not.
    offset = (skv - sq) if "bottom_right" in config.attn_mask_type else 0
    blocked = torch.zeros(sq, skv, dtype=torch.bool, device=qs.device)
    if right != -1:
        blocked |= torch.ones(sq, skv, dtype=torch.bool, device=qs.device).triu(offset + right + 1)
    if left != -1:
        blocked |= torch.ones(sq, skv, dtype=torch.bool, device=qs.device).tril(offset - left - 1)
    scores = scores.masked_fill(blocked, float("-inf"))
    reference = torch.softmax(scores, dim=-1) @ vs

    # Reported separately from the tolerance: an all-zero or non-finite output is the specific
    # failure this exists to catch, and it should be named rather than shown as a large error.
    assert torch.isfinite(out).all(), "non-CP output is not finite"
    assert out.abs().max() > 0, (
        "non-CP output is all zeros -- the backend computed nothing. The CP/no-CP comparison"
        " cannot see this, because both sides are equally zero."
    )
    denom = reference.abs().max().clamp_min(1e-12)
    error = float((got - reference).abs().max() / denom)
    assert error < 5e-2, (
        "non-CP output disagrees with an independent float64 reference: relative error"
        f" {error:.3e}. This is a loose sanity bound, so exceeding it points at a wrong mask or a"
        " wrong kernel rather than a precision issue."
    )


def run_dpa_with_cp(
    dtype="bf16",
    model=None,
    qkv_format="bshd",
    kernel_backend="FlashAttention",
    cp_comm_type="p2p",
    fp8_bwd="True",
    fp8_dpa="False",
    fp8_mha="False",
    scaling_mode="delayed",
    f16_O="False",
    is_training="True",
    fa_pad_between_seqs="False",
    deterministic="False",
    load_balancing_strategy="DUAL_CHUNK_SWAP",
    softcap="0.0",
    benchmark="0",
    thd_seqlen_pattern="random",
    log_level=logging.WARNING,
):
    """Test DotProductAttention module with context parallelism"""
    torch.manual_seed(1234)
    logging.root.setLevel(log_level)
    benchmark_iters = int(benchmark)
    cp_bench_only = os.getenv("NVTE_CP_BENCH_ONLY", "0") == "1"
    if cp_bench_only and benchmark_iters <= 0:
        raise ValueError("NVTE_CP_BENCH_ONLY requires benchmark > 0")
    if cp_bench_only and int(os.getenv("RANK", "0")) == 0:
        print("CP_BENCH_ONLY correctness_paths=skipped inputs=rank_local", flush=True)
    load_balancing_strategy = CPLoadBalancingStrategy[load_balancing_strategy]
    # When is_training is False, gradient outputs are None.
    is_training = is_training == "True"
    pad_between_seqs = None
    if qkv_format == "thd":
        # Keep this in sync with generate_input_shapes so DPA gets the explicit
        # padding state without a GPU-to-CPU sync.
        pad_between_seqs = kernel_backend == "FusedAttention" or fa_pad_between_seqs == "True"

    # set up environment variables and config
    if deterministic == "True":
        os.environ["NVTE_ALLOW_NONDETERMINISTIC_ALGO"] = "0"
    else:
        os.environ["NVTE_ALLOW_NONDETERMINISTIC_ALGO"] = "1"
    fp8_bwd = fp8_bwd == "True" and dtype == "fp8"
    os.environ["NVTE_FP8_DPA_BWD"] = "1" if fp8_bwd else "0"
    fp8_dpa = fp8_dpa == "True" and dtype == "fp8"
    fp8_mha = fp8_mha == "True" and dtype == "fp8" and scaling_mode != "mxfp8"
    if benchmark_iters > 0 and dtype == "fp8":
        raise ValueError("CP benchmark mode currently supports fp16 and bf16 only")
    f16_O = dtype == "fp8" and scaling_mode in ["current", "mxfp8"] and f16_O == "True"
    os.environ["NVTE_DPA_FP8CS_O_in_F16"] = "1" if f16_O else "0"
    os.environ["NVTE_FLASH_ATTN"] = "0"
    os.environ["NVTE_FUSED_ATTN"] = "0"
    if kernel_backend == "FlashAttention":
        os.environ["NVTE_FLASH_ATTN"] = "1"
        # Deep-copy: the module-level dict is shared across pool cases; the
        # THD branch below rewrites attn_mask_type in place, which would
        # otherwise leak into subsequent cases reusing the same model key.
        config = copy.deepcopy(model_configs_flash_attn[model])
    if kernel_backend == "FusedAttention":
        os.environ["NVTE_FUSED_ATTN"] = "1"
        if model in model_configs_fused_attn:
            config = copy.deepcopy(model_configs_fused_attn[model])
        else:
            assert False, f"{model=} is not a known FusedAttention CP config!"
    assert config.attn_mask_type in [
        "causal",
        "no_mask",
    ], f"{config.attn_mask_type=} is not supported!"
    if qkv_format == "thd":
        if "causal" in config.attn_mask_type:
            config.attn_mask_type = "padding_causal"
        else:
            config.attn_mask_type = "padding"
    config.softcap = float(softcap)

    # set up distributed group
    rank = int(os.getenv("RANK", "0"))
    world_size = int(os.getenv("WORLD_SIZE", "1"))
    # When NVTE_CP_POOL_PG=1, the pool runner owns the lifecycle of the main
    # process group across many cases; here we only reuse it.
    _pool_managed_pg = os.getenv("NVTE_CP_POOL_PG", "0") == "1"
    if dist.is_initialized():
        world_size = dist.get_world_size()
        rank = dist.get_rank()
    else:
        device_count = torch.cuda.device_count()
        device = rank % device_count
        torch.cuda.set_device(device)
    # Seed after selecting the rank-local device so every process seeds the GPU it uses.
    torch.cuda.manual_seed(1234)
    logging.info(f"[Rank {rank}] Setup: world_size {world_size}")
    if not _pool_managed_pg:
        dist.init_process_group(backend="nccl", world_size=world_size, rank=rank)

    # Set up communication group for CP. In pool mode, the pool worker has
    # already pre-created world-scoped and a2a+p2p sub-groups once and stashed
    # them in module-level pointers; we reuse those and the pool destroys them
    # at shutdown. In single-shot mode we create them per call and destroy in
    # the finally below.
    cp_comm_ranks = range(world_size)
    assert rank in cp_comm_ranks
    _reusing_pool_groups = _pool_managed_pg and _pool_cp_comm_group is not None
    cp_comm_group = None
    cp_comm_sub_groups: list = []
    if _reusing_pool_groups:
        cp_comm_group = _pool_cp_comm_group
        cp_comm_sub_groups = _pool_cp_comm_sub_groups if cp_comm_type == "a2a+p2p" else []
    else:
        cp_comm_group = dist.new_group(cp_comm_ranks, backend="nccl")
        if cp_comm_type == "a2a+p2p":
            assert world_size % 2 == 0, (
                "{cp_comm_type=} requires world_size % 2 = 0 as it assumes the a2a level has"
                " cp_size = 2."
            )
            cp_comm_sub_ranks = [range(i * 2, (i + 1) * 2) for i in range(world_size // 2)]
            cp_comm_sub_ranks += [range(i, world_size, 2) for i in range(2)]
            for sub_ranks in cp_comm_sub_ranks:
                sub_group = dist.new_group(sub_ranks, backend="nccl")
                if rank in sub_ranks:
                    cp_comm_sub_groups.append(sub_group)
    if dtype == "fp8":
        if scaling_mode == "delayed":
            fp8_recipe = DelayedScaling(fp8_dpa=fp8_dpa, fp8_mha=fp8_mha)
        if scaling_mode == "current":
            fp8_recipe = Float8CurrentScaling(fp8_dpa=fp8_dpa, fp8_mha=fp8_mha)
        if scaling_mode == "mxfp8":
            fp8_recipe = MXFP8BlockScaling(fp8_format=Format.E4M3, fp8_dpa=fp8_dpa, fp8_mha=fp8_mha)

    # instantiate attention module
    core_attn = DotProductAttention(
        config.num_heads,
        (config.head_dim_qk, config.head_dim_v),
        num_gqa_groups=config.num_gqa_groups,
        attention_dropout=config.dropout_p,
        qkv_format=qkv_format,
        attn_mask_type=config.attn_mask_type,
        window_size=config.window_size,
        softcap=config.softcap,
        softmax_type=config.softmax_type,
        return_max_logit=config.return_max_logit,
    ).cuda()
    if not is_training:
        core_attn.eval()
    if is_training and config.softmax_type != "vanilla":
        core_attn.softmax_offset.requires_grad = True

    # generate attention inputs
    (
        q_input_shape,
        k_input_shape,
        v_input_shape,
        attn_output_shape,
        cu_seqlens_q,
        cu_seqlens_kv,
        cu_seqlens_q_padded,
        cu_seqlens_kv_padded,
    ) = generate_input_shapes(
        qkv_format,
        config,
        world_size,
        kernel_backend,
        fa_pad_between_seqs,
        load_balancing_strategy,
        thd_seqlen_pattern,
    )
    input_shapes = [q_input_shape, k_input_shape, v_input_shape, attn_output_shape]
    if qkv_format in ("bshd", "sbhd"):
        # Dense inputs and bias use the same two chunks in both execution modes.
        seq_idx = torch.tensor([rank, 2 * world_size - rank - 1], device="cuda")
    if cp_bench_only:
        if qkv_format in ("bshd", "sbhd"):
            seq_dim = qkv_format.index("s")
            input_shapes = [list(shape) for shape in input_shapes]
            for shape in input_shapes:
                shape[seq_dim] //= world_size
        elif qkv_format == "thd":
            seq_idx_q = get_thd_partitioned_indices(
                cu_seqlens_q_padded,
                int(q_input_shape[0]),
                world_size,
                rank,
                device="cuda",
                load_balancing_strategy=load_balancing_strategy,
            )
            seq_idx_kv = get_thd_partitioned_indices(
                cu_seqlens_kv_padded,
                int(k_input_shape[0]),
                world_size,
                rank,
                device="cuda",
                load_balancing_strategy=load_balancing_strategy,
            )
            input_shapes = [
                (seq_idx_q.numel(), *q_input_shape[1:]),
                (seq_idx_kv.numel(), *k_input_shape[1:]),
                (seq_idx_kv.numel(), *v_input_shape[1:]),
                (seq_idx_q.numel(), *attn_output_shape[1:]),
            ]
        q_, k_, v_, dout_ = [
            torch.clamp(torch.randn(shape, dtype=dtypes[dtype]), min=-1, max=1).cuda()
            for shape in input_shapes
        ]
    else:
        q_orig, k_orig, v_orig, dout_orig = [
            torch.clamp(torch.randn(shape, dtype=dtypes[dtype]), min=-1, max=1).cuda()
            for shape in input_shapes
        ]

    if scaling_mode == "delayed":
        qkv_quantizer = Float8Quantizer(
            fp8_dtype=DType.kFloat8E4M3,
            scale=torch.tensor([1], dtype=torch.float32).cuda(),
            amax=torch.tensor([0], dtype=torch.float32).cuda(),
        )
        dout_quantizer = Float8Quantizer(
            fp8_dtype=DType.kFloat8E5M2,
            scale=torch.tensor([1], dtype=torch.float32).cuda(),
            amax=torch.tensor([0], dtype=torch.float32).cuda(),
        )
    if scaling_mode == "current":
        qkv_quantizer = Float8CurrentScalingQuantizer(
            fp8_dtype=DType.kFloat8E4M3,
            device="cuda",
        )
        dout_quantizer = Float8CurrentScalingQuantizer(
            fp8_dtype=DType.kFloat8E5M2,
            device="cuda",
        )
    if scaling_mode == "mxfp8":
        qkv_quantizer = MXFP8Quantizer(
            fp8_dtype=DType.kFloat8E4M3,
            rowwise=True,
            columnwise=True,
        )
        qkv_quantizer.optimize_for_gemm = True
        qkv_quantizer.internal = False
        dout_quantizer = MXFP8Quantizer(
            fp8_dtype=DType.kFloat8E5M2,
            rowwise=True,
            columnwise=True,
        )
        dout_quantizer.optimize_for_gemm = True
        dout_quantizer.internal = False
    qkv_layout = "_".join([qkv_format] * 3)
    if not cp_bench_only:
        q, k, v, dout = [x.clone().detach() for x in [q_orig, k_orig, v_orig, dout_orig]]
        if fp8_mha:
            q, k, v, qkv_layout, _ = combine_and_quantize(qkv_layout, q, k, v, qkv_quantizer)
        for x in [q, k, v]:
            x.requires_grad = True

    if config.attn_bias_type not in ["no_bias", "alibi"]:
        bias_shape_map = {
            "1hss": (1, config.num_heads, config.max_seqlen_q, config.max_seqlen_kv),
            "11ss": (1, 1, config.max_seqlen_q, config.max_seqlen_kv),
            "b1ss": (config.batch_size, 1, config.max_seqlen_q, config.max_seqlen_kv),
            "bhss": (
                config.batch_size,
                config.num_heads,
                config.max_seqlen_q,
                config.max_seqlen_kv,
            ),
            "111s": (1, 1, 1, config.max_seqlen_kv),
        }
        attn_bias_shape = bias_shape_map.get(config.bias_shape)
        if attn_bias_shape is None:
            assert False, f"cuDNN does not support {config.bias_shape=}"
        bias = torch.randn(*attn_bias_shape, dtype=dtypes[dtype]).cuda()
        # cuDNN does not support dbias calculation for 111s as of cuDNN 9.18
        # TODO(KshitijLakhani): Set requires_grad to True for all shapes once 111s is supported
        bias.requires_grad = True if config.bias_shape != "111s" else False
    else:
        bias = None

    if dtype == "fp8":
        fp8_context = autocast(enabled=True, recipe=fp8_recipe, amax_reduction_group=cp_comm_group)
    else:
        fp8_context = nullcontext()
    if not cp_bench_only:
        ############ run without CP ############
        logging.info(f"[Rank {rank}] Run without context parallelism")
        check_dkv_l2 = (
            is_training
            and fp8_bwd
            and cp_comm_type == "p2p"
            and qkv_format == "sbhd"
            and model == "cp_2_0"
            and world_size == 2
        )
        if check_dkv_l2 and scaling_mode in ("current", "delayed"):
            # Both recipes use delayed scaling for softmax probabilities.
            with autocast(enabled=True, recipe=fp8_recipe, amax_reduction_group=cp_comm_group):
                warmup_out = core_attn(q, k, v, fp8_output=fp8_mha)
                warmup_out.backward(dout_quantizer(dout) if fp8_mha else dout)
            del warmup_out
            q.grad = k.grad = v.grad = None

        max_logit = None
        with fp8_context:
            # q, k, v, out in FP8; dout in F16
            out = core_attn(
                q,
                k,
                v,
                core_attention_bias_type=config.attn_bias_type,
                core_attention_bias=bias,
                cu_seqlens_q=cu_seqlens_q,
                cu_seqlens_kv=cu_seqlens_kv,
                cu_seqlens_q_padded=cu_seqlens_q_padded,
                cu_seqlens_kv_padded=cu_seqlens_kv_padded,
                pad_between_seqs=pad_between_seqs,
                fp8_output=fp8_mha,
            )
            if config.return_max_logit:
                out, max_logit = out
            # Preserve the independent reference for correctness runs, while benchmark-only
            # execution continues to skip the full non-CP reference path.
            assert_matches_independent_reference(
                out, q, k, v, config, qkv_format, dtype, core_attn.softmax_scale
            )
            if is_training:
                if fp8_bwd and fp8_mha:
                    dout_fp8 = dout_quantizer(dout)
                    out.backward(dout_fp8)
                else:
                    out.backward(dout)
        if is_training:
            dq, dk, dv, dbias = q.grad, k.grad, v.grad, bias.grad if bias is not None else None
            d_softmax_offset = (
                core_attn.softmax_offset.grad if config.softmax_type != "vanilla" else None
            )
        else:
            dq, dk, dv, dbias = None, None, None, None
            d_softmax_offset = None

    ############ run with CP ############
    logging.info(f"[Rank {rank}] Run with context parallelism")

    # set up inputs
    bias_ = bias.clone().detach() if bias is not None else None
    if not cp_bench_only:
        q_, k_, v_, dout_ = [x.clone().detach() for x in [q_orig, k_orig, v_orig, dout_orig]]
        if qkv_format in ("bshd", "sbhd"):
            seq_dim = qkv_format.index("s")
            q_, k_, v_, dout_ = [
                x.view(
                    *x.shape[:seq_dim],
                    2 * world_size,
                    x.shape[seq_dim] // (2 * world_size),
                    *x.shape[(seq_dim + 1) :],
                )
                for x in [q_, k_, v_, dout_]
            ]
            q_, k_, v_, dout_ = [x.index_select(seq_dim, seq_idx) for x in [q_, k_, v_, dout_]]
            q_, k_, v_, dout_ = [
                x.view(*x.shape[:seq_dim], -1, *x.shape[(seq_dim + 2) :])
                for x in [q_, k_, v_, dout_]
            ]
        elif qkv_format == "thd":
            seq_idx_q = get_thd_partitioned_indices(
                cu_seqlens_q_padded,
                q_.shape[0],
                world_size,
                rank,
                device=q_.device,
                load_balancing_strategy=load_balancing_strategy,
            )
            seq_idx_kv = get_thd_partitioned_indices(
                cu_seqlens_kv_padded,
                k_.shape[0],
                world_size,
                rank,
                device=k_.device,
                load_balancing_strategy=load_balancing_strategy,
            )
            q_, dout_ = [x.index_select(0, seq_idx_q) for x in [q_, dout_]]
            k_, v_ = [x.index_select(0, seq_idx_kv) for x in [k_, v_]]
        else:
            assert False, f"{qkv_format} is an unsupported qkv_format!"
    q_, k_, v_, dout_ = [x.contiguous() for x in [q_, k_, v_, dout_]]
    if not cp_bench_only:
        out = out.detach()
        if max_logit is not None:
            max_logit = max_logit.detach()
        del q, k, v, dout, q_orig, k_orig, v_orig, dout_orig
    if scaling_mode == "delayed":
        qkv_quantizer.scale.fill_(1.0)
        qkv_quantizer.amax.fill_(0.0)
        dout_quantizer.scale.fill_(1.0)
        dout_quantizer.amax.fill_(0.0)
    if fp8_mha:
        q_, k_, v_, qkv_layout, _ = combine_and_quantize(qkv_layout, q_, k_, v_, qkv_quantizer)
    if is_training:
        q_, k_, v_ = [x.requires_grad_() for x in [q_, k_, v_]]
    if bias_ is not None:
        ndim = bias_.ndim
        seq_q_dim = ndim - 2
        shape_before_seq = bias_.shape[:seq_q_dim]
        seq_q_size = bias_.shape[seq_q_dim]
        seq_kv_size = bias_.shape[-1]
        if seq_q_size == 1:
            # TODO(KshitijLakhani): Set to True always once cuDNN supports dbias for 111s
            bias_.requires_grad = False
            # Bias is broadcast, no need to partition along sequence dimension
            pass
        else:
            bias_seq_idx = seq_idx_q if qkv_format == "thd" else seq_idx
            bias_ = bias_.view(
                *shape_before_seq, 2 * world_size, seq_q_size // (2 * world_size), seq_kv_size
            )
            bias_ = bias_.index_select(seq_q_dim, bias_seq_idx)
            bias_ = bias_.view(*shape_before_seq, -1, seq_kv_size)
            bias_.requires_grad = True
    # set up environment
    core_attn.set_context_parallel_group(
        cp_comm_sub_groups if cp_comm_type == "a2a+p2p" else cp_comm_group,
        cp_comm_ranks,
        torch.cuda.Stream(),
        cp_comm_type,
        load_balancing_strategy,
    )
    if (
        is_training
        and config.softmax_type != "vanilla"
        and core_attn.softmax_offset.grad is not None
    ):
        core_attn.softmax_offset.grad.zero_()
    if dtype == "fp8":
        core_attn.fp8_initialized = False
        core_attn.fp8_meta_tensors_initialized = False
        fp8_context = autocast(enabled=True, recipe=fp8_recipe, amax_reduction_group=cp_comm_group)
    else:
        fp8_context = nullcontext()

    if not cp_bench_only:
        # This pass is for correctness; benchmark-only mode enters warmup directly.
        max_logit_ = None
        with fp8_context:
            # q, k, v, out in FP8; dout in F16
            out_ = core_attn(
                q_,
                k_,
                v_,
                core_attention_bias_type=config.attn_bias_type,
                core_attention_bias=bias_,
                cu_seqlens_q=cu_seqlens_q,
                cu_seqlens_kv=cu_seqlens_kv,
                cu_seqlens_q_padded=cu_seqlens_q_padded,
                cu_seqlens_kv_padded=cu_seqlens_kv_padded,
                pad_between_seqs=pad_between_seqs,
                fp8_output=fp8_mha,
            )
            if config.return_max_logit:
                out_, max_logit_ = out_
            if is_training:
                if fp8_bwd and fp8_mha:
                    dout_fp8_ = dout_quantizer(dout_)
                    out_.backward(dout_fp8_)
                else:
                    out_.backward(dout_)
        if is_training:
            dq_, dk_, dv_, dbias_ = (
                q_.grad,
                k_.grad,
                v_.grad,
                bias_.grad if bias_ is not None else None,
            )
            d_softmax_offset_ = (
                core_attn.softmax_offset.grad.clone() if config.softmax_type != "vanilla" else None
            )
        else:
            dq_, dk_, dv_, dbias_ = None, None, None, None
            d_softmax_offset_ = None

    # Input leaves are recreated outside the timed window. Rank-local durations
    # are reduced after profiling so the endpoint metric is the mean of the
    # per-iteration rank maxima, which represents distributed completion time.
    if benchmark_iters > 0:
        warmup = 10
        local_latencies_ms = []
        for iteration in range(warmup + benchmark_iters):
            q_b, k_b, v_b = [x.clone().detach().requires_grad_(is_training) for x in (q_, k_, v_)]
            if bias_ is not None:
                bias_.grad = None
            if config.softmax_type != "vanilla":
                core_attn.softmax_offset.grad = None
            dist.barrier(group=cp_comm_group)
            torch.cuda.synchronize()
            if iteration == warmup:
                torch.cuda.cudart().cudaProfilerStart()
            start = time.perf_counter()
            with fp8_context:
                out_b = core_attn(
                    q_b,
                    k_b,
                    v_b,
                    core_attention_bias_type=config.attn_bias_type,
                    core_attention_bias=bias_,
                    cu_seqlens_q=cu_seqlens_q,
                    cu_seqlens_kv=cu_seqlens_kv,
                    cu_seqlens_q_padded=cu_seqlens_q_padded,
                    cu_seqlens_kv_padded=cu_seqlens_kv_padded,
                    pad_between_seqs=pad_between_seqs,
                    fp8_output=fp8_mha,
                )
                if isinstance(out_b, tuple):
                    out_b = out_b[0]
                if is_training:
                    out_b.backward(dout_)
            torch.cuda.synchronize()
            if iteration >= warmup:
                local_latencies_ms.append((time.perf_counter() - start) * 1000)
            del out_b, q_b, k_b, v_b
        torch.cuda.cudart().cudaProfilerStop()
        local_samples = torch.tensor(local_latencies_ms, dtype=torch.float64, device="cuda")
        gathered_samples = [torch.empty_like(local_samples) for _ in range(world_size)]
        dist.all_gather(gathered_samples, local_samples, group=cp_comm_group)
        if rank == 0:
            iteration_rank_max_ms = torch.stack(gathered_samples).max(dim=0).values.cpu().tolist()
            result = {
                "model": model,
                "backend": kernel_backend,
                "communication_type": cp_comm_type,
                "qkv_format": qkv_format,
                "dtype": dtype,
                "cp_size": world_size,
                "is_training": is_training,
                "thd_seqlen_pattern": thd_seqlen_pattern,
                "warmup_iterations": warmup,
                "timed_iterations": benchmark_iters,
                "statistic": "mean_of_iteration_rank_max_ms",
                "latency_ms": sum(iteration_rank_max_ms) / benchmark_iters,
                "iteration_rank_max_ms": iteration_rank_max_ms,
            }
            print(f"CP_BENCH_RESULT {json.dumps(result, sort_keys=True)}", flush=True)

    if cp_bench_only:
        if not _reusing_pool_groups:
            if cp_comm_group is not None:
                dist.destroy_process_group(cp_comm_group)
            for group in cp_comm_sub_groups:
                dist.destroy_process_group(group)
        if not _pool_managed_pg:
            dist.destroy_process_group()
        return

    # get outputs
    tensors = [out, dq, dk, dv, dbias, out_, dq_, dk_, dv_, dbias_]
    names = ["out", "dq", "dk", "dv", "dbias", "out_cp", "dq_cp", "dk_cp", "dv_cp", "dbias_cp"]
    if fp8_mha:
        tensors_to_deq = [out, out_] if not fp8_bwd else tensors
        for i, tensor in enumerate(tensors_to_deq):
            # dbias/dbias_ could be None, so skip check for it
            if tensor is not None:
                tensors_to_deq[i] = tensor.dequantize()
        if not fp8_bwd:
            tensors[0], tensors[5] = tensors_to_deq
    for tensor, name in zip(tensors, names):
        # dbias/dbias_ could be None, so skip check for it
        if tensor is not None:
            assert torch.all(~torch.isnan(tensor)), f"{name} has nan values"
            assert torch.all(~torch.isinf(tensor)), f"{name} has inf values"
    out, dq, dk, dv, dbias, out_, dq_, dk_, dv_, dbias_ = tensors

    ############  compare results between CP and no-CP ############
    if qkv_format in ("bshd", "sbhd"):
        if is_training:
            dq, dk, dv, out = [
                x.view(
                    *x.shape[:seq_dim],
                    2 * world_size,
                    x.shape[seq_dim] // (2 * world_size),
                    *x.shape[(seq_dim + 1) :],
                )
                for x in [dq, dk, dv, out]
            ]
            dq, dk, dv, out = [x.index_select(seq_dim, seq_idx) for x in [dq, dk, dv, out]]
            dq_, dk_, dv_, out_ = [
                x.view(*x.shape[:seq_dim], 2, x.shape[seq_dim] // 2, *x.shape[(seq_dim + 1) :])
                for x in [dq_, dk_, dv_, out_]
            ]
            if dbias is not None and dbias_ is not None:
                ndim = dbias.ndim
                # Query seq is at dim -2
                seq_q_dim = ndim - 2
                shape_before_seq = dbias.shape[:seq_q_dim]
                seq_q_size = dbias.shape[seq_q_dim]
                seq_kv_size = dbias.shape[-1]
                # Reshape to split seq_q dimension
                dbias = dbias.view(
                    *shape_before_seq,
                    2 * world_size,
                    seq_q_size // (2 * world_size),
                    seq_kv_size,
                )
                # Index select on the newly created dimension (now at position seq_q_dim)
                dbias = dbias.index_select(seq_q_dim, seq_idx)
                dbias_ = dbias_.view(
                    *shape_before_seq, 2, dbias_.shape[seq_q_dim] // 2, seq_kv_size
                )
        else:
            # Forward-only: reshape only out/out_ for comparison
            out = out.view(
                *out.shape[:seq_dim],
                2 * world_size,
                out.shape[seq_dim] // (2 * world_size),
                *out.shape[(seq_dim + 1) :],
            )
            out = out.index_select(seq_dim, seq_idx)
            out_ = out_.view(
                *out_.shape[:seq_dim], 2, out_.shape[seq_dim] // 2, *out_.shape[(seq_dim + 1) :]
            )

    elif qkv_format == "thd":
        if is_training:
            dq, out = [x.index_select(0, seq_idx_q).contiguous() for x in [dq, out]]
            dk, dv = [x.index_select(0, seq_idx_kv).contiguous() for x in [dk, dv]]
            cu_seqlens_q_padded = cu_seqlens_q_padded // world_size
            cu_seqlens_q = get_cu_seqlens_on_cp_rank(
                cu_seqlens_q, cu_seqlens_q_padded, world_size, rank, True, True
            )
            cu_pads_q = cu_seqlens_q_padded - cu_seqlens_q
            num_pads_q = cu_pads_q[1:] - cu_pads_q[:-1]
            cu_seqlens_kv_padded = cu_seqlens_kv_padded // world_size
            cu_seqlens_kv = get_cu_seqlens_on_cp_rank(
                cu_seqlens_kv, cu_seqlens_kv_padded, world_size, rank, True, True
            )
            num_pads_kv = (cu_seqlens_kv_padded - cu_seqlens_kv)[1:] - (
                cu_seqlens_kv_padded - cu_seqlens_kv
            )[:-1]
            # FA3/FA4 kernels may leave physically padded rows unwritten. The CP
            # implementation must clean them after partial-output/gradient merges.
            if fa_pad_between_seqs == "True":
                out_padding_mask = get_thd_padding_mask(
                    out_.shape[0], cu_seqlens_q, cu_seqlens_q_padded
                )
                nnz = torch.count_nonzero(out_[out_padding_mask]).item()
                assert nnz == 0, (
                    f"out_ has {nnz} nonzero values in THD padding — "
                    "context_parallel.py should zero padding positions"
                )

                # out_ is a view inside the CP custom autograd Function, so in-place
                # zeroing is blocked by PyTorch. Clone to break the view relationship.
                out_ = out_.clone()
                for x in [out, out_, dq]:
                    for b in range(config.batch_size):
                        x[
                            cu_seqlens_q_padded[b + 1] - num_pads_q[b] : cu_seqlens_q_padded[b + 1]
                        ] = 0.0
                    x[cu_seqlens_q_padded[-1] :] = 0.0
                for x in [dk, dv]:
                    for b in range(config.batch_size):
                        x[
                            cu_seqlens_kv_padded[b + 1]
                            - num_pads_kv[b] : cu_seqlens_kv_padded[b + 1]
                        ] = 0.0
                    x[cu_seqlens_kv_padded[-1] :] = 0.0
                # Verify CP backward tensors have clean padding (pre-zeroed in context_parallel.py).
                for xname, x, cu, np_ in [
                    ("dq_", dq_, cu_seqlens_q_padded, num_pads_q),
                    ("dk_", dk_, cu_seqlens_kv_padded, num_pads_kv),
                    ("dv_", dv_, cu_seqlens_kv_padded, num_pads_kv),
                ]:
                    nnz = torch.count_nonzero(x[cu[-1] :]).item()
                    assert nnz == 0, (
                        f"{xname} has {nnz} nonzero values in tail padding — "
                        "context_parallel.py should zero padding positions"
                    )
                    for b in range(config.batch_size):
                        if np_[b] > 0:
                            nnz = torch.count_nonzero(x[cu[b + 1] - np_[b] : cu[b + 1]]).item()
                            assert nnz == 0, (
                                f"{xname} has {nnz} nonzero values in batch {b} padding — "
                                "context_parallel.py should zero padding positions"
                            )
        else:
            out = out.index_select(0, seq_idx_q).contiguous()
            out_ = out_

    if check_dkv_l2:
        # Keep a separate error for each sequence chunk and batch element.
        dims = (1, 3, 4)
        for name, ref, actual in (("dk", dk, dk_), ("dv", dv, dv_)):
            ref = ref.float()
            error = torch.linalg.vector_norm(actual.float() - ref, dim=dims)
            relative_error = error / torch.linalg.vector_norm(ref, dim=dims)
            assert (
                relative_error < 0.15
            ).all(), f"Rank {rank} {name} relative L2 error by chunk and batch: {relative_error}"

    atol, rtol, rmse_tol = get_tols(config, dtype)
    tensors_cp = [out_, dq_, dk_, dv_, dbias_, d_softmax_offset_, max_logit_]
    tensors_no_cp = [out, dq, dk, dv, dbias, d_softmax_offset, max_logit]
    names = ["out", "dq", "dk", "dv", "dbias", "d_softmax_offset", "max_logit"]
    names_cp = [x + "_cp" for x in names]
    names_no_cp = [x + "_no_cp" for x in names]
    is_fp8 = dtype == "fp8"
    for i, t in enumerate(tensors_no_cp):
        if t is not None:
            if "softmax_offset" not in names[i] and "max_logit" not in names[i]:
                if qkv_format == "bshd":
                    # Compare the two sequence chunks separately
                    # Compare dbias
                    if names[i] == "dbias":
                        # Compare the two chunks along dimension 2 (the split sequence dimension)
                        seq_q_dim_bias = 2
                        ndim_bias = t.ndim
                        slice_0 = [slice(None)] * ndim_bias
                        slice_0[seq_q_dim_bias] = 0
                        slice_1 = [slice(None)] * ndim_bias
                        slice_1[seq_q_dim_bias] = 1
                        compare_and_assert(
                            t[tuple(slice_0)],
                            tensors_cp[i][tuple(slice_0)],
                            names_no_cp[i],
                            names_cp[i],
                            atol,
                            rtol,
                            rmse_tol,
                            is_fp8,
                        )
                        compare_and_assert(
                            t[tuple(slice_1)],
                            tensors_cp[i][tuple(slice_1)],
                            names_no_cp[i],
                            names_cp[i],
                            atol,
                            rtol,
                            rmse_tol,
                            is_fp8,
                        )
                    # Compare Q/K/V/out
                    else:
                        #  Compare the two chunks along dimension 1 (the split sequence dimension)
                        compare_and_assert(
                            t[:, 0],
                            tensors_cp[i][:, 0],
                            names_no_cp[i],
                            names_cp[i],
                            atol,
                            rtol,
                            rmse_tol,
                            is_fp8,
                        )
                        compare_and_assert(
                            t[:, 1],
                            tensors_cp[i][:, 1],
                            names_no_cp[i],
                            names_cp[i],
                            atol,
                            rtol,
                            rmse_tol,
                            is_fp8,
                        )
                elif qkv_format == "sbhd":
                    # Compare the two sequence chunks separately
                    # Compare dbias (same as BSHD)
                    if names[i] == "dbias":
                        # Same as bshd: Compare the two chunks along dimension 2 (the split sequence dimension)
                        seq_q_dim_bias = 2
                        ndim_bias = t.ndim
                        slice_0 = [slice(None)] * ndim_bias
                        slice_0[seq_q_dim_bias] = 0
                        slice_1 = [slice(None)] * ndim_bias
                        slice_1[seq_q_dim_bias] = 1
                        compare_and_assert(
                            t[tuple(slice_0)],
                            tensors_cp[i][tuple(slice_0)],
                            names_no_cp[i],
                            names_cp[i],
                            atol,
                            rtol,
                            rmse_tol,
                            is_fp8,
                        )
                        compare_and_assert(
                            t[tuple(slice_1)],
                            tensors_cp[i][tuple(slice_1)],
                            names_no_cp[i],
                            names_cp[i],
                            atol,
                            rtol,
                            rmse_tol,
                            is_fp8,
                        )
                    # Compare Q/K/V/out
                    else:
                        #  Compare the two chunks along dimension 0 (the split sequence dimension)
                        compare_and_assert(
                            t[0],
                            tensors_cp[i][0],
                            names_no_cp[i],
                            names_cp[i],
                            atol,
                            rtol,
                            rmse_tol,
                            is_fp8,
                        )
                        compare_and_assert(
                            t[1],
                            tensors_cp[i][1],
                            names_no_cp[i],
                            names_cp[i],
                            atol,
                            rtol,
                            rmse_tol,
                            is_fp8,
                        )
                elif qkv_format == "thd":
                    compare_and_assert(
                        t,
                        tensors_cp[i],
                        names_no_cp[i],
                        names_cp[i],
                        atol,
                        rtol,
                        rmse_tol,
                        is_fp8,
                    )
            else:
                compare_and_assert(
                    t, tensors_cp[i], names_no_cp[i], names_cp[i], atol, rtol, rmse_tol, is_fp8
                )
            logging.info(f"[Rank {rank}] CP vs no-CP: {names[i]} matches")

    # Teardown on the success path. Pool mode: cp_comm_group / cp_comm_sub_groups
    # point at pool-shared groups owned by the pool runner (which destroys them
    # at pool shutdown), and the main PG is also pool-owned — both branches
    # below are no-ops. Single-shot mode: destroy what we created here. If the
    # body above raises, we skip this — the subprocess dies at function return
    # and NCCL releases the communicators with the process.
    if not _reusing_pool_groups:
        if cp_comm_group is not None:
            try:
                dist.destroy_process_group(cp_comm_group)
            except Exception:
                pass
        for g in cp_comm_sub_groups:
            try:
                dist.destroy_process_group(g)
            except Exception:
                pass
    if not _pool_managed_pg:
        try:
            dist.destroy_process_group()
        except Exception:
            pass


def _set_projection_fusion(mha, **choices):
    core = mha.core_attention
    mha.set_context_parallel_group(
        core.cp_group, core.cp_global_ranks, core.cp_stream, "a2a", **choices
    )


def _check_projection_cp_fusion_reuse(candidate, reference, x, dy, rope, metadata, compare, group):
    """Compatible input changes refresh backend validation and preserve older graphs."""
    from unittest.mock import patch
    import mega_up.ops as ops
    from transformer_engine.pytorch.attention import fused_projection_cp as implementation

    cp = dist.get_world_size(group)
    rank = dist.get_rank(group)
    cu = metadata["cu_seqlens_q"].clone()
    maximum = metadata["max_seqlen_q"]
    object.__setattr__(candidate, "_megaup_validated_contract", None)

    def arguments(bounds, max_length=maximum):
        return dict(
            cu_seqlens_q=bounds,
            cu_seqlens_kv=bounds,
            cu_seqlens_q_padded=bounds,
            cu_seqlens_kv_padded=bounds,
            max_seqlen_q=max_length,
            max_seqlen_kv=max_length,
        )

    def step(bounds, expected, max_length=maximum, rows=None):
        source = x if rows is None else x[:rows]
        gradient = dy if rows is None else dy[:rows]
        xr, xc = (source.detach().clone().requires_grad_() for _ in range(2))
        reference.zero_grad(set_to_none=True)
        candidate.zero_grad(set_to_none=True)
        kwargs = arguments(bounds, max_length)
        yr = reference(xr, rotary_pos_emb=rope, **kwargs)
        yr.backward(gradient)
        with patch.object(
            dist, "all_gather_object", wraps=dist.all_gather_object
        ) as gathers, patch.object(
            ops, "_collective_validate", wraps=ops._collective_validate
        ) as validates, patch.object(
            implementation, "_thd_values", wraps=implementation._thd_values
        ) as reads:
            yc = candidate(xc, rotary_pos_emb=rope, **kwargs)
            yc.backward(gradient)
            counts = (gathers.call_count, validates.call_count, reads.call_count)
        assert counts == expected, (rank, counts, expected)
        compare(yc, yr, "dynamic output")
        compare(xc.grad, xr.grad, "dynamic dInput")
        for (name, actual), (_, wanted) in zip(
            candidate.named_parameters(), reference.named_parameters()
        ):
            compare(actual.grad, wanted.grad, f"dynamic gradient {name}")
        assert candidate._megaup_validated_contract["ready"]

    step(cu, (14, 14, 1))
    # A second layer can reuse the same pack before validating its own projection kernels.
    with patch.object(reference.core_attention, "cp_group", group), patch.object(
        implementation, "_thd_values", side_effect=AssertionError("reread shared THD pack")
    ):
        plan = implementation.prepare_projection_cp_fusion(
            reference,
            x,
            eligible_call=True,
            rotary_pos_emb=rope,
            attn_mask_type="padding_causal",
            **arguments(cu),
        )
        assert plan.qkv_proj.validate_group
    step(cu, (0, 0, 0))
    _set_projection_fusion(candidate, fuse_qkv_proj_cp=False, fuse_out_proj_cp=False)
    _set_projection_fusion(candidate, fuse_qkv_proj_cp=True, fuse_out_proj_cp=True)
    step(cu, (14, 14, 0))  # No forward observed the all-off configuration.
    _set_projection_fusion(candidate, fuse_out_proj_cp=False)
    step(cu, (0, 0, 0))
    _set_projection_fusion(candidate, fuse_out_proj_cp=True)
    step(cu, (14, 14, 0))  # Re-enable backend preflight without repeating the TE agreement.
    cu = cu.clone()
    step(cu, (0, 0, 1))  # Equivalent new identity rereads without changing the contract.
    cu.add_(0)
    step(cu, (0, 0, 1))  # Version-tracked edit with identical values also stays valid.
    cu[1] += 2 * cp
    step(cu, (14, 14, 1))  # New sample lengths, same number of local tokens.
    step(cu, (0, 0, 0))
    one_rank_copy = cu.clone() if rank == 0 else cu
    step(one_rank_copy, (0, 0, int(rank == 0)))
    step(one_rank_copy, (14, 14, 1), max_length=maximum + 2 * cp)

    # Invalid maxima cannot compare equal to an int inside a warmed cache key.
    with patch.object(implementation, "_thd_values", wraps=implementation._thd_values) as reads:
        try:
            implementation._cached_thd_metadata(
                group,
                x,
                cp,
                (one_rank_copy,) * 4,
                (torch.tensor(maximum + 2 * cp, device="cuda"), maximum + 2 * cp),
            )
        except ValueError:
            pass
        else:
            raise AssertionError("Tensor maximum bypassed validation via a cache hit")
        assert reads.call_count == 1
    with torch.inference_mode():
        inference_cu = cu.clone()
    with patch.object(implementation, "_thd_values", wraps=implementation._thd_values) as reads:
        for _ in range(2):
            implementation._cached_thd_metadata(
                group, x, cp, (inference_cu,) * 4, (maximum, maximum)
            )
        assert reads.call_count == 2
    short = torch.tensor([0, 32 * cp, 64 * cp], device="cuda", dtype=torch.int32)
    step(short, (14, 14, 1), rows=64)
    rows = x.shape[0] + 2
    oversized = cu.new_tensor([0, rows * cp])
    with patch.object(dist, "all_gather_object", wraps=dist.all_gather_object) as gathers:
        assert (
            implementation.prepare_projection_cp_fusion(
                candidate,
                x[:1].expand(rows, -1),
                eligible_call=True,
                rotary_pos_emb=rope,
                attn_mask_type="padding_causal",
                **arguments(oversized, rows * cp),
            )
            is None
        )
        assert gathers.call_count == 0

    # A backward from an older mask must not certify a newly enabled kernel.
    a = torch.tensor([0, 32 * cp, 80 * cp], device="cuda", dtype=torch.int32)
    candidate.zero_grad(set_to_none=True)
    _set_projection_fusion(candidate, fuse_out_proj_cp=False)
    ya = candidate(x.clone().requires_grad_(), rotary_pos_emb=rope, **arguments(a))
    state_a = candidate._megaup_validated_contract
    with patch.object(dist, "all_gather_object", wraps=dist.all_gather_object) as gathers:
        yb = candidate(x.clone().requires_grad_(), rotary_pos_emb=rope, **arguments(a))
        assert gathers.call_count == 4  # Only the QKV forward uses a fused kernel.
    assert candidate._megaup_validated_contract is state_a and not state_a["ready"]
    _set_projection_fusion(candidate, fuse_out_proj_cp=True)
    yc = candidate(
        x.clone().requires_grad_(), rotary_pos_emb=rope, **arguments(a, maximum + 2 * cp)
    )
    state_c = candidate._megaup_validated_contract
    yb.backward(dy)
    assert state_a["ready"] and not state_c["ready"]
    ya.backward(dy)
    assert not state_c["ready"]
    yc.backward(dy)
    assert state_c["ready"]
    print(
        f"Projection validation reuse passed: rank={rank}, CP={cp}; renewed14/14, warm0/0/0,"
        " fresh0/0/1 (gathers/library/metadata reads)",
        flush=True,
    )


def _check_projection_cp_fusion_planning(mha, other_mha, arguments, x, ranks, group):
    from unittest.mock import patch

    import mega_up
    import pytest

    from transformer_engine.pytorch import Linear, MultiheadAttention
    from transformer_engine.pytorch.attention import fused_projection_cp as implementation
    from transformer_engine.pytorch.attention.fused_projection_cp import (
        prepare_projection_cp_fusion,
    )

    plan_args = dict(eligible_call=True, rotary_pos_emb=None, attn_mask_type="causal")
    # The GEMM tile widths fit CP2, but the model width cannot be viewed as D96 heads.
    rectangular = MultiheadAttention(
        **{
            **arguments,
            "num_attention_heads": 16,
            "num_gqa_groups": 16,
            "kv_channels": 96,
            "input_layernorm": False,
            "return_layernorm_output": False,
        }
    ).cuda()
    rectangular.set_context_parallel_group(
        group, ranks, mha.core_attention.cp_stream, "a2a", fuse_qkv_proj_cp=True
    )
    assert prepare_projection_cp_fusion(rectangular, x, **plan_args) is None

    # A custom projection on one rank must preserve native forward on every rank.
    class CustomLinear(Linear):
        pass

    proj = mha.proj
    if dist.get_rank(group) == 0:
        proj = CustomLinear(
            proj.in_features,
            proj.out_features,
            bias=False,
            return_bias=proj.return_bias,
            params_dtype=x.dtype,
        ).cuda()
    calls = []
    with proj.register_forward_hook(lambda *_: calls.append(True)), patch.object(
        mha, "proj", proj
    ), torch.no_grad():
        _set_projection_fusion(mha, fuse_qkv_proj_cp=False, fuse_out_proj_cp=False)
        expected = mha(x)
        _set_projection_fusion(mha, fuse_qkv_proj_cp=True, fuse_out_proj_cp=True)
        torch.testing.assert_close(mha(x), expected, atol=0, rtol=0)
        assert len(calls) == 2

    class TensorSubclass(torch.Tensor):
        pass

    with pytest.raises(ValueError, match="all CP ranks"):
        _set_projection_fusion(
            mha, fuse_qkv_proj_cp=dist.get_rank(group) == 0, fuse_out_proj_cp=False
        )
    _set_projection_fusion(mha, fuse_qkv_proj_cp=False)
    rank_input = x.as_subclass(TensorSubclass) if dist.get_rank(group) == 0 else x
    assert prepare_projection_cp_fusion(mha, rank_input, **plan_args) is None
    _set_projection_fusion(mha, fuse_qkv_proj_cp=False, fuse_out_proj_cp=False)
    with patch.object(implementation, "prepare_projection_cp_fusion", side_effect=AssertionError):
        torch.testing.assert_close(mha(x), other_mha(x))
    assert group not in implementation._RUNTIMES

    capacity = x.numel() // x.shape[-1] + 2
    with pytest.raises(ValueError, match="positive integer"):
        _set_projection_fusion(mha, max_local_tokens=True)
    _set_projection_fusion(mha, fuse_out_proj_cp=True)
    assert prepare_projection_cp_fusion(mha, torch.cat((x, x)), **plan_args) is None
    assert group not in implementation._RUNTIMES
    # An incompatible installation on one rank must fail before either rank allocates.
    with patch.object(
        mega_up, "__version__", "0" if dist.get_rank(group) == 0 else mega_up.__version__
    ), pytest.raises(ImportError, match="Found mega_up 0"):
        prepare_projection_cp_fusion(mha, x, **plan_args)
    assert implementation._RUNTIMES[group] == [None, None]
    first = prepare_projection_cp_fusion(mha, x, **plan_args)
    del mha._megaup_batched_token_indices
    with torch.inference_mode():
        inference = prepare_projection_cp_fusion(mha, x, **plan_args)
    assert all(
        not indices.is_inference() for indices in (inference.to_sequence, *inference.to_rank)
    )
    assert first.qkv_proj is None and first.out_proj.runtime.max_rows == capacity
    assert implementation._RUNTIMES[group] == [None, first.out_proj.runtime]
    # Enabling QKV later must use the group's established row capacity.
    with pytest.raises(ValueError, match="configured capacity"):
        _set_projection_fusion(mha, max_local_tokens=capacity + 2)
    _set_projection_fusion(mha, fuse_qkv_proj_cp=True)
    both = prepare_projection_cp_fusion(mha, x, **plan_args)
    assert (
        both.qkv_proj.runtime.max_rows == capacity
        and both.out_proj.runtime is first.out_proj.runtime
    )
    _set_projection_fusion(other_mha, fuse_qkv_proj_cp=False, fuse_out_proj_cp=True)
    # A layer can use the output arena even if its QKV width differs.
    alternate = MultiheadAttention(
        **{**arguments, "num_gqa_groups": arguments["num_attention_heads"]}
    ).cuda()
    alternate.set_context_parallel_group(group, ranks, mha.core_attention.cp_stream, "a2a")
    assert (
        prepare_projection_cp_fusion(alternate, x, **plan_args).out_proj.runtime
        is first.out_proj.runtime
    )
    with patch.object(dist, "all_gather_object", wraps=dist.all_gather_object) as gathers:
        other = prepare_projection_cp_fusion(other_mha, x, **plan_args)
        assert other.out_proj.validate_group and other.qkv_proj is None
        assert both.qkv_proj.runtime is not None and gathers.call_count == 0

    _set_projection_fusion(mha, fuse_qkv_proj_cp=True, fuse_out_proj_cp=True)


def run_mha_with_projection_cp_fusion(gqa_only=False, norm_only=False, test_sites=False):
    """Check packed rectangular MHA against native CP, including outstanding forward graphs."""
    from datetime import timedelta
    from inspect import signature
    from itertools import accumulate
    from unittest.mock import patch

    from mega_up.ops import PreparedHeadShardPullGemmTHD, PreparedPeerWriteGemmTHD

    from transformer_engine.pytorch.constants import _FusedProjectionsWithCP
    from transformer_engine.pytorch.attention.fused_projection_cp import linear_with_cp_a2a
    from transformer_engine.pytorch import MultiheadAttention, TransformerLayer
    from transformer_engine.pytorch.attention import RotaryPositionEmbedding
    from transformer_engine.pytorch.attention.dot_product_attention import (
        context_parallel as cp_ops,
    )
    from transformer_engine.pytorch.attention.dot_product_attention.dot_product_attention import (
        _attention_backends,
    )

    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl", timeout=timedelta(minutes=10))
    world_size = dist.get_world_size()
    rank = dist.get_rank()
    assert world_size in (2, 4, 8)
    cases = [(list(range(world_size)), 2, 34, "sbhd", True)]
    cases.append((list(range(world_size)), 2, 64, "bshd", False))
    # Fresh groups isolate each fixed-capacity arena, including unequal THD samples.
    cases.extend(
        (list(range(world_size)), len(lengths), lengths, "thd", rope)
        for lengths, rope in [((34, 34), True), ((32, 48), True), ((64,), False)]
    )
    # Preserve subgroup-last ordering: the subgroup-to-world transition stalled
    # during validation; the mechanism remains unproven.
    if world_size == 4:
        cases.append(([1, 3], 2, 34, "bshd", True))
    cases = [(*case, 2048, 16, 16) for case in cases]
    if gqa_only:
        # Model width greater/smaller than Q width, then packed THD groups.
        cases = [
            (list(range(world_size)), 2, 32, "sbhd", True, 5120, 32, 8),
            (list(range(world_size)), 2, 32, "bshd", False, 5120, 64, 8),
            (list(range(world_size)), 2, (32, 48), "thd", True, 5120, 64, 8),
        ]
        if world_size == 2:
            cases.extend(
                (list(range(world_size)), 2, (32, 48), "thd", True, width, heads, 2)
                for width, heads in ((4096, 32), (8192, 64))
            )
    if norm_only:
        # SBHD with B>1 catches a transposed returned norm. Unequal THD tests
        # both directions of the packed sequence permutation.
        cases = [
            (list(range(world_size)), 2, 32, "sbhd", True, 1024, 8, max(4, world_size)),
            (list(range(world_size)), 2, (32, 48), "thd", True, 1024, 8, max(4, world_size)),
        ]
    cp_calls = [0, 0]
    cp_function = cp_ops.AttnFuncWithCPAndQKVOA2A
    original_cp_forward, original_cp_backward = cp_function.forward, cp_function.backward

    def cp_forward(*args, **kwargs):
        call = signature(original_cp_forward).bind(*args, **kwargs).arguments
        if not call["is_gemm_a2a_fused"]:
            return original_cp_forward(*args, **kwargs)
        cp_calls[0] += 1
        assert dist.get_world_size(call["cp_group"]) == len(ranks)
        assert call["q"].shape[-2] == heads // len(ranks)
        assert call["k"].shape[-2] == call["v"].shape[-2] == groups // len(ranks)
        # Input-change tests deliberately change maximum lengths between calls.
        selected = _attention_backends["attention_params"]
        assert call["max_seqlen_q"] == selected.max_seqlen_q
        assert call["max_seqlen_kv"] == selected.max_seqlen_kv
        # The real CP autograd Function must execute, with no inner payload exchange.
        with patch.object(
            cp_ops, "flash_attn_a2a_communicate", side_effect=AssertionError("duplicate A2A")
        ):
            out = original_cp_forward(*args, **kwargs)
        assert out.shape == (*call["q"].shape[:-1], call["v"].shape[-1])
        return out

    def cp_backward(ctx, *args):
        if not ctx.is_gemm_a2a_fused:
            return original_cp_backward(ctx, *args)
        cp_calls[1] += 1
        assert args[0].shape == ctx.orig_o_shape
        with patch.object(
            cp_ops, "flash_attn_a2a_communicate", side_effect=AssertionError("duplicate A2A")
        ):
            return original_cp_backward(ctx, *args)

    peer_calls = 0
    pull_calls = 0
    original_peer_thd = PreparedPeerWriteGemmTHD.__call__
    original_pull_thd = PreparedHeadShardPullGemmTHD.__call__

    def peer_thd(*args, **kwargs):
        nonlocal peer_calls
        peer_calls += 1
        return original_peer_thd(*args, **kwargs)

    def pull_thd(prepared, *args, **kwargs):
        nonlocal pull_calls
        pull_calls += 1
        return original_pull_thd(prepared, *args, **kwargs)

    def uniform(condition, name):
        flag = torch.tensor(int(condition), device="cuda", dtype=torch.int32)
        dist.all_reduce(flag, op=dist.ReduceOp.MIN, group=group)
        assert flag.item(), name

    def compare(actual, expected, name):
        # Report a rank-local numerical failure before peers enter the next exchange.
        failure = ""
        try:
            torch.testing.assert_close(actual, expected, atol=2.5e-2, rtol=2.5e-2)
            relative = (
                actual.float() - expected.float()
            ).norm() / expected.float().norm().clamp_min(1e-12)
            assert relative < 2.5e-2, f"relative L2={relative.item()}"
        except AssertionError as error:
            failure = str(error)
        uniform(not failure, f"{name}: {failure or 'failed on another rank'}")

    def check_transformer_layer(x, dy, rope):
        torch.manual_seed(1234)  # Replicated weights on the CP ranks.
        layer = TransformerLayer(
            width,
            2 * width,
            heads,
            num_gqa_groups=groups,
            params_dtype=x.dtype,
            fuse_qkv_params=True,
            bias=False,
            hidden_dropout=0.0,
            attention_dropout=0.0,
        ).cuda()

        def step(fuse_qkv):
            layer.set_context_parallel_group(
                group,
                ranks,
                candidate.core_attention.cp_stream,
                "a2a",
                fuse_qkv_proj_cp=fuse_qkv,
                fuse_out_proj_cp=False,
                max_local_tokens=capacity,
            )
            layer.zero_grad(set_to_none=True)
            inp = x.detach().requires_grad_()
            before = peer_calls, pull_calls
            out = layer(inp, rotary_pos_emb=rope)
            out.backward(dy)
            uniform(
                (peer_calls - before[0], pull_calls - before[1]) == (int(fuse_qkv), int(fuse_qkv)),
                "TransformerLayer QKV forward/backward route",
            )
            return out.detach(), inp.grad, {n: p.grad for n, p in layer.named_parameters()}

        ref_out, ref_dx, ref_dw = step(False)
        out, dx, dw = step(True)
        compare(out, ref_out, "TransformerLayer output")
        compare(dx, ref_dx, "TransformerLayer input gradient")
        for name in ref_dw:
            uniform(dw[name] is not None and ref_dw[name] is not None, name)
            compare(dw[name], ref_dw[name], name)

    with patch.object(PreparedPeerWriteGemmTHD, "__call__", peer_thd), patch.object(
        PreparedHeadShardPullGemmTHD, "__call__", pull_thd
    ), patch.object(cp_function, "forward", cp_forward), patch.object(
        cp_function, "backward", cp_backward
    ):
        for ranks, batch, sequence, qkv_format, use_rope, width, heads, groups in cases:
            group = dist.new_group(ranks)
            reference_group = dist.new_group(ranks)
            if rank in ranks:
                torch.manual_seed(1234)
                thd = qkv_format == "thd"
                lengths = sequence if thd else (sequence,) * batch
                maximum = max(lengths) * len(ranks)
                metadata = {}
                if thd:
                    cu = torch.tensor(
                        [0] + list(accumulate(length * len(ranks) for length in lengths)),
                        device="cuda",
                        dtype=torch.int32,
                    )
                    metadata = dict(
                        cu_seqlens_q=cu,
                        cu_seqlens_kv=cu,
                        cu_seqlens_q_padded=cu,
                        cu_seqlens_kv_padded=cu,
                        max_seqlen_q=maximum,
                        max_seqlen_kv=maximum,
                    )
                    # Independent token IDs prove both native permutations, including
                    # each sample's second (reverse-rank) half in the CP partition.
                    from transformer_engine.pytorch.attention.dot_product_attention import (
                        context_parallel as cp_ops,
                    )

                    bounds = cu.tolist()
                    rank_ids = torch.cat(
                        [
                            torch.arange(
                                a + chunk * ((z - a) // (2 * len(ranks))),
                                a + (chunk + 1) * ((z - a) // (2 * len(ranks))),
                                device="cuda",
                            )
                            for r in range(len(ranks))
                            for a, z in zip(bounds, bounds[1:])
                            for chunk in (r, 2 * len(ranks) - 1 - r)
                        ]
                    )
                    ids = (
                        torch.arange(bounds[-1], device="cuda", dtype=torch.float32)
                        .view(-1, 1, 1)
                        .repeat(1, 1, 4)
                    )
                    ordered = cp_ops.thd_sequence_order_to_cp_rank_order(ids, cu, len(ranks))
                    torch.testing.assert_close(ordered, ids[rank_ids], atol=0, rtol=0)
                    torch.testing.assert_close(
                        cp_ops.thd_cp_rank_order_to_sequence_order(ids, cu, len(ranks)),
                        ids[torch.argsort(rank_ids)],
                        atol=0,
                        rtol=0,
                    )
                arguments = dict(
                    hidden_size=width,
                    num_attention_heads=heads,
                    num_gqa_groups=groups,
                    kv_channels=128,
                    attention_dropout=0.0,
                    attn_mask_type=(
                        ("padding_causal" if use_rope else "padding")
                        if thd
                        else ("causal" if use_rope else "no_mask")
                    ),
                    params_dtype=torch.bfloat16,
                    bias=False,
                    input_layernorm=False,
                    fuse_qkv_params=True,
                    qkv_weight_interleaved=(groups != heads or use_rope),
                    qkv_format=qkv_format,
                )
                if norm_only:
                    arguments.update(
                        input_layernorm=True,
                        return_bias=test_sites,
                        return_layernorm_output=True,
                        normalization="RMSNorm" if thd else "LayerNorm",
                        zero_centered_gamma=thd,
                        layernorm_epsilon=3e-4,
                    )
                reference = MultiheadAttention(**arguments).cuda()
                candidate = MultiheadAttention(**arguments).cuda()
                candidate.load_state_dict(reference.state_dict())
                original_keys = set(candidate.state_dict())
                original_parameters = {
                    name: id(value) for name, value in candidate.named_parameters()
                }
                reference.set_context_parallel_group(group, ranks, torch.cuda.Stream(), "a2a")
                capacity = sum(lengths) + (2 if test_sites else 0)
                candidate.set_context_parallel_group(
                    group,
                    ranks,
                    torch.cuda.Stream(),
                    "a2a",
                    fuse_qkv_proj_cp=True,
                    fuse_out_proj_cp=True,
                    max_local_tokens=capacity,
                )
                rope = RotaryPositionEmbedding(128)(maximum).cuda() if use_rope else None
                shape = (
                    (sum(lengths), width)
                    if thd
                    else (
                        (batch, sequence, width)
                        if qkv_format == "bshd"
                        else (sequence, batch, width)
                    )
                )
                if world_size == 2 and qkv_format == "sbhd" and test_sites:
                    _check_projection_cp_fusion_planning(
                        candidate,
                        reference,
                        arguments,
                        torch.randn(shape, device="cuda", dtype=torch.bfloat16),
                        ranks,
                        group,
                    )
                reference.set_context_parallel_group(
                    reference_group, ranks, reference.core_attention.cp_stream, "a2a"
                )
                if groups != heads and not norm_only:
                    from transformer_engine.pytorch.attention.fused_projection_cp import (
                        prepare_projection_cp_fusion,
                    )

                    # Independent head IDs expose actual packed group ownership:
                    # rank r must receive its complete (queries,K,V) groups.
                    probe = torch.zeros(shape, device="cuda", dtype=torch.bfloat16)
                    probe[..., 0] = dist.get_rank(group) + 1
                    plan = prepare_projection_cp_fusion(
                        candidate,
                        probe,
                        eligible_call=True,
                        rotary_pos_emb=rope,
                        attn_mask_type=arguments["attn_mask_type"],
                        **metadata,
                    )
                    assert plan is not None
                    parameter = candidate.qkv.weight
                    original = parameter.detach().clone()
                    head_ids = torch.arange(1, heads + 2 * groups + 1, device="cuda")
                    with torch.no_grad():
                        parameter.zero_()
                        parameter[:, 0].copy_(head_ids.repeat_interleave(128))
                        actual = linear_with_cp_a2a(
                            candidate.qkv, plan.local_rows(probe), plan.qkv_proj
                        )
                        parameter.copy_(original)
                    del original
                    shard = head_ids.chunk(len(ranks))[dist.get_rank(group)].repeat_interleave(128)
                    factors = torch.arange(1, len(ranks) + 1, device="cuda").repeat_interleave(
                        plan.local_rows(probe).shape[0]
                    )
                    expected = (factors[:, None] * shard).to(torch.bfloat16)
                    uniform(torch.equal(actual, expected), "GQA head-group routing")
                    # Rectangular packed weights retain original Parameter version checks.
                    result = linear_with_cp_a2a(
                        candidate.qkv, plan.local_rows(probe), plan.qkv_proj
                    )
                    with torch.no_grad():
                        parameter.add_(0)
                    version_rejected = False
                    try:
                        result.sum().backward()
                    except RuntimeError as error:
                        version_rejected = "modified by an inplace operation" in str(error)
                    uniform(version_rejected, "GQA projection ignored original weight mutation")
                    del result, actual, expected, probe, plan
                if norm_only:
                    from transformer_engine.pytorch import LayerNormLinear

                    assert type(reference.layernorm_qkv) is LayerNormLinear
                    assert type(candidate.layernorm_qkv) is LayerNormLinear
                    reference.load_state_dict(candidate.state_dict(), strict=True)
                    # Compare outstanding graphs against native backward. Frozen x
                    # still needs dz for gamma/beta. The returned norm gets its own dy.
                    cp_before = tuple(cp_calls)
                    masks = (
                        [
                            _FusedProjectionsWithCP.ALL,
                            0,
                            _FusedProjectionsWithCP.QKV,
                            _FusedProjectionsWithCP.OUT,
                        ]
                        if test_sites
                        else [_FusedProjectionsWithCP.ALL] * 2
                    )
                    graphs = []
                    for microbatch, mask in enumerate(masks):
                        torch.manual_seed(1000 + rank * 100 + microbatch)
                        x = torch.randn(shape, device="cuda", dtype=torch.bfloat16)
                        if microbatch == 1 and not thd:
                            # The older graph must use its own gamma for dInput even
                            # when the next forward sees a replacement Parameter.
                            old_gammas = [
                                m.layernorm_qkv.layer_norm_weight for m in (reference, candidate)
                            ]
                            for m, gamma in zip((reference, candidate), old_gammas):
                                m.layernorm_qkv.layer_norm_weight = torch.nn.Parameter(
                                    gamma.detach() + 0.25
                                )
                        xr, xc = (x.clone().requires_grad_(not thd) for _ in range(2))
                        dy, dz = (torch.randn_like(x) * 0.1 for _ in range(2))
                        before = peer_calls, pull_calls
                        if test_sites:
                            _set_projection_fusion(
                                candidate,
                                fuse_qkv_proj_cp=bool(mask & _FusedProjectionsWithCP.QKV),
                                fuse_out_proj_cp=bool(mask & _FusedProjectionsWithCP.OUT),
                            )
                        calls = []

                        def scale_native_input(module, args):
                            calls.append(module)
                            return (args[0] * 0.5, *args[1:])

                        mixed = mask in (_FusedProjectionsWithCP.QKV, _FusedProjectionsWithCP.OUT)
                        leg = "proj" if mask == _FusedProjectionsWithCP.QKV else "layernorm_qkv"
                        with ExitStack() as stack:
                            if mixed:
                                for model in (reference, candidate):
                                    stack.enter_context(
                                        getattr(model, leg).register_forward_pre_hook(
                                            scale_native_input
                                        )
                                    )
                            ref_out = reference(xr, rotary_pos_emb=rope, **metadata)
                            kwargs = metadata
                            if test_sites and thd and microbatch == 0:
                                kwargs = {
                                    k: v for k, v in metadata.items() if not k.endswith("_padded")
                                }
                            with (
                                patch.dict(sys.modules, mega_up=None) if not mask else nullcontext()
                            ):
                                out = candidate(xc, rotary_pos_emb=rope, **kwargs)
                        if mixed:
                            assert calls == [getattr(reference, leg), getattr(candidate, leg)]
                        if test_sites:
                            assert out[1] is ref_out[1] is None
                        (yr, zr), (yc, zc) = (ref_out[0], ref_out[-1]), (out[0], out[-1])
                        uniform(
                            (peer_calls - before[0], pull_calls - before[1])
                            == (
                                bool(mask & _FusedProjectionsWithCP.QKV),
                                bool(mask & _FusedProjectionsWithCP.OUT),
                            ),
                            f"forward fusion sites {int(mask)}",
                        )
                        compare(yc, yr, "normalized MHA output")
                        compare(zc, zr, "local returned norm")
                        graphs.append((mask, xr, xc, (yr, zr), (yc, zc), (dy, dz)))
                    ref_parameters = dict(reference.named_parameters())
                    for mask, xr, xc, ref_out, candidate_out, grads in reversed(graphs):
                        before = peer_calls, pull_calls
                        torch.autograd.backward(ref_out, grads)
                        with patch.dict(sys.modules, mega_up=None) if not mask else nullcontext():
                            torch.autograd.backward(candidate_out, grads)
                        uniform(
                            (peer_calls - before[0], pull_calls - before[1])
                            == (
                                bool(mask & _FusedProjectionsWithCP.OUT),
                                bool(mask & _FusedProjectionsWithCP.QKV),
                            ),
                            f"backward fusion sites {int(mask)}",
                        )
                        if xr.requires_grad:
                            compare(xc.grad, xr.grad, "normalized input gradient")
                        # Each backward accumulates into the shared Parameters.
                        for name, param in candidate.named_parameters():
                            compare(param.grad, ref_parameters[name].grad, name)
                    if test_sites:
                        _set_projection_fusion(
                            candidate, fuse_qkv_proj_cp=True, fuse_out_proj_cp=True
                        )
                    if not thd:
                        compare(old_gammas[1].grad, old_gammas[0].grad, "original gamma gradient")
                    assert tuple(i - j for i, j in zip(cp_calls, cp_before)) == (
                        sum(bool(mask) for mask in masks),
                        sum(bool(mask) for mask in masks),
                    )
                    if test_sites and not thd:
                        check_transformer_layer(x, dy, rope)
                    print(
                        f"Projection/CP fusion normalized MHA passed: {arguments['normalization']},"
                        f" {qkv_format}, masks={[int(mask) for mask in masks]}",
                        flush=True,
                    )
                    continue
                # The second step must consume updated weights, not a cached transpose.
                for step in range(2):
                    reference.zero_grad(set_to_none=True)
                    candidate.zero_grad(set_to_none=True)
                    before = (peer_calls, pull_calls)
                    cp_before = tuple(cp_calls)
                    graphs = []
                    for microbatch in range(2):
                        torch.manual_seed(1000 + rank * 100 + step * 10 + microbatch)
                        x = torch.randn(shape, device="cuda", dtype=torch.bfloat16)
                        xr = x.clone().requires_grad_()
                        xc = x.clone().requires_grad_()
                        dy = torch.randn_like(x) * 0.1
                        yr = reference(xr, rotary_pos_emb=rope, **metadata)
                        yc = candidate(xc, rotary_pos_emb=rope, **metadata)
                        assert not hasattr(candidate, "_megaup_local_attention")
                        assert candidate.core_attention.num_attention_heads == heads
                        selected = _attention_backends["attention_params"]
                        assert selected.context_parallel and selected.cp_size == 1
                        assert selected.num_heads == heads // len(ranks)
                        assert selected.num_gqa_groups == groups // len(ranks)
                        assert selected.max_seqlen_q == selected.max_seqlen_kv == maximum
                        if not thd and step == 0 and microbatch == 0:
                            # Independent source-rank/early-or-late token oracle, B>1.
                            p, half = len(ranks), sequence // 2
                            coordinates = (
                                ((b, token) for b in range(batch) for token in range(p * sequence))
                                if qkv_format == "bshd"
                                else (
                                    (b, token)
                                    for token in range(p * sequence)
                                    for b in range(batch)
                                )
                            )
                            expected = []
                            for b, token in coordinates:
                                chunk, offset = divmod(token, half)
                                source = chunk if chunk < p else 2 * p - 1 - chunk
                                expected.append(
                                    (source * batch + b) * sequence
                                    + offset
                                    + (half if chunk >= p else 0)
                                )
                            expected = torch.tensor(expected, device="cuda")
                            to_sequence, to_rank = candidate._megaup_batched_token_indices[1:]
                            torch.testing.assert_close(to_sequence, expected, atol=0, rtol=0)
                            token_grid_shape = (
                                (batch, p * sequence)
                                if qkv_format == "bshd"
                                else (p * sequence, batch)
                            )
                            token_ids = torch.arange(expected.numel(), device="cuda").view(
                                token_grid_shape
                            )
                            torch.testing.assert_close(
                                token_ids[to_rank].flatten(), expected.argsort(), atol=0, rtol=0
                            )
                        if microbatch == 0:
                            residual = torch.randn_like(yc)
                            yr.add_(residual)
                            yc.add_(residual)
                        graphs.append((xr, xc, yr, yc, dy))
                    # Keep both graphs outstanding, but validate each gradient before
                    # accumulation: two valid contributions may nearly cancel.
                    ref_parameters = dict(reference.named_parameters())
                    gradient_sums = {}
                    for graph_index, (xr, xc, yr, yc, dy) in enumerate(reversed(graphs)):
                        reference.zero_grad(set_to_none=True)
                        candidate.zero_grad(set_to_none=True)
                        compare(yc, yr, "output")
                        yr.backward(dy)
                        yc.backward(dy)
                        compare(xc.grad, xr.grad, "dInput")
                        for name, parameter in candidate.named_parameters():
                            other = ref_parameters[name]
                            compare(parameter.grad, other.grad, f"graph {graph_index} local {name}")
                            actual, expected = parameter.grad.float(), other.grad.float()
                            if name not in gradient_sums:
                                gradient_sums[name] = (actual, expected, expected.abs())
                            else:
                                for total, value in zip(
                                    gradient_sums[name], (actual, expected, expected.abs())
                                ):
                                    total.add_(value)
                        del actual, expected
                    assert (peer_calls - before[0], pull_calls - before[1]) == (4, 4)
                    assert tuple(x - y for x, y in zip(cp_calls, cp_before)) == (2, 2)
                    # Metadata checks use initialized weights: unnormalized SGD can
                    # amplify cancellation-sensitive GEMM accumulation differences.
                    # Saved FP32 contributions below restore the main SGD gradients.
                    if step == 0 and thd and len(set(lengths)) > 1:
                        _check_projection_cp_fusion_reuse(
                            candidate, reference, x, dy, rope, metadata, compare, group
                        )
                    for name, parameter in candidate.named_parameters():
                        other = ref_parameters[name]
                        # Both microbatch accumulation and rank reduction are FP32
                        # in this fixture; all individual BF16 gradients passed above.
                        reduced, wanted, abs_partials = gradient_sums.pop(name)
                        for value in (reduced, wanted, abs_partials):
                            dist.all_reduce(value, group=group)
                        error = (reduced - wanted).abs()
                        bound = len(graphs) * len(ranks) * 2.5e-2 + 2.5e-2 * abs_partials
                        strict = int((error > (2.5e-2 + 2.5e-2 * wanted.abs())).sum().item())
                        adjusted = int((error > bound).sum().item())
                        relative = (reduced - wanted).norm() / wanted.norm().clamp_min(1e-12)
                        print(
                            f"Projection/CP fusion reduced gradient {name}:"
                            f" accumulation/reduction=FP32, strict_mismatches={strict},"
                            f" bound_mismatches={adjusted}, relative_L2={relative.item():.6g},"
                            f" max_abs={error.max().item():.6g}",
                            flush=True,
                        )
                        uniform(adjusted == 0 and relative.item() < 2.5e-2, f"reduced {name}")
                        parameter.grad.copy_(reduced)
                        other.grad.copy_(wanted)
                        del reduced, wanted, abs_partials, error, bound
                        with torch.no_grad():
                            parameter.add_(parameter.grad, alpha=-0.01)
                            other.add_(other.grad, alpha=-0.01)
                        compare(parameter, other, f"updated parameter {name}")
                        print(
                            f"Projection/CP fusion updated {name}: unequal_before_sync="
                            f"{int((parameter != other).sum().item())}, max_abs_before_sync="
                            f"{(parameter.float() - other.float()).abs().max().item():.6g}",
                            flush=True,
                        )
                        # The next live-weight check must compare the same function,
                        # not two trajectories with independently rounded updates.
                        with torch.no_grad():
                            parameter.copy_(other)
                    assert set(candidate.state_dict()) == original_keys
                    assert {
                        name: id(value) for name, value in candidate.named_parameters()
                    } == original_parameters
                if thd and len(set(lengths)) == 1:
                    # Same local dual-chunk rows, weights and dy: format alone changes.
                    bshd = MultiheadAttention(
                        **{
                            **arguments,
                            "qkv_format": "bshd",
                            "attn_mask_type": "causal" if use_rope else "no_mask",
                        }
                    ).cuda()
                    bshd.load_state_dict(candidate.state_dict())
                    bshd.set_context_parallel_group(
                        group,
                        ranks,
                        torch.cuda.Stream(),
                        "a2a",
                        fuse_qkv_proj_cp=True,
                        fuse_out_proj_cp=True,
                    )
                    for enabled in (False, True):
                        _set_projection_fusion(
                            candidate, fuse_qkv_proj_cp=enabled, fuse_out_proj_cp=enabled
                        )
                        results = []
                        for module, value, kwargs in (
                            (candidate, x, metadata),
                            (bshd, x.view(batch, lengths[0], width), {}),
                        ):
                            module.zero_grad(set_to_none=True)
                            leaf = value.detach().clone().requires_grad_()
                            result = module(leaf, rotary_pos_emb=rope, **kwargs)
                            result.backward(dy.view_as(leaf))
                            results.append(
                                [result.detach().reshape(-1, width), leaf.grad.reshape(-1, width)]
                                + [p.grad for p in module.parameters()]
                            )
                        for thd_value, bshd_value in zip(*results):
                            compare(thd_value, bshd_value, f"THD/BSHD enabled={enabled}")
                    del bshd, results
                if thd:
                    from transformer_engine.pytorch.attention.fused_projection_cp import (
                        prepare_projection_cp_fusion,
                    )

                    # Malformed metadata must return uniformly before kernel barriers;
                    # do not send invalid inputs down native attention afterwards.
                    before_guard = (peer_calls, pull_calls)
                    bad_dtype = {**metadata, "cu_seqlens_q": cu.to(torch.int64)}
                    mismatch = cu.clone()
                    if rank == ranks[0]:
                        mismatch[1] += 2 * len(ranks)
                    bad_rank = {
                        **metadata,
                        "cu_seqlens_q": mismatch,
                        "cu_seqlens_kv": mismatch,
                        "cu_seqlens_q_padded": mismatch,
                        "cu_seqlens_kv_padded": mismatch,
                        "max_seqlen_q": maximum + 2 * len(ranks),
                        "max_seqlen_kv": maximum + 2 * len(ranks),
                    }
                    from transformer_engine.pytorch.attention import (
                        fused_projection_cp as implementation,
                    )

                    # Exercise rank agreement before allocation without launching kernels.
                    with patch.dict(implementation._RUNTIMES, clear=True):
                        for bad in (bad_dtype, bad_rank, {**metadata, "max_seqlen_q": 1}):
                            assert (
                                prepare_projection_cp_fusion(
                                    candidate,
                                    x,
                                    eligible_call=True,
                                    rotary_pos_emb=rope,
                                    attn_mask_type=arguments["attn_mask_type"],
                                    **bad,
                                )
                                is None
                            )
                    assert (peer_calls, pull_calls) == before_guard
                    # A real padding-gap input is valid native THD but outside fusion.
                    logical = cu.clone()
                    logical[1:] -= torch.arange(1, batch + 1, device="cuda", dtype=torch.int32) * (
                        2 * len(ranks)
                    )
                    padded = {**metadata, "cu_seqlens_q": logical, "cu_seqlens_kv": logical}
                    with torch.no_grad():
                        expected = reference(
                            x, rotary_pos_emb=rope, pad_between_seqs=True, **padded
                        )
                        actual = candidate(x, rotary_pos_emb=rope, pad_between_seqs=True, **padded)
                    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
                    assert (peer_calls, pull_calls) == before_guard
                # Unsupported policies must take the rank-uniform native path.
                fallback_options = [{"bias": True}]
                if groups != heads:
                    fallback_options.append({"qkv_weight_interleaved": False})
                for options in fallback_options:
                    fallback = MultiheadAttention(**{**arguments, **options}).cuda()
                    fallback.set_context_parallel_group(
                        group,
                        ranks,
                        torch.cuda.Stream(),
                        "a2a",
                        fuse_qkv_proj_cp=True,
                        fuse_out_proj_cp=True,
                    )
                    before = (peer_calls, pull_calls)
                    with torch.no_grad():
                        _set_projection_fusion(
                            fallback, fuse_qkv_proj_cp=False, fuse_out_proj_cp=False
                        )
                        expected = fallback(x, rotary_pos_emb=rope, **metadata)
                        _set_projection_fusion(
                            fallback, fuse_qkv_proj_cp=True, fuse_out_proj_cp=True
                        )
                        actual = fallback(x, rotary_pos_emb=rope, **metadata)
                    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
                    assert (peer_calls, pull_calls) == before
                print(
                    f"Projection/CP fusion passed: rank={rank}, CP={len(ranks)}, B={batch},"
                    f" S={sequence}, {qkv_format}, RoPE={use_rope}, W={width}, Hq={heads},"
                    f" Hkv={groups}",
                    flush=True,
                )
            dist.barrier()
    dist.destroy_process_group()


def run_projection_cp_fusion_linear():
    """Check dedicated projections against explicit rank/feature routing and GEMMs."""
    import weakref
    from unittest.mock import patch
    import pytest
    import mega_up
    from transformer_engine.pytorch import Linear
    from transformer_engine.pytorch.attention.fused_projection_cp import (
        _ProjectionCPFusionRunner,
        linear_with_cp_a2a,
    )

    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl")
    group, rank, cp = dist.group.WORLD, dist.get_rank(), dist.get_world_size()

    def compare(actual, expected):
        error = None
        try:
            torch.testing.assert_close(actual, expected, rtol=0.025, atol=0.025)
            relative = (
                actual.float() - expected.float()
            ).norm() / expected.float().norm().clamp_min(1e-12)
            assert relative < 0.025, f"relative L2={relative.item()}"
        except AssertionError as failure:
            error = str(failure)
        passed = torch.tensor(int(error is None), device="cuda", dtype=torch.int32)
        dist.all_reduce(passed, op=dist.ReduceOp.MIN)
        assert passed.item(), error or "Projection comparison failed on another rank"

    m, k, d = 128, 1024, 128
    for is_qkv, interleave in ((True, False), (True, True), (False, False)):
        n = 3 * k if is_qkv else k
        runtime = mega_up.initialize_runtime(
            group, hidden=n if is_qkv else k, max_rows=m, device=torch.device("cuda")
        )
        projection = _ProjectionCPFusionRunner(
            runtime, is_qkv, d, k // d if interleave else None, group=group, cp=cp
        )
        linear = Linear(k, n, bias=False, params_dtype=torch.bfloat16).cuda()
        torch.manual_seed(941)
        with torch.no_grad():
            linear.weight.copy_(torch.randn_like(linear.weight) * 0.02)
        w = linear.weight.detach().clone()
        for need_dx, need_dw in ((True, True), (False, True), (True, False)):
            torch.manual_seed(713)
            linear.weight.requires_grad_(need_dw)
            linear.weight.grad = None
            if is_qkv:
                all_x = torch.randn(cp, m, k, device="cuda", dtype=torch.bfloat16) * 0.1
                all_dy = torch.randn(cp, cp * m, n // cp, device="cuda", dtype=torch.bfloat16) * 0.1
                all_y = all_x @ w.t()
                if interleave:
                    all_y = all_y.view(cp, m, 3, k // d, d).transpose(2, 3).reshape(cp, m, n)
                expected_y = all_y[:, :, rank * (n // cp) : (rank + 1) * (n // cp)].reshape(
                    cp * m, n // cp
                )
                full_dy = all_dy[:, rank * m : (rank + 1) * m].movedim(0, 1).reshape(m, n)
                if interleave:
                    full_dy = full_dy.view(m, k // d, 3, d).transpose(1, 2).reshape(m, n)
                expected_dx, expected_dw = full_dy @ w, full_dy.t() @ all_x[rank]
            else:
                all_x = torch.randn(cp, cp * m, k // cp, device="cuda", dtype=torch.bfloat16) * 0.1
                all_dy = torch.randn(cp, m, n, device="cuda", dtype=torch.bfloat16) * 0.1
                materialized = all_x[:, rank * m : (rank + 1) * m].movedim(0, 1).reshape(m, k)
                expected_y = materialized @ w.t()
                full_dx = all_dy @ w
                expected_dx = full_dx[:, :, rank * (k // cp) : (rank + 1) * (k // cp)].reshape(
                    cp * m, k // cp
                )
                expected_dw = all_dy[rank].t() @ materialized
            x = all_x[rank].clone().requires_grad_(need_dx)
            with patch.object(
                mega_up, "peer_write_gemm_thd", wraps=mega_up.peer_write_gemm_thd
            ) as peers, patch.object(
                mega_up,
                "prepare_headshard_pull_gemm_thd",
                wraps=mega_up.prepare_headshard_pull_gemm_thd,
            ) as pulls:
                y = linear_with_cp_a2a(linear, x, projection)
                saved = weakref.ref(y.grad_fn.saved_tensors[0]) if not is_qkv and need_dw else None
                y.add_(0.125)
                compare(y, expected_y + 0.125)
                y.backward(all_dy[rank])
                if need_dx:
                    compare(x.grad, expected_dx)
                if need_dw:
                    compare(linear.weight.grad, expected_dw)
                if saved is not None:
                    assert saved() is None
                expected_calls = (1, int(need_dx)) if is_qkv else (int(need_dx), 1)
                assert (peers.call_count, pulls.call_count) == expected_calls

        if is_qkv and not interleave:
            from mega_up import ops

            linear.weight.requires_grad_(True)
            cache = {}
            cached_projection = _ProjectionCPFusionRunner(
                runtime, True, d, validate_group=False, peer_cache=cache, group=group, cp=cp
            )

            def cached_forward(rows=m):
                source = all_x[rank, :rows].clone().requires_grad_()
                result = linear_with_cp_a2a(linear, source, cached_projection)
                expected = (all_x[:, :rows] @ linear.weight.detach().t())[
                    :, :, rank * (n // cp) : (rank + 1) * (n // cp)
                ].reshape(cp * rows, n // cp)
                compare(result, expected)
                return source, result

            with patch.object(ops, "_bind_peer_write", wraps=ops._bind_peer_write) as bindings:
                first_x, first_y = cached_forward()
                second_x, second_y = cached_forward()
                assert bindings.call_count == 1 and first_y.data_ptr() != second_y.data_ptr()
                for source, result in ((second_x, second_y), (first_x, first_y)):
                    source.grad = linear.weight.grad = None
                    result.backward(all_dy[rank])
                    compare(source.grad, full_dy @ linear.weight.detach())
                    compare(linear.weight.grad, full_dy.t() @ all_x[rank])
                with torch.no_grad():
                    linear.weight.add_(0.001)
                _, updated = cached_forward()
                assert bindings.call_count == 1  # Same storage reads live values.
                del updated
                old_weight = linear.weight
                old_weight.grad = None
                old_x, old_y = cached_forward()
                linear.weight = torch.nn.Parameter(old_weight.detach().clone())
                _, replaced = cached_forward()
                assert bindings.call_count == 2
                old_y.backward(all_dy[rank])
                compare(old_x.grad, full_dy @ old_weight.detach())
                compare(old_weight.grad, full_dy.t() @ all_x[rank])
                del replaced, old_x, old_y, old_weight
                linear.weight.data = linear.weight.detach().clone()
                _, rebound = cached_forward()
                assert bindings.call_count == 3
                del rebound
                _, resized = cached_forward(m // 2)
                assert bindings.call_count == 4
                del resized
                # Requested validation and derived storage retain the uncached path.
                checked = _ProjectionCPFusionRunner(
                    runtime, True, d, peer_cache=cache, group=group, cp=cp
                )
                linear_with_cp_a2a(linear, all_x[rank], checked)
                assert bindings.call_count == 5
                weight = linear.weight
                linear.weight = torch.nn.Parameter(weight.detach().t().contiguous().t())
                linear_with_cp_a2a(linear, all_x[rank], cached_projection)
                linear_with_cp_a2a(linear, all_x[rank], cached_projection)
                assert bindings.call_count == 7
                linear.weight = weight

        linear.weight.requires_grad_(True)
        x = x.detach().requires_grad_()
        with torch.autocast("cuda", dtype=torch.float16), pytest.raises(ValueError, match="BF16"):
            linear_with_cp_a2a(linear, x, projection)
        with pytest.raises((ValueError, torch._dynamo.exc.Unsupported)):
            torch.compile(
                lambda z: linear_with_cp_a2a(linear, z, projection),
                backend="eager",
                fullgraph=True,
            )(x)
        # Packing must not hide an in-place update of the original Parameter.
        y = linear_with_cp_a2a(linear, x, projection)
        if interleave:
            saved_input, saved_weight = y.grad_fn.saved_tensors
            assert saved_input is x and saved_weight is linear.weight
        with torch.no_grad():
            linear.weight.add_(0.001)
        with pytest.raises(RuntimeError, match="modified by an inplace operation"):
            y.backward(torch.ones_like(y))
    if rank == 0:
        print(
            "Projection/CP fusion projections passed: routing, frozen gradients, retained graphs,"
            " ownership, guards",
            flush=True,
        )
    dist.destroy_process_group()


def main(**kwargs):
    run_dpa_with_cp(**kwargs)


if __name__ == "__main__":
    if sys.argv[1:2] == ["projection_cp_fusion"]:
        run_mha_with_projection_cp_fusion()
    elif sys.argv[1:2] == ["projection_cp_fusion_gqa"]:
        run_mha_with_projection_cp_fusion(gqa_only=True)
    elif sys.argv[1:2] == ["projection_cp_fusion_sites"]:
        run_mha_with_projection_cp_fusion(norm_only=True, test_sites=True)
    elif sys.argv[1:2] == ["projection_cp_fusion_norm"]:
        run_mha_with_projection_cp_fusion(norm_only=True)
    elif sys.argv[1:2] == ["projection_cp_fusion_linear"]:
        run_projection_cp_fusion_linear()
    else:
        kwargs = dict(arg.split("=") for arg in sys.argv[2:])
        main(**kwargs)
