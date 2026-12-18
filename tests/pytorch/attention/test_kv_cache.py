# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

from collections import OrderedDict
from typing import List
import copy
import os
import sys
import pathlib
import logging
import math

import pytest
import torch

from torch.distributions import Exponential
from transformer_engine.pytorch import (
    make_graphed_callables,
    autocast,
    quantized_model_init,
    TransformerLayer,
    DotProductAttention,
    InferenceParams,
    is_bf16_available,
)
from transformer_engine.common import recipe
from transformer_engine.pytorch.constants import (
    DType,
    FusedAttnBackend,
    QKVLayout,
    QKVFormat,
    AttnMaskType,
)
from transformer_engine.pytorch.cpp_extensions.fused_attn import (
    fused_attn_fwd,
    get_fused_attn_backend,
)
from transformer_engine.pytorch.attention.dot_product_attention.utils import (
    FlashAttentionUtils as fa_utils,
    FusedAttentionParams,
)
from transformer_engine.pytorch.utils import (
    init_method_normal,
    scaled_init_method_normal,
)

_current_file = pathlib.Path(__file__).resolve()
# Prepend so installed packages with a top-level utils module cannot shadow the test helpers.
sys.path = [str(_current_file.parent.parent)] + sys.path
from utils import (
    ModelConfig,
    reset_rng_states,
    get_available_attention_backends,
)

# Reset RNG states
reset_rng_states()

param_types = [torch.float16]
if is_bf16_available():
    param_types.append(torch.bfloat16)

model_configs_infer = {
    #    test:             b, sq, hq, dqk,
    "infer_0": ModelConfig(4, 64, 16, 128, total_requests=8, max_ctx_len=16),
    "infer_1": ModelConfig(2, 66, 16, 256, num_gqa_groups=4, total_requests=6, max_ctx_len=16),
}

qkv_formats = ["bshd", "sbhd", "thd"]


@pytest.mark.parametrize("dtype", (torch.float16, torch.bfloat16))
@pytest.mark.parametrize("q_format", ("bshd", "sbhd", "thd"))
@pytest.mark.parametrize("kv_format", ("bshd", "sbhd"))
def test_fused_attn_paged_cache_layout(dtype, q_format, kv_format):
    """Paged cache dimensions must match support queries and independent FP32 SDPA."""
    from torch.nn.attention import SDPBackend, sdpa_kernel

    batch, seqlen, heads, groups, dim = 2, 4, 4, 2, 64
    num_pages, page_size = 6, 128
    lengths = (203, 137)
    q_dense = torch.randn(batch, seqlen, heads, dim, device="cuda", dtype=dtype)
    q = q_dense.transpose(0, 1).contiguous() if q_format == "sbhd" else q_dense
    if q_format == "thd":
        q = q.reshape(batch * seqlen, heads, dim)
    pages = [
        torch.randn(num_pages, page_size, groups, dim, device="cuda", dtype=dtype) for _ in range(2)
    ]
    k, v = [
        tensor.transpose(0, 1).contiguous() if kv_format == "sbhd" else tensor for tensor in pages
    ]
    # Nonconsecutive, distinct K/V mappings also exercise page-table addressing.
    table_ids = ((3, 0), (5, 2)), ((4, 1), (0, 3))
    tables = [torch.tensor(ids, device="cuda", dtype=torch.int32) for ids in table_ids]
    cu_q = torch.tensor((0, seqlen, batch * seqlen), device="cuda", dtype=torch.int32)
    cu_kv = torch.tensor((0, lengths[0], sum(lengths)), device="cuda", dtype=torch.int32)
    layout = f"paged_kv_{q_format}_{kv_format}_{kv_format}"
    te_dtype = DType.kFloat16 if dtype == torch.float16 else DType.kBFloat16
    config = FusedAttentionParams(
        is_training=False,
        qkv_layout=QKVLayout[layout],
        o_format=QKVFormat[q_format],
        qkv_dtype=te_dtype,
        o_dtype=te_dtype,
        batch_size=batch,
        num_attn_heads=heads,
        num_gqa_groups=groups,
        head_dim_qk=dim,
        head_dim_v=dim,
        max_seqlen_q=seqlen,
        max_seqlen_kv=2 * page_size,
        num_tokens_q=batch * seqlen if q_format == "thd" else 0,
        num_pages_k=num_pages,
        num_pages_v=num_pages,
        page_size_k=page_size,
        page_size_v=page_size,
        max_pages_per_seq_k=2,
        max_pages_per_seq_v=2,
        attn_mask_type=AttnMaskType["padding"],
    )
    backend, message = get_fused_attn_backend(config)
    if backend == FusedAttnBackend.No_Backend:
        pytest.skip(f"Paged fused attention is unsupported for {layout}: {message}")
    out, _ = fused_attn_fwd(
        is_training=False,
        max_seqlen_q=seqlen,
        max_seqlen_kv=2 * page_size,
        cu_seqlens_q=cu_q,
        cu_seqlens_kv=cu_kv,
        q=q,
        k=k,
        v=v,
        fake_dtype=dtype,
        fused_attention_backend=backend,
        page_table_k=tables[0],
        page_table_v=tables[1],
        qkv_layout=layout,
        o_format=q_format,
        attn_mask_type="padding",
    )
    expected = []
    with sdpa_kernel(SDPBackend.MATH):
        for index, length in enumerate(lengths):
            kr, vr = [
                tensor[list(ids[index])]
                .reshape(-1, groups, dim)[:length]
                .float()
                .transpose(0, 1)
                .repeat_interleave(heads // groups, dim=0)
                for tensor, ids in zip(pages, table_ids)
            ]
            expected.append(
                torch.nn.functional.scaled_dot_product_attention(
                    q_dense[index].float().transpose(0, 1), kr, vr
                ).transpose(0, 1)
            )
    actual = out.transpose(0, 1) if q_format == "sbhd" else out.reshape(q_dense.shape)
    rtol, atol = (2e-2, 1e-2) if dtype == torch.bfloat16 else (3e-3, 2e-3)
    torch.testing.assert_close(actual.float(), torch.stack(expected), rtol=rtol, atol=atol)


def to_pretty_string(x: torch.Tensor):
    return "[" + ",".join(["{:>3s}".format(str(i)) for i in x.tolist()]) + "]"


def round_up(a: int, b: int):
    return b * math.ceil(a / b)


class Simulation:
    def __init__(
        self,
        total_requests: int = 10,
        max_seq_len: int = 1024,
        max_ctx_len: int = 128,
        max_batch_size: int = 5,
        poisson_rate: float = 1,
    ):
        self.total_requests = total_requests
        self.max_seq_len = max_seq_len
        self.max_batch_size = max_batch_size
        self.poisson_rate = poisson_rate

        # calculate maximum context/generation length
        self.max_ctx_len = max_ctx_len
        self.max_gen_len = max_seq_len - self.max_ctx_len

        # simulate sequence ids in monotonically increasing fashion
        self.seq_ids = torch.range(0, total_requests - 1, dtype=torch.int32, device="cpu")

        # simulate context lengths in Uniform distribution
        self.context_lens = torch.randint(
            1, self.max_ctx_len, [total_requests], dtype=torch.int32, device="cpu"
        )

        # simulate gen lengths in Exponential distribution
        gen_dist = Exponential(1 / self.max_gen_len)
        gen_lens = gen_dist.sample((total_requests,))
        gen_lens = torch.where(gen_lens > self.max_gen_len, self.max_gen_len, gen_lens).to(
            dtype=torch.int32, device="cpu"
        )
        self.gen_lens = torch.where(gen_lens == 0, 1, gen_lens).to(dtype=torch.int32, device="cpu")

        # simulate arrival times in Poisson distribution
        if poisson_rate is None:
            self.poisson_rate = torch.randint(1, max_batch_size, [1]).item()
        interval_dist = Exponential(self.poisson_rate)
        arrival_intervals = interval_dist.sample((total_requests,))
        self.arrival_times = torch.cumsum(arrival_intervals, dim=0).to(
            dtype=torch.int32, device="cpu"
        )
        self.last_arrival = self.arrival_times.max().item()

        # initialize tensors
        self.reset()

    def reset(self):
        self.t = 0
        self.request_delays = torch.zeros([self.total_requests], dtype=torch.int32, device="cpu")
        self.delayed_seq_ids = torch.Tensor().to(dtype=torch.int32, device="cpu")
        self.serving_times = self.arrival_times
        self.complete_times = self.arrival_times

        # batch info at step t
        self.t_seq_ids = torch.Tensor([]).to(dtype=torch.bool, device="cpu")
        self.t_ctx_lens = torch.Tensor([]).to(dtype=torch.bool, device="cpu")
        self.t_gen_lens = torch.Tensor([]).to(dtype=torch.bool, device="cpu")
        self.t_total_lens = self.t_ctx_lens + self.t_gen_lens
        self.t_batch_size = 0

        # step info from step t-1 to t
        self.step_lens = torch.Tensor([]).to(dtype=torch.int32, device="cpu")

    def print_setup(self, logger):
        logger.info("Simulation:")
        logger.info("  {:<31s}: {}".format("total number of requests", self.total_requests))
        logger.info("  {:<31s}: {}".format("max sequence length per request", self.max_seq_len))
        logger.info("  {:<31s}: {}".format("max context length", self.max_ctx_len))
        logger.info("  {:<31s}: {}".format("max generation length", self.max_gen_len))
        logger.info("  {:<31s}: {}".format("max batch size per iteration", self.max_batch_size))
        logger.info("  {:<31s}: {}".format("Poisson rate", self.poisson_rate))
        logger.info("  {:<17s}: {}".format("sequence ids", to_pretty_string(self.seq_ids)))
        logger.info("  {:<17s}: {}".format("arrival times", to_pretty_string(self.arrival_times)))
        logger.info("  {:<17s}: {}".format("context lengths", to_pretty_string(self.context_lens)))
        logger.info("  {:<17s}: {}".format("generation lengths", to_pretty_string(self.gen_lens)))

    def print_step(self, logger):
        logger.info(f"Step t = {self.t}:")
        logger.info("  {:<15s}: {}".format("t_batch_size", self.t_batch_size))
        logger.info("  {:<15s}: {}".format("t_seq_ids", self.t_seq_ids.tolist()))
        logger.info("  {:<15s}: {}".format("t_ctx_lens", self.t_ctx_lens.tolist()))
        logger.info("  {:<15s}: {}".format("t_gen_lens", self.t_gen_lens.tolist()))
        logger.info("  {:<15s}: {}".format("t_total_lens", self.t_total_lens.tolist()))
        logger.info("  {:<15s}: {}".format("step_lens", self.step_lens.tolist()))

    def print_summary(self, logger):
        logger.info("Summary:")
        logger.info("  {:<18s}: {}".format("total steps taken", self.t))
        logger.info("  {:<18s}: {}".format("arrival_times", to_pretty_string(self.arrival_times)))
        logger.info("  {:<18s}: {}".format("serving_times", to_pretty_string(self.serving_times)))
        logger.info("  {:<18s}: {}".format("total_gen_lens", to_pretty_string(self.gen_lens)))
        logger.info("  {:<18s}: {}".format("complete_times", to_pretty_string(self.complete_times)))

    def add_new_seqs(self, new_seq_ids):
        # get ctx_lens for new seqs
        self.t_seq_ids = torch.cat([self.t_seq_ids, new_seq_ids], dim=0)
        self.t_ctx_lens = torch.cat([self.t_ctx_lens, self.context_lens[new_seq_ids]], dim=0)
        gen_lens = torch.Tensor([0] * len(new_seq_ids)).to(dtype=torch.int32, device="cpu")
        self.t_gen_lens = torch.cat([self.t_gen_lens, gen_lens], dim=0)

        # append new seqs' ctx_lens to step_lens
        self.step_lens = torch.cat([self.step_lens, self.context_lens[new_seq_ids]], dim=0)

    def remove_finished(self):
        # figure out which seqs have finished
        finished = torch.where(self.t_gen_lens - self.gen_lens[self.t_seq_ids] < 0, False, True).to(
            dtype=torch.bool, device="cpu"
        )
        self.t_seq_ids = self.t_seq_ids[~finished]
        self.t_ctx_lens = self.t_ctx_lens[~finished]
        self.t_gen_lens = self.t_gen_lens[~finished]

        # add ones for unfinished seqs to step_lens
        self.step_lens = torch.ones([len(self.t_seq_ids)], dtype=torch.int32, device="cpu")

    def step(self, dynamic_fill: bool = True):
        # remove finished seqs
        if self.t != 0:
            self.remove_finished()

        # get allowed new seqs
        arrived_seq_ids = torch.where(self.arrival_times == self.t, True, False).nonzero().view(-1)
        queuing_seq_ids = torch.cat([self.delayed_seq_ids, arrived_seq_ids], dim=0)
        if dynamic_fill:
            allowed_num_new_seqs = self.max_batch_size - len(self.t_seq_ids)
        else:
            allowed_num_new_seqs = 0 if len(self.t_seq_ids) else self.max_batch_size
        if len(queuing_seq_ids) > allowed_num_new_seqs:
            new_seq_ids = queuing_seq_ids[:allowed_num_new_seqs]
            self.delayed_seq_ids = queuing_seq_ids[allowed_num_new_seqs:]
            self.request_delays[self.delayed_seq_ids.tolist()] += 1
        else:
            new_seq_ids = queuing_seq_ids
            self.delayed_seq_ids = torch.Tensor().to(dtype=torch.int32)

        # add new seqs to batch
        self.add_new_seqs(new_seq_ids)

        # update batch variables
        self.t_batch_size = len(self.t_seq_ids)
        self.t_total_lens = self.t_ctx_lens + self.t_gen_lens


def get_model(
    module: torch.nn.Module,
    config: ModelConfig,
    dtype: torch.dtype,
    backend: str = "FusedAttention",
    qkv_format: str = "bshd",
    num_layers: int = 1,
    mode: str = "reference",
    is_fp8: bool = False,
):
    reset_rng_states()
    sigma = 0.023
    init_method = init_method_normal(sigma)
    output_layer_init_method = scaled_init_method_normal(sigma, num_layers)

    if mode == "reference":
        attn_mask_type = "causal"
        qkv_format = "bshd"
    if mode == "inference":
        attn_mask_type = "padding_causal"

    fp8_recipe = recipe.DelayedScaling(
        margin=0,
        fp8_format=recipe.Format.HYBRID,
        amax_history_len=1,
        amax_compute_algo="most_recent",
        fp8_dpa=is_fp8,
        fp8_mha=False,
    )

    if module == "TransformerLayer":
        hidden_size = config.head_dim_qk * config.num_heads
        with quantized_model_init(enabled=is_fp8, recipe=fp8_recipe):
            model = [
                TransformerLayer(
                    hidden_size=hidden_size,
                    ffn_hidden_size=4 * hidden_size,
                    num_attention_heads=config.num_heads,
                    num_gqa_groups=config.num_gqa_groups,
                    hidden_dropout=0.0,
                    attention_dropout=config.dropout_p,
                    init_method=init_method,
                    output_layer_init_method=output_layer_init_method,
                    layer_number=layer_number,
                    kv_channels=config.head_dim_qk,
                    self_attn_mask_type=attn_mask_type,
                    fuse_qkv_params=False,
                    params_dtype=dtype,
                    attn_input_format=qkv_format,
                )
                .cuda()
                .eval()
                for layer_number in range(1, num_layers + 1)
            ]
    if module == "DotProductAttention":
        with quantized_model_init(enabled=is_fp8, recipe=fp8_recipe):
            model = [
                DotProductAttention(
                    kv_channels=config.head_dim_qk,
                    num_attention_heads=config.num_heads,
                    num_gqa_groups=config.num_gqa_groups,
                    layer_number=layer_number,
                    attention_dropout=config.dropout_p,
                    qkv_format=qkv_format,
                    attn_mask_type=attn_mask_type,
                )
                .cuda()
                .eval()
                for layer_number in range(1, num_layers + 1)
            ]
    return model


def generate_args(
    module: torch.nn.Module,
    config: ModelConfig,
    dtype: torch.dtype,
    qkv_format: str = "bshd",
    mode: str = "full_inputs",
):
    # full inputs used as reference
    if mode == "full_inputs":
        warmup = False
        shapes = []
        if module == "TransformerLayer":
            shapes.append(
                [config.total_requests, config.max_seqlen_kv, config.num_heads * config.head_dim_qk]
            )
        if module == "DotProductAttention":
            shapes.append(
                [config.total_requests, config.max_seqlen_kv, config.num_heads, config.head_dim_qk]
            )
            shapes.append(
                [
                    config.total_requests,
                    config.max_seqlen_kv,
                    config.num_gqa_groups,
                    config.head_dim_qk,
                ]
            )
            shapes.append(
                [
                    config.total_requests,
                    config.max_seqlen_kv,
                    config.num_gqa_groups,
                    config.head_dim_v,
                ]
            )
    # sample args used for cuda graph warmup
    elif mode == "sample_args":
        warmup = True
        shapes = []
        if qkv_format == "bshd":
            shape = [config.batch_size, config.max_ctx_len]
        if qkv_format == "sbhd":
            shape = [config.max_ctx_len, config.batch_size]
        if qkv_format == "thd":
            shape = [config.batch_size * config.max_ctx_len]
        if module == "TransformerLayer":
            shapes.append([*shape, config.num_heads * config.head_dim_qk])
        if module == "DotProductAttention":
            shapes.append([*shape, config.num_heads, config.head_dim_qk])
            shapes.append([*shape, config.num_gqa_groups, config.head_dim_qk])
            shapes.append([*shape, config.num_gqa_groups, config.head_dim_v])

    num_tensors = len(shapes)
    if warmup:
        return [
            torch.ones(
                *shapes[i],
                device="cuda",
                dtype=dtype,
            )
            for i in range(num_tensors)
        ]
    elif module == "TransformerLayer":
        return [
            0.01
            * torch.randint(
                -100,
                100,
                shapes[i],
                device="cuda",
                dtype=dtype,
            )
            for i in range(num_tensors)
        ]
    elif module == "DotProductAttention":
        return [
            0.1
            * torch.randn(
                *shapes[i],
                device="cuda",
                dtype=dtype,
            )
            for i in range(num_tensors)
        ]


def get_tols(config, module, backend, dtype):
    if module == "TransformerLayer":
        if config.head_dim_qk <= 128:
            tols = {
                torch.half: (5e-3, 5e-3),
                torch.bfloat16: (3.5e-2, 3.5e-2),
            }
        else:
            if backend in ("UnfusedAttention", "FlashAttention"):
                tols = {
                    torch.half: (1.6e-2, 1.6e-2),
                    torch.bfloat16: (1.2e-1, 1e-1),
                }
            else:
                # head_dim > 128 in fp16 is the worst case for accumulated rounding, and the
                # full-sequence vs incremental-KV-cache paths use different kernels/mask types.
                # On sm80 with older cuDNN the agreement grazes 1e-2 on a single element, so the
                # fp16 tolerance is widened slightly. Tolerances were originally calibrated on
                # Hopper/Blackwell + newer cuDNN.
                tols = {
                    torch.half: (1.5e-2, 1.5e-2),
                    torch.bfloat16: (8e-2, 7e-2),
                }
    if module == "DotProductAttention":
        tols = {
            torch.half: (1e-3, 1e-3),
            torch.bfloat16: (1e-2, 1e-3),
            torch.float8_e4m3fn: (2e-2, 3e-2),
        }
    return tols[dtype]


@pytest.mark.parametrize("dtype", param_types)
@pytest.mark.parametrize("model", model_configs_infer.keys())
@pytest.mark.parametrize("qkv_format", qkv_formats)
@pytest.mark.parametrize("is_paged", [False, True])
@pytest.mark.parametrize("backend", ["FusedAttention", "FlashAttention", "UnfusedAttention"])
@pytest.mark.parametrize("module", ["TransformerLayer", "DotProductAttention"])
@pytest.mark.parametrize("is_cuda_graph", [False, True])
@pytest.mark.parametrize("is_fp8", [False, True])
@torch.no_grad()
def test_kv_cache(dtype, model, qkv_format, is_paged, backend, module, is_cuda_graph, is_fp8):
    reset_rng_states()
    logger = logging.getLogger("test_kv_cache")
    fp8_recipe = recipe.DelayedScaling(
        margin=0,
        fp8_format=recipe.Format.HYBRID,
        amax_history_len=1,
        amax_compute_algo="most_recent",
        fp8_dpa=is_fp8,
        fp8_mha=False,
    )
    fp8_meta = {}
    fp8_meta["recipe"] = fp8_recipe

    config = model_configs_infer[model]
    num_layers = 2 if module == "TransformerLayer" else 1
    # flash-attn v2 requires page_size >= 256
    if backend == "FlashAttention" and not fa_utils.v3_is_installed:
        config_max_seqlen_q = config.max_seqlen_q
        config_max_seqlen_kv = config.max_seqlen_kv
        config.max_seqlen_q = 256
        config.max_seqlen_kv = 256

    # create a real-life simulation
    max_batch_size = config.batch_size
    page_size = None
    total_num_pages = None
    if is_paged:
        page_size = 256 if backend == "FlashAttention" and not fa_utils.v3_is_installed else 1
        config.max_seqlen_kv = round_up(config.max_seqlen_kv, page_size)
        total_num_pages = int(max_batch_size * config.max_seqlen_kv / page_size)
    else:
        config.max_seqlen_kv = round_up(config.max_seqlen_kv, 64)
    sim = Simulation(
        total_requests=config.total_requests,
        max_seq_len=config.max_seqlen_kv,
        max_ctx_len=config.max_ctx_len,
        max_batch_size=max_batch_size,
        poisson_rate=2,
    )
    sim.print_setup(logger)

    # initialize inference_params
    inference_params = InferenceParams(
        max_batch_size=max_batch_size,
        max_sequence_length=config.max_seqlen_kv,
        num_heads_kv=config.num_gqa_groups,
        head_dim_k=config.head_dim_qk,
        head_dim_v=config.head_dim_v,
        dtype=dtype,
        is_paged=is_paged,
        page_size=page_size,
        total_num_pages=total_num_pages,
        max_ctx_len=config.max_ctx_len,
        qkv_format=qkv_format,
    )
    if module == "DotProductAttention":
        for layer_number in range(1, num_layers + 1):
            inference_params.allocate_memory(layer_number)

    # figure out supported backends for both reference and inference models
    inference_params_qkv_format = "bshd"
    qkv_layout = qkv_format + "_" + "_".join([inference_params_qkv_format] * 2)
    if is_paged:
        qkv_layout = "paged_kv_" + qkv_layout
    inference_config = copy.deepcopy(config)
    inference_config.attn_mask_type = "padding_causal"
    inference_backends, _, _ = get_available_attention_backends(
        inference_config,
        qkv_dtype=dtype,
        qkv_layout=qkv_layout,
        pad_between_seqs=False,
        is_training=False,
        fp8=is_fp8,
        fp8_meta=fp8_meta,
        inference_params=inference_params,
    )
    reference_config = copy.deepcopy(config)
    reference_config.attn_mask_type = "causal"
    reference_config.batch_size = config.total_requests
    reference_config.max_seqlen_q = config.max_seqlen_kv
    reference_backends, _, _ = get_available_attention_backends(
        reference_config,
        qkv_dtype=dtype,
        qkv_layout="bshd_bshd_bshd",
        pad_between_seqs=False,
        is_training=False,
    )
    backend_index = ("FlashAttention", "FusedAttention", "UnfusedAttention").index(backend)
    for probe, supported in (
        ("inference", inference_backends),
        ("reference", reference_backends),
    ):
        if not supported[backend_index]:
            pytest.skip(f"{backend} backend is not supported for the {probe} config")
    os.environ["NVTE_FLASH_ATTN"] = str(int(backend == "FlashAttention"))
    os.environ["NVTE_FUSED_ATTN"] = str(int(backend == "FusedAttention"))
    os.environ["NVTE_UNFUSED_ATTN"] = str(int(backend == "UnfusedAttention"))
    if backend == "UnfusedAttention" and is_cuda_graph:
        pytest.skip("CUDA graph is not supported for UnfusedAttention backend")
    # TransformerLayer FP8 TN Gemm currently requires %8=0
    if is_fp8 and not (qkv_format == "thd" and module == "DotProductAttention"):
        pytest.skip("BSHD/SBHD <-> THD conversions for FP8 are not supported")

    # create full model
    logger.info("=== Generating all tokens at once ===")
    model = get_model(module, config, dtype, backend, qkv_format, num_layers, mode="reference")

    # generate data for all requests
    full_inputs = generate_args(module, config, dtype, qkv_format="bshd", mode="full_inputs")

    # generate reference results
    if module == "DotProductAttention":
        full_output = full_inputs
        for m in model:
            full_output = m(
                *full_output if isinstance(full_output, List) else full_output,
            )
    if module == "TransformerLayer":
        full_output = full_inputs
        for m in model:
            full_output = m(
                full_output[0] if isinstance(full_output, List) else full_output,
            )

    # create inference model
    logger.info("=== Generating one token at a time ===")
    model = get_model(
        module,
        config,
        dtype,
        backend,
        qkv_format,
        num_layers,
        mode="inference",
        is_fp8=is_fp8,
    )

    # graph the model if necessary
    if is_cuda_graph:
        t_seq_ids = torch.range(0, max_batch_size, dtype=torch.int32, device="cpu")
        step_lens = config.max_ctx_len * torch.ones(max_batch_size, dtype=torch.int32, device="cpu")
        step_dict = OrderedDict(zip(t_seq_ids.tolist(), step_lens.tolist()))
        inference_params.pre_step(step_dict)

        sample_args = generate_args(
            module, config, dtype, qkv_format=qkv_format, mode="sample_args"
        )
        sample_kwargs = {}
        sample_kwargs["cu_seqlens_q"] = torch.linspace(
            0,
            config.batch_size * config.max_ctx_len,
            steps=config.batch_size + 1,
            device="cuda",
            dtype=torch.int32,
        )
        sample_kwargs["cu_seqlens_kv"] = torch.linspace(
            0,
            config.batch_size * config.max_ctx_len,
            steps=config.batch_size + 1,
            device="cuda",
            dtype=torch.int32,
        )
        sample_kwargs["inference_params"] = inference_params
        sample_kwargs["max_seqlen_q"] = config.max_ctx_len
        sample_kwargs["max_seqlen_kv"] = config.max_seqlen_kv

        model = [
            make_graphed_callables(
                model[i],
                sample_args,
                num_warmup_iters=10,
                enabled=is_fp8,
                sample_kwargs=sample_kwargs,
                recipe=fp8_recipe,
            )
            for i in range(num_layers)
        ]

        sim.reset()
        inference_params.reset()
        step_dict = OrderedDict()

    # simulate step by step
    # t-1: ...
    #      compute for seq_ids = [0, 1, 2], ctx_lens = [5, 2, 3], gen_lens = [2, 9, 4],
    #              batch_size = 3, step_lens = [1, 1, 1]
    #      increase counter for gen_lens = [3, 10, 5]
    # t:   detect seq 1 is finished since expected_gen_lens = [12, 10, 15]
    #      add two new seqs 3 and 4, with ctx lens 10 and 11
    #      compute for seq_ids = [0, 2, 3, 4], ctx_lens = [5, 3, 10, 11], gen_lens = [3, 5, 0, 0],
    #              batch_size = 4, step_lens = [1, 1, 10, 11]
    #      increase counter for gen_lens = [3, 5, 1, 1]
    max_tokens = config.batch_size * config.max_ctx_len
    while True:
        # prepare batch for the current step
        dynamic_fill = True  # inference_params.is_paged
        sim.step(dynamic_fill=dynamic_fill)
        sim.print_step(logger)

        if sim.t_batch_size == 0:
            # all sequences are finished
            if sim.t > sim.last_arrival:
                sim.serving_times = sim.arrival_times + sim.request_delays
                sim.complete_times = sim.serving_times + sim.gen_lens
                break
            # not finished; run next iteration
            else:
                sim.t += 1
                continue

        # create incremental input
        batch_size = max_batch_size if is_cuda_graph else sim.t_batch_size
        max_seqlen_q = sim.max_ctx_len if is_cuda_graph else max(sim.step_lens).item()
        num_tensors = len(full_inputs)
        if qkv_format == "thd":
            incremental_inputs = []
            for i in range(num_tensors):
                inp = full_inputs[i]
                inc_inp = torch.Tensor().to(dtype=dtype, device="cuda")
                for i, seq in enumerate(sim.t_seq_ids):
                    start = (sim.t_total_lens[i] - sim.step_lens[i]).item()
                    end = sim.t_total_lens[i].item()
                    inc_inp = torch.cat([inc_inp, inp[seq, start:end]], dim=0)
                if is_cuda_graph:
                    inc_inp = torch.cat(
                        [
                            inc_inp,
                            torch.zeros(
                                max_tokens - sum(sim.step_lens),
                                *inp.shape[2:],
                                dtype=dtype,
                                device=inc_inp.device,
                            ),
                        ],
                        dim=0,
                    )
                incremental_inputs.append(inc_inp)
        else:
            incremental_inputs = []
            for i in range(num_tensors):
                inp = full_inputs[i]
                inc_inp = torch.zeros(
                    batch_size,
                    max_seqlen_q,
                    *inp.shape[2:],
                    dtype=dtype,
                    device="cuda",
                )
                for i, seq in enumerate(sim.t_seq_ids):
                    start = (sim.t_total_lens[i] - sim.step_lens[i]).item()
                    end = sim.t_total_lens[i].item()
                    inc_inp[i, : sim.step_lens[i], :] = inp[seq, start:end]
                if qkv_format == "sbhd":
                    inc_inp = inc_inp.transpose(0, 1).contiguous()
                incremental_inputs.append(inc_inp)

        # run step
        batch_size = max_batch_size if is_cuda_graph else sim.t_batch_size
        cu_seqlens_q = torch.zeros(batch_size + 1, dtype=torch.int32, device="cuda")
        cu_seqlens_q[1 : sim.t_batch_size + 1] = torch.cumsum(sim.step_lens, dim=0)
        cu_seqlens_kv = cu_seqlens_q.clone()
        step_dict = OrderedDict(zip(sim.t_seq_ids.tolist(), sim.step_lens.tolist()))
        inference_params.pre_step(step_dict)
        if inference_params.is_paged:
            inference_params.cache_manager.print_cache()
        incremental_output = incremental_inputs
        with autocast(enabled=is_fp8, recipe=fp8_recipe):
            for m in model:
                incremental_output = m(
                    *incremental_output,
                    cu_seqlens_q=cu_seqlens_q,
                    cu_seqlens_kv=cu_seqlens_kv,
                    inference_params=inference_params,
                    max_seqlen_q=max_seqlen_q,
                    max_seqlen_kv=config.max_seqlen_kv,
                )
                incremental_output = [incremental_output]
        incremental_output = incremental_output[0]

        # compare results
        atol, rtol = get_tols(
            config, module, backend, dtype=dtype if not is_fp8 else torch.float8_e4m3fn
        )
        for i, seq in enumerate(sim.t_seq_ids):
            token_index = sim.step_lens[i] - 1
            if qkv_format == "bshd":
                torch.testing.assert_close(
                    full_output[seq, sim.t_total_lens[i] - 1, :],
                    incremental_output[i, sim.step_lens[i] - 1, :],
                    atol=atol,
                    rtol=rtol,
                )
            if qkv_format == "sbhd":
                torch.testing.assert_close(
                    full_output[seq, sim.t_total_lens[i] - 1, :],
                    incremental_output[sim.step_lens[i] - 1, i, :],
                    atol=atol,
                    rtol=rtol,
                )
            if qkv_format == "thd":
                torch.testing.assert_close(
                    full_output[seq, sim.t_total_lens[i] - 1, :],
                    incremental_output[cu_seqlens_q[i + 1] - 1, :],
                    atol=atol,
                    rtol=rtol,
                )

        sim.t += 1
        sim.t_gen_lens = sim.t_gen_lens + 1

    # last value in complete_times should be equal to sim.t
    sim.serving_times = sim.arrival_times + sim.request_delays
    sim.complete_times = sim.serving_times + sim.gen_lens
    sim.print_summary(logger)

    if backend == "FlashAttention" and not fa_utils.v3_is_installed:
        config.max_seqlen_q = config_max_seqlen_q
        config.max_seqlen_kv = config_max_seqlen_kv


@pytest.fixture
def _release_cuda_cache():
    yield
    torch.cuda.empty_cache()


def _skip_unless_free_cuda_mem(min_gib: float):
    torch.cuda.empty_cache()
    free_bytes, _ = torch.cuda.mem_get_info()
    if free_bytes < int(min_gib * 1024**3):
        pytest.skip(
            f"Requires >= {min_gib:.1f} GiB free CUDA memory, got {free_bytes / 1024**3:.2f} GiB"
        )


@pytest.mark.parametrize(
    "b,s,h,d",
    [
        # Multi-sequence: (b - 1) * s * h * d == 2**31 -> overflows starting offsets
        (5, 131072, 32, 128),
        # Single-sequence: s * h * d == 2**31 + 4096 -> overflows num_elts & copy loop counter
        (1, 524289, 32, 128),
    ],
)
@torch.no_grad()
def test_convert_bshd_thd_int64_offsets(b: int, s: int, h: int, d: int, _release_cuda_cache):
    """Regression test for int32 overflow in convert_bshd_to_thd / convert_thd_to_bshd."""
    import transformer_engine_torch as tex

    _skip_unless_free_cuda_mem(11.0)
    cu_seqlens = torch.tensor([i * s for i in range(b + 1)], dtype=torch.int32, device="cuda")
    bshd = torch.zeros((b, s, h, d), dtype=torch.bfloat16, device="cuda")
    bshd[0, 0, 0, 0] = 2.5
    bshd[-1, -1, -1, -1] = 1.5

    thd = tex.convert_bshd_to_thd(bshd, cu_seqlens, b * s)
    torch.cuda.synchronize()
    assert thd[0, 0, 0].item() == 2.5
    assert thd[-1, -1, -1].item() == 1.5
    assert thd[-2, -1, -1].item() == 0.0
    del bshd

    bshd_back = tex.convert_thd_to_bshd(thd, cu_seqlens, b, s)
    torch.cuda.synchronize()
    assert bshd_back[0, 0, 0, 0].item() == 2.5
    assert bshd_back[-1, -1, -1, -1].item() == 1.5
    assert bshd_back[-1, -2, -1, -1].item() == 0.0


@torch.no_grad()
def test_copy_to_kv_cache_grid_y_limit():
    """Regression test for gridDim.y > 65535 launch failure in copy_to_kv_cache."""
    import transformer_engine_torch as tex

    b, max_seq_len, h_kv, d_k, d_v = 1, 70000, 1, 8, 8
    k_cache = torch.zeros((b, max_seq_len, h_kv, d_k), dtype=torch.bfloat16, device="cuda")
    v_cache = torch.zeros((b, max_seq_len, h_kv, d_v), dtype=torch.bfloat16, device="cuda")
    new_k = torch.zeros((b, max_seq_len, h_kv, d_k), dtype=torch.bfloat16, device="cuda")
    new_v = torch.zeros((b, max_seq_len, h_kv, d_v), dtype=torch.bfloat16, device="cuda")
    new_k[0, 0, 0, 0] = 1.5
    new_k[0, 65535, 0, -1] = 3.0
    new_k[0, -1, 0, -1] = 7.0
    new_v[0, -1, 0, -1] = 9.0

    cu_lens = torch.tensor([0, max_seq_len], dtype=torch.int32, device="cuda")
    page_table = torch.tensor([0], dtype=torch.int32, device="cuda")

    tex.copy_to_kv_cache(
        new_k,
        new_v,
        k_cache,
        v_cache,
        page_table,
        cu_lens,
        cu_lens,
        QKVFormat["bshd"],
        b,
        max_seq_len,
        max_seq_len,
        1,
        True,
    )
    torch.cuda.synchronize()
    assert torch.equal(k_cache, new_k)
    assert torch.equal(v_cache, new_v)


@pytest.mark.parametrize("qkv_format", ["bshd", "sbhd", "thd"])
@pytest.mark.parametrize("is_non_paged", [True, False])
@torch.no_grad()
def test_copy_to_kv_cache_int64_offsets(qkv_format: str, is_non_paged: bool, _release_cuda_cache):
    """Regression test for int32 offset overflow in copy_to_kv_cache & reindex_kv_cache."""
    import transformer_engine_torch as tex

    _skip_unless_free_cuda_mem(10.0)
    b, max_seq_len, h_kv, d_k, d_v = 5, 131072, 32, 128, 1
    # k_cache has 5 * 131072 * 32 * 128 = 2,684,354,560 elems (> 2**31); d_v=1 keeps VRAM ~5.0 GiB
    k_cache = torch.zeros((b, max_seq_len, h_kv, d_k), dtype=torch.bfloat16, device="cuda")
    v_cache = torch.zeros((b, max_seq_len, h_kv, d_v), dtype=torch.bfloat16, device="cuda")
    k_cache[4, 0, 0, 0] = 2.0

    cu_new_lens = torch.arange(b + 1, dtype=torch.int32, device="cuda")
    cu_cached_lens = torch.tensor(
        [i * max_seq_len for i in range(b + 1)], dtype=torch.int32, device="cuda"
    )
    if is_non_paged:
        page_table = torch.tensor([4, 0, 1, 2, 3], dtype=torch.int32, device="cuda")
        max_pages_per_seq = 1
    else:
        page_table = torch.tensor([[4], [3], [2], [1], [0]], dtype=torch.int32, device="cuda")
        max_pages_per_seq = 1

    if qkv_format == "bshd":
        new_k = torch.zeros((b, 1, h_kv, d_k), dtype=torch.bfloat16, device="cuda")
        new_v = torch.zeros((b, 1, h_kv, d_v), dtype=torch.bfloat16, device="cuda")
        new_k[0, 0, -1, -1] = 5.0
        new_v[0, 0, -1, -1] = 6.0
        new_k[4, 0, -1, -1] = 3.0
        new_v[4, 0, -1, -1] = 4.0
    elif qkv_format == "sbhd":
        new_k = torch.zeros((1, b, h_kv, d_k), dtype=torch.bfloat16, device="cuda")
        new_v = torch.zeros((1, b, h_kv, d_v), dtype=torch.bfloat16, device="cuda")
        new_k[0, 0, -1, -1] = 5.0
        new_v[0, 0, -1, -1] = 6.0
        new_k[0, 4, -1, -1] = 3.0
        new_v[0, 4, -1, -1] = 4.0
    else:
        new_k = torch.zeros((b, h_kv, d_k), dtype=torch.bfloat16, device="cuda")
        new_v = torch.zeros((b, h_kv, d_v), dtype=torch.bfloat16, device="cuda")
        new_k[0, -1, -1] = 5.0
        new_v[0, -1, -1] = 6.0
        new_k[4, -1, -1] = 3.0
        new_v[4, -1, -1] = 4.0

    tex.copy_to_kv_cache(
        new_k,
        new_v,
        k_cache,
        v_cache,
        page_table,
        cu_new_lens,
        cu_cached_lens,
        QKVFormat[qkv_format],
        b,
        1,
        max_seq_len,
        max_pages_per_seq,
        is_non_paged,
    )
    torch.cuda.synchronize()
    if is_non_paged:
        assert k_cache[0, 0, 0, 0].item() == 2.0
        assert k_cache[4, max_seq_len - 1, -1, -1].item() == 3.0
        assert v_cache[4, max_seq_len - 1, -1, -1].item() == 4.0
    else:
        # Paged: batch 0 maps to page 4 (offset >= 2**31); batch 4 maps to page 0
        assert k_cache[4, max_seq_len - 1, -1, -1].item() == 5.0
        assert v_cache[4, max_seq_len - 1, -1, -1].item() == 6.0
        assert k_cache[0, max_seq_len - 1, -1, -1].item() == 3.0
        assert v_cache[0, max_seq_len - 1, -1, -1].item() == 4.0


@pytest.mark.parametrize("qkv_format", ["bshd", "sbhd", "thd"])
@torch.no_grad()
def test_copy_to_kv_cache_int64_input_offsets(qkv_format: str, _release_cuda_cache):
    """Regression test for int32 overflow in source (new_k/new_v) offsets during long prefill."""
    import transformer_engine_torch as tex

    _skip_unless_free_cuda_mem(10.0)
    b, max_seq_len, h_kv, d_k, d_v = 2, 262145, 32, 128, 1
    # new_k and k_cache each have 2 * 262145 * 32 * 128 = 2**31 + 8192 elems (~4.0 GiB each in BF16)
    k_cache = torch.zeros((b, max_seq_len, h_kv, d_k), dtype=torch.bfloat16, device="cuda")
    v_cache = torch.zeros((b, max_seq_len, h_kv, d_v), dtype=torch.bfloat16, device="cuda")

    cu_lens = torch.tensor([0, max_seq_len, b * max_seq_len], dtype=torch.int32, device="cuda")
    # Swap pages so batch 1 (source offset > 2**31 in all formats) writes to page 0
    # (cache offset < 2**31), isolating source-offset overflow from cache-offset overflow.
    page_table = torch.tensor([[1], [0]], dtype=torch.int32, device="cuda")

    if qkv_format == "bshd":
        new_k = torch.zeros((b, max_seq_len, h_kv, d_k), dtype=torch.bfloat16, device="cuda")
        new_v = torch.zeros((b, max_seq_len, h_kv, d_v), dtype=torch.bfloat16, device="cuda")
        new_k[0, -1, -1, -1] = 5.5
        new_v[0, -1, -1, -1] = 6.5
        new_k[1, -1, -1, -1] = 7.5
        new_v[1, -1, -1, -1] = 8.5
    elif qkv_format == "sbhd":
        new_k = torch.zeros((max_seq_len, b, h_kv, d_k), dtype=torch.bfloat16, device="cuda")
        new_v = torch.zeros((max_seq_len, b, h_kv, d_v), dtype=torch.bfloat16, device="cuda")
        new_k[-1, 0, -1, -1] = 5.5
        new_v[-1, 0, -1, -1] = 6.5
        new_k[-1, 1, -1, -1] = 7.5
        new_v[-1, 1, -1, -1] = 8.5
    else:
        new_k = torch.zeros((b * max_seq_len, h_kv, d_k), dtype=torch.bfloat16, device="cuda")
        new_v = torch.zeros((b * max_seq_len, h_kv, d_v), dtype=torch.bfloat16, device="cuda")
        new_k[max_seq_len - 1, -1, -1] = 5.5
        new_v[max_seq_len - 1, -1, -1] = 6.5
        new_k[-1, -1, -1] = 7.5
        new_v[-1, -1, -1] = 8.5

    tex.copy_to_kv_cache(
        new_k,
        new_v,
        k_cache,
        v_cache,
        page_table,
        cu_lens,
        cu_lens,
        QKVFormat[qkv_format],
        b,
        max_seq_len,
        max_seq_len,
        1,
        False,
    )
    torch.cuda.synchronize()
    assert k_cache[0, -1, -1, -1].item() == 7.5
    assert v_cache[0, -1, -1, -1].item() == 8.5
    assert k_cache[0, -2, -1, -1].item() == 0.0
    assert k_cache[1, -1, -1, -1].item() == 5.5
    assert v_cache[1, -1, -1, -1].item() == 6.5
    assert k_cache[1, -2, -1, -1].item() == 0.0
