# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.
"""Multi-process PyTorch EP tests, launched via torchrun (one process per GPU)."""

from contextlib import nullcontext
from dataclasses import replace
import itertools
import os
import sys
import unittest
from unittest import mock

import numpy as np
import torch
import torch.distributed as dist

from ep_reference import BlockScaledTensor, MoeEpReference, MoeFormat, quantize_blockwise
import transformer_engine.pytorch as te
from transformer_engine.pytorch import ops as te_ops
from transformer_engine.common.recipe import MXFP8BlockScaling, NVFP4BlockScaling
from transformer_engine.pytorch.ep import (
    EpBuffer,
    EpConfig,
    EpSmConfig,
    ep_bootstrap,
    ep_finalize,
    get_ep_drop_on_overflow,
    get_ep_group,
    ep_prepare,
    ep_dispatch,
    ep_combine,
    symm_mem_alloc,
    release_symm_mem_pool,
    is_symm_backed,
    _ep_combine_raw,
    _ep_dispatch_raw,
)
from transformer_engine.pytorch.tensor.mxfp8_tensor import MXFP8Tensor
import transformer_engine_torch as tex

ZERO_COPY = os.environ.get("NVTE_EP_ZERO_COPY", "0") == "1"
EAGER = os.environ.get("NVTE_EP_EAGER", "0") == "1"
OVERFLOW = os.environ.get("NVTE_EP_OVERFLOW", "0") == "1"
# Deterministic routing-weight gradient reduction, set at ep_bootstrap.
DETERMINISTIC = os.environ.get("NVTE_EP_DETERMINISTIC", "0") == "1"
# Fused prepare+dispatch (caller-supplied recv buffers) is opt-in on the C++ side; the tests
# that exercise it only run when the same env var is set so they match the active dispatch path.
FUSED_COUNT = os.environ.get("NVTE_EP_FUSED_PREPARE_DISPATCH", "0") == "1"
# Overlapped MoE ops (ep_gemm.h): only the tests marked _overlap_test run, with NVTE_EP_MXFP8_PASS.
OVERLAP = os.environ.get("NVTE_EP_OVERLAP", "0") == "1"
if not OVERLAP:
    # The other passes keep the MoE ops unfused, which the fuser rejects while the overlap is on.
    os.environ.pop("NVTE_MOE_OVERLAP", None)
# Per-expert alignment of the overlap tests: the overlap GEMMs take 256 only.
OVERLAP_ALIGNMENT = 256


# SM 10.7 has no BF16 grouped MLP fusion, so there the BF16 unfused ops never fuse into it.
UNFUSED_BF16_MLP_REFERENCE = torch.cuda.is_available() and torch.cuda.get_device_capability() == (
    10,
    7,
)

# High-precision dtype pass: exercises fp16/fp32 payloads (in addition to bf16). The EP group is
# bootstrapped with the widest dtype so every payload fits the staging buffers.
DTYPE_PASS = os.environ.get("NVTE_EP_DTYPE_PASS", "0") == "1"
_DTYPE_BY_NAME = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
}
MAX_TOKEN_DTYPE = _DTYPE_BY_NAME[os.environ.get("NVTE_EP_MAX_TOKEN_DTYPE", "bfloat16")]

NUM_LOCAL_EXPERTS = 2
# MXFP8 dispatch needs HIDDEN_DIM % 512 == 0 and TOKENS_PER_RANK % 32 == 0. Defaults
# satisfy both so the MXFP8 tests run by default; override via NVTE_EP_HIDDEN_DIM /
# NVTE_EP_TOKENS_PER_RANK.
HIDDEN_DIM = int(os.environ.get("NVTE_EP_HIDDEN_DIM", "512"))
TOP_K = 2
TOKENS_PER_RANK = int(os.environ.get("NVTE_EP_TOKENS_PER_RANK", "32"))
OVERLAP_COMM_SMS = 16  # SMs the dispatch keeps; the overlapped GEMM runs on the rest
# SMs of the forward dispatch, forward combine, backward dispatch and backward combine
# (NVTE_EP_COMM_SMS=12,20,24,16); 0 inherits as ep_bootstrap documents.
COMM_SMS = tuple(int(sms) for sms in os.environ.get("NVTE_EP_COMM_SMS", "0,0,0,0").split(","))
RESERVED_SMS = int(os.environ.get("NVTE_EP_RESERVED_SMS", "0"))
if len(COMM_SMS) != 4:
    raise ValueError(f"NVTE_EP_COMM_SMS needs 4 comma-separated counts, got {COMM_SMS}")
# Hidden columns per combine flag of the overlapped ops (NVTE_EP_OVERLAP_CONFIG); 0 is automatic.
COMBINE_CHUNK_HIDDEN = int(os.environ.get("NVTE_EP_OVERLAP_CONFIG", "0"))
# NCCL EP SM-count variable set at ep_bootstrap, which the overlapped ops reject.
DISPATCH_SMS_ENV = os.environ.get("NCCL_EP_DISPATCH_SMS")


def _zero_copy_test_include(fn):
    """Mark a test to also run in the zero-copy pass; others skip there."""
    fn._zero_copy_test_include = True
    return fn


def _eager_test_include(fn):
    """Mark a test to run in the eager pass; others skip there."""
    fn._eager_test_include = True
    return fn


def _overflow_test_include(fn):
    """Mark a test to run in the overflow (drop-on-overflow) pass; others skip there."""
    fn._overflow_test_include = True
    return fn


def _highprec_test(fn):
    """Mark a test that sweeps high-precision payload dtypes; runs only in the dtype pass."""
    fn._highprec_test = True
    return fn


# Grouped MLP fusion needs a per-expert alignment of 256, but the EP backend caches a single
# alignment per process, so alignment=256 tests cannot share a process with the alignment=0 tests.
# They run in a dedicated pass (NVTE_EP_MXFP8_PASS=1) instead.
MXFP8_PASS = os.environ.get("NVTE_EP_MXFP8_PASS", "0") == "1"


def _mxfp8_align_test(fn):
    """Mark a test that dispatches with alignment=256; runs only in the MXFP8 pass."""
    fn._mxfp8_align_test = True
    return fn


def _overlap_test(fn):
    """Mark a test of the overlapped MoE ops; it runs only in the overlap pass."""
    fn._overlap_test = True
    return fn


def _overlap_recipes():
    """Recipes of the overlap tests: BF16, and MXFP8 where the shapes allow FusedMoE to take it."""
    mxfp8 = HIDDEN_DIM % 512 == 0 and TOKENS_PER_RANK % 32 == 0
    return [None] + ([MXFP8BlockScaling()] if mxfp8 else [])


class _StageToSymm(torch.autograd.Function):
    """Identity op that stages ``src`` into a symm-mem buffer; grad passes through.
    Lets a test feed a symm-mem-backed, autograd-tracked tensor into ep_combine.
    """

    @staticmethod
    def forward(ctx, src, symm_buf):  # type: ignore[override]
        symm_buf.copy_(src)
        return symm_buf

    @staticmethod
    def backward(ctx, g):  # type: ignore[override]
        return g, None


class _GradToSymm(torch.autograd.Function):
    """Identity fwd; bwd stages the upstream grad into a symm-mem buffer and
    returns it, so the next backward (dispatch_bwd) receives a symm-window grad
    input — which zero-copy ncclEpCombine requires.
    """

    @staticmethod
    def forward(ctx, x, symm_buf):  # type: ignore[override]
        ctx.symm_buf = symm_buf
        return x

    @staticmethod
    def backward(ctx, g):  # type: ignore[override]
        ctx.symm_buf.copy_(g)
        return ctx.symm_buf, None


def _device_sm() -> int:
    major, minor = torch.cuda.get_device_capability()
    return major * 10 + minor


def _build_ep_group():
    """EP group spanning all ranks of the default PG."""
    world_pg = dist.distributed_c10d._get_default_group()
    ranks = list(range(world_pg.size()))
    return dist.new_group(ranks=ranks, backend="nccl")


def _assert_close_in_norm(actual, expected, rtol):
    """``actual`` is within ``rtol`` of ``expected`` in norm, per expert of a grouped weight."""
    assert actual.shape == expected.shape, (actual.shape, expected.shape)
    assert actual.dtype == expected.dtype, (actual.dtype, expected.dtype)
    rows = expected.shape[0] if expected.dim() == 3 else 1
    actual = actual.float().reshape(rows, -1)
    expected = expected.float().reshape(rows, -1)
    err, ref = (actual - expected).norm(dim=1), expected.norm(dim=1)
    if not bool((err <= rtol * ref).all()):
        raise AssertionError(f"error norms {err.tolist()} exceed {rtol} x {ref.tolist()}")


def _make_identity_inputs(rank, ep_size, device="cuda", dtype=torch.bfloat16):
    """Per-rank identity routing + uniform weights so combine matches tokens."""
    T = TOKENS_PER_RANK
    E = ep_size * NUM_LOCAL_EXPERTS
    topk_idx = np.empty((T, TOP_K), dtype=np.int64)
    base = rank * T
    for t in range(T):
        for k in range(TOP_K):
            topk_idx[t, k] = ((base + t) * TOP_K + k) % E
    tokens_np = np.linspace(
        0.1 + rank * 0.01, 0.9 + rank * 0.01, T * HIDDEN_DIM, dtype=np.float32
    ).reshape(T, HIDDEN_DIM)
    topk_weights = np.full((T, TOP_K), 1.0 / TOP_K, dtype=np.float32)
    return (
        torch.from_numpy(topk_idx).to(device),
        torch.from_numpy(tokens_np).to(device=device, dtype=dtype),
        torch.from_numpy(topk_weights).to(device),
    )


def _make_moe_inputs(rank, ep_size, device="cuda"):
    """Deterministic BF16 activations and FP32 top-k router weights."""
    generator = torch.Generator(device=device)
    generator.manual_seed(2026 + rank)
    tokens = (
        torch.randn(
            TOKENS_PER_RANK,
            HIDDEN_DIM,
            generator=generator,
            dtype=torch.float32,
            device=device,
        )
        * 0.25
    ).to(torch.bfloat16)
    router_logits = torch.randn(
        TOKENS_PER_RANK,
        ep_size * NUM_LOCAL_EXPERTS,
        generator=generator,
        dtype=torch.float32,
        device=device,
    )
    topk_logits, topk_idx = torch.topk(router_logits, TOP_K, dim=-1)
    return topk_idx, tokens, torch.softmax(topk_logits, dim=-1)


def _make_skewed_routing(rank, ep_size, device="cuda"):
    """Routing whose per-expert and per-rank totals differ from the identity routing's uniform
    distribution: every token's first top-k slot lands on this rank's own expert. A replay that
    reuses stale counts from an identity-routed capture would then fail the count comparison."""
    T = TOKENS_PER_RANK
    E = ep_size * NUM_LOCAL_EXPERTS
    topk_idx = np.empty((T, TOP_K), dtype=np.int64)
    for t in range(T):
        topk_idx[t, 0] = rank % E
        for k in range(1, TOP_K):
            topk_idx[t, k] = (rank % E + t * TOP_K + k) % E
    return torch.from_numpy(topk_idx).to(device)


def _degroup_mxfp8(recv_grouped, valid_counts=None):
    """Dequantize a per-expert MXFP8 GroupedTensor to a dense tensor in expert-major order.
    With ``valid_counts`` keep only the first ``valid_counts[e]`` rows of each padded expert
    slot; otherwise return every (padded) row."""
    parts = recv_grouped.split_into_quantized_tensors()
    if valid_counts is None:
        return torch.cat([p.dequantize() for p in parts], dim=0)
    return torch.cat([p.dequantize()[:v] for p, v in zip(parts, valid_counts)], dim=0)


class _Cfg:
    rank: int
    world_size: int
    ep_size: int
    num_experts: int
    recv_capacity_per_rank: int
    device: torch.device


def _make_cfg() -> _Cfg:
    cfg = _Cfg()
    cfg.rank = dist.get_rank()
    cfg.world_size = dist.get_world_size()
    cfg.ep_size = cfg.world_size
    cfg.num_experts = NUM_LOCAL_EXPERTS * cfg.ep_size
    T = TOKENS_PER_RANK
    active = min(cfg.num_experts, T * cfg.ep_size * TOP_K)
    overconc = cfg.num_experts // active
    cfg.recv_capacity_per_rank = NUM_LOCAL_EXPERTS * max(T * cfg.ep_size * TOP_K, 16) * overconc * 2
    if OVERFLOW:
        # Undersize recv capacity so identity routing overflows a rank's budget;
        # HT requires capacity >= max_tokens_per_rank. Each expert pads to 256 rows, so one slab
        # fits and the second overflows.
        cfg.recv_capacity_per_rank = 256 if OVERLAP else TOKENS_PER_RANK
    cfg.device = torch.device("cuda", torch.cuda.current_device())
    return cfg


class _EpTestCase(unittest.TestCase):
    """Shared NCCL EP process state and pass selection."""

    cfg: _Cfg
    ep_group: dist.ProcessGroup
    # Why this pass's EP group could not be created, if so; every test class then skips.
    bootstrap_skip = None

    @classmethod
    def setUpClass(cls):
        # unittest invokes this fixture for each concrete subclass, but EP is process-global.
        if hasattr(_EpTestCase, "cfg"):
            if _EpTestCase.bootstrap_skip:
                raise unittest.SkipTest(_EpTestCase.bootstrap_skip)
            return
        if _device_sm() < 90:
            raise unittest.SkipTest(f"NCCL EP requires SM>=90 (got SM{_device_sm()})")
        _EpTestCase.cfg = _make_cfg()
        _EpTestCase.ep_group = _build_ep_group()
        # max_num_sms and sm_config are mutually exclusive: pass explicit per-call budgets when
        # NVTE_EP_COMM_SMS is set, else the single max_num_sms cap for the overlap.
        sm_config = (
            (EpSmConfig(*COMM_SMS) if any(COMM_SMS) else EpSmConfig())
            if (any(COMM_SMS) or RESERVED_SMS)
            else None
        )
        if sm_config is not None:
            sm_config.reserved_sms = RESERVED_SMS
        try:
            ep_bootstrap(
                cls.ep_group,
                num_experts=cls.cfg.num_experts,
                max_tokens_per_rank=TOKENS_PER_RANK,
                hidden_dim=HIDDEN_DIM,
                num_topk=TOP_K,
                # Omit recv_capacity_per_rank to select eager mode.
                recv_capacity_per_rank=None if EAGER else cls.cfg.recv_capacity_per_rank,
                zero_copy=ZERO_COPY,
                drop_on_overflow=OVERFLOW,
                max_num_sms=(OVERLAP_COMM_SMS if OVERLAP and sm_config is None else 0),
                sm_config=sm_config,
                deterministic=DETERMINISTIC,
                max_token_dtype=MAX_TOKEN_DTYPE,
            )
        except RuntimeError as err:
            # A backward count other than the forward one needs NCCL EP backward budgets.
            if "built against an NCCL EP with dispatch_bwd_num_sms" not in str(err):
                raise
            _EpTestCase.bootstrap_skip = "NCCL EP has no backward SM budgets"
            raise unittest.SkipTest(_EpTestCase.bootstrap_skip) from err
        # An overlap pass must actually run the fused ops; if the environment cannot, fail loudly
        # here rather than let every fused test skip and the pass pass with no coverage.
        if OVERLAP:
            from transformer_engine.pytorch.ops.fused import moe_overlap

            if not moe_overlap.FusedMoE.is_supported():
                raise RuntimeError(
                    "the overlap pass requires FusedMoE support (SM 10.0, 10.3 or 10.7,"
                    " NVTE_MOE_OVERLAP=1 and nvidia-cudnn-frontend 1.35.1 or newer)"
                )

    def setUp(self):
        # High-precision dtype tests run only in the dtype pass (bootstrapped with a wide
        # max_token_dtype); everything else skips there and they skip outside it.
        is_highprec = getattr(getattr(self, self._testMethodName), "_highprec_test", False)
        if DTYPE_PASS and not is_highprec:
            self.skipTest("only high-precision dtype tests run in the dtype pass")
        if not DTYPE_PASS and is_highprec:
            self.skipTest("high-precision dtype tests run in the dedicated dtype pass")
        # alignment=256 MXFP8 tests run only in the dedicated MXFP8 pass; everything else skips
        # there (and the MXFP8 tests skip outside it) since the backend pins one alignment/process.
        is_mxfp8_align = getattr(getattr(self, self._testMethodName), "_mxfp8_align_test", False)
        is_overlap = getattr(getattr(self, self._testMethodName), "_overlap_test", False)
        if OVERLAP != is_overlap:
            self.skipTest("overlapped MoE tests run only in the overlap pass")
        if MXFP8_PASS and not is_mxfp8_align:
            self.skipTest("only alignment=256 MXFP8 tests run in the MXFP8 pass")
        if not MXFP8_PASS and is_mxfp8_align:
            self.skipTest("alignment=256 MXFP8 tests run in the dedicated MXFP8 pass")
        # MXFP8 quantization requires Blackwell (SM 10.0) or newer; the BF16 overlap tests do not.
        if is_mxfp8_align and not is_overlap and torch.cuda.get_device_capability() < (10, 0):
            self.skipTest("MXFP8 EP tests require Blackwell (SM 10.0) or newer")
        # Only the zero-copy-capable tests run in the zero-copy pass.
        if ZERO_COPY and not getattr(
            getattr(self, self._testMethodName), "_zero_copy_test_include", False
        ):
            self.skipTest("not exercised in zero-copy mode")
        # Only the eager-capable tests run in the eager pass.
        if EAGER and not getattr(getattr(self, self._testMethodName), "_eager_test_include", False):
            self.skipTest("not exercised in eager mode")
        # Only the overflow-capable tests run in the overflow pass.
        if OVERFLOW and not getattr(
            getattr(self, self._testMethodName), "_overflow_test_include", False
        ):
            self.skipTest("not exercised in overflow mode")

    def _make_config(
        self,
        alignment=0,
        top_k=TOP_K,
        dispatch_fwd_quant_recipe=None,
        combine_bwd_quant_recipe=None,
        combine_chunk_hidden=0,
        payload_dtype=torch.bfloat16,
    ):
        # Primitive/count/overflow tests explicitly cover the unpadded path.
        # The MXFP8 pass overrides this with alignment=256 for grouped MLP fusion.
        return EpConfig(
            top_k=top_k,
            max_tokens_per_rank=TOKENS_PER_RANK,
            hidden_dim=HIDDEN_DIM,
            num_local_experts=NUM_LOCAL_EXPERTS,
            recv_capacity_per_rank=None if EAGER else self.cfg.recv_capacity_per_rank,
            ep_group=self.ep_group,
            alignment=alignment,
            payload_dtype=payload_dtype,
            zero_copy=ZERO_COPY,
            drop_on_overflow=OVERFLOW,
            dispatch_fwd_quant_recipe=dispatch_fwd_quant_recipe,
            combine_bwd_quant_recipe=combine_bwd_quant_recipe,
            combine_chunk_hidden=combine_chunk_hidden,
        )

    def _overlap_config(self, recipe=None):
        """EpConfig of the overlapped MoE tests; ``recipe`` is the EP transport recipe."""
        return self._make_config(
            alignment=OVERLAP_ALIGNMENT,
            dispatch_fwd_quant_recipe=recipe,
            combine_bwd_quant_recipe=recipe,
            combine_chunk_hidden=COMBINE_CHUNK_HIDDEN,
        )

    def _make_buffer_from_config(self, config):
        """Build the NCCL EP buffer that a config describes, recipes included."""
        return EpBuffer(
            top_k=config.top_k,
            max_tokens_per_rank=config.max_tokens_per_rank,
            hidden_dim=config.hidden_dim,
            num_local_experts=config.num_local_experts,
            recv_capacity_per_rank=config.recv_capacity_per_rank,
            alignment=config.alignment,
            payload_dtype=config.payload_dtype,
            dispatch_fwd_quant_recipe=config.dispatch_fwd_quant_recipe,
            combine_bwd_quant_recipe=config.combine_bwd_quant_recipe,
        )

    def _make_buffer(
        self,
        alignment=0,
        top_k=TOP_K,
        dispatch_fwd_quant_recipe=None,
        combine_bwd_quant_recipe=None,
        payload_dtype=torch.bfloat16,
    ):
        config = self._make_config(
            alignment=alignment,
            top_k=top_k,
            dispatch_fwd_quant_recipe=dispatch_fwd_quant_recipe,
            combine_bwd_quant_recipe=combine_bwd_quant_recipe,
            payload_dtype=payload_dtype,
        )
        return self._make_buffer_from_config(config)

    def _require_mxfp8_shapes(self):
        if HIDDEN_DIM % 512 != 0 or TOKENS_PER_RANK % 32 != 0:
            self.skipTest(
                "MXFP8 needs HIDDEN_DIM % 512 == 0 and TOKENS_PER_RANK % 32 == 0 "
                "(set NVTE_EP_HIDDEN_DIM / NVTE_EP_TOKENS_PER_RANK)"
            )

    def _capture(self, step):
        """Warm up ``step`` on a side stream and return its captured graph."""
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                step()
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            step()
        return graph


class TestEP(_EpTestCase):
    """NCCL EP tests inherited from nvidia_origin/main."""

    def test_bootstrap_accessors(self):
        self.assertIs(get_ep_group(), self.ep_group)
        self.assertEqual(get_ep_drop_on_overflow(), OVERFLOW)

    def test_bootstrap_rejects_max_num_sms_with_sm_config(self):
        with self.assertRaisesRegex(ValueError, "mutually exclusive"):
            ep_bootstrap(self.ep_group, 4, 8, 8, 2, max_num_sms=8, sm_config=EpSmConfig())

    def _expert_out(self, expert_out):
        """Stage the combine input into symm-mem under zero-copy (combine requires it)."""
        if not ZERO_COPY:
            return expert_out
        symm_buf = symm_mem_alloc(
            tuple(expert_out.shape), expert_out.dtype, self.ep_group, use_pool=True
        )
        return _StageToSymm.apply(expert_out, symm_buf)

    def _stage_grad_symm(self, x, symm_buf=None):
        """Route x's upstream grad through a symm-mem buffer so dispatch_bwd gets
        a symm-window grad input under zero-copy; passthrough otherwise. Pass a
        pre-allocated symm_buf to avoid allocating during an interleaved schedule."""
        if not ZERO_COPY:
            return x
        if symm_buf is None:
            symm_buf = symm_mem_alloc(tuple(x.shape), x.dtype, self.ep_group)
        return _GradToSymm.apply(x, symm_buf)

    def _make_raw_recv(self, dtype=torch.bfloat16):
        """Raw recv tensors + tokens_per_expert for the primitive tests."""
        rc = self.cfg.recv_capacity_per_rank
        return (
            torch.empty(rc, HIDDEN_DIM, dtype=dtype, device=self.cfg.device),
            torch.empty(rc, dtype=torch.float32, device=self.cfg.device),
            torch.empty(NUM_LOCAL_EXPERTS, dtype=torch.int64, device=self.cfg.device),
        )

    @staticmethod
    def _weighted(recv_tokens, recv_w):
        """fp32 per-slot weighting + cast back; matches the upstream combine input."""
        mask = (recv_w != 0).to(torch.float32).unsqueeze(-1)
        return (recv_tokens.float() * recv_w.unsqueeze(-1).float() * mask).to(recv_tokens.dtype)

    def _moe_step(self, buffer, topk_idx, tokens, w):
        recv_t, recv_w_out, _tc = ep_dispatch(buffer, tokens, topk_idx, w)
        expert_out = self._weighted(recv_t, recv_w_out)
        return ep_combine(buffer, expert_out)

    # Prepare

    @_eager_test_include
    def test_primitive_prepare(self):
        buf = self._make_buffer()
        topk_idx, _toks, _w = _make_identity_inputs(self.cfg.rank, self.cfg.ep_size)
        tokens_per_expert = ep_prepare(buf, topk_idx)
        torch.cuda.synchronize()
        self.assertEqual(tokens_per_expert.shape, (NUM_LOCAL_EXPERTS,))
        local = int(tokens_per_expert.sum().item())
        total = torch.tensor([local], dtype=torch.int64, device=self.cfg.device)
        dist.all_reduce(total, op=dist.ReduceOp.SUM, group=self.ep_group)
        self.assertEqual(int(total.item()), self.cfg.world_size * TOKENS_PER_RANK * TOP_K)

    @_eager_test_include
    def test_eager_recv_sizing(self):
        """Eager mode sizes dispatch outputs to the exact per-step recv-token total."""
        if not EAGER:
            self.skipTest("eager-only assertions")
        buf = self._make_buffer()
        topk_idx, tokens, w = _make_identity_inputs(self.cfg.rank, self.cfg.ep_size)
        recv_t, recv_w, tokens_per_expert = ep_dispatch(buf, tokens, topk_idx, w)
        torch.cuda.synchronize()
        # The per-step recv-token total is exposed on the buffer (int64 [1]).
        self.assertEqual(buf.total_recv_tokens.dtype, torch.int64)
        total = int(buf.total_recv_tokens.item())
        # recv outputs are sized to the recv total, not recv_capacity_per_rank.
        self.assertEqual(recv_t.shape[0], total)
        self.assertEqual(recv_w.shape[0], total)
        # padded total is at least the unpadded per-expert sum and within capacity.
        self.assertGreaterEqual(total, int(tokens_per_expert.sum().item()))
        self.assertLessEqual(total, self.cfg.recv_capacity_per_rank)

    @_eager_test_include
    def test_eager_rank_with_zero_recv_tokens(self):
        """Empty recv tensors remain valid through the forward and backward pipeline."""
        if not EAGER:
            self.skipTest("eager-only assertions")
        buf = self._make_buffer()
        _topk_idx, tokens, w = _make_identity_inputs(self.cfg.rank, self.cfg.ep_size)
        # Experts [0, TOP_K) are local to rank 0, so every other rank receives
        # no tokens and PyTorch gives its eager recv tensors null data pointers.
        topk_idx = torch.arange(TOP_K, dtype=torch.int64, device=self.cfg.device).repeat(
            TOKENS_PER_RANK, 1
        )
        tokens_p = tokens.detach().clone().requires_grad_(True)

        recv_t, recv_w, tokens_per_expert = ep_dispatch(buf, tokens_p, topk_idx, w)
        recv_rows = int(buf.total_recv_tokens.item())
        self.assertEqual(recv_t.shape, (recv_rows, HIDDEN_DIM))
        self.assertEqual(recv_w.shape, (recv_rows,))
        if self.cfg.rank == 0:
            self.assertGreater(recv_rows, 0)
            self.assertEqual(
                int(tokens_per_expert.sum().item()),
                self.cfg.world_size * TOKENS_PER_RANK * TOP_K,
            )
        else:
            self.assertEqual(recv_rows, 0)
            self.assertEqual(int(tokens_per_expert.sum().item()), 0)
            self.assertEqual(recv_t.data_ptr(), 0)
            self.assertEqual(recv_w.data_ptr(), 0)

        expert_out = self._weighted(recv_t, recv_w)
        result = ep_combine(buf, expert_out, num_local_tokens=TOKENS_PER_RANK)
        (0.5 * (result.float() ** 2).sum()).backward()
        torch.cuda.synchronize()
        torch.testing.assert_close(result.float(), tokens.float(), atol=5e-2, rtol=5e-2)
        torch.testing.assert_close(tokens_p.grad.float(), tokens.float(), atol=5e-2, rtol=5e-2)

    @_overflow_test_include
    def test_overflow_drop(self):
        """drop_on_overflow: recv past capacity is dropped and dispatch continues
        instead of trapping; the pre-drop recv total exceeds recv_capacity."""
        if not OVERFLOW:
            self.skipTest("overflow-only assertions")
        buf = self._make_buffer()
        topk_idx, tokens, w = _make_identity_inputs(self.cfg.rank, self.cfg.ep_size)
        # Identity routing sends TOKENS_PER_RANK * TOP_K tokens to each rank, which
        # overflows the deliberately undersized capacity.
        expected_recv = TOKENS_PER_RANK * TOP_K
        self.assertGreater(expected_recv, self.cfg.recv_capacity_per_rank)
        # total_recv_tokens reports the true (pre-drop) recv total, counting the
        # tokens that will be dropped; the per-expert counts exclude them and sum
        # to the kept tokens (capped at recv_capacity_per_rank).
        tokens_per_expert = ep_prepare(buf, topk_idx)
        torch.cuda.synchronize()
        self.assertEqual(int(buf.total_recv_tokens.item()), expected_recv)
        self.assertEqual(int(tokens_per_expert.sum().item()), self.cfg.recv_capacity_per_rank)
        # Dispatch drops overflowing tokens and completes (no trap); recv outputs
        # stay capped at recv_capacity_per_rank.
        recv_t, recv_w, _ = ep_dispatch(buf, tokens, topk_idx, w)
        torch.cuda.synchronize()
        self.assertEqual(recv_t.shape[0], self.cfg.recv_capacity_per_rank)
        self.assertEqual(recv_w.shape[0], self.cfg.recv_capacity_per_rank)

    # Identity round-trip via raw primitives

    def test_primitive_dispatch_combine_identity(self):
        buf = self._make_buffer()
        topk_idx, tokens, w = _make_identity_inputs(self.cfg.rank, self.cfg.ep_size)
        recv_tokens, recv_w, _ = self._make_raw_recv()
        ep_prepare(buf, topk_idx)
        _ep_dispatch_raw(buf, topk_idx, tokens, w, recv_tokens, recv_w)
        result = torch.empty_like(tokens)
        _ep_combine_raw(buf, self._weighted(recv_tokens, recv_w), result)
        torch.cuda.synchronize()
        torch.testing.assert_close(result.float(), tokens.float(), atol=5e-2, rtol=5e-2)

    # Overlapped MoE

    @_zero_copy_test_include
    def test_dispatch_autograd(self):
        """0.5*||recv_tokens||^2 ; grad_tokens equals TOP_K * tokens. Covers the
        EpBuffer-owned recv tokens (symm-mem under zero-copy) and, in normal
        mode, a caller-supplied recv_tokens buffer."""
        if ZERO_COPY:
            cases = [("buffer_owned", None)]
        else:
            rt_buf, _rw_buf, _ = self._make_raw_recv()
            cases = [
                ("default_alloc", None),
                ("caller_recv", rt_buf),
            ]
        for label, recv_tokens in cases:
            with self.subTest(case=label):
                buf = self._make_buffer()
                topk_idx, tokens, w = _make_identity_inputs(self.cfg.rank, self.cfg.ep_size)
                tokens_p = tokens.detach().clone().requires_grad_(True)
                rt, rw, _tc = ep_dispatch(buf, tokens_p, topk_idx, w, recv_tokens=recv_tokens)
                if recv_tokens is not None:  # caller-supplied recv_tokens must be used in place
                    self.assertEqual(rt.data_ptr(), recv_tokens.data_ptr())
                rt = self._stage_grad_symm(rt)
                rw = self._stage_grad_symm(rw)
                (0.5 * (rt.float() ** 2).sum() + 0.0 * rw.float().sum()).backward()
                torch.cuda.synchronize()
                torch.testing.assert_close(
                    tokens_p.grad.float(), tokens.float() * float(TOP_K), atol=5e-2, rtol=5e-2
                )

    # High-precision payload dtypes

    @_highprec_test
    def test_dispatch_combine_identity_dtypes(self):
        """Dispatch+combine round-trip and dispatch autograd for each high-precision payload dtype
        the group can stage. Identity routing makes combine reconstruct the tokens and the grad of
        0.5*||out||^2 equal the tokens."""
        for dt in (torch.bfloat16, torch.float16, torch.float32):
            if dt.itemsize > MAX_TOKEN_DTYPE.itemsize:
                continue
            with self.subTest(dtype=dt):
                buf = self._make_buffer(payload_dtype=dt)
                topk_idx, tokens, w = _make_identity_inputs(
                    self.cfg.rank, self.cfg.ep_size, dtype=dt
                )
                tokens_p = tokens.detach().clone().requires_grad_(True)
                recv_t, recv_w, _ = ep_dispatch(buf, tokens_p, topk_idx, w)
                self.assertEqual(recv_t.dtype, dt)
                out = ep_combine(buf, self._weighted(recv_t, recv_w))
                self.assertEqual(out.dtype, dt)
                (0.5 * (out.float() ** 2).sum()).backward()
                torch.cuda.synchronize()
                torch.testing.assert_close(out.float(), tokens.float(), atol=5e-2, rtol=5e-2)
                torch.testing.assert_close(
                    tokens_p.grad.float(), tokens.float(), atol=5e-2, rtol=5e-2
                )

    # MXFP8 dispatch

    def _mxfp8_quantizer(self):
        from transformer_engine.pytorch.tensor.mxfp8_tensor import MXFP8Quantizer

        return MXFP8Quantizer(fp8_dtype=te.DType.kFloat8E4M3, rowwise=True, columnwise=False)

    def _assert_mxfp8_matches_bf16(self, recv_mx, tokens, topk_idx, w, tc):
        """Dequantized MXFP8 recv matches a bf16 dispatch of the same tokens, per expert. Row
        order within an expert's block can differ between the two dispatch kernels, so compare
        by sorted row sums (order-tolerant) instead of position."""
        ref_tokens = self._mxfp8_quantizer().quantize(tokens).dequantize()
        ref_recv, _rw, _tc = ep_dispatch(self._make_buffer(alignment=256), ref_tokens, topk_idx, w)
        torch.cuda.synchronize()
        got = _degroup_mxfp8(recv_mx).float()
        cum = [0] + tc.cumsum(0).tolist()
        for lo, hi in zip(cum[:-1], cum[1:]):
            torch.testing.assert_close(
                got[lo:hi].sum(dim=1).sort().values,
                ref_recv[lo:hi].float().sum(dim=1).sort().values,
                atol=1e-1,
                rtol=1e-1,
            )

    @_eager_test_include
    @_zero_copy_test_include
    @_mxfp8_align_test
    def test_dispatch_mxfp8(self):
        """MXFP8 dispatch quantizes bf16 tokens internally; recv (a per-expert GroupedTensor)
        dequantized matches a bf16 dispatch of the same tokens. Under zero-copy the recv data and
        scales are symm-mem backed."""
        self._require_mxfp8_shapes()
        topk_idx, tokens, w = _make_identity_inputs(self.cfg.rank, self.cfg.ep_size)
        buf = self._make_buffer(dispatch_fwd_quant_recipe=MXFP8BlockScaling(), alignment=256)
        recv_mx, _rw, tc = ep_dispatch(buf, tokens, topk_idx, w)
        if ZERO_COPY:
            self.assertTrue(is_symm_backed(recv_mx.rowwise_data))
            self.assertTrue(is_symm_backed(recv_mx.scale_inv))
        self._assert_mxfp8_matches_bf16(recv_mx, tokens, topk_idx, w, tc)

    @_eager_test_include
    @_mxfp8_align_test
    def test_dispatch_mxfp8_autograd(self):
        """MXFP8 dispatch fwd+bwd. Seeding the recv grad with ones scatters TOP_K back to each token
        under identity routing, so grad_tokens equals TOP_K through the dispatch backward and the
        input quantizer STE. Exercises the fused eager MXFP8 dispatch backward."""
        self._require_mxfp8_shapes()
        topk_idx, tokens, w = _make_identity_inputs(self.cfg.rank, self.cfg.ep_size)
        tokens_p = tokens.detach().clone().requires_grad_(True)
        buf = self._make_buffer(dispatch_fwd_quant_recipe=MXFP8BlockScaling(), alignment=256)
        recv_mx, _rw, _tc = ep_dispatch(buf, tokens_p, topk_idx, w)
        g_recv = torch.ones(recv_mx.shape, dtype=torch.bfloat16, device=self.cfg.device)
        torch.autograd.backward(recv_mx, grad_tensors=g_recv)
        torch.cuda.synchronize()
        torch.testing.assert_close(
            tokens_p.grad.float(),
            torch.full_like(tokens_p, float(TOP_K)).float(),
            atol=5e-2,
            rtol=5e-2,
        )

    @_zero_copy_test_include
    @_mxfp8_align_test
    def test_caller_provides_dispatch_recv_mxfp8(self):
        """One caller-supplied buffer holds the recv data followed by the e8m0 scales; ep_dispatch
        slices it and the returned GroupedTensor views the data and scale regions of that buffer."""
        self._require_mxfp8_shapes()
        from transformer_engine.pytorch.constants import MXFP8_BLOCK_SCALING_SIZE

        rc = self.cfg.recv_capacity_per_rank
        cols = HIDDEN_DIM // MXFP8_BLOCK_SCALING_SIZE
        nbytes = rc * (HIDDEN_DIM + cols)  # fp8 data + e8m0 scales, one byte per element
        if ZERO_COPY:
            recv_buf = symm_mem_alloc((nbytes,), torch.uint8, self.ep_group)
        else:
            recv_buf = torch.empty(nbytes, dtype=torch.uint8, device=self.cfg.device)
        buf = self._make_buffer(dispatch_fwd_quant_recipe=MXFP8BlockScaling(), alignment=256)
        topk_idx, tokens, w = _make_identity_inputs(self.cfg.rank, self.cfg.ep_size)
        recv_mx, _rw, tc = ep_dispatch(buf, tokens, topk_idx, w, recv_tokens=recv_buf)
        # the returned GroupedTensor views the caller buffer's data then scale regions
        self.assertEqual(recv_mx.rowwise_data.data_ptr(), recv_buf.data_ptr())
        self.assertEqual(recv_mx.scale_inv.data_ptr(), recv_buf.data_ptr() + rc * HIDDEN_DIM)
        self._assert_mxfp8_matches_bf16(recv_mx, tokens, topk_idx, w, tc)

    @_zero_copy_test_include
    def test_caller_provides_dispatch_recv_tokens(self):
        """Caller-supplied recv_tokens (symm-mem-backed in zero-copy): ep_dispatch
        writes into it and returns a view of the caller's buffer."""
        if ZERO_COPY:
            rc = self.cfg.recv_capacity_per_rank
            rt_buf = symm_mem_alloc((rc, HIDDEN_DIM), torch.bfloat16, self.ep_group)
        else:
            rt_buf, _rw_buf, _ = self._make_raw_recv()
        buf = self._make_buffer()
        topk_idx, tokens, w = _make_identity_inputs(self.cfg.rank, self.cfg.ep_size)
        tokens_p = tokens.detach().clone().requires_grad_(True)
        rt, rw, _ = ep_dispatch(buf, tokens_p, topk_idx, w, recv_tokens=rt_buf)
        self.assertEqual(rt.data_ptr(), rt_buf.data_ptr())
        rt = self._stage_grad_symm(rt)
        rw = self._stage_grad_symm(rw)
        (0.5 * (rt.float() ** 2).sum() + 0.0 * rw.float().sum()).backward()
        torch.cuda.synchronize()
        torch.testing.assert_close(
            tokens_p.grad.float(), tokens.float() * float(TOP_K), atol=5e-2, rtol=5e-2
        )

    @_zero_copy_test_include
    def test_caller_provides_grad_expert_out(self):
        """Caller-supplied grad_out (symm-mem-backed in zero-copy): ep_combine's
        backward scatters the expert-out grad into it."""
        rc = self.cfg.recv_capacity_per_rank
        if ZERO_COPY:
            gbuf = symm_mem_alloc((rc, HIDDEN_DIM), torch.bfloat16, self.ep_group)
        else:
            gbuf = torch.empty(rc, HIDDEN_DIM, dtype=torch.bfloat16, device=self.cfg.device)
        gbuf.zero_()
        buf = self._make_buffer()
        topk_idx, tokens, w = _make_identity_inputs(self.cfg.rank, self.cfg.ep_size)
        tokens_p = tokens.detach().clone().requires_grad_(True)
        recv_t, recv_w, _ = ep_dispatch(buf, tokens_p, topk_idx, w)
        recv_t = self._stage_grad_symm(recv_t)
        recv_w = self._stage_grad_symm(recv_w)
        expert_out = self._expert_out(self._weighted(recv_t, recv_w))
        out = ep_combine(buf, expert_out, grad_out=gbuf)
        (0.5 * (out.float() ** 2).sum()).backward()
        torch.cuda.synchronize()
        torch.testing.assert_close(out.float(), tokens.float(), atol=5e-2, rtol=5e-2)
        torch.testing.assert_close(tokens_p.grad.float(), tokens.float(), atol=5e-2, rtol=5e-2)
        # the caller-owned buffer was used as the combine-bwd scatter target
        self.assertGreater(gbuf.abs().sum().item(), 0.0)

    @_zero_copy_test_include
    @_mxfp8_align_test
    def test_combine_bwd_mxfp8_caller_grad_out(self):
        """MXFP8 combine backward into a single caller buffer sliced into data + e8m0 scales: the
        returned per-expert GroupedTensor views those regions and, dequantized, matches a bf16
        combine backward reference on the same routing. Under zero-copy the caller buffer and combine
        input are symm-mem backed."""
        self._require_mxfp8_shapes()
        from transformer_engine.pytorch.constants import MXFP8_BLOCK_SCALING_SIZE

        rc = self.cfg.recv_capacity_per_rank
        cols = HIDDEN_DIM // MXFP8_BLOCK_SCALING_SIZE
        topk_idx, tokens, w = _make_identity_inputs(self.cfg.rank, self.cfg.ep_size)
        eo_vals = (
            torch.linspace(-0.5, 0.5, rc * HIDDEN_DIM, device=self.cfg.device)
            .reshape(rc, HIDDEN_DIM)
            .to(torch.bfloat16)
        )
        # MXFP8 combine backward writes into one caller buffer (data then e8m0 scales)
        buf_mx = self._make_buffer(combine_bwd_quant_recipe=MXFP8BlockScaling(), alignment=256)
        _recv, _rw, tc = ep_dispatch(buf_mx, tokens, topk_idx, w)  # seeds the routing
        nbytes = rc * (HIDDEN_DIM + cols)
        if ZERO_COPY:
            grad_buf = symm_mem_alloc((nbytes,), torch.uint8, self.ep_group)
        else:
            grad_buf = torch.empty(nbytes, dtype=torch.uint8, device=self.cfg.device)
        src_mx = eo_vals.detach().clone().requires_grad_(True)
        out_mx = ep_combine(buf_mx, self._expert_out(src_mx), grad_out=grad_buf)
        (0.5 * (out_mx.float() ** 2).sum()).backward()
        g_mx = src_mx.grad  # per-expert GroupedTensor viewing grad_buf
        self.assertEqual(g_mx.rowwise_data.data_ptr(), grad_buf.data_ptr())
        self.assertEqual(g_mx.scale_inv.data_ptr(), grad_buf.data_ptr() + rc * HIDDEN_DIM)
        # bf16 reference combine backward on the same routing
        buf_bf = self._make_buffer(alignment=256)
        ep_dispatch(buf_bf, tokens, topk_idx, w)
        src_bf = eo_vals.detach().clone().requires_grad_(True)
        out_bf = ep_combine(buf_bf, self._expert_out(src_bf))
        (0.5 * (out_bf.float() ** 2).sum()).backward()
        torch.cuda.synchronize()
        n = int(tc.sum())
        torch.testing.assert_close(
            _degroup_mxfp8(g_mx).float(), src_bf.grad.float()[:n], atol=5e-2, rtol=5e-2
        )

    @_eager_test_include
    @_zero_copy_test_include
    @_mxfp8_align_test
    def test_combine_bwd_mxfp8(self):
        """MXFP8 combine backward with an internally allocated grad target: the returned per-expert
        GroupedTensor, dequantized, matches a bf16 combine backward reference on the same routing.
        Under zero-copy the combine input is symm-mem backed.
        """
        self._require_mxfp8_shapes()
        topk_idx, tokens, w = _make_identity_inputs(self.cfg.rank, self.cfg.ep_size)
        buf_mx = self._make_buffer(combine_bwd_quant_recipe=MXFP8BlockScaling(), alignment=256)
        _recv, _rw, tc = ep_dispatch(buf_mx, tokens, topk_idx, w)  # seeds the routing
        # Combine input rows match the recv total (per-step in eager, capacity otherwise).
        rows = int(buf_mx.total_recv_tokens.item()) if EAGER else self.cfg.recv_capacity_per_rank
        eo_vals = (
            torch.linspace(-0.5, 0.5, rows * HIDDEN_DIM, device=self.cfg.device)
            .reshape(rows, HIDDEN_DIM)
            .to(torch.bfloat16)
        )
        src_mx = eo_vals.detach().clone().requires_grad_(True)
        out_mx = ep_combine(buf_mx, self._expert_out(src_mx))
        (0.5 * (out_mx.float() ** 2).sum()).backward()
        g_mx = src_mx.grad  # per-expert GroupedTensor
        # bf16 reference combine backward on the same routing
        buf_bf = self._make_buffer(alignment=256)
        ep_dispatch(buf_bf, tokens, topk_idx, w)
        src_bf = eo_vals.detach().clone().requires_grad_(True)
        out_bf = ep_combine(buf_bf, self._expert_out(src_bf))
        (0.5 * (out_bf.float() ** 2).sum()).backward()
        torch.cuda.synchronize()
        n = int(tc.sum())
        torch.testing.assert_close(
            _degroup_mxfp8(g_mx).float(), src_bf.grad.float()[:n], atol=5e-2, rtol=5e-2
        )

    # NVFP4 dispatch / combine backward

    def _require_nvfp4_shapes(self):
        if HIDDEN_DIM % 512 != 0:
            self.skipTest("NVFP4 EP needs HIDDEN_DIM % 512 == 0 (set NVTE_EP_HIDDEN_DIM)")
        if torch.cuda.get_device_capability() < (10, 0):
            self.skipTest("NVFP4 EP tests require Blackwell (SM 10.0) or newer")

    @staticmethod
    def _nvfp4_decoded(tokens):
        """Tokens as the receiver decodes them: RN pack then decode."""
        return tex.ep_nvfp4_unpack(tex.ep_nvfp4_pack(tokens, False), HIDDEN_DIM)

    class _RecordPack:
        """Records the packed rows of every stochastic NVFP4 pack the EP module runs."""

        def __enter__(self):
            self.orig, self.packed = tex.ep_nvfp4_pack, []

            def record(tokens, stochastic):
                out = self.orig(tokens, stochastic)
                if stochastic:
                    self.packed.append(out)
                return out

            tex.ep_nvfp4_pack = record
            return self

        def __exit__(self, *exc):
            tex.ep_nvfp4_pack = self.orig

    def _assert_rows_match_per_expert(self, got, ref, counts, max_mismatch=0.0):
        """Row-set equality inside each expert block (row order can differ between dispatch
        runs). Rows are keyed by a fixed random projection: FP4-decoded rows can share a row
        sum, which would make a sum-sorted order ambiguous. ``max_mismatch`` is the largest
        fraction of differing elements allowed per expert."""
        cum = [0] + counts.cumsum(0).tolist()
        generator = torch.Generator(device=got.device)
        generator.manual_seed(7)
        proj = torch.randn(HIDDEN_DIM, generator=generator, device=got.device, dtype=torch.float64)
        worst = 0.0
        for lo, hi in zip(cum[:-1], cum[1:]):
            a, b = got[lo:hi].double(), ref[lo:hi].double()
            a = a[torch.argsort(a @ proj)]
            b = b[torch.argsort(b @ proj)]
            worst = max(worst, (a != b).float().mean().item() if hi > lo else 0.0)
        if worst > max_mismatch:
            print(f"[rank {self.cfg.rank}] NVFP4 rows differ in {worst:.5f}", flush=True)
        self.assertLessEqual(worst, max_mismatch)

    def _nvfp4_dispatch_ref(self, tokens, topk_idx, w, alignment=0):
        """BF16 dispatch of the receiver-decoded tokens: (recv, counts)."""
        ref_recv, _rw, ref_tc = ep_dispatch(
            self._make_buffer(alignment=alignment), self._nvfp4_decoded(tokens), topk_idx, w
        )
        torch.cuda.synchronize()
        return ref_recv, ref_tc

    @staticmethod
    def _decode_nvfp4_rowwise(grouped, counts, hidden):
        """Decode the rowwise part of a swizzled NVFP4 GroupedTensor to FP32 [rows, hidden]."""
        e2m1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device=counts.device)
        rows = int(counts.sum().item())
        data = grouped.rowwise_data.view(torch.uint8)[: rows * hidden // 2].view(rows, hidden // 2)
        codes = torch.stack([data & 15, data >> 4], dim=-1).reshape(rows, hidden).long()
        vals = e2m1[codes & 7] * torch.where((codes & 8) != 0, -1.0, 1.0)
        ks = hidden // 16
        r = torch.arange(rows, device=counts.device)[:, None]
        c = torch.arange(ks, device=counts.device)[None, :]
        idx = ((r // 128) * ((ks + 3) // 4) + c // 4) * 512 + (r % 32) * 16 + ((r // 32) % 4) * 4
        idx = idx + c % 4
        scales = grouped.scale_inv.view(torch.uint8)[idx].view(torch.float8_e4m3fn).float()
        group = torch.repeat_interleave(torch.arange(counts.numel(), device=counts.device), counts)
        dec = grouped.amax.view(-1)[group].float() / (6.0 * 448.0)
        return vals * scales.repeat_interleave(16, dim=1) * dec[:, None]

    @_eager_test_include
    @_zero_copy_test_include
    def test_dispatch_nvfp4(self):
        """NVFP4 dispatch outside NVFP4 autocast returns BF16 recv tokens equal to dispatching
        the sender-decoded tokens; recv weights are not quantized."""
        self._require_nvfp4_shapes()
        topk_idx, tokens, w = _make_moe_inputs(self.cfg.rank, self.cfg.ep_size)
        buf = self._make_buffer(dispatch_fwd_quant_recipe=NVFP4BlockScaling())
        recv, rw, tc = ep_dispatch(buf, tokens, topk_idx, w)
        torch.cuda.synchronize()
        self.assertEqual(recv.dtype, torch.bfloat16)
        self.assertEqual(recv.shape[-1], HIDDEN_DIM)
        n = int(tc.sum().item())
        ref_recv, ref_tc = self._nvfp4_dispatch_ref(tokens, topk_idx, w)
        self.assertEqual(int(ref_tc.sum().item()), n)
        self._assert_rows_match_per_expert(recv, ref_recv, ref_tc)
        _ref, ref_rw, _ = ep_dispatch(self._make_buffer(), tokens, topk_idx, w)
        torch.cuda.synchronize()
        torch.testing.assert_close(rw[:n].sort().values, ref_rw[:n].sort().values, atol=0, rtol=0)

    @_eager_test_include
    def test_dispatch_nvfp4_autograd(self):
        """The NVFP4 dispatch backward is a straight-through BF16 gradient: seeding the recv grad
        with ones scatters TOP_K back to each token under identity routing."""
        self._require_nvfp4_shapes()
        topk_idx, tokens, w = _make_identity_inputs(self.cfg.rank, self.cfg.ep_size)
        tokens_p = tokens.detach().clone().requires_grad_(True)
        buf = self._make_buffer(dispatch_fwd_quant_recipe=NVFP4BlockScaling())
        recv, _rw, _tc = ep_dispatch(buf, tokens_p, topk_idx, w)
        torch.autograd.backward(recv, grad_tensors=torch.ones_like(recv))
        torch.cuda.synchronize()
        torch.testing.assert_close(
            tokens_p.grad.float(), torch.full_like(tokens_p, float(TOP_K)).float(), atol=0, rtol=0
        )

    @_zero_copy_test_include
    def test_dispatch_nvfp4_capture(self):
        """NVFP4 dispatch captured in a CUDA graph with caller recv buffers: a replay with new
        tokens decodes the new tokens into the caller buffer, bounded by the replay's counts.
        Under zero-copy the caller buffers are symm-mem and the packed rows land in the buffer's
        persistent symm-mem scratch, so capture allocates nothing from the symm-mem pool."""
        if EAGER:
            self.skipTest("capture requires non-eager static recv capacity")
        self._require_nvfp4_shapes()
        recv_buf, rw_buf = self._caller_recv_symm() if ZERO_COPY else self._caller_recv()
        buf = self._make_buffer(dispatch_fwd_quant_recipe=NVFP4BlockScaling())
        topk_idx, tokens, w = _make_moe_inputs(self.cfg.rank, self.cfg.ep_size)
        static_tokens = tokens.clone()
        out = {}

        def step():
            out["recv"], out["rw"], _tc = ep_dispatch(
                buf, static_tokens, topk_idx, w, recv_tokens=recv_buf, recv_topk_weights=rw_buf
            )

        graph = self._capture(step)
        self._assert_nvfp4_scratch(buf)
        new_tokens = (tokens.float() * -3.0 + 0.125).to(torch.bfloat16)
        static_tokens.copy_(new_tokens)
        recv_buf.zero_()
        graph.replay()
        torch.cuda.synchronize()
        self.assertEqual(out["recv"].data_ptr(), recv_buf.data_ptr())
        ref_recv, ref_tc = self._nvfp4_dispatch_ref(new_tokens, topk_idx, w)
        self.assertEqual(int(buf.tokens_per_expert.sum().item()), int(ref_tc.sum().item()))
        self._assert_rows_match_per_expert(recv_buf, ref_recv, ref_tc)

    def _caller_recv_symm(self):
        """Persistent symm-mem recv token + weight buffers for a zero-copy capture."""
        rc = self.cfg.recv_capacity_per_rank
        return (
            symm_mem_alloc((rc, HIDDEN_DIM), torch.bfloat16, self.ep_group),
            symm_mem_alloc((rc,), torch.float32, self.ep_group),
        )

    def _assert_nvfp4_scratch(self, buf):
        """Under zero-copy the BF16-decode path keeps its packed landing as a persistent
        symm-mem scratch on the buffer; otherwise it allocates per call and keeps none."""
        if ZERO_COPY:
            self.assertIsNotNone(buf.nvfp4_packed_scratch)
            self.assertTrue(is_symm_backed(buf.nvfp4_packed_scratch))
        else:
            self.assertIsNone(buf.nvfp4_packed_scratch)

    @_eager_test_include
    @_zero_copy_test_include
    @_mxfp8_align_test
    def test_dispatch_nvfp4_direct_receive(self):
        """NVFP4 dispatch under NVFP4 autocast returns a swizzled NVFP4 GroupedTensor whose
        rowwise rows decode to the sender's packed tokens (per expert, order-tolerant), with
        finite per-expert scales; the backward is the straight-through BF16 gradient. Outside
        autocast, and in eager mode, recv is the decoded BF16 tokens."""
        self._require_nvfp4_shapes()
        from transformer_engine.pytorch.tensor.grouped_tensor import GroupedTensor

        topk_idx, tokens, w = _make_moe_inputs(self.cfg.rank, self.cfg.ep_size)
        tokens_p = tokens.detach().clone().requires_grad_(True)
        buf = self._make_buffer(dispatch_fwd_quant_recipe=NVFP4BlockScaling(), alignment=256)
        recv_bf16, _, _ = ep_dispatch(buf, tokens, topk_idx, w)
        self.assertEqual(recv_bf16.dtype, torch.bfloat16)
        with te.autocast(enabled=True, recipe=NVFP4BlockScaling()):
            recv, _rw, tc = ep_dispatch(buf, tokens_p, topk_idx, w)
        counts = tc.clone()
        if EAGER:
            self.assertEqual(recv.dtype, torch.bfloat16)
            return
        self.assertIsInstance(recv, GroupedTensor)
        self.assertTrue(recv._with_gemm_swizzled_scales)
        torch.cuda.synchronize()
        self.assertTrue(torch.isfinite(recv.amax).all() and (recv.amax > 0).all())
        self.assertTrue(torch.isfinite(recv.columnwise_amax).all())

        ref_recv, ref_tc = self._nvfp4_dispatch_ref(tokens, topk_idx, w, alignment=256)
        torch.testing.assert_close(counts, ref_tc, atol=0, rtol=0)
        got = self._decode_nvfp4_rowwise(recv, counts, HIDDEN_DIM)
        # Block scales re-expressed against the expert scale can underflow for tokens far
        # smaller than the expert's largest; allow a tiny fraction of such elements.
        self._assert_rows_match_per_expert(got, ref_recv[: got.shape[0]], counts, max_mismatch=1e-3)

        if ZERO_COPY:
            return  # zero-copy dispatch_bwd needs a symm-mem grad; checked in the other passes
        g_recv = torch.ones(recv.shape, dtype=torch.bfloat16, device=self.cfg.device)
        torch.autograd.backward(recv, grad_tensors=g_recv)
        torch.cuda.synchronize()
        torch.testing.assert_close(
            tokens_p.grad.float(), torch.full_like(tokens_p, float(TOP_K)).float(), atol=0, rtol=0
        )

    def _combine_bwd_bf16_ref(self, tokens, topk_idx, w, rows, grad, alignment=0):
        """BF16 combine backward of ``grad`` on the same routing: the expert_out grad."""
        buf = self._make_buffer(alignment=alignment)
        ep_dispatch(buf, tokens, topk_idx, w)
        src = torch.zeros(rows, HIDDEN_DIM, dtype=torch.bfloat16, device=self.cfg.device)
        src.requires_grad_(True)
        out = ep_combine(buf, self._expert_out(src))
        torch.autograd.backward(out, grad_tensors=grad)
        torch.cuda.synchronize()
        return src.grad

    def _combine_grad(self, num_tokens):
        generator = torch.Generator(device=self.cfg.device)
        generator.manual_seed(100 + self.cfg.rank)
        g = torch.randn(num_tokens, HIDDEN_DIM, generator=generator, device=self.cfg.device)
        g = g * torch.logspace(-2, 1, num_tokens, device=self.cfg.device)[:, None]
        return g.to(torch.bfloat16)

    @_eager_test_include
    @_zero_copy_test_include
    def test_combine_bwd_nvfp4(self):
        """NVFP4 combine backward outside NVFP4 autocast returns a BF16 expert_out grad equal to
        a BF16 combine backward of the sender-decoded (stochastically rounded) result-grad."""
        self._require_nvfp4_shapes()
        topk_idx, tokens, w = _make_moe_inputs(self.cfg.rank, self.cfg.ep_size)
        buf = self._make_buffer(combine_bwd_quant_recipe=NVFP4BlockScaling())
        recv, _rw, tc = ep_dispatch(buf, tokens, topk_idx, w)
        rows = recv.shape[0]
        src = torch.zeros(rows, HIDDEN_DIM, dtype=torch.bfloat16, device=self.cfg.device)
        src.requires_grad_(True)
        out = ep_combine(buf, self._expert_out(src))
        grad = self._combine_grad(out.shape[0])
        with self._RecordPack() as rec:
            torch.autograd.backward(out, grad_tensors=grad)
        torch.cuda.synchronize()
        self.assertEqual(len(rec.packed), 1)
        self.assertEqual(src.grad.dtype, torch.bfloat16)
        self.assertEqual(tuple(src.grad.shape), (rows, HIDDEN_DIM))
        decoded = tex.ep_nvfp4_unpack(rec.packed[0], HIDDEN_DIM)
        n = int(tc.sum().item())
        ref = self._combine_bwd_bf16_ref(tokens, topk_idx, w, rows, decoded)
        self._assert_rows_match_per_expert(src.grad[:n], ref[:n], tc)
        # The only quantization is on the sender: the SR-decoded grad stays close to the grad.
        rel = (decoded.float() - grad.float()).norm(dim=1) / grad.float().norm(dim=1)
        self.assertLess(rel.max().item(), 0.25)

    def test_combine_bwd_nvfp4_caller_grad_out(self):
        """NVFP4 combine backward decodes into the caller grad_out and leaves rows past the live
        recv count untouched."""
        if EAGER:
            self.skipTest("eager mode forbids a caller grad_out")
        self._require_nvfp4_shapes()
        rc = self.cfg.recv_capacity_per_rank
        topk_idx, tokens, w = _make_moe_inputs(self.cfg.rank, self.cfg.ep_size)
        buf = self._make_buffer(combine_bwd_quant_recipe=NVFP4BlockScaling())
        _recv, _rw, tc = ep_dispatch(buf, tokens, topk_idx, w)
        gbuf = torch.full((rc, HIDDEN_DIM), 7.0, dtype=torch.bfloat16, device=self.cfg.device)
        src = torch.zeros(rc, HIDDEN_DIM, dtype=torch.bfloat16, device=self.cfg.device)
        src.requires_grad_(True)
        out = ep_combine(buf, self._expert_out(src), grad_out=gbuf)
        grad = self._combine_grad(out.shape[0])
        with self._RecordPack() as rec:
            torch.autograd.backward(out, grad_tensors=grad)
        torch.cuda.synchronize()
        self.assertEqual(src.grad.data_ptr(), gbuf.data_ptr())
        n = int(tc.sum().item())
        self.assertTrue(bool((gbuf[n:] == 7.0).all()))
        decoded = tex.ep_nvfp4_unpack(rec.packed[0], HIDDEN_DIM)
        ref = self._combine_bwd_bf16_ref(tokens, topk_idx, w, rc, decoded)
        self._assert_rows_match_per_expert(gbuf[:n], ref[:n], tc)

    @_zero_copy_test_include
    def test_combine_bwd_nvfp4_capture(self):
        """NVFP4 combine fwd+bwd captured in a CUDA graph: each replay decodes the replay's grad
        exactly into the caller grad_out, and draws fresh stochastic-rounding bits. Under
        zero-copy the combine input and grad_out are symm-mem and the packed rows land in the
        buffer's persistent symm-mem scratch, so capture allocates nothing from the pool."""
        if EAGER:
            self.skipTest("capture requires non-eager static recv capacity")
        self._require_nvfp4_shapes()
        rc = self.cfg.recv_capacity_per_rank
        topk_idx, tokens, w = _make_moe_inputs(self.cfg.rank, self.cfg.ep_size)
        buf = self._make_buffer(combine_bwd_quant_recipe=NVFP4BlockScaling())
        _recv, _rw, tc = ep_dispatch(buf, tokens, topk_idx, w)  # fixes the routing
        torch.cuda.synchronize()
        if ZERO_COPY:
            gbuf = symm_mem_alloc((rc, HIDDEN_DIM), torch.bfloat16, self.ep_group)
            src = symm_mem_alloc((rc, HIDDEN_DIM), torch.bfloat16, self.ep_group)
            gbuf.zero_()
            src.zero_()
        else:
            gbuf = torch.zeros(rc, HIDDEN_DIM, dtype=torch.bfloat16, device=self.cfg.device)
            src = torch.zeros(rc, HIDDEN_DIM, dtype=torch.bfloat16, device=self.cfg.device)
        src.requires_grad_(True)
        static_grad = self._combine_grad(buf.max_tokens_per_rank)

        def step():
            out = ep_combine(buf, src, grad_out=gbuf)
            torch.autograd.grad(out, src, grad_outputs=static_grad)

        with self._RecordPack() as rec:
            graph = self._capture(step)
            self._assert_nvfp4_scratch(buf)
            static_grad.copy_((static_grad.float() * -2.0 + 0.0625).to(torch.bfloat16))
            gbuf.zero_()
            graph.replay()
            torch.cuda.synchronize()
            first_packed = rec.packed[-1].clone()
            first = gbuf.clone()
            graph.replay()
            torch.cuda.synchronize()
            second_packed = rec.packed[-1].clone()
        n = int(tc.sum().item())
        self.assertFalse(torch.equal(first_packed, second_packed))
        for packed, got in ((first_packed, first), (second_packed, gbuf)):
            decoded = tex.ep_nvfp4_unpack(packed, HIDDEN_DIM)
            ref = self._combine_bwd_bf16_ref(tokens, topk_idx, w, rc, decoded)
            self._assert_rows_match_per_expert(got[:n], ref[:n], tc)

    def _assert_direct_grad_matches(self, g, packed, tokens, topk_idx, w, counts, rows):
        """Rowwise rows of the direct-receive grad decode to a BF16 combine backward of the
        sender's packed (stochastically rounded) grad, per expert and order-tolerant; per-expert
        scales are finite."""
        from transformer_engine.pytorch.tensor.grouped_tensor import GroupedTensor

        self.assertIsInstance(g, GroupedTensor)
        self.assertTrue(g._with_gemm_swizzled_scales)
        self.assertTrue(g.quantizer.stochastic_rounding)
        self.assertTrue(torch.isfinite(g.amax).all() and torch.isfinite(g.columnwise_amax).all())
        decoded = tex.ep_nvfp4_unpack(packed, HIDDEN_DIM)
        ref = self._combine_bwd_bf16_ref(tokens, topk_idx, w, rows, decoded, alignment=256)
        got = self._decode_nvfp4_rowwise(g, counts, HIDDEN_DIM)
        self._assert_rows_match_per_expert(got, ref[: got.shape[0]], counts, max_mismatch=1e-3)

    @_eager_test_include
    @_zero_copy_test_include
    @_mxfp8_align_test
    def test_combine_bwd_nvfp4_direct(self):
        """NVFP4 combine backward under NVFP4 autocast returns FC2's grad_output as a swizzled
        NVFP4 GroupedTensor (stochastic rounding) matching a BF16 combine backward of the
        sender-packed grad. In eager mode it decodes to BF16."""
        self._require_nvfp4_shapes()
        topk_idx, tokens, w = _make_moe_inputs(self.cfg.rank, self.cfg.ep_size)
        buf = self._make_buffer(combine_bwd_quant_recipe=NVFP4BlockScaling(), alignment=256)
        recv, _rw, tc = ep_dispatch(buf, tokens, topk_idx, w)
        rows = recv.shape[0]
        counts = tc.clone()
        src = torch.zeros(rows, HIDDEN_DIM, dtype=torch.bfloat16, device=self.cfg.device)
        src.requires_grad_(True)
        with self._RecordPack() as rec:
            with te.autocast(enabled=True, recipe=NVFP4BlockScaling()):
                out = ep_combine(buf, self._expert_out(src))
            grad = self._combine_grad(out.shape[0])
            torch.autograd.backward(out, grad_tensors=grad)
        torch.cuda.synchronize()
        self.assertEqual(len(rec.packed), 1)
        if EAGER:
            self.assertEqual(src.grad.dtype, torch.bfloat16)
            return
        self._assert_direct_grad_matches(src.grad, rec.packed[0], tokens, topk_idx, w, counts, rows)

    @_mxfp8_align_test
    def test_combine_bwd_nvfp4_direct_receive_opt_out(self):
        """With nvfp4_grad_direct_receive=False the NVFP4 combine backward returns the BF16
        expert_out grad even under NVFP4 autocast, for consumers that need the decoded grad
        (a grouped linear with a bias): it equals a BF16 combine backward of the sender-decoded
        result-grad."""
        self._require_nvfp4_shapes()
        topk_idx, tokens, w = _make_moe_inputs(self.cfg.rank, self.cfg.ep_size)
        buf = self._make_buffer(combine_bwd_quant_recipe=NVFP4BlockScaling(), alignment=256)
        recv, _rw, tc = ep_dispatch(buf, tokens, topk_idx, w)
        rows = recv.shape[0]
        src = torch.zeros(rows, HIDDEN_DIM, dtype=torch.bfloat16, device=self.cfg.device)
        src.requires_grad_(True)
        with self._RecordPack() as rec:
            with te.autocast(enabled=True, recipe=NVFP4BlockScaling()):
                out = ep_combine(buf, self._expert_out(src), nvfp4_grad_direct_receive=False)
            grad = self._combine_grad(out.shape[0])
            torch.autograd.backward(out, grad_tensors=grad)
        torch.cuda.synchronize()
        self.assertEqual(len(rec.packed), 1)
        self.assertIsInstance(src.grad, torch.Tensor)
        self.assertEqual(src.grad.dtype, torch.bfloat16)
        self.assertEqual(tuple(src.grad.shape), (rows, HIDDEN_DIM))
        decoded = tex.ep_nvfp4_unpack(rec.packed[0], HIDDEN_DIM)
        n = int(tc.sum().item())
        ref = self._combine_bwd_bf16_ref(tokens, topk_idx, w, rows, decoded, alignment=256)
        self._assert_rows_match_per_expert(src.grad[:n], ref[:n], tc)

    @_mxfp8_align_test
    def test_combine_bwd_nvfp4_direct_capture(self):
        """Combine fwd+bwd (direct NVFP4 grad, packed rows landing in the caller grad_out)
        captured in a CUDA graph: each replay matches a BF16 combine backward of that replay's
        packed grad, and replays draw fresh stochastic-rounding bits."""
        if EAGER:
            self.skipTest("capture requires non-eager static recv capacity")
        self._require_nvfp4_shapes()
        rc = self.cfg.recv_capacity_per_rank
        topk_idx, tokens, w = _make_moe_inputs(self.cfg.rank, self.cfg.ep_size)
        buf = self._make_buffer(combine_bwd_quant_recipe=NVFP4BlockScaling(), alignment=256)
        _recv, _rw, tc = ep_dispatch(buf, tokens, topk_idx, w)
        torch.cuda.synchronize()
        counts = tc.clone()
        gbuf = torch.zeros(rc, HIDDEN_DIM, dtype=torch.bfloat16, device=self.cfg.device)
        src = torch.zeros(rc, HIDDEN_DIM, dtype=torch.bfloat16, device=self.cfg.device)
        src.requires_grad_(True)
        static_grad = self._combine_grad(buf.max_tokens_per_rank)
        res = {}

        def step():
            with te.autocast(enabled=True, recipe=NVFP4BlockScaling()):
                out = ep_combine(buf, src, grad_out=gbuf)
            (res["g"],) = torch.autograd.grad(out, src, grad_outputs=static_grad)

        with self._RecordPack() as rec:
            graph = self._capture(step)
            static_grad.copy_((static_grad.float() * -2.0 + 0.0625).to(torch.bfloat16))
            packs = []
            for _ in range(2):
                graph.replay()
                torch.cuda.synchronize()
                packs.append(rec.packed[-1].clone())
                self._assert_direct_grad_matches(
                    res["g"], packs[-1], tokens, topk_idx, w, counts, rc
                )
        self.assertFalse(torch.equal(packs[0], packs[1]), "replays must draw fresh bits")

    @_zero_copy_test_include
    def test_zero_copy_pool_auto_alloc(self):
        """Zero-copy with recv/grad left None: ep_dispatch/ep_combine allocate their IO
        tensors from the symm-mem pool (is_symm_backed). This is the primary mcore
        path — mcore hands no caller buffers, TE pools them on the fly."""
        if not ZERO_COPY:
            self.skipTest("zero-copy pool auto-alloc only")
        buf = self._make_buffer()
        topk_idx, tokens, w = _make_identity_inputs(self.cfg.rank, self.cfg.ep_size)
        tokens_p = tokens.detach().clone().requires_grad_(True)
        recv_t, recv_w, _ = ep_dispatch(buf, tokens_p, topk_idx, w)  # recv_tokens=None -> pool
        self.assertTrue(is_symm_backed(recv_t))  # dispatch recv came from the symm-mem pool
        recv_t = self._stage_grad_symm(recv_t)
        recv_w = self._stage_grad_symm(recv_w)
        expert_out = self._expert_out(self._weighted(recv_t, recv_w))
        out = ep_combine(buf, expert_out)  # grad_out=None -> bwd allocs the grad from the pool
        (0.5 * (out.float() ** 2).sum()).backward()
        torch.cuda.synchronize()
        torch.testing.assert_close(out.float(), tokens.float(), atol=5e-2, rtol=5e-2)
        torch.testing.assert_close(tokens_p.grad.float(), tokens.float(), atol=5e-2, rtol=5e-2)

    # Multi-iter stability

    @_eager_test_include
    def test_dispatch_autograd_multiple_iterations(self):
        """5 fwd+bwd iters on the same EpBuffer must be bit-stable."""
        buf = self._make_buffer()
        topk_idx, tokens, w = _make_identity_inputs(self.cfg.rank, self.cfg.ep_size)

        def one_step():
            tokens_p = tokens.detach().clone().requires_grad_(True)
            out = self._moe_step(buf, topk_idx, tokens_p, w)
            loss = 0.5 * (out.float() ** 2).sum()
            loss.backward()
            return out.detach().clone(), tokens_p.grad.detach().clone()

        out_ref, grad_ref = one_step()
        torch.cuda.synchronize()
        for _ in range(4):
            out_i, grad_i = one_step()
            torch.cuda.synchronize()
            torch.testing.assert_close(out_i, out_ref, atol=0, rtol=0)
            torch.testing.assert_close(grad_i, grad_ref, atol=0, rtol=0)

    # CUDA graph

    def test_cuda_graph_capture(self):
        """Capture raw dispatch+combine into a CUDA graph; replay must be bit-stable."""
        buf = self._make_buffer()
        topk_idx, tokens, w = _make_identity_inputs(self.cfg.rank, self.cfg.ep_size)
        recv_tokens, recv_w, _ = self._make_raw_recv()
        result = torch.empty_like(tokens)

        def step():
            ep_prepare(buf, topk_idx)
            _ep_dispatch_raw(buf, topk_idx, tokens, w, recv_tokens, recv_w)
            _ep_combine_raw(buf, self._weighted(recv_tokens, recv_w), result)

        for _ in range(3):
            step()
        torch.cuda.synchronize()

        # Routing is fixed per layer; prepare runs once before capture.
        ep_prepare(buf, topk_idx)
        torch.cuda.synchronize()

        graph = torch.cuda.CUDAGraph()
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            with torch.cuda.graph(graph):
                _ep_dispatch_raw(buf, topk_idx, tokens, w, recv_tokens, recv_w)
                _ep_combine_raw(buf, self._weighted(recv_tokens, recv_w), result)
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()

        ref = result.clone()
        for _ in range(5):
            graph.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(result.float(), ref.float(), atol=0, rtol=0)

    def _caller_recv(self):
        """A persistent recv token + weight buffer pair sized to recv_capacity_per_rank, for
        capturing a caller-provided-recv dispatch."""
        rc = self.cfg.recv_capacity_per_rank
        return (
            torch.empty(rc, HIDDEN_DIM, dtype=torch.bfloat16, device=self.cfg.device),
            torch.empty(rc, dtype=torch.float32, device=self.cfg.device),
        )

    def test_fused_count_mode_parity(self):
        """Under CUDA graph capture with a caller recv buffer, dispatch derives
        tokens_per_expert / total_recv_tokens from the fused count scan instead of the
        AllGather prepare. Zeroing the counts before replay forces the replayed graph to
        repopulate them; the result must match the AllGather counts for the same routing."""
        if not FUSED_COUNT:
            self.skipTest("fused count-mode dispatch not enabled")
        if EAGER:
            self.skipTest("fused count mode requires non-eager static recv capacity")
        topk_idx, tokens, w = _make_identity_inputs(self.cfg.rank, self.cfg.ep_size)

        # Reference counts via the AllGather prepare path.
        ref_buf = self._make_buffer()
        ref_tokens_per_expert = ep_prepare(ref_buf, topk_idx).clone()
        torch.cuda.synchronize()
        ref_total = int(ref_buf.total_recv_tokens.item())

        # Fused path: capture a caller-recv dispatch, clear the counts, then replay so the
        # replayed graph is the sole source of the counts.
        buf = self._make_buffer()
        rbuf_t, rbuf_w = self._caller_recv()
        graph = self._capture(
            lambda: ep_dispatch(
                buf, tokens, topk_idx, w, recv_tokens=rbuf_t, recv_topk_weights=rbuf_w
            )
        )
        buf.tokens_per_expert.zero_()
        buf.total_recv_tokens.zero_()
        graph.replay()
        torch.cuda.synchronize()

        torch.testing.assert_close(buf.tokens_per_expert, ref_tokens_per_expert, atol=0, rtol=0)
        self.assertEqual(int(buf.total_recv_tokens.item()), ref_total)

    def test_fused_count_mode_changing_routing(self):
        """Routing may differ between graph replays. Each replay must re-derive its counts from
        its own routing rather than reuse the captured step's values (stale-count guard)."""
        if not FUSED_COUNT:
            self.skipTest("fused count-mode dispatch not enabled")
        if EAGER:
            self.skipTest("fused count mode requires non-eager static recv capacity")
        idx_a, tokens, w = _make_identity_inputs(self.cfg.rank, self.cfg.ep_size)
        idx_b = _make_skewed_routing(self.cfg.rank, self.cfg.ep_size)  # skews expert/rank totals

        buf = self._make_buffer()
        topk_idx, rbuf_t, rbuf_w = idx_a.clone(), *self._caller_recv()
        graph = self._capture(
            lambda: ep_dispatch(
                buf, tokens, topk_idx, w, recv_tokens=rbuf_t, recv_topk_weights=rbuf_w
            )
        )

        ref_tpes = []
        for routing in (idx_b, idx_a):
            # Reference counts for this routing via the AllGather prepare path.
            ref_buf = self._make_buffer()
            ref_tpe = ep_prepare(ref_buf, routing).clone()
            torch.cuda.synchronize()
            ref_tpes.append(ref_tpe)

            topk_idx.copy_(routing)
            buf.tokens_per_expert.zero_()
            buf.total_recv_tokens.zero_()
            graph.replay()
            torch.cuda.synchronize()

            torch.testing.assert_close(buf.tokens_per_expert, ref_tpe, atol=0, rtol=0)
            self.assertEqual(
                int(buf.total_recv_tokens.item()), int(ref_buf.total_recv_tokens.item())
            )

        # Guard the guard: if the two routings happen to produce identical counts, reusing a
        # stale copy would pass unnoticed and this test would stop detecting the bug.
        self.assertFalse(torch.equal(ref_tpes[0], ref_tpes[1]))

    @_overflow_test_include
    def test_fused_count_mode_overflow(self):
        """Fused count-mode dispatch under capture reports the pre-drop recv total and caps the
        per-expert counts at recv_capacity, matching the AllGather prepare overflow semantics."""
        if not FUSED_COUNT:
            self.skipTest("fused count-mode dispatch not enabled")
        if not OVERFLOW:
            self.skipTest("overflow-only assertions")
        if EAGER:
            self.skipTest("fused count mode requires non-eager static recv capacity")
        topk_idx, tokens, w = _make_identity_inputs(self.cfg.rank, self.cfg.ep_size)
        expected_recv = TOKENS_PER_RANK * TOP_K
        self.assertGreater(expected_recv, self.cfg.recv_capacity_per_rank)

        buf = self._make_buffer()
        rbuf_t, rbuf_w = self._caller_recv()
        graph = self._capture(
            lambda: ep_dispatch(
                buf, tokens, topk_idx, w, recv_tokens=rbuf_t, recv_topk_weights=rbuf_w
            )
        )
        buf.tokens_per_expert.zero_()
        buf.total_recv_tokens.zero_()
        graph.replay()
        torch.cuda.synchronize()

        self.assertEqual(int(buf.total_recv_tokens.item()), expected_recv)
        self.assertEqual(int(buf.tokens_per_expert.sum().item()), self.cfg.recv_capacity_per_rank)

    @_mxfp8_align_test
    def test_dispatch_mxfp8_fused_capture(self):
        """Fused count-mode MXFP8 dispatch with a caller recv buffer. The returned GroupedTensor
        views the caller buffer's data then scale regions; counts, payload/weights (per-expert,
        order-tolerant), and total must match the AllGather prepare."""
        if not FUSED_COUNT:
            self.skipTest("fused count-mode dispatch not enabled")
        if EAGER:
            self.skipTest("fused count mode requires non-eager static recv capacity")
        self._require_mxfp8_shapes()
        from transformer_engine.pytorch.constants import MXFP8_BLOCK_SCALING_SIZE

        rc = self.cfg.recv_capacity_per_rank
        cols = HIDDEN_DIM // MXFP8_BLOCK_SCALING_SIZE
        nbytes = rc * (HIDDEN_DIM + cols)  # fp8 data + e8m0 scales, one byte per element
        recv_buf = torch.empty(nbytes, dtype=torch.uint8, device=self.cfg.device)
        rbuf_w = torch.empty(rc, dtype=torch.float32, device=self.cfg.device)
        buf = self._make_buffer(dispatch_fwd_quant_recipe=MXFP8BlockScaling(), alignment=256)
        topk_idx, tokens, w = _make_identity_inputs(self.cfg.rank, self.cfg.ep_size)

        # Reference counts via the AllGather prepare path (alignment=256, no quant).
        ref_tokens_per_expert = ep_prepare(self._make_buffer(alignment=256), topk_idx).clone()
        torch.cuda.synchronize()

        out = {}

        def step():
            out["recv_mx"], out["rw"], _tc = ep_dispatch(
                buf, tokens, topk_idx, w, recv_tokens=recv_buf, recv_topk_weights=rbuf_w
            )

        graph = self._capture(step)
        buf.tokens_per_expert.zero_()
        buf.total_recv_tokens.zero_()
        graph.replay()
        torch.cuda.synchronize()

        # The returned GroupedTensor views the caller buffer's data then scale regions, and the
        # replayed fused scan repopulates the per-expert counts to match the AllGather path.
        recv_mx = out["recv_mx"]
        self.assertEqual(recv_mx.rowwise_data.data_ptr(), recv_buf.data_ptr())
        self.assertEqual(recv_mx.scale_inv.data_ptr(), recv_buf.data_ptr() + rc * HIDDEN_DIM)
        torch.testing.assert_close(buf.tokens_per_expert, ref_tokens_per_expert, atol=0, rtol=0)

        # Replayed payload correctness: received tokens/scales, weights, and total count must
        # come from the replay's own dispatch, not a stale copy from the captured step.
        self._assert_mxfp8_matches_bf16(recv_mx, tokens, topk_idx, w, buf.tokens_per_expert)
        ref_buf = self._make_buffer(alignment=256)
        _ref_recv, ref_rw, _ref_tc = ep_dispatch(ref_buf, tokens, topk_idx, w)
        torch.cuda.synchronize()
        cum = [0] + buf.tokens_per_expert.cumsum(0).tolist()
        for lo, hi in zip(cum[:-1], cum[1:]):
            torch.testing.assert_close(
                out["rw"][lo:hi].sort().values, ref_rw[lo:hi].sort().values, atol=0, rtol=0
            )
        self.assertEqual(int(buf.total_recv_tokens.item()), int(ref_buf.total_recv_tokens.item()))

    # PP-1F1B handle isolation

    @_zero_copy_test_include
    def test_pp_1f1b_two_handles(self):
        """PP-1F1B interleave (F0 F1 B0 F2 B1 B2) over 3 per-microbatch buffers,
        run eagerly and replayed from a CUDA graph capturing the full fwd+bwd
        schedule (prepare included; routing is fixed so replay reproduces it)."""
        for capture in (False, True):
            with self.subTest(capture=capture):
                self._run_1f1b(capture)

    def _run_1f1b(self, capture):
        T, H = TOKENS_PER_RANK, HIDDEN_DIM
        idx, _toks, w = _make_identity_inputs(self.cfg.rank, self.cfg.ep_size)
        scales = (0.13, 0.41, 0.77)
        buffers, tokens, tokens_p = [], [], []
        for s in scales:
            buffers.append(self._make_buffer())
            t = torch.full(
                (T, H), s + self.cfg.rank * 0.01, dtype=torch.bfloat16, device=self.cfg.device
            )
            tokens.append(t)
            tokens_p.append(t.detach().clone().requires_grad_(True))

        recv = [None, None, None]
        # Per-microbatch grad-staging buffers, symm-mem under zero-copy and
        # pre-allocated so nothing is allocated/freed mid-interleave.
        recv_w = [None, None, None]
        rc = self.cfg.recv_capacity_per_rank
        if ZERO_COPY:
            gbuf_t = [symm_mem_alloc((rc, H), torch.bfloat16, self.ep_group) for _ in scales]
            gbuf_w = [symm_mem_alloc((rc,), torch.float32, self.ep_group) for _ in scales]
            # Persistent symm-mem recv buffers per microbatch: leaving recv None
            # pool-allocates, which is not CUDA-graph capturable.
            rbuf_t = [symm_mem_alloc((rc, H), torch.bfloat16, self.ep_group) for _ in scales]
            rbuf_w = [symm_mem_alloc((rc,), torch.float32, self.ep_group) for _ in scales]
        else:
            gbuf_t = gbuf_w = [None, None, None]
            rbuf_t = rbuf_w = [None, None, None]

        def fwd(k):
            rt, rw, _ = ep_dispatch(
                buffers[k],
                tokens_p[k],
                idx,
                w,
                recv_tokens=rbuf_t[k],
                recv_topk_weights=rbuf_w[k],
            )
            recv[k] = self._stage_grad_symm(rt, gbuf_t[k])
            recv_w[k] = self._stage_grad_symm(rw, gbuf_w[k])

        def bwd(k):
            (0.5 * (recv[k].float() ** 2).sum() + 0.0 * recv_w[k].float().sum()).backward()
            recv[k] = None
            recv_w[k] = None

        def interleave():
            fwd(0)
            fwd(1)
            bwd(0)
            fwd(2)
            bwd(1)
            bwd(2)

        def zero_grads():
            for tp in tokens_p:
                if tp.grad is not None:
                    tp.grad.zero_()

        if not capture:
            interleave()
        else:
            # Warmup on a side stream, then capture the full schedule and replay.
            # Grads stay pre-allocated (zeroed, not None) so backward accumulates
            # in place during both capture and replay.
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                for _ in range(3):
                    zero_grads()
                    interleave()
            torch.cuda.current_stream().wait_stream(s)
            torch.cuda.synchronize()

            zero_grads()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                interleave()
            zero_grads()
            graph.replay()

        torch.cuda.synchronize()
        for k in range(3):
            torch.testing.assert_close(
                tokens_p[k].grad.float(),
                tokens[k].float() * float(TOP_K),
                atol=5e-2,
                rtol=5e-2,
            )

    @_zero_copy_test_include
    @_eager_test_include
    def test_combine_autograd(self):
        """ep_combine fwd+bwd; bwd grad target is the EpBuffer symm buffer (zc) or in-flight."""
        buf = self._make_buffer()
        topk_idx, tokens, w = _make_identity_inputs(self.cfg.rank, self.cfg.ep_size)
        tokens_p = tokens.detach().clone().requires_grad_(True)
        recv_t, recv_w, _ = ep_dispatch(buf, tokens_p, topk_idx, w)
        recv_t = self._stage_grad_symm(recv_t)
        recv_w = self._stage_grad_symm(recv_w)
        expert_out = self._expert_out(self._weighted(recv_t, recv_w))
        out = ep_combine(buf, expert_out)
        (0.5 * (out.float() ** 2).sum()).backward()
        torch.cuda.synchronize()
        torch.testing.assert_close(out.float(), tokens.float(), atol=5e-2, rtol=5e-2)
        torch.testing.assert_close(tokens_p.grad.float(), tokens.float(), atol=5e-2, rtol=5e-2)


class TestMoeEpSequential(_EpTestCase):
    """Integration tests for Dispatch -> expert MLP -> Combine sequences."""

    @staticmethod
    def _reference_weights(op):
        """Pack GroupedLinear weights into MoeEpReference ``(E, in, out)`` layout."""
        weight = op.weight
        num_groups = op.num_groups
        out_features = op.out_features
        in_features = op.in_features
        data = weight.rowwise_data.view(
            num_groups,
            out_features,
            in_features,
        ).permute(0, 2, 1)
        if weight.quantizer is None:
            return data.detach()
        scale = (
            weight.scale_inv.view(
                num_groups,
                out_features,
                in_features // 32,
            )
            .view(torch.float8_e8m0fnu)
            .permute(0, 2, 1)
        )
        return BlockScaledTensor(
            data=data.view(torch.float8_e4m3fn).detach(),
            scale=scale.detach(),
            format="mxfp8",
            logical_shape=tuple(data.shape),
            axis=1,
        )

    def test_runtime_buffer_config_mismatch(self):
        config = self._make_config()
        buffer = self._make_buffer_from_config(config)
        topk_idx, tokens, topk_weights = _make_identity_inputs(
            self.cfg.rank,
            self.cfg.ep_size,
        )
        dispatch = te_ops.MoeDispatch(config, buffer)
        replacements = {
            "top_k": config.top_k + 1,
            "hidden_dim": config.hidden_dim + 1,
            "num_local_experts": config.num_local_experts + 1,
            "max_tokens_per_rank": config.max_tokens_per_rank + 1,
            "recv_capacity_per_rank": config.recv_capacity_per_rank + 1,
            "alignment": 1,
            "payload_dtype": torch.float16,
            "zero_copy": not config.zero_copy,
        }
        for field_name, wrong_value in replacements.items():
            with self.subTest(field_name=field_name):
                original = getattr(buffer, field_name)
                setattr(buffer, field_name, wrong_value)
                try:
                    with self.assertRaisesRegex(ValueError, field_name):
                        dispatch(tokens, topk_idx, topk_weights)
                finally:
                    setattr(buffer, field_name, original)

        wrong_config = replace(config, drop_on_overflow=not config.drop_on_overflow)
        with self.assertRaisesRegex(ValueError, "drop_on_overflow"):
            te_ops.MoeDispatch(wrong_config, buffer)(tokens, topk_idx, topk_weights)
        with self.assertRaisesRegex(ValueError, "ep_group"):
            te_ops.MoeDispatch(replace(config, ep_group=None), buffer)(
                tokens, topk_idx, topk_weights
            )
        expert_out = torch.empty(
            self.cfg.recv_capacity_per_rank,
            HIDDEN_DIM,
            dtype=torch.bfloat16,
            device=self.cfg.device,
        )
        with self.assertRaisesRegex(ValueError, "buffer config"):
            original = buffer.hidden_dim
            buffer.hidden_dim += 1
            try:
                te_ops.MoeCombine(config, buffer)(expert_out, topk_idx)
            finally:
                buffer.hidden_dim = original

        # The communication recipes are backend configuration, so a config that
        # disagrees with the buffer about the transport format is rejected.
        mxfp8_config = replace(
            config,
            dispatch_fwd_quant_recipe=MXFP8BlockScaling(),
            combine_bwd_quant_recipe=MXFP8BlockScaling(),
        )
        mxfp8_buffer = self._make_buffer_from_config(mxfp8_config)
        with self.assertRaisesRegex(ValueError, "dispatch_fwd_quant_recipe"):
            te_ops.MoeDispatch(config, mxfp8_buffer)(tokens, topk_idx, topk_weights)
        with self.assertRaisesRegex(ValueError, "combine_bwd_quant_recipe"):
            te_ops.MoeCombine(config, mxfp8_buffer)(expert_out, topk_idx)

    def _run_dispatch_combine_identity(self, *, mxfp8):
        """Route, apply top-k weights, and combine back to local token order."""
        recipe = MXFP8BlockScaling() if mxfp8 else None
        if mxfp8:
            self._require_mxfp8_shapes()
        config = self._make_config(
            alignment=256 if mxfp8 else 0,
            dispatch_fwd_quant_recipe=recipe,
            combine_bwd_quant_recipe=recipe,
        )
        buffer = self._make_buffer_from_config(config)
        dispatch = te_ops.MoeDispatch(config, buffer)
        combine = te_ops.MoeCombine(config, buffer)
        topk_idx, tokens, topk_weights = _make_identity_inputs(
            self.cfg.rank,
            self.cfg.ep_size,
        )
        recv_tokens, tokens_per_expert, recv_weights = dispatch(
            tokens,
            topk_idx,
            topk_weights,
        )
        if mxfp8:
            # Convert to BF16 since combine only supports BF16 in NCCL EP
            # for now. dequantizing to mxfp8 below changes its overall shape
            # to sum(tokens_per_expert).
            recv_tokens = _degroup_mxfp8(recv_tokens)
            recv_weights = recv_weights[: recv_tokens.shape[0]]
        weighted_expert_output = (recv_tokens.float() * recv_weights.float().unsqueeze(-1)).to(
            torch.bfloat16
        )
        output = combine(weighted_expert_output, topk_idx)
        torch.cuda.synchronize()
        torch.testing.assert_close(output, tokens, atol=5e-2, rtol=5e-2)
        self.assertEqual(tokens_per_expert.data_ptr(), buffer.tokens_per_expert.data_ptr())

    @_eager_test_include
    def test_dispatch_combine_identity_bf16(self):
        """MoeDispatch and MoeCombine basic ops form an identity in BF16."""
        self._run_dispatch_combine_identity(mxfp8=False)

    @_eager_test_include
    @_mxfp8_align_test
    def test_dispatch_combine_identity_mxfp8(self):
        """MoeDispatch and MoeCombine basic ops form an identity with MXFP8 transport."""
        self._run_dispatch_combine_identity(mxfp8=True)

    def _make_megamoe_model(
        self,
        *,
        recipe,
        accumulate_into_main_grad=False,
        delay_wgrad_compute=False,
        glu_interleave_size=None,
    ):
        """Build the exact five-op sequence recognized by MegaMoE fusion."""
        config = self._make_config(
            alignment=256 if recipe is not None else 0,
            dispatch_fwd_quant_recipe=recipe,
            combine_bwd_quant_recipe=recipe,
        )
        buffer = self._make_buffer_from_config(config)
        dispatch = te_ops.MoeDispatch(config, buffer)
        init_ctx = (
            te.quantized_model_init(enabled=True, recipe=recipe)
            if recipe is not None
            else nullcontext()
        )
        with init_ctx:
            fc1 = te_ops.GroupedLinear(
                NUM_LOCAL_EXPERTS,
                HIDDEN_DIM,
                2 * 256,
                bias=False,
                device=self.cfg.device,
                dtype=torch.bfloat16,
                single_grouped_weight=True,
                accumulate_into_main_grad=accumulate_into_main_grad,
                delay_wgrad_compute=delay_wgrad_compute,
            )
            activation = te_ops.ScaledSwiGLU(
                glu_interleave_size=glu_interleave_size,
            )
            fc2 = te_ops.GroupedLinear(
                NUM_LOCAL_EXPERTS,
                256,
                HIDDEN_DIM,
                bias=False,
                device=self.cfg.device,
                dtype=torch.bfloat16,
                single_grouped_weight=True,
                accumulate_into_main_grad=accumulate_into_main_grad,
                delay_wgrad_compute=delay_wgrad_compute,
            )
        combine = te_ops.MoeCombine(config, buffer)
        dispatch.set_extra_output_channel(0, "tokens_per_expert", output_to_caller=False)
        dispatch.set_extra_output_channel(1, "routing_weights", output_to_caller=False)
        fc1.set_extra_input_channel(0, "tokens_per_expert")
        activation.set_extra_input_channel(0, "routing_weights")
        fc2.set_extra_input_channel(0, "tokens_per_expert")
        model = te_ops.Sequential(dispatch, fc1, activation, fc2, combine)
        return model, fc1, fc2, buffer

    @_eager_test_include
    def test_megamoe_bf16_numerics(self):
        self._run_megamoe_vs_reference(quantization="bf16")

    @_eager_test_include
    @_mxfp8_align_test
    def test_megamoe_mxfp8_numerics(self):
        self._run_megamoe_vs_reference(quantization="mxfp8")

    @_mxfp8_align_test
    def test_megamoe_mxfp8_cuda_graph_matches_eager(self):
        """Unfused Sequential forward/backward graph replay matches eager execution."""
        self._run_megamoe_mxfp8_cuda_graph_matches_eager()

    def _run_megamoe_mxfp8_cuda_graph_matches_eager(self):
        recipe = MXFP8BlockScaling()
        graph_model, graph_fc1, graph_fc2, _ = self._make_megamoe_model(
            recipe=recipe,
        )
        eager_model, eager_fc1, eager_fc2, _ = self._make_megamoe_model(
            recipe=recipe,
        )
        eager_model.load_state_dict(graph_model.state_dict())

        topk_idx, tokens, topk_weights = _make_moe_inputs(
            self.cfg.rank,
            self.cfg.ep_size,
            self.cfg.device,
        )

        static_tokens = tokens.requires_grad_(True)
        static_topk_idx = topk_idx
        static_topk_weights = topk_weights.requires_grad_(True)
        static_dy = torch.randn_like(static_tokens)
        graphed_model = te.make_graphed_callables(
            graph_model,
            (static_tokens, static_topk_idx, static_topk_weights, static_topk_idx),
            num_warmup_iters=3,
            enabled=True,
            recipe=recipe,
        )

        def reset_graphed_model():
            # Release captured NCCL work before the process group is destroyed.
            graphed_model.reset()
            torch.cuda.synchronize()

        self.addCleanup(reset_graphed_model)

        # Replace the capture-time contents while retaining captured addresses.
        with torch.no_grad():
            static_tokens.copy_(torch.randn_like(static_tokens))
            static_topk_weights.copy_(torch.rand_like(static_topk_weights))
            static_dy.copy_(torch.randn_like(static_dy))

        for parameter in graph_model.parameters():
            parameter.grad = torch.zeros_like(parameter)
        if static_tokens.grad is not None:
            static_tokens.grad.zero_()
        if static_topk_weights.grad is not None:
            static_topk_weights.grad.zero_()
        with te.autocast(enabled=True, recipe=recipe):
            graph_out = graphed_model(
                static_tokens,
                static_topk_idx,
                static_topk_weights,
                static_topk_idx,
            )
        graph_out_snapshot = graph_out.detach().clone()
        graph_out.backward(static_dy)
        torch.cuda.synchronize()
        graph_grad_results = (
            static_tokens.grad.detach().clone(),
            static_topk_weights.grad.detach().clone(),
            graph_fc1.weight.grad.detach().clone(),
            graph_fc2.weight.grad.detach().clone(),
        )

        eager_tokens = static_tokens.detach().clone().requires_grad_(True)
        eager_topk_weights = static_topk_weights.detach().clone().requires_grad_(True)
        for parameter in eager_model.parameters():
            parameter.grad = torch.zeros_like(parameter)
        with te.autocast(enabled=True, recipe=recipe):
            eager_out = eager_model(
                eager_tokens,
                static_topk_idx,
                eager_topk_weights,
                static_topk_idx,
            )
        tolerances = {"rtol": 0.125, "atol": 0.25}
        torch.testing.assert_close(graph_out_snapshot, eager_out, **tolerances)

        eager_out.backward(static_dy)
        torch.cuda.synchronize()
        eager_grad_results = (
            eager_tokens.grad,
            eager_topk_weights.grad,
            eager_fc1.weight.grad,
            eager_fc2.weight.grad,
        )

        for graph_result, eager_result in zip(
            graph_grad_results,
            eager_grad_results,
        ):
            torch.testing.assert_close(graph_result, eager_result, **tolerances)

    @_eager_test_include
    def test_megamoe_main_grad_accumulation_bf16(self):
        self._run_megamoe_vs_reference(
            quantization="bf16",
            accumulate_into_main_grad=True,
        )

    @_eager_test_include
    @_mxfp8_align_test
    def test_megamoe_main_grad_accumulation(self):
        self._run_megamoe_vs_reference(
            quantization="mxfp8",
            accumulate_into_main_grad=True,
        )

    @_eager_test_include
    def test_megamoe_main_grad_overwrite_bf16(self):
        self._run_megamoe_vs_reference(
            quantization="bf16",
            accumulate_into_main_grad=True,
            overwrite_main_grad=True,
        )

    @_eager_test_include
    @_mxfp8_align_test
    def test_megamoe_main_grad_overwrite(self):
        self._run_megamoe_vs_reference(
            quantization="mxfp8",
            accumulate_into_main_grad=True,
            overwrite_main_grad=True,
        )

    @_eager_test_include
    def test_megamoe_delayed_wgrad_bf16(self):
        self._run_megamoe_vs_reference(
            quantization="bf16",
            delay_wgrad_compute=True,
        )

    @_eager_test_include
    @_mxfp8_align_test
    def test_megamoe_delayed_wgrad(self):
        self._run_megamoe_vs_reference(
            quantization="mxfp8",
            delay_wgrad_compute=True,
        )

    @_eager_test_include
    def test_megamoe_delayed_main_grad_bf16(self):
        self._run_megamoe_vs_reference(
            quantization="bf16",
            accumulate_into_main_grad=True,
            delay_wgrad_compute=True,
        )

    @_eager_test_include
    @_mxfp8_align_test
    def test_megamoe_delayed_main_grad(self):
        self._run_megamoe_vs_reference(
            quantization="mxfp8",
            accumulate_into_main_grad=True,
            delay_wgrad_compute=True,
        )

    def _run_megamoe_vs_reference(
        self,
        *,
        quantization,
        accumulate_into_main_grad=False,
        overwrite_main_grad=False,
        delay_wgrad_compute=False,
    ):
        """Compare the five-op MoE sequence with the PyTorch EP reference.

        The fuser selects MegaMoE when its runtime gates pass. Otherwise this
        exercises the same sequence as separate NCCL EP and grouped-MLP ops.
        """
        recipe = MXFP8BlockScaling() if quantization == "mxfp8" else None
        model, fc1, fc2, _ = self._make_megamoe_model(
            recipe=recipe,
            accumulate_into_main_grad=accumulate_into_main_grad,
            delay_wgrad_compute=delay_wgrad_compute,
            glu_interleave_size=32 if quantization == "mxfp8" else None,
        )
        generator = torch.Generator(device=self.cfg.device)
        generator.manual_seed(3100 + self.cfg.rank)
        with torch.no_grad():
            for op in (fc1, fc2):
                weights = op.weight.quantized_tensors
                if weights is None:
                    weights = op.weight.split_into_quantized_tensors()
                for expert in range(NUM_LOCAL_EXPERTS):
                    weight = (
                        torch.randn(
                            weights[expert].shape,
                            generator=generator,
                            dtype=torch.float32,
                            device=self.cfg.device,
                        )
                        * 0.1
                    ).to(torch.bfloat16)
                    weights[expert].copy_(weight)
                    if quantization == "mxfp8":
                        self.assertIsInstance(weights[expert], MXFP8Tensor)

        topk_idx, tokens, topk_weights = _make_moe_inputs(
            self.cfg.rank,
            self.cfg.ep_size,
            self.cfg.device,
        )
        seq_tokens = tokens.requires_grad_(True)
        seq_topk_weights = topk_weights.requires_grad_(True)
        main_grad_sentinel = 0.5
        if accumulate_into_main_grad:
            for op in (fc1, fc2):
                op.weight.main_grad = torch.full(
                    op.weight.size(),
                    main_grad_sentinel,
                    dtype=torch.float32,
                    device=op.weight.device,
                )
                op.weight.overwrite_main_grad = overwrite_main_grad
                op.weight.zero_out_wgrad = False
                op.weight.grad_added_to_main_grad = False
        autocast_ctx = (
            te.autocast(enabled=True, recipe=recipe) if recipe is not None else nullcontext()
        )
        with autocast_ctx:
            seq_out = model(
                seq_tokens,
                topk_idx,
                seq_topk_weights,
                topk_idx,
            )

        self.assertEqual(seq_out.dtype, torch.bfloat16)

        fc1_weight = self._reference_weights(fc1)
        fc2_weight = self._reference_weights(fc2)
        emulate_mxfp8 = quantization == "mxfp8"
        reference = MoeEpReference(
            num_experts=self.cfg.num_experts,
            hidden_size=HIDDEN_DIM,
            intermediate_size=256,
            top_k=TOP_K,
            ep_group=self.ep_group,
            max_tokens_per_rank=TOKENS_PER_RANK,
            output_format=MoeFormat.BF16,
            combine_format=MoeFormat.BF16,
            apply_topk_in_fc1=True,
            generate_c=True,
            intermediate_format=MoeFormat.MXFP8 if emulate_mxfp8 else None,
            backward_operand_format=MoeFormat.MXFP8 if emulate_mxfp8 else None,
            backward_wgrad_mode="operands",
            token_padding_size=256,
            weight_interleave_size=32 if quantization == "mxfp8" else None,
        )
        if emulate_mxfp8:
            reference_activation = quantize_blockwise(
                tokens.detach(),
                MoeFormat.MXFP8,
                axis=1,
            )
        else:
            reference_activation = tokens.detach()
        if emulate_mxfp8 and not isinstance(fc1_weight, BlockScaledTensor):
            fc1_weight = quantize_blockwise(fc1_weight, MoeFormat.MXFP8, axis=1)
        if emulate_mxfp8 and not isinstance(fc2_weight, BlockScaledTensor):
            fc2_weight = quantize_blockwise(fc2_weight, MoeFormat.MXFP8, axis=1)
        reference_outputs = reference(
            reference_activation,
            fc1_weight,
            fc2_weight,
            topk_idx,
            topk_weights.detach(),
        )
        ref_out, fc1_c, route_metadata, wgrad_forward_stash = reference_outputs

        tolerances = {"rtol": 0.125, "atol": 0.25}
        torch.testing.assert_close(seq_out, ref_out, **tolerances)

        dy = (
            torch.randn(
                seq_out.shape,
                generator=generator,
                dtype=torch.float32,
                device=self.cfg.device,
            )
            * 0.1
        ).to(torch.bfloat16)
        seq_out.backward(dy)
        if delay_wgrad_compute:
            fc1.backward_dw()
            fc2.backward_dw()
        grad_tokens, grad_topk_weights, wgrad_operands = reference.backward(
            dy,
            fc1_weight,
            fc2_weight,
            topk_idx,
            topk_weights.detach(),
            fc1_c,
            route_metadata,
            wgrad_forward_stash=wgrad_forward_stash,
        )
        grad_fc1, grad_fc2 = wgrad_operands.dense_wgrads()
        reference_wgrads = (grad_fc1, grad_fc2)

        torch.cuda.synchronize()
        torch.testing.assert_close(
            seq_tokens.grad,
            grad_tokens.to(dtype=seq_tokens.dtype),
            **tolerances,
        )
        torch.testing.assert_close(seq_topk_weights.grad, grad_topk_weights.float(), **tolerances)
        for op, ref_grad in zip((fc1, fc2), reference_wgrads):
            expected_grad = ref_grad.transpose(1, 2)
            if accumulate_into_main_grad:
                if not overwrite_main_grad:
                    expected_grad = expected_grad + main_grad_sentinel
                torch.testing.assert_close(
                    op.weight.main_grad,
                    expected_grad.to(dtype=op.weight.main_grad.dtype),
                    **tolerances,
                )
                self.assertTrue(op.weight.grad_added_to_main_grad)
                self.assertIsNone(op.weight.grad)
                continue
            seq_grad = op.weight.grad
            self.assertEqual(seq_grad.dtype, torch.bfloat16)
            self.assertEqual(
                tuple(seq_grad.shape),
                (NUM_LOCAL_EXPERTS, op.out_features, op.in_features),
            )
            self.assertTrue(seq_grad.is_contiguous())
            torch.testing.assert_close(
                seq_grad,
                expected_grad.to(dtype=seq_grad.dtype),
                **tolerances,
            )

    def _moe_ops(
        self, config, buffer, accumulate_into_main_grad=False, *, ffn=HIDDEN_DIM,
        glu_interleave_size=32, **linear_kwargs
    ):  # fmt: skip
        """MoeDispatch, GroupedLinear, ScaledSwiGLU, GroupedLinear and MoeCombine over ``buffer``,
        with the routing channels connected and fixed weights (BF16 unless ``linear_kwargs``
        change the GroupedLinear settings)."""
        device = self.cfg.device
        gen = torch.Generator(device=device).manual_seed(5)
        linear_kwargs = {
            "bias": False,
            "dtype": torch.bfloat16,
            "single_grouped_weight": True,
            "split_alignment": OVERLAP_ALIGNMENT,
            "accumulate_into_main_grad": accumulate_into_main_grad,
            **linear_kwargs,
        }
        dispatch = te_ops.MoeDispatch(config, buffer)
        fc1 = te_ops.GroupedLinear(
            NUM_LOCAL_EXPERTS, HIDDEN_DIM, 2 * ffn, device=device, **linear_kwargs
        )
        fc2 = te_ops.GroupedLinear(
            NUM_LOCAL_EXPERTS, ffn, HIDDEN_DIM, device=device, **linear_kwargs
        )
        act = te_ops.ScaledSwiGLU(glu_interleave_size=glu_interleave_size)
        combine = te_ops.MoeCombine(config, buffer)
        with torch.no_grad():
            for fc in (fc1, fc2):
                for w in fc.parameters():
                    w.copy_((torch.rand(w.shape, device=device, generator=gen) - 0.5) * 0.1)
        dispatch.set_extra_output_channel(0, "tokens_per_expert", output_to_caller=False)
        dispatch.set_extra_output_channel(1, "routing_weights", output_to_caller=False)
        fc1.set_extra_input_channel(0, "tokens_per_expert")
        act.set_extra_input_channel(0, "routing_weights")
        fc2.set_extra_input_channel(0, "tokens_per_expert")
        return dispatch, fc1, act, fc2, combine

    @staticmethod
    def _scale_weights(ops, seed=6):
        """Give the GroupedLinear weights a power-of-two factor per row and column, so every MXFP8
        scale block has its own exponent."""
        gen = torch.Generator(device=ops[1].weight.device).manual_seed(seed)
        with torch.no_grad():
            for fc in (ops[1], ops[3]):
                for w in fc.parameters():
                    rows = torch.randint(-3, 4, (*w.shape[:-1], 1), device=w.device, generator=gen)
                    cols = torch.randint(-3, 4, w.shape[-1:], device=w.device, generator=gen)
                    values = torch.rand(w.shape, device=w.device, generator=gen) - 0.5
                    w.copy_(values * 0.1 * torch.exp2((rows + cols).float()))

    @_eager_test_include
    @_overflow_test_include
    @_mxfp8_align_test
    @_overlap_test
    def test_moe_overlap_op(self):
        """The fused MoE op matches the same ops run unfused in output, every gradient, and
        published receive counts, also when tokens overflow the capacity, in BF16 and under MXFP8
        transport. Skipped where the overlapped GEMMs cannot run."""
        for recipe in _overlap_recipes():
            self._check_moe_overlap_op(recipe)

    @_eager_test_include
    @_overflow_test_include
    @_mxfp8_align_test
    @_overlap_test
    def test_moe_overlap_op_variants(self):
        """Compare fused and unfused gradients across weight layouts and training settings."""
        # (recipe, _check_moe_overlap_op settings)
        cases = [
            (None, {"input_grad": False}),
            (None, {"ffn": HIDDEN_DIM // 2}),  # a transposed weight layout cannot pass
            (None, {"params_to_bf16": True, "main_grad": torch.float32}),
            (None, {"frozen": (1,), "main_grad": torch.bfloat16, "overwrite": True}),
            # Canonical gate/up storage instead of 32-wide interleaving.
            (None, {"glu_interleave_size": None}),
            # Routing of rank 3 shares the token count of the 2D tokens.
            (None, {"routing_rank3": True}),
        ]
        if len(_overlap_recipes()) > 1:
            recipe = MXFP8BlockScaling()
            cases += [
                (recipe, {"quantized_weights": True, "main_grad": torch.float32}),
                (recipe, {"frozen": (3,)}),
                (recipe, {"frozen": (1,)}),
                (recipe, {"glu_interleave_size": None}),
            ]
        for recipe, settings in cases:
            with self.subTest(recipe=recipe, **settings):
                self._check_moe_overlap_op(recipe, **settings)

    @_eager_test_include
    @_mxfp8_align_test
    @_overlap_test
    def test_moe_overlap_op_bitwise(self):
        """Two fused runs under PyTorch deterministic algorithms produce identical outputs and
        gradients."""
        if not DETERMINISTIC:
            self.skipTest("bitwise reproducibility needs ep_bootstrap deterministic=True")
        enabled = torch.are_deterministic_algorithms_enabled()
        warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
        torch.use_deterministic_algorithms(True, warn_only=True)
        try:
            for recipe in _overlap_recipes():
                self._check_moe_overlap_op(recipe, bitwise=True)
        finally:
            torch.use_deterministic_algorithms(enabled, warn_only=warn_only)

    def _check_moe_overlap_op(
        self, recipe, quantized_weights=False, main_grad=None, overwrite=False, input_grad=True,
        params_to_bf16=False, ffn=HIDDEN_DIM, frozen=(), glu_interleave_size=32, bitwise=False,
        routing_rank3=False,
    ):  # fmt: skip
        device = self.cfg.device
        config = self._overlap_config(recipe)
        if recipe is not None and not te_ops.fused.GroupedMLP_CuTeGEMMGLU.is_supported():
            self.skipTest("the MXFP8 reference backend is not supported here")
        # SM 10.7 runs the MXFP8 weight gradients into main_grad only above 256 receive rows.
        if (
            main_grad is not None
            and len(frozen) < 2
            and recipe is not None
            and torch.cuda.get_device_capability() == (10, 7)
            and config.recv_capacity_per_rank == 256
        ):
            self.skipTest("SM 10.7 MXFP8 main_grad weight gradients need more than 256 rows")
        with te.quantized_model_init(enabled=quantized_weights, recipe=recipe):
            buffer = self._make_buffer_from_config(config)
            ops = self._moe_ops(
                config,
                buffer,
                accumulate_into_main_grad=main_grad is not None,
                ffn=ffn,
                glu_interleave_size=glu_interleave_size,
                dtype=torch.float32 if params_to_bf16 else torch.bfloat16,
            )
        if recipe is not None:
            self._scale_weights(ops)
        if params_to_bf16:
            for op in ops:
                op.to(torch.bfloat16)
        # The weights of the GroupedLinear ops at these positions (1: FC1, 3: FC2) are frozen.
        for idx in frozen:
            ops[idx].weight.requires_grad_(False)
        tokens, topk_idx, w, grad_out = self._moe_calls(1)[0]
        if routing_rank3:
            topk_idx = topk_idx.reshape(2, -1, topk_idx.shape[-1])
            w = w.reshape(topk_idx.shape)

        def run(fused):
            # The BF16 grouped MLP fusion reads the weight data as stored, so the reference runs
            # the GroupedLinear ops, which cast it, and not FusedMoE.
            cast_reference = mock.patch.object(
                te_ops.fused.GroupedMLP_CuTeGEMMGLUBf16, "is_supported", return_value=False
            )
            # Each run publishes its own counts: a stale value would show.
            buffer.tokens_per_expert.fill_(-1)
            buffer.total_recv_tokens.fill_(-1)
            with self._moe_fusion(fused), (
                cast_reference if (params_to_bf16 and not fused) else nullcontext()
            ), te.autocast(enabled=recipe is not None, recipe=recipe):
                model = te_ops.Sequential(*ops)
                x = tokens.clone().requires_grad_(input_grad)
                topk_w = w.clone().requires_grad_(input_grad)
                for p in model.parameters():
                    p.grad = None
                    if main_grad is not None:
                        # An overwritten reference starts at zero, so it holds the fresh
                        # weight gradient the fused op must leave over its nonzero start.
                        start = 0.0 if overwrite and not fused else 0.5
                        p.main_grad = torch.full(p.shape, start, dtype=main_grad, device=device)
                        p.overwrite_main_grad = overwrite
                        p.grad_added_to_main_grad = False
                y = model(x, topk_idx, topk_w, topk_idx)
                y.backward(grad_out)
            torch.cuda.synchronize()
            self._assert_fusion(model, fused)
            trained = [p for p in model.parameters() if p.requires_grad]
            if main_grad is not None:
                self.assertTrue(all(p.grad_added_to_main_grad for p in trained))
            grads = [(p.grad if main_grad is None else p.main_grad).clone() for p in trained]
            published = (buffer.tokens_per_expert.clone(), int(buffer.total_recv_tokens.item()))
            return (y.detach(), x.grad, topk_w.grad), grads, published

        if bitwise:
            # Run the fused op twice and compare: with the deterministic routing-weight gradient the
            # overlap path reproduces its output and every gradient bit for bit across runs.
            (outs_a, grads_a, _), (outs_b, grads_b, _) = run(True), run(True)
            names = ["output", "input grad", "topk weights grad"][: 3 if input_grad else 1]
            names += [f"weight grad {i}" for i in range(len(grads_a))]
            for name, got, want in zip(names, [*outs_a, *grads_a], [*outs_b, *grads_b]):
                self.assertTrue(torch.equal(got, want), f"{name} is not bitwise reproducible")
            return
        (ref_outs, ref_grads, ref_published), (outs, grads, published) = run(False), run(True)
        # The fused op publishes the buffer counters as the unfused ops do: the kept tokens per
        # expert and the recv total before any drop, which exceeds the kept total on overflow.
        kept = int(published[0].sum())
        self.assertTrue(torch.equal(published[0], ref_published[0]), "per-expert counts")
        self.assertEqual(published[1], ref_published[1], "recv total")
        if OVERFLOW:
            self.assertGreater(published[1], config.recv_capacity_per_rank)
            self.assertGreater(published[1], kept)
        # Single elements may round differently where the unfused ops compute the SwiGLU in their
        # own kernel, and the unfused MXFP8 ops round to BF16 before quantizing, so compare in
        # norm, within the E4M3 epsilon for MXFP8.
        norm_rtol = 2e-2 if recipe is None else 1 / 32
        outputs_in_norm = (recipe is None and UNFUSED_BF16_MLP_REFERENCE) or params_to_bf16
        if not input_grad:
            self.assertTrue(all(g is None for g in outs[1:] + ref_outs[1:]))
        for got, want in zip(outs[: 3 if input_grad else 1], ref_outs):
            if outputs_in_norm:
                _assert_close_in_norm(got, want, rtol=norm_rtol)
            else:
                torch.testing.assert_close(got, want, rtol=2e-2, atol=2e-2)
        for g, g_ref in zip(grads, ref_grads):
            if recipe is None and not (UNFUSED_BF16_MLP_REFERENCE or params_to_bf16):
                torch.testing.assert_close(g, g_ref, rtol=2e-2, atol=2e-2)
            else:
                _assert_close_in_norm(g, g_ref, rtol=norm_rtol)

    @staticmethod
    def _moe_fusion(fused):
        """Context in which the fuser may select FusedMoE, or runs with the overlap off so that
        the MoE ops stay unfused."""
        from transformer_engine.pytorch.ops.fused import moe_overlap

        if fused:
            return nullcontext()
        return mock.patch.object(moe_overlap, "_moe_overlap_enabled", return_value=False)

    def _assert_fusion(self, model, fused):
        """Check that ``model`` ran FusedMoE exactly when ``fused``."""
        from transformer_engine.pytorch.ops.fused import moe_overlap

        ran = any(
            isinstance(op, moe_overlap.FusedMoE)
            for group in model._module_groups
            for op, _ in getattr(group, "_forward_ops", [])
        )
        self.assertEqual(ran, fused)

    def _moe_calls(self, num_calls):
        """(tokens, topk_idx, topk_weights, grad_output) of calls that each route differently."""
        gen = torch.Generator(device=self.cfg.device).manual_seed(8)
        topk_idx, tokens, w = _make_identity_inputs(self.cfg.rank, self.cfg.ep_size)
        return [
            (
                tokens.roll(i, 0),
                (topk_idx + i) % self.cfg.num_experts,
                w,
                torch.randn(tokens.shape, device=self.cfg.device, generator=gen).to(torch.bfloat16),
            )
            for i in range(num_calls)
        ]

    @staticmethod
    def _moe_call(model, tokens, topk_idx, w, grad, *, tokens_grad=True, weights_grad=True):
        """Forward, then backward when ``grad`` is given: (output, tokens grad, topk_weights
        grad). Parameter gradients accumulate on the parameters."""
        x = tokens.clone().requires_grad_(tokens_grad)
        topk_w = w.clone().requires_grad_(weights_grad)
        y = model(x, topk_idx, topk_w, topk_idx)
        if grad is not None:
            y.backward(grad)
        return y.detach(), x.grad, topk_w.grad

    @staticmethod
    def _param_grads(model):
        return [None if p.grad is None else p.grad.clone() for p in model.parameters()]

    def _assert_moe_close(
        self, got, ref, in_norm=UNFUSED_BF16_MLP_REFERENCE, outputs_in_norm=True, rtol=2e-2
    ):
        """Fused and unfused MoE results, nested in lists, agree within ``rtol``; with in_norm the
        grouped weight gradients in norm, and with outputs_in_norm as well the outputs and input
        gradients."""
        if isinstance(ref, (list, tuple)):
            self.assertEqual(len(got), len(ref))
            for g, r in zip(got, ref):
                self._assert_moe_close(g, r, in_norm, outputs_in_norm, rtol)
        elif ref is None:
            self.assertIsNone(got)
        elif in_norm and (outputs_in_norm or ref.dim() == 3):
            _assert_close_in_norm(got, ref, rtol=rtol)
        else:
            torch.testing.assert_close(got, ref, rtol=rtol, atol=rtol)

    @_eager_test_include
    @_overflow_test_include
    @_mxfp8_align_test
    @_overlap_test
    def test_moe_overlap_inference(self):
        """Forward only, under no_grad, the fused op matches the unfused ops and publishes the
        same per-expert counts and recv total, also when tokens overflow the capacity. It is
        selected with accumulate_into_main_grad, as no weight gradient runs."""
        topk_idx, tokens, w = _make_identity_inputs(self.cfg.rank, self.cfg.ep_size)
        for recipe in _overlap_recipes():
            with self.subTest(recipe=recipe):
                config = self._overlap_config(recipe)
                buffer = self._make_buffer_from_config(config)
                ops = self._moe_ops(config, buffer, accumulate_into_main_grad=True)
                for p in (ops[1].weight, ops[3].weight):
                    p.main_grad = torch.zeros(p.size(), dtype=torch.float32, device=self.cfg.device)
                results = []
                for fused in (False, True):
                    buffer.tokens_per_expert.fill_(-1)
                    buffer.total_recv_tokens.fill_(-1)
                    with self._moe_fusion(fused), torch.no_grad(), te.autocast(
                        enabled=recipe is not None, recipe=recipe
                    ):
                        model = te_ops.Sequential(*ops)
                        out = model(tokens, topk_idx, w, topk_idx)
                    torch.cuda.synchronize()
                    self._assert_fusion(model, fused)
                    results.append(
                        (out, buffer.tokens_per_expert.clone(), int(buffer.total_recv_tokens))
                    )
                (ref_out, ref_counts, ref_total), (out, counts, total) = results
                _assert_close_in_norm(out, ref_out, rtol=2e-2 if recipe is None else 1 / 16)
                self.assertTrue(torch.equal(counts, ref_counts), "published per-expert counts")
                self.assertEqual(total, ref_total, "published recv total")
                if OVERFLOW:
                    self.assertGreater(total, int(counts.sum()))

    @_eager_test_include
    @_mxfp8_align_test
    @_overlap_test
    def test_moe_overlap_rank_without_tokens(self):
        """Every token picks the first expert of ranks 0 and 1, so the other ranks and the other
        experts of ranks 0 and 1 receive no tokens. The fused op matches the unfused ops, and
        the weight gradients of the experts without tokens are zero."""
        if self.cfg.ep_size < 3:
            self.skipTest("needs a rank that receives no tokens")
        config = self._overlap_config()
        ops = self._moe_ops(config, self._make_buffer_from_config(config))
        tokens, _, w, grad = self._moe_calls(1)[0]
        topk_idx = torch.tensor([0, NUM_LOCAL_EXPERTS], device=self.cfg.device).repeat(
            TOKENS_PER_RANK, 1
        )
        results = []
        for fused in (False, True):
            for p in (*ops[1].parameters(), *ops[3].parameters()):
                p.grad = None
            with self._moe_fusion(fused):
                model = te_ops.Sequential(*ops)
                out = self._moe_call(model, tokens, topk_idx, w, grad)
            torch.cuda.synchronize()
            self._assert_fusion(model, fused)
            results.append((out, self._param_grads(model)))
        self._assert_moe_close(results[1], results[0])
        has_tokens = self.cfg.rank < 2
        for g in results[1][1]:
            per_expert = g.view(NUM_LOCAL_EXPERTS, -1)
            self.assertEqual(int(per_expert[int(has_tokens) :].count_nonzero()), 0)
            if has_tokens:
                self.assertGreater(int(per_expert[0].count_nonzero()), 0)

    @_eager_test_include
    @_mxfp8_align_test
    @_overlap_test
    def test_moe_overlap_rank_without_input_grad(self):
        """Rank 0 needs neither the token nor the routing weight gradient, its peers do. Every
        rank joins the reverse dispatch, and the peers' gradients match a run where all ranks
        need them."""
        if self.cfg.ep_size < 2:
            self.skipTest("needs a peer rank")
        config = self._overlap_config()
        model = te_ops.Sequential(*self._moe_ops(config, self._make_buffer_from_config(config)))
        args = (model, *self._moe_calls(1)[0])
        needs_grad = self.cfg.rank != 0
        _, ref_x_grad, ref_w_grad = self._moe_call(*args)
        _, x_grad, w_grad = self._moe_call(*args, tokens_grad=needs_grad, weights_grad=needs_grad)
        torch.cuda.synchronize()
        self._assert_fusion(model, True)
        if needs_grad:
            torch.testing.assert_close(x_grad, ref_x_grad)
            torch.testing.assert_close(w_grad, ref_w_grad)
        else:
            self.assertIsNone(x_grad)
            self.assertIsNone(w_grad)

    @_mxfp8_align_test
    @_overlap_test
    def test_moe_overlap_rejects_sm_env(self):
        """An NCCL EP SM-count variable set at ep_bootstrap is rejected when the overlapped op runs.
        Runs in the pass that sets one."""
        if DISPATCH_SMS_ENV is None:
            self.skipTest("needs NCCL_EP_DISPATCH_SMS set at ep_bootstrap")
        config = self._overlap_config()
        model = te_ops.Sequential(*self._moe_ops(config, self._make_buffer_from_config(config)))
        tokens, topk_idx, w, _ = self._moe_calls(1)[0]
        with self.assertRaisesRegex(RuntimeError, "unset NCCL_EP_DISPATCH_SMS before ep_bootstrap"):
            self._moe_call(model, tokens, topk_idx, w, None)

    @_mxfp8_align_test
    @_overlap_test
    def test_moe_overlap_ignores_sm_env_after_bootstrap(self):
        """An NCCL EP SM-count variable set after ep_bootstrap, which NCCL EP does not read, leaves
        the overlapped op running and matching the unfused ops."""
        if DISPATCH_SMS_ENV is not None:
            self.skipTest("NCCL_EP_DISPATCH_SMS is set at ep_bootstrap")
        os.environ["NCCL_EP_DISPATCH_SMS"] = "1"
        try:
            self._check_moe_overlap_op(None)
        finally:
            os.environ.pop("NCCL_EP_DISPATCH_SMS", None)

    @_mxfp8_align_test
    @_overlap_test
    def test_moe_overlap_cuda_graph(self):
        """The fused forward and backward, captured in a CUDA graph after warmup and replayed with
        new routing, tokens, topk_weights, output gradient and weights, match the unfused ops; in
        BF16, and under MXFP8 transport with BF16 and with MXFP8 weight parameters."""
        device = self.cfg.device
        cases = [(recipe, False) for recipe in _overlap_recipes()]
        if len(cases) > 1:
            cases.append((MXFP8BlockScaling(), True))
        for recipe, quantized_weights in cases:
            with self.subTest(recipe=recipe, quantized_weights=quantized_weights):
                config = self._overlap_config(recipe)
                if (
                    quantized_weights
                    and torch.cuda.get_device_capability() == (10, 7)
                    and config.recv_capacity_per_rank == 256
                ):
                    self.skipTest(
                        "SM 10.7 MXFP8 main_grad weight gradients need more than 256 rows"
                    )
                # MXFP8 weight parameters take their gradients in main_grad.
                with te.quantized_model_init(enabled=quantized_weights, recipe=recipe):
                    ops, ref_ops = (
                        self._moe_ops(
                            config,
                            self._make_buffer_from_config(config),
                            accumulate_into_main_grad=quantized_weights,
                        )
                        for _ in range(2)
                    )
                if recipe is not None:
                    self._scale_weights(ops)
                    self._scale_weights(ref_ops)
                tokens, topk_idx, w, grad = (t.clone() for t in self._moe_calls(1)[0])
                x = tokens.requires_grad_(True)
                topk_w = w.requires_grad_(True)
                model = te_ops.Sequential(*ops)
                ref_model = te_ops.Sequential(*ref_ops)
                params = list(model.parameters())
                if quantized_weights:
                    for p in (*params, *ref_model.parameters()):
                        p.main_grad = torch.zeros(p.size(), dtype=torch.float32, device=device)
                out = {}

                def grads(parameters):
                    return [
                        (p.main_grad if quantized_weights else p.grad).clone() for p in parameters
                    ]

                def step():
                    for t in (x, topk_w, *params):
                        t.grad = None
                    if quantized_weights:
                        for p in params:
                            p.main_grad.zero_()
                    with te.autocast(enabled=recipe is not None, recipe=recipe):
                        out["y"] = model(x, topk_idx, topk_w, topk_idx)
                        out["y"].backward(grad)

                graph = self._capture(step)
                self._assert_fusion(model, True)
                # Replay with other routing, tokens, topk_weights and output gradient.
                new_idx, new_tokens, new_w = _make_moe_inputs(self.cfg.rank, self.cfg.ep_size)
                gen = torch.Generator(device=device).manual_seed(9)
                new_grad = torch.randn(new_tokens.shape, device=device, generator=gen)
                call = (new_tokens, new_idx, new_w, new_grad.to(torch.bfloat16))
                with torch.no_grad():
                    for static, value in zip((x, topk_idx, topk_w, grad), call):
                        static.copy_(value)
                    # Update the weights in place, as an optimizer step does.
                    for weights in (ops, ref_ops):
                        if recipe is None:
                            for p in (*weights[1].parameters(), *weights[3].parameters()):
                                p.mul_(-0.5)
                        else:
                            self._scale_weights(weights, seed=7)
                graph.replay()
                got = (
                    (out["y"].detach().clone(), x.grad.clone(), topk_w.grad.clone()),
                    grads(params),
                )
                for p in ref_model.parameters():
                    p.grad = None
                with self._moe_fusion(False), te.autocast(
                    enabled=recipe is not None, recipe=recipe
                ):
                    ref = (self._moe_call(ref_model, *call), grads(ref_model.parameters()))
                torch.cuda.synchronize()
                # The unfused MXFP8 ops requantize to E4M3, so they are compared in norm at its
                # tolerance.
                if recipe is None:
                    self._assert_moe_close(got, ref)
                else:
                    self._assert_moe_close(got, ref, in_norm=True, rtol=1 / 16)

    @_mxfp8_align_test
    @_overlap_test
    def test_moe_overlap_cuda_graph_main_grad(self):
        """Graph replay accumulates both microbatches and preserves untouched experts' gradients."""
        self._require_mxfp8_shapes()
        if self.cfg.ep_size < 4:
            self.skipTest("Changing the two hot ranks needs at least four EP ranks")
        recipe = MXFP8BlockScaling()
        config = self._overlap_config(recipe)
        if torch.cuda.get_device_capability() == (10, 7) and config.recv_capacity_per_rank == 256:
            self.skipTest("SM 10.7 MXFP8 main_grad weight gradients need more than 256 rows")
        device = self.cfg.device
        initial_grad = 0.125
        microbatches = 2

        def calls(replay):
            values = []
            for mb in range(microbatches):
                gen = torch.Generator(device=device).manual_seed(
                    41000 + self.cfg.rank * 1000 + replay * 100 + mb
                )
                x = (
                    torch.randn((TOKENS_PER_RANK, HIDDEN_DIM), device=device, generator=gen) * 0.25
                ).bfloat16()
                if replay == 0:
                    ids = (
                        torch.arange(TOKENS_PER_RANK * TOP_K, device=device).reshape(
                            TOKENS_PER_RANK, TOP_K
                        )
                        + self.cfg.rank * TOKENS_PER_RANK * TOP_K
                        + mb * TOP_K
                    )
                    ids = ids % self.cfg.num_experts
                else:
                    # One expert on each of two hot ranks; change experts between microbatches.
                    first_rank = 0 if replay == 1 else 2
                    ids = torch.tensor(
                        [
                            first_rank * NUM_LOCAL_EXPERTS + mb % NUM_LOCAL_EXPERTS,
                            (first_rank + 1) * NUM_LOCAL_EXPERTS + mb % NUM_LOCAL_EXPERTS,
                        ],
                        device=device,
                    ).repeat(TOKENS_PER_RANK, 1)
                probs = (
                    torch.softmax(
                        torch.randn((TOKENS_PER_RANK, TOP_K), device=device, generator=gen),
                        -1,
                    )
                    .bfloat16()
                    .float()
                )
                dy = torch.randn(x.shape, device=device, generator=gen).bfloat16()
                values.append((x, ids, probs, dy))
            return values

        for main_dtype, frozen_fc1 in itertools.product(
            (torch.bfloat16, torch.float32), (False, True)
        ):
            with self.subTest(main_grad=main_dtype, frozen_fc1=frozen_fc1):
                with te.quantized_model_init(enabled=True, recipe=recipe):
                    ops, ref_ops = (
                        self._moe_ops(
                            config,
                            self._make_buffer_from_config(config),
                            accumulate_into_main_grad=True,
                            ffn=HIDDEN_DIM // 2,
                        )
                        for _ in range(2)
                    )
                for weights in (ops, ref_ops):
                    self._scale_weights(weights)
                    weights[1].weight.requires_grad_(not frozen_fc1)
                model, ref_model = (te_ops.Sequential(*weights) for weights in (ops, ref_ops))
                params, ref_params = list(model.parameters()), list(ref_model.parameters())
                for p in (*params, *ref_params):
                    p.main_grad = torch.full(p.shape, initial_grad, dtype=main_dtype, device=device)
                    p.overwrite_main_grad = False
                    p.grad_added_to_main_grad = False
                original_grads = [(p.main_grad, p.main_grad.data_ptr()) for p in params]
                static = [
                    (
                        x.clone().requires_grad_(),
                        ids.clone(),
                        probs.clone().requires_grad_(),
                        dy.clone(),
                    )
                    for x, ids, probs, dy in calls(0)
                ]
                outputs = [None] * microbatches

                def step():
                    for p in params:
                        p.main_grad.fill_(initial_grad)
                    for mb, (x, ids, probs, dy) in enumerate(static):
                        x.grad = None
                        probs.grad = None
                        with te.autocast(enabled=True, recipe=recipe):
                            outputs[mb] = model(x, ids, probs, ids)
                            outputs[mb].backward(dy)

                graph = self._capture(step)
                try:
                    self._assert_fusion(model, True)
                    # Run every replay and snapshot its results first; assert afterward. Both the
                    # replayed graph and the unfused reference are collective, so an assertion that
                    # raised mid-loop would desync the ranks and hang instead of failing.
                    snapshots = []
                    for replay in range(3):
                        replay_calls = calls(replay)
                        with torch.no_grad():
                            for dst, src in zip(static, replay_calls):
                                for tensor, value in zip(dst, src):
                                    tensor.copy_(value)
                        graph.replay()
                        torch.cuda.synchronize()
                        got = [
                            (y.detach().clone(), x.grad.clone(), probs.grad.clone())
                            for y, (x, _, probs, _) in zip(outputs, static)
                        ]
                        got_grads = [p.main_grad.clone() for p in params]
                        for p in ref_params:
                            p.main_grad.fill_(initial_grad)
                        # GroupedMLP_CuTeGEMMGLU computes a frozen FC1's weight gradient when FC2
                        # needs one, so the frozen-FC1 reference runs the basic ops.
                        unfused_reference = (
                            mock.patch.object(
                                te_ops.fused.GroupedMLP_CuTeGEMMGLU,
                                "is_supported",
                                return_value=False,
                            )
                            if frozen_fc1
                            else nullcontext()
                        )
                        with self._moe_fusion(False), unfused_reference, te.autocast(
                            enabled=True, recipe=recipe
                        ):
                            ref = [self._moe_call(ref_model, *call) for call in replay_calls]
                        torch.cuda.synchronize()
                        snapshots.append(
                            {
                                "replay": replay,
                                "got": got,
                                "ref": ref,
                                "got_grads": got_grads,
                                "ref_grads": [p.main_grad.clone() for p in ref_params],
                                "counts": ops[0].buffer.tokens_per_expert.clone(),
                                "ref_counts": ref_ops[0].buffer.tokens_per_expert.clone(),
                                "total_recv": int(ops[0].buffer.total_recv_tokens.item()),
                                "ref_total_recv": int(ref_ops[0].buffer.total_recv_tokens.item()),
                            }
                        )
                    # The reference model's composition is the same on every rank and every replay.
                    self._assert_fusion(ref_model, False)
                    for snap in snapshots:
                        replay = snap["replay"]
                        self._assert_moe_close(snap["got"], snap["ref"], in_norm=True, rtol=1 / 16)
                        active_ranks = (
                            range(self.cfg.ep_size)
                            if replay == 0
                            else ((0, 1) if replay == 1 else (2, 3))
                        )
                        for p, grad, ref_grad, original in zip(
                            params, snap["got_grads"], snap["ref_grads"], original_grads
                        ):
                            # Subtract the sentinel so it cannot mask a missing weight gradient.
                            _assert_close_in_norm(
                                grad.float() - initial_grad,
                                ref_grad.float() - initial_grad,
                                rtol=1 / 16,
                            )
                            if frozen_fc1 and p is ops[1].weight:
                                self.assertTrue(
                                    torch.equal(grad, torch.full_like(grad, initial_grad))
                                )
                                self.assertTrue(torch.equal(ref_grad, grad))
                            else:
                                self.assertTrue(p.grad_added_to_main_grad)
                                self.assertEqual(
                                    bool(torch.count_nonzero(grad.float() - initial_grad)),
                                    self.cfg.rank in active_ranks,
                                )
                            self.assertIsNone(p.grad)
                            self.assertIs(p.main_grad, original[0])
                            self.assertEqual(p.main_grad.data_ptr(), original[1])
                        counts = snap["counts"]
                        self.assertTrue(torch.equal(counts, snap["ref_counts"]))
                        self.assertEqual(snap["total_recv"], snap["ref_total_recv"])
                        self.assertLess(snap["total_recv"], config.recv_capacity_per_rank)
                        if replay:
                            self.assertTrue(bool((counts == 0).any()))
                finally:
                    graph.reset()
                    torch.cuda.synchronize()

    @_eager_test_include
    @_mxfp8_align_test
    @_overlap_test
    def test_moe_overlap_host_objects(self):
        """Under MXFP8, with BF16 and with MXFP8 weight parameters, every forward prepares the
        GEMM operands of both weights anew, a later call copies no quantizer, the EP calls
        quantize their inputs, and the inputs quantized into the symm-mem window share one
        storage."""
        from transformer_engine.pytorch.tensor.mxfp8_tensor import MXFP8Quantizer

        if len(_overlap_recipes()) < 2:
            self.skipTest("MXFP8 FusedMoE does not support these shapes")
        recipe = MXFP8BlockScaling()
        config = self._overlap_config(recipe)
        if torch.cuda.get_device_capability() == (10, 7) and config.recv_capacity_per_rank == 256:
            self.skipTest("SM 10.7 MXFP8 main_grad weight gradients need more than 256 rows")
        tokens, topk_idx, w, grad = self._moe_calls(1)[0]
        for quantized_weights in (False, True):
            with self.subTest(quantized_weights=quantized_weights):
                # MXFP8 weight parameters take their gradients in main_grad.
                with te.quantized_model_init(enabled=quantized_weights, recipe=recipe):
                    model = te_ops.Sequential(
                        *self._moe_ops(
                            config,
                            self._make_buffer_from_config(config),
                            accumulate_into_main_grad=True,
                        )
                    )
                for p in model.parameters():
                    p.main_grad = torch.zeros(p.size(), dtype=torch.float32, device=self.cfg.device)
                weight_operands = mock.Mock(wraps=tex.ep_mxfp8_weight_operands)
                dispatch = mock.Mock(wraps=tex.ep_dispatch_gemm_fwd)
                combine_bwd = mock.Mock(wraps=tex.ep_combine_gemm_bwd)
                quantize = mock.Mock(wraps=tex.quantize)
                with mock.patch.multiple(
                    tex,
                    ep_mxfp8_weight_operands=weight_operands,
                    ep_dispatch_gemm_fwd=dispatch,
                    ep_combine_gemm_bwd=combine_bwd,
                    quantize=quantize,
                ):
                    for _ in range(2):
                        copies = mock.patch.object(
                            MXFP8Quantizer, "copy", autospec=True, side_effect=MXFP8Quantizer.copy
                        )
                        with copies as copy, te.autocast(recipe=recipe):
                            self._moe_call(model, tokens, topk_idx, w, grad)
                torch.cuda.synchronize()
                self._assert_fusion(model, True)
                self.assertEqual(weight_operands.call_count, 4, "weight operands per forward")
                self.assertEqual(copy.call_count, 0, "quantizer copies in a later call")
                self.assertEqual(quantize.call_count, 0, "transport quantize outside the EP calls")
                symm = [
                    c.kwargs["transport_out"]
                    for c in dispatch.call_args_list + combine_bwd.call_args_list
                    if c.kwargs["symm_input"]
                ]
                self.assertTrue(all(t is symm[0] for t in symm), "window storages")
                if tex.ep_zero_copy_supported():
                    self.assertEqual(len(symm), 4, "inputs quantized into the window")

    @_eager_test_include
    @_mxfp8_align_test
    @_overlap_test
    def test_moe_overlap_mxfp8_dispatch_window_reuse(self):
        """Under MXFP8, fused calls with T, T/2 and T tokens per rank match the unfused ops and
        quantize their inputs into window storage of their own shape. Without the window the output
        and input gradients are the same, and the ops then run unfused as fresh ones do."""
        from transformer_engine.pytorch.ops.fused import moe_overlap

        if len(_overlap_recipes()) < 2:
            self.skipTest("MXFP8 FusedMoE does not support these shapes")
        recipe = MXFP8BlockScaling()
        config = self._overlap_config(recipe)
        ops, ref_ops = (
            self._moe_ops(config, self._make_buffer_from_config(config)) for _ in range(2)
        )
        self._scale_weights(ops)
        self._scale_weights(ref_ops)
        tokens, topk_idx, w, grad = self._moe_calls(1)[0]

        def run(op_list, rows, fused=True):
            model = te_ops.Sequential(*op_list)
            with self._moe_fusion(fused), te.autocast(recipe=recipe):
                out = self._moe_call(model, tokens[:rows], topk_idx[:rows], w[:rows], grad[:rows])
            torch.cuda.synchronize()
            self._assert_fusion(model, fused)
            grads = self._param_grads(model)
            for p in model.parameters():
                p.grad = None
            return out, grads

        dispatch = mock.Mock(wraps=tex.ep_dispatch_gemm_fwd)
        combine_bwd = mock.Mock(wraps=tex.ep_combine_gemm_bwd)
        storages = []
        for rows in (TOKENS_PER_RANK, TOKENS_PER_RANK // 2, TOKENS_PER_RANK):
            with mock.patch.multiple(
                tex, ep_dispatch_gemm_fwd=dispatch, ep_combine_gemm_bwd=combine_bwd
            ):
                got = run(ops, rows)
            self._assert_moe_close(got, run(ref_ops, rows, fused=False), in_norm=True, rtol=1 / 16)
            storage, grad_storage = (
                m.call_args.kwargs["transport_out"] for m in (dispatch, combine_bwd)
            )
            if tex.ep_zero_copy_supported():
                self.assertIs(grad_storage, storage, "window storage of the backward")
                self.assertEqual(storage._rowwise_data.shape[0], rows, "window storage rows")
                storages.append(storage)
        if storages:
            self.assertIsNot(storages[1], storages[0], "window storage after fewer tokens")
            self.assertIsNot(storages[2], storages[1], "window storage after more tokens")

        window = run(ops, TOKENS_PER_RANK)
        with mock.patch.object(moe_overlap, "_get_or_create_dispatch_window", return_value=None):
            no_window = run(ops, TOKENS_PER_RANK)
        # The routing-weight gradient reduces atomically, so the window and no-window runs match
        # within tolerance rather than bit for bit.
        self._assert_moe_close(no_window, window, in_norm=True, rtol=1 / 16)
        self._assert_moe_close(
            run(ops, TOKENS_PER_RANK, fused=False),
            run(ref_ops, TOKENS_PER_RANK, fused=False),
            in_norm=True,
            rtol=1e-3,
        )

    # Autograd


def _init_distributed():
    dist.init_process_group(backend="nccl")
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    try:
        from torch.distributed import _symmetric_memory as _symm_mem

        _symm_mem.set_backend("NCCL")
    except (ImportError, RuntimeError):
        pass


if __name__ == "__main__":
    _init_distributed()
    loader = unittest.TestLoader()
    name_filter = os.environ.get("NVTE_EP_TEST_FILTER")
    if name_filter:
        loader.testMethodPrefix = name_filter
    suite = unittest.TestSuite(
        (
            loader.loadTestsFromTestCase(TestEP),
            loader.loadTestsFromTestCase(TestMoeEpSequential),
        )
    )
    runner = unittest.TextTestRunner(stream=sys.stdout, verbosity=2)
    result = runner.run(suite)
    dist.barrier()
    ep_finalize()
    # Deregister symm-mem windows while the comm is still valid.
    release_symm_mem_pool()
    dist.destroy_process_group()
    sys.exit(0 if result.wasSuccessful() else 1)
