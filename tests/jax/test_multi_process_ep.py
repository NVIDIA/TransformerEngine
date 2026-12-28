# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.
"""Multi-process unit tests for the TE-JAX Expert Parallelism (EP) primitives.

Default mesh is (dp=2, ep=2); override via ``NVTE_TEST_EP_MESH=DPxEP``.
Coverage:

  - ``ep_bootstrap`` rejects when ``ep_resource`` is unset.
  - Individual primitives (``ep_prepare``, ``ep_dispatch_fwd``, ``ep_combine_fwd``)
    round-trip an identity expert → output ≈ tokens.
  - ``ep_dispatch`` custom_vjp: ``grad_tokens ≈ TOP_K · tokens`` (closed form).
  - ``ep_combine`` custom_vjp: ``max|grad_eo| ≈ eo_const / TOP_K`` (closed form).
  - ``ep_dispatch`` custom_vjp: exact per-(t, k) ``grad_topk_weights`` under
    skewed upstream gradients (no k-axis averaging).
  - HLO reshard guard: compile-only, no XLA collectives outside the EP FFI.
  - Drop-on-overflow: ``ep_finalize`` + re-bootstrap with a small recv capacity
    drops the overflow instead of trapping; ``total_recv_tokens`` reports the
    pre-drop demand.

Launch via tests/jax/multi_process_launch_ep.sh (one process per GPU).
"""

import ctypes
import ctypes.util
import importlib
import os
import re
import sys
import unittest
import warnings
from unittest import mock

import jax
import jax.experimental.multihost_utils as jmu
import jax.numpy as jnp
import numpy as np
from jax.sharding import Mesh, NamedSharding, PartitionSpec

from utils import is_devices_enough
import transformer_engine.jax  # noqa: F401 -- registers the transformer_engine_jax module alias
import transformer_engine_jax
from transformer_engine.jax.sharding import MeshResource, global_shard_guard
from transformer_engine.jax.ep import (
    EpLayerConfig,
    ep_bootstrap,
    ep_finalize,
    ep_dispatch,
    ep_combine,
    _ep_domain_for_rank,
    _ep_flattened_replica_groups,
)
from transformer_engine.jax.cpp_extensions.ep import (
    ep_prepare,
    ep_dispatch_fwd,
    ep_combine_fwd,
    get_ep_config,
    _leading_axis_ok,
    _ep_spec_ok,
    is_ep_borrowed_comm_built,
    use_nccl_comm_from_xla,
)
from transformer_engine.jax.cpp_extensions.misc import TEDType
from transformer_engine.jax.version_utils import (
    is_collective_stream_supported,
    is_xla_ffi_collectives_supported,
)

# ── Test config ─────────────────────────────────────────────────────────────
# NCCL EP requires NUM_LOCAL_EXPERTS*ep % 4 == 0 (TMA alignment in
# device/hybridep_adapter.cu:511). With NUM_LOCAL_EXPERTS=2, ep must be even.

NUM_LOCAL_EXPERTS = 2  # per-rank → num_experts = NLE * EP
HIDDEN_DIM = 32
TOP_K = 2
TOKENS_PER_DP_SHARD = 4  # per device along dp
# EpLayerConfig.topk_idx_dtype must match this file's topk_idx arrays (always int32):
# ncclEpImportHandle consumes it on every dispatch/combine/_bwd call.
TOPK_IDX_DTYPE = int(TEDType.kInt32)


def _factor_dp_ep(num_procs):
    """Default to a (2, 2) mesh. Override via ``NVTE_TEST_EP_MESH=DPxEP``.

    NUM_LOCAL_EXPERTS*ep must be a multiple of 4 for NCCL EP's TMA alignment.
    """
    override = os.environ.get("NVTE_TEST_EP_MESH")
    if override:
        dp_str, ep_str = override.lower().split("x")
        dp, ep = int(dp_str), int(ep_str)
        if dp * ep != num_procs:
            raise ValueError(
                f"NVTE_TEST_EP_MESH={override!r} does not multiply to num_procs={num_procs}"
            )
        if (NUM_LOCAL_EXPERTS * ep) % 4 != 0:
            raise ValueError(
                f"NUM_LOCAL_EXPERTS*ep ({NUM_LOCAL_EXPERTS}*{ep}) must be a multiple of 4 "
                "for NCCL EP TMA alignment"
            )
        return dp, ep
    if num_procs != 4:
        raise ValueError(
            f"default mesh expects exactly 4 ranks (got {num_procs}); set "
            "NVTE_TEST_EP_MESH=DPxEP to override"
        )
    return 2, 2


def _build_mesh(dp, ep):
    devs = np.asarray(jax.devices()).reshape(dp, ep)
    return Mesh(devs, ("dp", "ep"))


def _cudart():
    # Defer loading CUDA so test collection does not require it.
    if not hasattr(_cudart, "_lib"):
        _cudart._lib = ctypes.CDLL(ctypes.util.find_library("cudart") or "libcudart.so")
    return _cudart._lib


def _cuda_device_count():
    """Return the number of CUDA-visible devices."""
    n = ctypes.c_int()
    assert _cudart().cudaGetDeviceCount(ctypes.byref(n)) == 0
    return n.value


def _cuda_current_device():
    d = ctypes.c_int()
    assert _cudart().cudaGetDevice(ctypes.byref(d)) == 0
    return d.value


def _cuda_set_device(d):
    assert _cudart().cudaSetDevice(d) == 0


def _local_device_sm():
    """Return SM major*10+minor of the first local CUDA device, or None."""
    try:
        dev = jax.local_devices()[0]
        cap = getattr(dev, "compute_capability", None)
        if cap is None:
            return None
        major, minor = (int(x) for x in str(cap).split("."))
        return major * 10 + minor
    except Exception:
        return None


class TestEP(unittest.TestCase):
    # Selects the EP comm path for this class. False forces the self-hosted NCCL
    # comm; the TestEPBorrowedComm subclass flips it to exercise the borrowed path.
    USE_BORROWED_COMM = False
    DETERMINISTIC = True

    @classmethod
    def _bootstrap(cls, num_procs, rank):
        """Initialize the test mesh, communicator, and layer configuration."""
        cls.num_procs = num_procs
        cls.rank = rank
        cls.dp, cls.ep = _factor_dp_ep(cls.num_procs)
        cls.num_experts = NUM_LOCAL_EXPERTS * cls.ep
        # recv_capacity is per-DP-group (NCCL EP comms isolated per DP color).
        # Under PartitionSpec(("dp","ep"), None) each EP group sees
        # T_global/dp = TOKENS_PER_DP_SHARD tokens total; pad for routing skew.
        T_per_ep_group = TOKENS_PER_DP_SHARD
        active_experts = min(cls.num_experts, T_per_ep_group * TOP_K)
        overconc = cls.num_experts // active_experts
        cls.recv_capacity_per_rank = (
            NUM_LOCAL_EXPERTS * max(T_per_ep_group * TOP_K, 16) * overconc * 2
        )
        cls.mesh = _build_mesh(cls.dp, cls.ep)
        cls.mr = MeshResource(dp_resource="dp", ep_resource="ep")
        with cls.mesh, global_shard_guard(cls.mr):
            ep_bootstrap(
                world_size=cls.num_procs,
                rank=cls.rank,
                num_experts=cls.num_experts,
                max_tokens_per_rank=TOKENS_PER_DP_SHARD,
                recv_capacity_per_rank=cls.recv_capacity_per_rank,
                hidden_dim=HIDDEN_DIM,
                deterministic=cls.DETERMINISTIC,
                num_topk=TOP_K,
                # Widest payload dtype the group will dispatch; lets
                # test_primitive_dispatch_combine_identity_dtypes sweep bf16/fp16/fp32.
                max_token_dtype=jnp.float32,
            )
        # Bootstrap must snapshot ep_size and num_ep_groups onto EpConfig so
        # abstract-eval never needs the active mesh.
        assert get_ep_config().ep_size == cls.ep
        assert get_ep_config().num_ep_groups == cls.dp
        # One layer config shared by all single-layer tests below; non-zero
        # alignment exercises dispatch_output_per_expert_alignment end-to-end.
        cls.hk = EpLayerConfig(
            top_k=TOP_K, dispatch_output_per_expert_alignment=16, topk_idx_dtype=TOPK_IDX_DTYPE
        )

    @classmethod
    def setUpClass(cls):
        sm = _local_device_sm()
        if sm is not None and sm < 90:
            raise unittest.SkipTest(f"NCCL EP requires SM>=90 (got SM{sm})")
        if cls.USE_BORROWED_COMM and not (
            is_ep_borrowed_comm_built() and is_xla_ffi_collectives_supported()
        ):
            raise unittest.SkipTest("EP borrowed-comm path needs a newer JAX/XLA build")
        cls._prev_comm_env = os.environ.get("NVTE_JAX_EP_NCCL_COMM_FROM_XLA")
        os.environ["NVTE_JAX_EP_NCCL_COMM_FROM_XLA"] = "1" if cls.USE_BORROWED_COMM else "0"
        # Drop any communicator a prior class left so we bootstrap on a clean slate.
        ep_finalize()
        cls._bootstrap(jax.device_count(), jax.process_index())

    @classmethod
    def tearDownClass(cls):
        # Leave a clean slate for the next class and restore the env override.
        ep_finalize()
        if cls._prev_comm_env is None:
            os.environ.pop("NVTE_JAX_EP_NCCL_COMM_FROM_XLA", None)
        else:
            os.environ["NVTE_JAX_EP_NCCL_COMM_FROM_XLA"] = cls._prev_comm_env

    # ── Bootstrap precondition ────────────────────────────────────────────

    def test_bootstrap_rejects_missing_ep_axis(self):
        """ep_bootstrap raises when MeshResource has no ep_resource."""
        with self.mesh, global_shard_guard(MeshResource()):
            with self.assertRaisesRegex(ValueError, "ep_resource"):
                ep_bootstrap(
                    world_size=self.num_procs,
                    rank=self.rank,
                    num_experts=self.num_experts,
                    max_tokens_per_rank=TOKENS_PER_DP_SHARD,
                    recv_capacity_per_rank=self.recv_capacity_per_rank,
                    hidden_dim=HIDDEN_DIM,
                )

    def test_finalize_restores_current_cuda_device(self):
        """Verify self-hosted teardown preserves the caller's current CUDA device."""
        if self.USE_BORROWED_COMM:
            self.skipTest("self-hosted communicator ownership test")
        if _cuda_device_count() < 2:
            self.skipTest("requires two CUDA-visible devices")
        jax.clear_caches()
        owner = _cuda_current_device()
        other = (owner + 1) % _cuda_device_count()
        _cuda_set_device(other)
        try:
            ep_finalize()
            current = _cuda_current_device()
        finally:
            _cuda_set_device(owner)
            # Re-bootstrap on every rank before an assertion can interrupt the collective.
            # Must match _bootstrap's max_token_dtype: this re-init replaces the group
            # config for the rest of the class's tests (e.g. the dtype sweep below).
            with self.mesh, global_shard_guard(self.mr):
                ep_bootstrap(
                    world_size=self.num_procs,
                    rank=self.rank,
                    num_experts=self.num_experts,
                    max_tokens_per_rank=TOKENS_PER_DP_SHARD,
                    recv_capacity_per_rank=self.recv_capacity_per_rank,
                    hidden_dim=HIDDEN_DIM,
                    num_topk=TOP_K,
                    max_token_dtype=jnp.float32,
                )
        self.assertEqual(current, other)

    # ── Helpers ───────────────────────────────────────────────────────────

    def _make_identity_inputs(self, nonuniform=False, dtype=jnp.bfloat16):
        """Identity routing + uniform weights — combined output ≈ tokens.

        ``nonuniform=False``: ``(t*TOP_K+k) % E`` (round-robin, near-balanced).
        ``nonuniform=True``: ``top1=0`` for every token, ``top2=1+(t%(E-1))`` —
        expert 0 absorbs the entire batch while the others split the second
        slot evenly. Exercises a skewed per-expert load.
        """
        T_global = TOKENS_PER_DP_SHARD * self.dp
        E = self.num_experts
        topk_idx = np.empty((T_global, TOP_K), dtype=np.int32)
        if nonuniform:
            assert TOP_K == 2, "non-uniform pattern assumes top_k=2"
            for t in range(T_global):
                topk_idx[t, 0] = 0
                topk_idx[t, 1] = 1 + (t % (E - 1))
        else:
            for t in range(T_global):
                for k in range(TOP_K):
                    topk_idx[t, k] = (t * TOP_K + k) % E
        topk_idx = jnp.asarray(topk_idx)
        topk_weights = jnp.full((T_global, TOP_K), 1.0 / TOP_K, dtype=jnp.float32)
        tokens = jnp.asarray(
            np.linspace(0.1, 0.9, T_global * HIDDEN_DIM, dtype=np.float32).reshape(
                T_global, HIDDEN_DIM
            ),
            dtype=dtype,
        )
        return T_global, topk_idx, tokens, topk_weights

    def _make_random_inputs(self, seed=42, nonuniform=True):
        """Random tokens + skewed top-2 routing (top1=0 always; top2 varies).

        Non-uniform load by default — guarantees expert 0 receives every token
        while the rest of the experts split the second slot. Use
        ``nonuniform=False`` for a balanced (t%E, (t+1)%E) pattern.
        """
        T_dp = TOKENS_PER_DP_SHARD * self.dp
        E = self.num_experts
        rng = np.random.default_rng(seed=seed)
        tokens = jnp.asarray(
            rng.standard_normal((T_dp, HIDDEN_DIM), dtype=np.float32) * 0.5,
            dtype=jnp.bfloat16,
        )
        topk_idx_np = np.empty((T_dp, TOP_K), dtype=np.int32)
        if nonuniform:
            assert TOP_K == 2, "non-uniform pattern assumes top_k=2"
            for t in range(T_dp):
                topk_idx_np[t, 0] = 0
                topk_idx_np[t, 1] = 1 + (t % (E - 1))
        else:
            for t in range(T_dp):
                a, b = t % E, (t + 1) % E
                topk_idx_np[t, 0], topk_idx_np[t, 1] = (a, b) if a < b else (b, a)
        topk_idx = jnp.asarray(topk_idx_np)
        topk_weights = jnp.asarray(np.full((T_dp, TOP_K), 1.0 / TOP_K, dtype=np.float32))
        return T_dp, tokens, topk_idx, topk_weights

    @staticmethod
    def _preweight_expert_out(expert_out, recv_topk_weights):
        """ep_combine is unweighted; mirror the caller-side weighting + mask."""
        mask = (recv_topk_weights != 0).astype(jnp.float32)[..., None]
        w = recv_topk_weights[..., None]
        return (expert_out.astype(jnp.float32) * w * mask).astype(expert_out.dtype)

    # ── Individual primitives (cpp_extensions level) ──────────────────────

    def test_two_handle_mems_no_aliasing(self):
        """Two ``ep_prepare`` calls in one jit must produce distinct handle_mem
        buffers so distinct logical layers never share prepared state."""
        _T, topk_idx, _tokens, _w = self._make_identity_inputs()
        layer_cfg_kwargs = dict(
            top_k=TOP_K, dispatch_output_per_expert_alignment=16, topk_idx_dtype=TOPK_IDX_DTYPE
        )
        ka, kb = EpLayerConfig(**layer_cfg_kwargs), EpLayerConfig(**layer_cfg_kwargs)
        dp_spec = PartitionSpec(("dp", "ep"), None)
        with self.mesh, global_shard_guard(self.mr):
            idx_s = jax.lax.with_sharding_constraint(topk_idx, NamedSharding(self.mesh, dp_spec))

            @jax.jit
            def run(idx):
                _tc_a, _trt_a, ha = ep_prepare(ka, idx)
                _tc_b, _trt_b, hb = ep_prepare(kb, idx)
                return ha, hb

            hm_a, hm_b = run(idx_s)
            hm_a.block_until_ready()
            hm_b.block_until_ready()
        # unsafe_buffer_pointer() requires an unsharded array; compare
        # per-shard pointers instead (also covers the single-shard case).
        ptrs_a = {s.data.unsafe_buffer_pointer() for s in hm_a.addressable_shards}
        ptrs_b = {s.data.unsafe_buffer_pointer() for s in hm_b.addressable_shards}
        self.assertTrue(ptrs_a.isdisjoint(ptrs_b))

    def test_two_layer_dispatch_no_handle_aliasing(self):
        """Two ep_dispatch calls in one jit must not clobber each other's routing
        state. A->B data edge forces XLA to order the collectives sequentially."""
        T_global, topk_idx, tokens, topk_w = self._make_identity_inputs(nonuniform=False)
        tokens_b = (tokens.astype(jnp.float32) * -1.0 + 0.25).astype(tokens.dtype)
        layer_cfg_kwargs = dict(
            top_k=TOP_K, dispatch_output_per_expert_alignment=16, topk_idx_dtype=TOPK_IDX_DTYPE
        )
        ka, kb = EpLayerConfig(**layer_cfg_kwargs), EpLayerConfig(**layer_cfg_kwargs)
        dp_spec = PartitionSpec(("dp", "ep"), None)
        ep_spec_3d = PartitionSpec(("dp", "ep"), None, None)
        ep_spec_2d = PartitionSpec(("dp", "ep"), None)
        with self.mesh, global_shard_guard(self.mr):
            idx_s = jax.lax.with_sharding_constraint(topk_idx, NamedSharding(self.mesh, dp_spec))
            ta = jax.lax.with_sharding_constraint(tokens, NamedSharding(self.mesh, dp_spec))
            tb = jax.lax.with_sharding_constraint(tokens_b, NamedSharding(self.mesh, dp_spec))
            w = jax.lax.with_sharding_constraint(topk_w, NamedSharding(self.mesh, dp_spec))

            def one_layer(hk, idx, toks, w_):
                recv_t, recv_w, hm, tc, _trt = ep_dispatch(
                    hk, idx, toks, w_, self.recv_capacity_per_rank
                )
                recv_t = jax.lax.with_sharding_constraint(
                    recv_t, NamedSharding(self.mesh, ep_spec_3d)
                )
                recv_w = jax.lax.with_sharding_constraint(
                    recv_w, NamedSharding(self.mesh, ep_spec_2d)
                )
                weighted = self._preweight_expert_out(recv_t, recv_w)
                return ep_combine(hk, hm, tc, weighted, T_global, out_sharding=(("dp", "ep"), None))

            @jax.jit
            def run(idx, ta_, tb_, w_):
                out_a = one_layer(ka, idx, ta_, w_)
                # Give XLA a data edge so it cannot schedule B's ep_prepare before A's completes.
                tb_dep = tb_ + (out_a * 0).astype(tb_.dtype)
                return out_a, one_layer(kb, idx, tb_dep, w_)

            out_a, out_b = run(idx_s, ta, tb, w)
            out_a.block_until_ready()
            out_b.block_until_ready()
            out_a_g = jmu.process_allgather(out_a, tiled=True)
            out_b_g = jmu.process_allgather(out_b, tiled=True)

        if self.rank == 0:
            np.testing.assert_allclose(
                np.asarray(out_a_g.astype(jnp.float32)),
                np.asarray(tokens.astype(jnp.float32)),
                atol=5e-2,
                rtol=5e-2,
            )
            np.testing.assert_allclose(
                np.asarray(out_b_g.astype(jnp.float32)),
                np.asarray(tokens_b.astype(jnp.float32)),
                atol=5e-2,
                rtol=5e-2,
            )

    def test_primitive_prepare(self):
        """ep_prepare returns token_counts, total_recv_tokens and handle_mem.

        total_recv_tokens is the per-rank pre-drop recv-slot total; with no
        overflow it equals the padded per-expert count sum that dispatch fills.
        """
        T_global, topk_idx, _tokens, _w = self._make_identity_inputs()
        del T_global
        dp_spec = PartitionSpec(("dp", "ep"), None)
        align = max(int(self.hk.dispatch_output_per_expert_alignment), 1)
        with self.mesh, global_shard_guard(self.mr):
            idx_s = jax.lax.with_sharding_constraint(topk_idx, NamedSharding(self.mesh, dp_spec))

            @jax.jit
            def run(idx):
                tc, trt, hm = ep_prepare(self.hk, idx)
                return tc, trt, hm

            tc, trt, hm = run(idx_s)
            trt.block_until_ready()
        self.assertEqual(tc.shape, (self.dp * self.ep, NUM_LOCAL_EXPERTS))
        self.assertEqual(hm.shape[0], self.dp * self.ep)
        self.assertGreater(hm.shape[1], 0)
        self.assertEqual(trt.shape, (self.dp * self.ep, 1))
        self.assertEqual(trt.dtype, jnp.int32)
        padded = ((np.asarray(tc).astype(np.int64) + align - 1) // align) * align
        expected = padded.sum(axis=-1, keepdims=True)
        np.testing.assert_array_equal(np.asarray(trt).astype(np.int64), expected)

    def test_primitive_prepare_rejects_topk_idx_dtype_mismatch(self):
        """Reject a topk_idx dtype that differs from EpLayerConfig.topk_idx_dtype."""
        _T, topk_idx, _tokens, _w = self._make_identity_inputs()
        cfg = EpLayerConfig(top_k=TOP_K, topk_idx_dtype=int(TEDType.kInt64))
        with self.assertRaisesRegex(ValueError, "does not match EpLayerConfig.topk_idx_dtype"):
            ep_prepare(cfg, topk_idx)

    def test_primitive_prepare_rejects_undersized_handle(self):
        """Reject an undersized handle before NCCL EP writes routing state."""
        import transformer_engine_jax

        _T, topk_idx, _tokens, _w = self._make_identity_inputs()
        dp_spec = PartitionSpec(("dp", "ep"), None)
        jax.clear_caches()
        with self.mesh, global_shard_guard(self.mr):
            idx_s = jax.lax.with_sharding_constraint(topk_idx, NamedSharding(self.mesh, dp_spec))

            @jax.jit
            def run(idx):
                return ep_prepare(self.hk, idx)

            try:
                with mock.patch.object(
                    transformer_engine_jax, "ep_handle_mem_size", return_value=1
                ):
                    with self.assertRaisesRegex(RuntimeError, "handle_mem buffer is too small"):
                        jax.block_until_ready(run(idx_s))
            finally:
                jax.clear_caches()

    def _run_identity_round_trip(self, nonuniform, dtype=jnp.bfloat16):
        T_global, topk_idx, tokens, topk_w = self._make_identity_inputs(
            nonuniform=nonuniform, dtype=dtype
        )
        dp_spec = PartitionSpec(("dp", "ep"), None)
        with self.mesh, global_shard_guard(self.mr):
            idx_s = jax.lax.with_sharding_constraint(topk_idx, NamedSharding(self.mesh, dp_spec))
            tok_s = jax.lax.with_sharding_constraint(tokens, NamedSharding(self.mesh, dp_spec))
            w_s = jax.lax.with_sharding_constraint(topk_w, NamedSharding(self.mesh, dp_spec))

            ep_spec_3d = PartitionSpec(("dp", "ep"), None, None)
            ep_spec_2d = PartitionSpec(("dp", "ep"), None)

            @jax.jit
            def run(idx, toks, w):
                _tc, _trt, hm = ep_prepare(self.hk, idx)
                recv_t, recv_w, hm = ep_dispatch_fwd(
                    self.hk, hm, idx, toks, w, self.recv_capacity_per_rank
                )
                recv_t = jax.lax.with_sharding_constraint(
                    recv_t, NamedSharding(self.mesh, ep_spec_3d)
                )
                recv_w = jax.lax.with_sharding_constraint(
                    recv_w, NamedSharding(self.mesh, ep_spec_2d)
                )
                # Apply the weighted hadamard inline (combine FFI is unweighted).
                mask = (recv_w != 0).astype(jnp.float32)[..., None]
                weighted = (recv_t.astype(jnp.float32) * recv_w[..., None] * mask).astype(
                    recv_t.dtype
                )
                weighted = jax.lax.with_sharding_constraint(
                    weighted, NamedSharding(self.mesh, ep_spec_3d)
                )
                out = ep_combine_fwd(
                    self.hk,
                    hm,
                    weighted,
                    T_global,
                    out_partition_spec=(("dp", "ep"), None),
                )
                return jax.lax.with_sharding_constraint(out, NamedSharding(self.mesh, dp_spec))

            out = run(idx_s, tok_s, w_s)
            out.block_until_ready()
            # Allgather so the rank-0 numpy comparison sees the full global tensor.
            out_global = jmu.process_allgather(out, tiled=True)

        # Identity expert + uniform weights → out ≈ tokens (rank-0 check). fp32 is held tight so a
        # payload narrowed to bf16 in flight fails.
        tol = {jnp.float32: 1e-5, jnp.float16: 3e-3}.get(dtype, 5e-2)
        if self.rank == 0:
            np.testing.assert_allclose(
                np.asarray(out_global.astype(jnp.float32)),
                np.asarray(tokens.astype(jnp.float32)),
                atol=tol,
                rtol=tol,
            )

    def test_primitive_dispatch_combine_identity_uniform(self):
        """Round-robin routing → identity round-trip via the primitive layer."""
        self._run_identity_round_trip(nonuniform=False)

    def test_primitive_dispatch_combine_identity_nonuniform(self):
        """Skewed routing (top1=0 always) → identity round-trip via the primitive layer."""
        self._run_identity_round_trip(nonuniform=True)

    def test_primitive_dispatch_combine_identity_dtypes(self):
        """Round-robin identity round-trip for each high-precision payload dtype
        the group can stage (bf16/fp16/fp32; group bootstrapped with max_token_dtype=fp32)."""
        for dt in (jnp.bfloat16, jnp.float16, jnp.float32):
            with self.subTest(dtype=dt):
                self._run_identity_round_trip(nonuniform=False, dtype=dt)

    def test_primitive_dispatch_combine_identity_bwd_uniform(self):
        """Bwd through identity round-trip: ∇(0.5 ||out||²) w.r.t. tokens ≈ tokens.

        Identity routing + uniform top-k weights ⇒ dispatch∘combine is the
        identity, so loss = 0.5||tokens||² and ∇_tokens loss = tokens.
        """
        T_global, topk_idx, tokens, topk_w = self._make_identity_inputs(nonuniform=False)
        dp_spec = PartitionSpec(("dp", "ep"), None)
        ep_spec_3d = PartitionSpec(("dp", "ep"), None, None)
        ep_spec_2d = PartitionSpec(("dp", "ep"), None)

        with self.mesh, global_shard_guard(self.mr):

            def loss_fn(toks):
                toks = jax.lax.with_sharding_constraint(toks, NamedSharding(self.mesh, dp_spec))
                idx = jax.lax.with_sharding_constraint(topk_idx, NamedSharding(self.mesh, dp_spec))
                w = jax.lax.with_sharding_constraint(topk_w, NamedSharding(self.mesh, dp_spec))
                recv_t, recv_w, hm, tc, _trt = ep_dispatch(
                    self.hk, idx, toks, w, self.recv_capacity_per_rank
                )
                recv_t = jax.lax.with_sharding_constraint(
                    recv_t, NamedSharding(self.mesh, ep_spec_3d)
                )
                recv_w = jax.lax.with_sharding_constraint(
                    recv_w, NamedSharding(self.mesh, ep_spec_2d)
                )
                weighted = self._preweight_expert_out(recv_t, recv_w)
                out = ep_combine(
                    self.hk, hm, tc, weighted, T_global, out_sharding=(("dp", "ep"), None)
                )
                return 0.5 * (out.astype(jnp.float32) ** 2).sum()

            grad = jax.jit(jax.grad(loss_fn))(tokens)
            grad.block_until_ready()
            grad_global = jmu.process_allgather(grad, tiled=True)

        if self.rank == 0:
            np.testing.assert_allclose(
                np.asarray(grad_global.astype(jnp.float32)),
                np.asarray(tokens.astype(jnp.float32)),
                atol=5e-2,
                rtol=5e-2,
            )

    def test_dispatch_combine_3d_input_output(self):
        """3D input ``[B, S, H]`` sharded on the first dim only —
        ``(("dp","ep"), None, None)`` here — dispatch accepts the rank-3 shape
        and combine returns a matching 3D ``[B, S, H]`` output. End-to-end
        round trip recovers the original tokens under identity routing +
        uniform top-k weights."""
        T_global, topk_idx, tokens, topk_w = self._make_identity_inputs(nonuniform=False)
        # B is sharded across all (dp*ep) ranks; S held in one piece per rank.
        B, S, H = T_global, 1, tokens.shape[-1]
        tokens_3d = tokens.reshape(B, S, H)
        topk_idx_3d = topk_idx.reshape(B, S, -1)
        topk_w_3d = topk_w.reshape(B, S, -1)
        spec_3d = PartitionSpec(("dp", "ep"), None, None)
        out_spec_3d = (("dp", "ep"), None, None)
        with self.mesh, global_shard_guard(self.mr):
            idx_s = jax.lax.with_sharding_constraint(topk_idx_3d, NamedSharding(self.mesh, spec_3d))
            tok_s = jax.lax.with_sharding_constraint(tokens_3d, NamedSharding(self.mesh, spec_3d))
            w_s = jax.lax.with_sharding_constraint(topk_w_3d, NamedSharding(self.mesh, spec_3d))

            ep_t = PartitionSpec(("dp", "ep"), None, None)
            ep_w = PartitionSpec(("dp", "ep"), None)

            @jax.jit
            def run(idx, toks, w):
                recv_t, recv_w, hm, _tc, _trt = ep_dispatch(
                    self.hk, idx, toks, w, self.recv_capacity_per_rank
                )
                recv_t = jax.lax.with_sharding_constraint(recv_t, NamedSharding(self.mesh, ep_t))
                recv_w = jax.lax.with_sharding_constraint(recv_w, NamedSharding(self.mesh, ep_w))
                weighted = self._preweight_expert_out(recv_t, recv_w)
                out = ep_combine(
                    self.hk,
                    hm,
                    _tc,
                    weighted,
                    num_local_tokens=(B, S),
                    out_sharding=out_spec_3d,
                )
                return out

            out = run(idx_s, tok_s, w_s)
            out.block_until_ready()
            out_global = jmu.process_allgather(out, tiled=True)

        if self.rank == 0:
            self.assertEqual(out_global.shape, (B, S, H))
            np.testing.assert_allclose(
                np.asarray(out_global.astype(jnp.float32)),
                np.asarray(tokens_3d.astype(jnp.float32)),
                atol=5e-2,
                rtol=5e-2,
            )

    # ── Custom-VJP tests ─────────────────────────────────────────────────

    def test_dispatch_vjp_fwd_bwd(self):
        """ep_dispatch fwd + jax.grad w.r.t. tokens.

        Identity routing + loss = 0.5||recv_tokens||² ⇒ each token appears
        TOP_K times in recv_tokens (all routes fit recv_capacity), so
        grad_tokens = TOP_K * tokens (closed form).
        """
        T_global, topk_idx, tokens, topk_w = self._make_identity_inputs()
        del T_global
        dp_spec = PartitionSpec(("dp", "ep"), None)
        ep_spec_3d = PartitionSpec(("dp", "ep"), None, None)

        with self.mesh, global_shard_guard(self.mr):

            align = max(int(self.hk.dispatch_output_per_expert_alignment), 1)

            def loss_fn(toks):
                toks = jax.lax.with_sharding_constraint(toks, NamedSharding(self.mesh, dp_spec))
                idx = jax.lax.with_sharding_constraint(topk_idx, NamedSharding(self.mesh, dp_spec))
                w = jax.lax.with_sharding_constraint(topk_w, NamedSharding(self.mesh, dp_spec))
                recv_tokens, _recv_w, _hm, tc, _trt = ep_dispatch(
                    self.hk, idx, toks, w, self.recv_capacity_per_rank
                )
                recv_tokens = jax.lax.with_sharding_constraint(
                    recv_tokens, NamedSharding(self.mesh, ep_spec_3d)
                )
                # ep_dispatch fills only slots [0, sum(padded_per_expert));
                # the tail is uninitialized. Mask with jnp.where (NaN-safe;
                # multiply would propagate NaN*0=NaN).
                padded = ((tc + align - 1) // align) * align
                total_recv = jnp.sum(padded, axis=-1, keepdims=True).astype(jnp.int32)
                slot_idx = jnp.arange(self.recv_capacity_per_rank, dtype=jnp.int32)
                mask = slot_idx[None, :] < total_recv
                rt32 = jnp.where(mask[..., None], recv_tokens.astype(jnp.float32), 0.0)
                return 0.5 * (rt32**2).sum()

            loss, grad_tokens = jax.jit(jax.value_and_grad(loss_fn))(tokens)
            grad_tokens.block_until_ready()
            grad_global = jmu.process_allgather(grad_tokens, tiled=True)

        self.assertTrue(np.isfinite(float(loss)))
        self.assertEqual(grad_tokens.shape, tokens.shape)
        if self.rank == 0:
            np.testing.assert_allclose(
                np.asarray(grad_global.astype(jnp.float32)),
                np.asarray(tokens.astype(jnp.float32)) * float(TOP_K),
                atol=5e-2,
                rtol=5e-2,
            )

    def test_combine_vjp_fwd_bwd(self):
        """ep_combine fwd + jax.grad w.r.t. expert_out.

        Identity routing + constant eo=c + uniform topk_w ⇒ combined[t] = c
        (sum_k topk_w = 1) and grad_eo[e, s, h] = recv_w[e, s] * c at filled
        slots — so max|grad_eo| ≈ c / TOP_K.
        """
        T_global, topk_idx, tokens, topk_w = self._make_identity_inputs()
        eo_const = 0.5
        expert_out = jnp.full(
            (self.dp * self.ep, self.recv_capacity_per_rank, HIDDEN_DIM),
            eo_const,
            dtype=jnp.bfloat16,
        )
        dp_spec = PartitionSpec(("dp", "ep"), None)
        ep_spec_3d = PartitionSpec(("dp", "ep"), None, None)

        with self.mesh, global_shard_guard(self.mr):

            align = max(int(self.hk.dispatch_output_per_expert_alignment), 1)

            def loss_fn(eo):
                eo = jax.lax.with_sharding_constraint(eo, NamedSharding(self.mesh, ep_spec_3d))
                toks = jax.lax.with_sharding_constraint(tokens, NamedSharding(self.mesh, dp_spec))
                idx = jax.lax.with_sharding_constraint(topk_idx, NamedSharding(self.mesh, dp_spec))
                w = jax.lax.with_sharding_constraint(topk_w, NamedSharding(self.mesh, dp_spec))
                _recv_tokens, recv_w, hm, tc, _trt = ep_dispatch(
                    self.hk, idx, toks, w, self.recv_capacity_per_rank
                )
                recv_w = jax.lax.with_sharding_constraint(
                    recv_w, NamedSharding(self.mesh, PartitionSpec(("dp", "ep"), None))
                )
                weighted = self._preweight_expert_out(eo, recv_w)
                combined = ep_combine(self.hk, hm, tc, weighted, T_global)
                # Pin combined to dp-sharded so autodiff transpose feeds
                # ep_combine_bwd a per-shard cotangent.
                combined = jax.lax.with_sharding_constraint(
                    combined, NamedSharding(self.mesh, dp_spec)
                )
                # ep_combine_bwd writes only slots [0, sum(padded_per_expert)); the tail
                # is uninitialized and masked out below.
                padded = ((tc + align - 1) // align) * align
                total_recv = jnp.sum(padded, axis=-1, keepdims=True).astype(jnp.int32)
                slot_idx = jnp.arange(self.recv_capacity_per_rank, dtype=jnp.int32)
                filled = slot_idx[None, :] < total_recv
                return 0.5 * (combined.astype(jnp.float32) ** 2).sum(), filled

            def masked_value_and_grad(eo):
                (loss, filled), grad = jax.value_and_grad(loss_fn, has_aux=True)(eo)
                return loss, jnp.where(filled[..., None], grad, 0.0)

            loss, grad_eo = jax.jit(masked_value_and_grad)(expert_out)
            grad_eo.block_until_ready()

        self.assertTrue(np.isfinite(float(loss)))
        self.assertEqual(grad_eo.shape, expert_out.shape)
        for shard in grad_eo.addressable_shards:
            arr = np.asarray(shard.data.astype(jnp.float32))
            self.assertTrue(np.all(np.isfinite(arr)))
            self.assertGreater(arr.max(), 0.0, "grad_eo has no positive entry on filled slots")
            np.testing.assert_allclose(
                arr.max(),
                eo_const / float(TOP_K),
                atol=5e-2,
                rtol=5e-2,
            )

    def test_dispatch_bwd_exact_per_k_topk_weights(self):
        """Distinct per-(t, k) upstream grads ⇒ grad[t, 0] != grad[t, 1] for all t.

        Guards against a regression where the bwd would average across the k
        axis (per-token mean instead of per-slot exact recovery).
        """
        T_dp, tokens, topk_idx, topk_w = self._make_random_inputs()
        dp_spec = PartitionSpec(("dp", "ep"), None)

        with self.mesh, global_shard_guard(self.mr):

            def loss_fn(idx_in, tok_in, w_in):
                idx_in = jax.lax.with_sharding_constraint(idx_in, NamedSharding(self.mesh, dp_spec))
                tok_in = jax.lax.with_sharding_constraint(tok_in, NamedSharding(self.mesh, dp_spec))
                w_in = jax.lax.with_sharding_constraint(w_in, NamedSharding(self.mesh, dp_spec))
                _recv_t, recv_w, _h, _tc, _trt = ep_dispatch(
                    self.hk, idx_in, tok_in, w_in, self.recv_capacity_per_rank
                )
                # Per-slot index scale ⇒ each slot's contribution differs.
                scale = jnp.asarray(
                    np.arange(recv_w.size, dtype=np.float32).reshape(recv_w.shape) + 1.0
                )
                return jnp.sum(recv_w * scale)

            grad_topk_w = jax.jit(jax.grad(loss_fn, argnums=2))(topk_idx, tokens, topk_w)
            grad_topk_w.block_until_ready()
            grad_global = jmu.process_allgather(grad_topk_w, tiled=True)

        if self.rank == 0:
            grad_np = np.asarray(grad_global).astype(np.float32)
            mismatch = sum(int(abs(grad_np[t, 0] - grad_np[t, 1]) < 1e-6) for t in range(T_dp))
            self.assertEqual(
                mismatch,
                0,
                f"Expected grad[t, 0] != grad[t, 1] for all {T_dp} tokens under skewed "
                f"upstream scaling; got {mismatch} tokens with grad[t, 0] == grad[t, 1].",
            )

    # ── HLO reshard guard ────────────────────────────────────────────────
    # Compile-only: assert XLA inserts no cross-device collectives outside
    # the EP FFI. EP-axis flux is carried by the FFI itself.

    def test_z_no_unexpected_reshard_in_hlo_fwd(self):
        """Compiled fwd HLO must not insert XLA collectives outside the EP FFI."""
        T_dp, tokens, topk_idx, topk_w = self._make_random_inputs()
        dp_spec = PartitionSpec(("dp", "ep"), None)
        ep_spec_3d = PartitionSpec(("dp", "ep"), None, None)
        ep_spec_2d = PartitionSpec(("dp", "ep"), None)

        with self.mesh, global_shard_guard(self.mr):

            @jax.jit
            def run(idx, toks, w):
                idx = jax.lax.with_sharding_constraint(idx, NamedSharding(self.mesh, dp_spec))
                toks = jax.lax.with_sharding_constraint(toks, NamedSharding(self.mesh, dp_spec))
                w = jax.lax.with_sharding_constraint(w, NamedSharding(self.mesh, dp_spec))
                recv_t, recv_w, hm, tc, _trt = ep_dispatch(
                    self.hk, idx, toks, w, self.recv_capacity_per_rank
                )
                recv_t = jax.lax.with_sharding_constraint(
                    recv_t, NamedSharding(self.mesh, ep_spec_3d)
                )
                recv_w = jax.lax.with_sharding_constraint(
                    recv_w, NamedSharding(self.mesh, ep_spec_2d)
                )
                weighted = self._preweight_expert_out(recv_t, recv_w)
                out = ep_combine(self.hk, hm, tc, weighted, T_dp, out_sharding=(("dp", "ep"), None))
                return jax.lax.with_sharding_constraint(out, NamedSharding(self.mesh, dp_spec))

            compiled = run.lower(topk_idx, tokens, topk_w).compile()
            hlo = compiled.as_text()
            # Match instruction names; "all-gather-start" and "all-gather-done"
            # bracket a single async all-gather.
            for op in ("all-gather-start", "all-to-all", "collective-permute"):
                self.assertEqual(hlo.count(op), 0, f"unexpected XLA {op} in fwd HLO:\n{hlo}")
            # XLA drops trailing-None entries from the spec; compare as a tuple.
            # JAX collapses size-1 mesh axes, so dp=1 reduces ("dp","ep") to "ep".
            expected = (("dp", "ep"),) if self.dp > 1 else ("ep",)
            self.assertEqual(tuple(compiled.output_shardings.spec), expected)

    @unittest.skipUnless(
        is_collective_stream_supported(),
        "JAX/XLA lacks the gpu_stream:collective annotation (openxla/xla#39604)",
    )
    def test_z_dispatch_combine_on_collective_stream(self):
        """Every EP FFI custom call must run on the collective stream. compute_on
        puts the annotation on the async wrapper XLA generates, so assert each EP
        call is reachable from a wrapper that carries it."""
        T_dp, tokens, topk_idx, topk_w = self._make_random_inputs()
        dp_spec = PartitionSpec(("dp", "ep"), None)
        ep_spec_3d = PartitionSpec(("dp", "ep"), None, None)
        ep_spec_2d = PartitionSpec(("dp", "ep"), None)

        with self.mesh, global_shard_guard(self.mr):

            @jax.jit
            def run(idx, toks, w):
                idx = jax.lax.with_sharding_constraint(idx, NamedSharding(self.mesh, dp_spec))
                toks = jax.lax.with_sharding_constraint(toks, NamedSharding(self.mesh, dp_spec))
                w = jax.lax.with_sharding_constraint(w, NamedSharding(self.mesh, dp_spec))
                recv_t, recv_w, hm, tc, _trt = ep_dispatch(
                    self.hk, idx, toks, w, self.recv_capacity_per_rank
                )
                recv_t = jax.lax.with_sharding_constraint(
                    recv_t, NamedSharding(self.mesh, ep_spec_3d)
                )
                recv_w = jax.lax.with_sharding_constraint(
                    recv_w, NamedSharding(self.mesh, ep_spec_2d)
                )
                weighted = self._preweight_expert_out(recv_t, recv_w)
                out = ep_combine(self.hk, hm, tc, weighted, T_dp, out_sharding=(("dp", "ep"), None))
                return jax.lax.with_sharding_constraint(out, NamedSharding(self.mesh, dp_spec))

            hlo = run.lower(topk_idx, tokens, topk_w).compile().as_text()

        # Parse the HLO into computations and follow the call graph: a call
        # carrying the collective-stream annotation places its callee (and every
        # nested callee) on the collective stream.
        comps = {}
        cur = None
        for line in hlo.splitlines():
            stripped = line.strip()
            header = re.match(r"(?:ENTRY\s+)?(%[\w.\-]+)\s*\(", stripped)
            if header and stripped.endswith("{"):
                cur = header.group(1)
                comps[cur] = []
            elif stripped == "}":
                cur = None
            elif cur is not None:
                comps[cur].append(line)

        callees = lambda l: re.findall(r"(?:calls|to_apply)=(%[\w.\-]+)", l)
        edges = {c: {x for l in ls for x in callees(l)} for c, ls in comps.items()}

        collective = set()
        for ls in comps.values():
            for l in ls:
                if '_xla_stream_annotation="collective"' in l.replace(" ", ""):
                    collective.update(callees(l))
        stack = list(collective)
        while stack:
            for callee in edges.get(stack.pop(), ()):
                if callee not in collective:
                    collective.add(callee)
                    stack.append(callee)

        ep_calls = [
            (c, l) for c, ls in comps.items() for l in ls if 'custom_call_target="te_ep_' in l
        ]
        self.assertTrue(ep_calls, f"no te_ep_* custom calls in compiled HLO:\n{hlo}")
        missing = [
            l.strip()[:200]
            for c, l in ep_calls
            if c not in collective
            and '_xla_stream_annotation="collective"' not in l.replace(" ", "")
        ]
        self.assertFalse(
            missing,
            "te_ep_* custom calls not on the collective stream:\n" + "\n".join(missing),
        )

    def test_z_no_unexpected_reshard_in_hlo_bwd(self):
        """Compiled bwd HLO must not insert XLA collectives outside the EP FFI."""
        T_dp, tokens, topk_idx, topk_w = self._make_random_inputs()
        rng = np.random.default_rng(seed=44)
        expert_out = jnp.asarray(
            rng.standard_normal(
                (self.dp * self.ep, self.recv_capacity_per_rank, HIDDEN_DIM), dtype=np.float32
            )
            * 0.5,
            dtype=jnp.bfloat16,
        )
        dp_spec = PartitionSpec(("dp", "ep"), None)
        ep_spec_3d = PartitionSpec(("dp", "ep"), None, None)
        ep_spec_2d = PartitionSpec(("dp", "ep"), None)

        with self.mesh, global_shard_guard(self.mr):

            def fwd(eo, toks, idx, w):
                eo = jax.lax.with_sharding_constraint(eo, NamedSharding(self.mesh, ep_spec_3d))
                toks = jax.lax.with_sharding_constraint(toks, NamedSharding(self.mesh, dp_spec))
                idx = jax.lax.with_sharding_constraint(idx, NamedSharding(self.mesh, dp_spec))
                w = jax.lax.with_sharding_constraint(w, NamedSharding(self.mesh, dp_spec))
                _rt, rw, hm, tc, _trt = ep_dispatch(
                    self.hk, idx, toks, w, self.recv_capacity_per_rank
                )
                rw = jax.lax.with_sharding_constraint(rw, NamedSharding(self.mesh, ep_spec_2d))
                weighted = self._preweight_expert_out(eo, rw)
                combined = ep_combine(
                    self.hk, hm, tc, weighted, T_dp, out_sharding=(("dp", "ep"), None)
                )
                return jax.lax.with_sharding_constraint(combined, NamedSharding(self.mesh, dp_spec))

            # jax.vjp + pinned cotangent feeds ep_combine_bwd/ep_dispatch_bwd
            # the expected sharding without relying on XLA-transpose propagation.
            def bwd_only(eo, toks, idx, w, g):
                _y, vjp_fn = jax.vjp(fwd, eo, toks, idx, w)
                g = jax.lax.with_sharding_constraint(g, NamedSharding(self.mesh, dp_spec))
                grads = vjp_fn(g)
                return (
                    jax.lax.with_sharding_constraint(
                        grads[0], NamedSharding(self.mesh, ep_spec_3d)
                    ),
                    jax.lax.with_sharding_constraint(grads[1], NamedSharding(self.mesh, dp_spec)),
                )

            g_seed = jnp.ones((T_dp, HIDDEN_DIM), dtype=jnp.bfloat16)
            compiled = (
                jax.jit(bwd_only).lower(expert_out, tokens, topk_idx, topk_w, g_seed).compile()
            )
            hlo = compiled.as_text()
            for op in ("all-gather-start", "all-to-all", "collective-permute"):
                self.assertEqual(hlo.count(op), 0, f"unexpected XLA {op} in bwd HLO:\n{hlo}")


# ── Borrowed-comm path ───────────────────────────────────────────────────────


class TestEPBorrowedComm(TestEP):
    """Re-run EP primitives on the XLA borrowed-comm path.

    Skipped entirely unless the build and installed JAX both provide the
    collectives FFI extension. To keep L0/L1 fast, only a small smoke subset
    (_SMOKE) runs by default; the full borrowed-path suite runs at L2
    (NVTE_JAX_UNITTEST_LEVEL=L2).
    """

    USE_BORROWED_COMM = True

    # Representative cases kept outside L2: one dispatch/combine round-trip (fwd)
    # and its gradient (bwd). Every other inherited case runs only at L2.
    _SMOKE = frozenset(
        {
            "test_primitive_dispatch_combine_identity_uniform",
            "test_primitive_dispatch_combine_identity_bwd_uniform",
        }
    )

    def setUp(self):
        if (
            os.environ.get("NVTE_JAX_UNITTEST_LEVEL", "L0") != "L2"
            and self._testMethodName not in self._SMOKE
        ):
            self.skipTest("borrowed-comm full suite runs at L2 (NVTE_JAX_UNITTEST_LEVEL=L2)")


# ── Single-process, multi-device, multi-domain EP ────────────────────────────


class TestEpSingleProcessMultiDomain(TestEP):
    """Test multiple EP domains in one process with borrowed XLA communicators."""

    USE_BORROWED_COMM = True

    @classmethod
    def setUpClass(cls):
        if jax.process_count() != 1:
            raise unittest.SkipTest(
                "single-process multi-domain EP test requires jax.process_count() == 1"
            )
        sm = _local_device_sm()
        if sm is not None and sm < 90:
            raise unittest.SkipTest(f"NCCL EP requires SM>=90 (got SM{sm})")
        if not (is_ep_borrowed_comm_built() and is_xla_ffi_collectives_supported()):
            raise unittest.SkipTest("EP borrowed-comm path needs a newer JAX/XLA build")
        if jax.local_device_count() < 4:
            raise unittest.SkipTest(
                "needs >=4 local GPUs for a multi-domain (dp=2, ep=2) mesh, got"
                f" {jax.local_device_count()}"
            )
        cls._prev_comm_env = os.environ.get("NVTE_JAX_EP_NCCL_COMM_FROM_XLA")
        os.environ["NVTE_JAX_EP_NCCL_COMM_FROM_XLA"] = "1"
        ep_finalize()
        cls._bootstrap(jax.local_device_count(), 0)


# ── Drop-on-overflow ─────────────────────────────────────────────────────────


class TestEPOverflowDrop(unittest.TestCase):
    """Re-bootstraps with drop_on_overflow=True and a small recv capacity.

    ``ep_finalize`` tears down the default TestEP communicator so this class can
    re-bootstrap with its own config in the same process. Every token routes its
    top-1 slot to expert 0, so the rank owning it demands more than the recv
    capacity; the dispatch drops the excess instead of trapping, while
    total_recv_tokens still reports the pre-drop demand.
    """

    USE_BORROWED_COMM = False

    ALIGN = 16
    # Each EP group routes all OVF_TOKENS_PER_DP_SHARD top-1 slots to expert 0,
    # whose padded count then exceeds the recv capacity. HT mode requires the
    # recv capacity to be >= the per-rank dispatch count (tokens // ep), so the
    # capacity sits between that floor and the concentrated expert-0 demand.
    OVF_TOKENS_PER_DP_SHARD = 48
    OVF_RECV_CAPACITY = NUM_LOCAL_EXPERTS * ALIGN  # 32 slots per rank

    @classmethod
    def setUpClass(cls):
        sm = _local_device_sm()
        if sm is not None and sm < 90:
            raise unittest.SkipTest(f"NCCL EP requires SM>=90 (got SM{sm})")
        cls._prev_comm_env = os.environ.get("NVTE_JAX_EP_NCCL_COMM_FROM_XLA")
        os.environ["NVTE_JAX_EP_NCCL_COMM_FROM_XLA"] = "0"
        cls.num_procs = jax.device_count()
        cls.rank = jax.process_index()
        cls.dp, cls.ep = _factor_dp_ep(cls.num_procs)
        cls.num_experts = NUM_LOCAL_EXPERTS * cls.ep
        cls.recv_capacity_per_rank = cls.OVF_RECV_CAPACITY
        # True per-rank dispatch count; HT mode needs recv_capacity >= this.
        cls.max_tokens_per_rank = cls.OVF_TOKENS_PER_DP_SHARD // cls.ep
        cls.mesh = _build_mesh(cls.dp, cls.ep)
        cls.mr = MeshResource(dp_resource="dp", ep_resource="ep")
        # Drop any communicator a prior test class bootstrapped, then re-init.
        ep_finalize()
        with cls.mesh, global_shard_guard(cls.mr):
            ep_bootstrap(
                world_size=cls.num_procs,
                rank=cls.rank,
                num_experts=cls.num_experts,
                max_tokens_per_rank=cls.max_tokens_per_rank,
                recv_capacity_per_rank=cls.recv_capacity_per_rank,
                hidden_dim=HIDDEN_DIM,
                drop_on_overflow=True,
                num_topk=TOP_K,
            )
        cls.hk = EpLayerConfig(
            top_k=TOP_K,
            dispatch_output_per_expert_alignment=cls.ALIGN,
            topk_idx_dtype=TOPK_IDX_DTYPE,
        )

    @classmethod
    def tearDownClass(cls):
        # Leave a clean slate so another class can bootstrap after us.
        ep_finalize()
        if cls._prev_comm_env is None:
            os.environ.pop("NVTE_JAX_EP_NCCL_COMM_FROM_XLA", None)
        else:
            os.environ["NVTE_JAX_EP_NCCL_COMM_FROM_XLA"] = cls._prev_comm_env

    def _make_concentrated_inputs(self):
        """All top-1 routes to expert 0; top-2 spread over the rest, so the rank
        owning expert 0 overloads beyond recv_capacity_per_rank."""
        T_global = self.OVF_TOKENS_PER_DP_SHARD * self.dp
        E = self.num_experts
        topk_idx = np.empty((T_global, TOP_K), dtype=np.int32)
        for t in range(T_global):
            topk_idx[t, 0] = 0
            for k in range(1, TOP_K):
                topk_idx[t, k] = 1 + (t % (E - 1))
        topk_idx = jnp.asarray(topk_idx)
        topk_w = jnp.full((T_global, TOP_K), 1.0 / TOP_K, dtype=jnp.float32)
        tokens = jnp.asarray(
            np.linspace(0.1, 0.9, T_global * HIDDEN_DIM, dtype=np.float32).reshape(
                T_global, HIDDEN_DIM
            ),
            dtype=jnp.bfloat16,
        )
        return T_global, topk_idx, tokens, topk_w

    def test_overflow_drops_without_trap(self):
        """Dispatch drops the overflow instead of trapping; total_recv_tokens
        reports the pre-drop demand, which exceeds recv_capacity_per_rank."""
        _T, topk_idx, tokens, topk_w = self._make_concentrated_inputs()
        dp_spec = PartitionSpec(("dp", "ep"), None)
        ep_spec_3d = PartitionSpec(("dp", "ep"), None, None)
        with self.mesh, global_shard_guard(self.mr):

            @jax.jit
            def run(idx, toks, w):
                idx = jax.lax.with_sharding_constraint(idx, NamedSharding(self.mesh, dp_spec))
                toks = jax.lax.with_sharding_constraint(toks, NamedSharding(self.mesh, dp_spec))
                w = jax.lax.with_sharding_constraint(w, NamedSharding(self.mesh, dp_spec))
                _tc, trt_prep, _hm = ep_prepare(self.hk, idx)
                recv_t, _rw, _hm2, _tc2, trt_disp = ep_dispatch(
                    self.hk, idx, toks, w, self.recv_capacity_per_rank
                )
                recv_t = jax.lax.with_sharding_constraint(
                    recv_t, NamedSharding(self.mesh, ep_spec_3d)
                )
                return trt_prep, trt_disp, recv_t

            trt_prep, trt_disp, recv_t = run(topk_idx, tokens, topk_w)
            recv_t.block_until_ready()

        # Reaching here means the dispatch dropped the overflow rather than
        # trapping (an overflow trap is a device-side abort).
        self.assertEqual(recv_t.shape[1], self.recv_capacity_per_rank)
        # total_recv_tokens is sharded across processes; gather before host reads.
        trt_prep = np.asarray(jmu.process_allgather(trt_prep, tiled=True)).reshape(-1)
        trt_disp = np.asarray(jmu.process_allgather(trt_disp, tiled=True)).reshape(-1)
        # prepare and dispatch see the same routing -> identical pre-drop totals.
        np.testing.assert_array_equal(trt_prep, trt_disp)
        # The rank owning expert 0 demands more than it can receive.
        self.assertGreater(int(trt_prep.max()), self.recv_capacity_per_rank)


# lax.scan handle_mem relocation


class TestEpScanHandleRelocation(TestEP):
    """Regression test for handle_mem address relocation under ``lax.scan``.

    XLA may reuse the same ``handle_mem`` address for a different prepared
    routing state at each forward step, and independently restore each
    backward step's saved state at its own address. EPBackend never caches
    handles by address for JAX (the handle cache is disabled by
    default): every
    dispatch/combine/_bwd call rebinds a fresh handle from
    ``handle_mem``'s own contents via ``ncclEpImportHandle``, so the address
    is irrelevant.

    Runs several EP-MoE-style layers, each with a different per-layer routing
    pattern so consecutive scan steps genuinely prepare distinct state, via
    ``lax.scan`` and cross-checks against the same computation unrolled as a
    plain Python loop (no loop-carried buffer for XLA to alias). If handle
    binding ever breaks again, the two diverge or the scanned path errors.
    """

    NUM_LAYERS = 3

    def _make_layered_inputs(self):
        """Per-layer routing that differs across layers/steps, so consecutive
        scan steps genuinely prepare distinct handle_mem state (the condition
        under which stale/misattributed handle reuse would be visible)."""
        T_global = TOKENS_PER_DP_SHARD * self.dp
        E = self.num_experts
        idx = np.empty((self.NUM_LAYERS, T_global, TOP_K), dtype=np.int32)
        for layer in range(self.NUM_LAYERS):
            for t in range(T_global):
                for k in range(TOP_K):
                    idx[layer, t, k] = (t * TOP_K + k + layer * 7) % E
        topk_idx_stack = jnp.asarray(idx)
        topk_weights = jnp.full((T_global, TOP_K), 1.0 / TOP_K, dtype=jnp.float32)
        tokens = jnp.asarray(
            np.linspace(0.1, 0.9, T_global * HIDDEN_DIM, dtype=np.float32).reshape(
                T_global, HIDDEN_DIM
            ),
            dtype=jnp.bfloat16,
        )
        return T_global, topk_idx_stack, tokens, topk_weights

    def _layer_step(self, dp_spec, ep_spec_3d, ep_spec_2d, T_global, tokens, topk_idx_layer, w):
        """One EP-MoE-style layer: dispatch, an identity "expert" (the round
        trip itself), and combine. Returns the combined output, which a
        deterministic routing with per-token top-k weights summing to 1
        recovers as ``tokens`` regardless of which experts were chosen."""
        tokens = jax.lax.with_sharding_constraint(tokens, NamedSharding(self.mesh, dp_spec))
        topk_idx_layer = jax.lax.with_sharding_constraint(
            topk_idx_layer, NamedSharding(self.mesh, dp_spec)
        )
        w = jax.lax.with_sharding_constraint(w, NamedSharding(self.mesh, dp_spec))
        recv_t, recv_w, hm, tc, _trt = ep_dispatch(
            self.hk, topk_idx_layer, tokens, w, self.recv_capacity_per_rank
        )
        recv_t = jax.lax.with_sharding_constraint(recv_t, NamedSharding(self.mesh, ep_spec_3d))
        recv_w = jax.lax.with_sharding_constraint(recv_w, NamedSharding(self.mesh, ep_spec_2d))
        weighted = self._preweight_expert_out(recv_t, recv_w)
        out = ep_combine(self.hk, hm, tc, weighted, T_global, out_sharding=(("dp", "ep"), None))
        return jax.lax.with_sharding_constraint(out, NamedSharding(self.mesh, dp_spec))

    def test_scan_matches_unrolled_forward(self):
        """lax.scan over layers with distinct per-step routing == the unrolled loop."""
        T_global, topk_idx_stack, tokens, topk_w = self._make_layered_inputs()
        dp_spec = PartitionSpec(("dp", "ep"), None)
        ep_spec_3d = PartitionSpec(("dp", "ep"), None, None)
        ep_spec_2d = PartitionSpec(("dp", "ep"), None)

        with self.mesh, global_shard_guard(self.mr):

            def step(carry, idx_layer):
                out = self._layer_step(
                    dp_spec, ep_spec_3d, ep_spec_2d, T_global, carry, idx_layer, topk_w
                )
                return out, None

            @jax.jit
            def scanned(toks, idx_stack):
                final, _ = jax.lax.scan(step, toks, idx_stack)
                return final

            @jax.jit
            def unrolled(toks, idx_stack):
                carry = toks
                # Plain Python loop: fully unrolled at trace time, no
                # loop-carried buffer for XLA to alias across "steps".
                for layer in range(self.NUM_LAYERS):
                    carry, _ = step(carry, idx_stack[layer])
                return carry

            out_scan = scanned(tokens, topk_idx_stack)
            out_unroll = unrolled(tokens, topk_idx_stack)
            out_scan.block_until_ready()
            out_unroll.block_until_ready()
            scan_g = jmu.process_allgather(out_scan, tiled=True)
            unroll_g = jmu.process_allgather(out_unroll, tiled=True)

        if self.rank == 0:
            # Primary regression signal: scan and unrolled run the identical
            # math with different XLA buffer scheduling -- they must agree.
            np.testing.assert_allclose(
                np.asarray(scan_g.astype(jnp.float32)),
                np.asarray(unroll_g.astype(jnp.float32)),
                atol=5e-2,
                rtol=5e-2,
            )
            # Secondary sanity check: N identity-routing layers recover tokens.
            np.testing.assert_allclose(
                np.asarray(scan_g.astype(jnp.float32)),
                np.asarray(tokens.astype(jnp.float32)),
                atol=5e-2,
                rtol=5e-2,
            )

    def test_scan_matches_unrolled_backward(self):
        """Gradients through lax.scan (fwd+bwd relocation) == the unrolled loop.

        Each scan step's backward re-imports handle_mem at whatever address
        XLA restored that step's saved (forward) state to, which may differ
        from the forward address and from every other step's.
        """
        T_global, topk_idx_stack, tokens, topk_w = self._make_layered_inputs()
        dp_spec = PartitionSpec(("dp", "ep"), None)
        ep_spec_3d = PartitionSpec(("dp", "ep"), None, None)
        ep_spec_2d = PartitionSpec(("dp", "ep"), None)

        with self.mesh, global_shard_guard(self.mr):

            def step(carry, idx_layer):
                out = self._layer_step(
                    dp_spec, ep_spec_3d, ep_spec_2d, T_global, carry, idx_layer, topk_w
                )
                return out, None

            def loss_scan(toks, idx_stack):
                final, _ = jax.lax.scan(step, toks, idx_stack)
                return 0.5 * (final.astype(jnp.float32) ** 2).sum()

            def loss_unrolled(toks, idx_stack):
                carry = toks
                for layer in range(self.NUM_LAYERS):
                    carry, _ = step(carry, idx_stack[layer])
                return 0.5 * (carry.astype(jnp.float32) ** 2).sum()

            grad_scan = jax.jit(jax.grad(loss_scan))(tokens, topk_idx_stack)
            grad_unroll = jax.jit(jax.grad(loss_unrolled))(tokens, topk_idx_stack)
            grad_scan.block_until_ready()
            grad_unroll.block_until_ready()
            grad_scan_g = jmu.process_allgather(grad_scan, tiled=True)
            grad_unroll_g = jmu.process_allgather(grad_unroll, tiled=True)

        if self.rank == 0:
            np.testing.assert_allclose(
                np.asarray(grad_scan_g.astype(jnp.float32)),
                np.asarray(grad_unroll_g.astype(jnp.float32)),
                atol=5e-2,
                rtol=5e-2,
            )
            self.assertTrue(np.all(np.isfinite(np.asarray(grad_scan_g))))

    # scan without remat, checked against a routing-sensitive reference

    def _make_routed_weights(self, T_global):
        """Per-layer non-uniform top-k weights (rows sum to 1)."""
        w = np.empty((self.NUM_LAYERS, T_global, TOP_K), dtype=np.float32)
        for layer in range(self.NUM_LAYERS):
            for t in range(T_global):
                row = np.asarray([1.0 + k + (t + layer) % 3 for k in range(TOP_K)])
                w[layer, t] = row / row.sum()
        return w

    def _routed_layer_step(self, T_global, tokens, idx_layer, w_layer):
        """EP layer whose expert scales its input by a factor that depends on the
        destination ep rank, so the output changes if routing state is misattributed."""
        dp_spec = PartitionSpec(("dp", "ep"), None)
        ep_spec_3d = PartitionSpec(("dp", "ep"), None, None)
        ep_spec_2d = PartitionSpec(("dp", "ep"), None)
        tokens = jax.lax.with_sharding_constraint(tokens, NamedSharding(self.mesh, dp_spec))
        idx_layer = jax.lax.with_sharding_constraint(idx_layer, NamedSharding(self.mesh, dp_spec))
        w_layer = jax.lax.with_sharding_constraint(w_layer, NamedSharding(self.mesh, dp_spec))
        recv_t, recv_w, hm, tc, _trt = ep_dispatch(
            self.hk, idx_layer, tokens, w_layer, self.recv_capacity_per_rank
        )
        recv_t = jax.lax.with_sharding_constraint(recv_t, NamedSharding(self.mesh, ep_spec_3d))
        recv_w = jax.lax.with_sharding_constraint(recv_w, NamedSharding(self.mesh, ep_spec_2d))
        rank_in_ep = jax.lax.broadcasted_iota(jnp.int32, recv_t.shape, 0) % self.ep
        scale = (rank_in_ep + self.ep).astype(jnp.float32) / (2 * self.ep)
        scaled = (recv_t.astype(jnp.float32) * scale).astype(recv_t.dtype)
        weighted = self._preweight_expert_out(scaled, recv_w)
        out = ep_combine(self.hk, hm, tc, weighted, T_global, out_sharding=(("dp", "ep"), None))
        return jax.lax.with_sharding_constraint(out, NamedSharding(self.mesh, dp_spec))

    def _routed_reference(self, tokens, idx_stack, w_stack):
        """Numpy reference: per-token coefficient of each layer and the final output."""
        x = np.asarray(tokens.astype(jnp.float32))
        coefs = []
        for layer in range(self.NUM_LAYERS):
            dest = idx_stack[layer] // NUM_LOCAL_EXPERTS
            scale = (dest + self.ep).astype(np.float32) / (2 * self.ep)
            coef = (w_stack[layer] * scale).sum(-1)
            coefs.append(coef)
            x = x * coef[:, None]
        return x, np.prod(coefs, axis=0)

    def _check_scan_matches_reference(self, remat_policy=None):
        """lax.scan forward and token gradients match a routing-aware numpy reference."""
        T_global, topk_idx_stack, tokens, _ = self._make_layered_inputs()
        w_stack = self._make_routed_weights(T_global)

        with self.mesh, global_shard_guard(self.mr):

            def step(carry, xs):
                idx_layer, w_layer = xs
                return self._routed_layer_step(T_global, carry, idx_layer, w_layer), None

            if remat_policy is not None:
                step = jax.checkpoint(step, policy=remat_policy)

            def fwd(toks, idx_stack, w_stk):
                final, _ = jax.lax.scan(step, toks, (idx_stack, w_stk))
                return final

            def loss(toks, idx_stack, w_stk):
                return 0.5 * (fwd(toks, idx_stack, w_stk).astype(jnp.float32) ** 2).sum()

            w_j = jnp.asarray(w_stack)
            out = jax.jit(fwd)(tokens, topk_idx_stack, w_j)
            grad = jax.jit(jax.grad(loss))(tokens, topk_idx_stack, w_j)
            out.block_until_ready()
            grad.block_until_ready()
            out_g = jmu.process_allgather(out, tiled=True)
            grad_g = jmu.process_allgather(grad, tiled=True)

        if self.rank == 0:
            ref_out, ref_coef = self._routed_reference(tokens, np.asarray(topk_idx_stack), w_stack)
            # d(0.5 * sum(out^2))/dx = out * prod(coef) = x * prod(coef)^2
            ref_grad = ref_out * ref_coef[:, None]
            np.testing.assert_allclose(
                np.asarray(out_g.astype(jnp.float32)), ref_out, atol=2e-3, rtol=5e-2
            )
            np.testing.assert_allclose(
                np.asarray(grad_g.astype(jnp.float32)), ref_grad, atol=2e-3, rtol=5e-2
            )

    def test_scan_no_remat_matches_reference(self):
        """Without remat, handle_mem is a saved residual of each scan step."""
        self._check_scan_matches_reference()

    def test_scan_full_remat_matches_reference(self):
        """With full remat, backward recomputes each step's dispatch and handle_mem together."""
        self._check_scan_matches_reference(jax.checkpoint_policies.nothing_saveable)


class TestEpNonDeterministic(TestEpScanHandleRelocation):
    """Bootstraps with deterministic=False, which stays correct without remat and with full remat."""

    DETERMINISTIC = False
    _TESTS = frozenset(
        {
            "test_scan_no_remat_matches_reference",
            "test_scan_full_remat_matches_reference",
            "test_checkpoint_names_warn",
            "test_checkpoint_names_warn_env_override",
        }
    )

    def setUp(self):
        if self._testMethodName not in self._TESTS:
            self.skipTest("covered by the deterministic classes")

    def test_checkpoint_names_warn(self):
        """moe() checkpoint names warn once on a non-deterministic group; no names stay silent."""
        moe_module = importlib.import_module("transformer_engine.jax.moe")
        with mock.patch.object(moe_module, "_nondeterministic_remat_warned", False):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                moe_module._warn_if_nondeterministic_remat(None, None, None, None)
                self.assertEqual(caught, [])
                moe_module._warn_if_nondeterministic_remat(None, None, None, "saved_dispatch")
                moe_module._warn_if_nondeterministic_remat("wi_0", None, None, None)
            self.assertEqual(len(caught), 1)
            self.assertIn("non-deterministic", str(caught[0].message))

    def test_checkpoint_names_warn_env_override(self):
        """A user-set NCCL_EP_DETERMINISTIC decides the warning over the bootstrap argument."""
        moe_module = importlib.import_module("transformer_engine.jax.moe")
        det_cfg = mock.Mock(ep_size=2, deterministic=True)
        nondet_cfg = moe_module.tex.ep._ep_config
        for env_value, cfg, expected in (("0", det_cfg, 1), ("1", nondet_cfg, 0)):
            env = {"NCCL_EP_DETERMINISTIC": env_value}
            with mock.patch.dict(os.environ, env), mock.patch.object(
                moe_module.tex.ep, "_ep_config", cfg
            ):
                with mock.patch.object(moe_module, "_nondeterministic_remat_warned", False):
                    with warnings.catch_warnings(record=True) as caught:
                        warnings.simplefilter("always")
                        moe_module._warn_if_nondeterministic_remat("wi_0", None, None, None)
            self.assertEqual(len(caught), expected, env_value)


# ── EP domain grouping (single-process; runs under plain pytest) ─────────────


class TestEpDomainGrouping(unittest.TestCase):
    """EP domains group ranks sharing all non-ep coords, so an orthogonal tp
    axis splits the world into one EP domain per tp coordinate."""

    def test_ep_tp_splits_domains(self):
        # Gate on device count inside the test: calling jax.devices() at
        # class-definition time would initialize the XLA backend before
        # jax.distributed.initialize().
        if not is_devices_enough(8):
            self.skipTest("requires 8 devices")
        # ep=4, tp=2: tp must yield 2 EP domains, each a fixed tp coordinate.
        mesh = Mesh(np.asarray(jax.devices()[:8]).reshape(4, 2), ("expert", "tensor"))
        # Single host shares one process_index; inject row-major ranks to mimic
        # one device per process.
        order = {int(d.id): i for i, d in enumerate(mesh.devices.reshape(-1))}
        d2r = lambda d: order[int(d.id)]

        domains = {}
        for rank in range(8):
            root, col, ndom = _ep_domain_for_rank(mesh, "expert", rank, device_to_rank=d2r)
            self.assertEqual(ndom, 2)  # every rank must agree on the domain count
            domains.setdefault(root, {})[col] = rank
        domains = {root: [m[c] for c in sorted(m)] for root, m in domains.items()}

        self.assertEqual(domains, {0: [0, 2, 4, 6], 1: [1, 3, 5, 7]})

    def test_compound_ep_axis(self):
        if not is_devices_enough(4):
            self.skipTest("requires 4 devices")
        mesh = Mesh(np.asarray(jax.devices()[:4]).reshape(2, 2), ("expert", "tensor"))
        order = {int(device.id): i for i, device in enumerate(mesh.devices.reshape(-1))}

        domains = {}
        for rank in range(4):
            root, col, num_domains = _ep_domain_for_rank(
                mesh,
                ("expert", "tensor"),
                rank,
                device_to_rank=lambda device: order[int(device.id)],
            )
            self.assertEqual(num_domains, 1)
            domains.setdefault(root, {})[col] = rank
        self.assertEqual([domains[0][i] for i in range(4)], [0, 1, 2, 3])

        ep_axes = ("expert", "tensor")
        with mesh, global_shard_guard(MeshResource(ep_resource=ep_axes)):
            ok, ep_axis, outer_axes = _leading_axis_ok(PartitionSpec(ep_axes, None, None))
            self.assertTrue(ok)
            self.assertEqual(ep_axis, ("expert", "tensor"))
            self.assertEqual(outer_axes, ())
            self.assertTrue(_ep_spec_ok(PartitionSpec(ep_axes, None, None), 2))

    def test_ep_flattened_replica_groups_multi_domain(self):
        """Verify flattened replica IDs are grouped by DP coordinate."""
        if not is_devices_enough(4):
            self.skipTest("requires 4 devices")
        mesh = Mesh(np.asarray(jax.devices()[:4]).reshape(2, 2), ("dp", "ep"))
        flat_groups, ep_size = _ep_flattened_replica_groups(mesh, "ep")
        self.assertEqual(ep_size, 2)
        np.testing.assert_array_equal(np.asarray(flat_groups), np.array([0, 1, 2, 3]))

    def test_ep_flattened_replica_groups_ep_axis_first(self):
        """Verify replica grouping when EP is the first mesh axis."""
        if not is_devices_enough(4):
            self.skipTest("requires 4 devices")
        mesh = Mesh(np.asarray(jax.devices()[:4]).reshape(2, 2), ("ep", "dp"))
        flat_groups, ep_size = _ep_flattened_replica_groups(mesh, "ep")
        self.assertEqual(ep_size, 2)
        np.testing.assert_array_equal(np.asarray(flat_groups), np.array([0, 2, 1, 3]))


# ── Comm-path selection (single-process; no GPU needed) ──────────────────────


class TestEpCommSelection(unittest.TestCase):
    """use_nccl_comm_from_xla() build/version gating and NVTE_JAX_EP_NCCL_COMM_FROM_XLA override."""

    @staticmethod
    def _use(env, built, supported):
        import transformer_engine.jax.cpp_extensions.ep as ep_mod

        prev = os.environ.pop("NVTE_JAX_EP_NCCL_COMM_FROM_XLA", None)
        if env is not None:
            os.environ["NVTE_JAX_EP_NCCL_COMM_FROM_XLA"] = env
        try:
            with mock.patch.object(
                ep_mod, "is_ep_borrowed_comm_built", return_value=built
            ), mock.patch.object(
                ep_mod, "is_xla_ffi_collectives_supported", return_value=supported
            ):
                return ep_mod.use_nccl_comm_from_xla()
        finally:
            os.environ.pop("NVTE_JAX_EP_NCCL_COMM_FROM_XLA", None)
            if prev is not None:
                os.environ["NVTE_JAX_EP_NCCL_COMM_FROM_XLA"] = prev

    def test_auto_requires_build_and_version(self):
        # Env unset: borrowed path only when both build and JAX support it.
        self.assertTrue(self._use(None, built=True, supported=True))
        self.assertFalse(self._use(None, built=True, supported=False))
        self.assertFalse(self._use(None, built=False, supported=True))

    def test_env_override_wins_over_version(self):
        self.assertTrue(self._use("1", built=True, supported=False))
        self.assertFalse(self._use("0", built=True, supported=True))

    def test_force_on_without_build_raises(self):
        with self.assertRaisesRegex(RuntimeError, "without the EP borrowed-comm path"):
            self._use("1", built=False, supported=True)


class TestEpBootstrapMultiDeviceGuard(unittest.TestCase):
    """Require borrowed XLA communicators for multiple local devices at EP>1."""

    def test_raises_when_borrowed_comm_unavailable(self):
        from types import SimpleNamespace
        from transformer_engine.jax import sharding
        import transformer_engine.jax.ep as ep_mod

        # An EP=2 mesh without devices: bootstrap reaches the guard before any NCCL setup.
        mesh = SimpleNamespace(empty=False, shape={"ep": 2})
        with mock.patch.object(ep_mod.jax, "local_device_count", return_value=2), mock.patch.object(
            ep_mod.tex.ep, "use_nccl_comm_from_xla", return_value=False
        ), mock.patch.object(ep_mod, "_get_mesh", return_value=mesh), mock.patch.object(
            sharding, "_get_mesh", return_value=mesh
        ), global_shard_guard(
            MeshResource(ep_resource="ep")
        ):
            with self.assertRaisesRegex(RuntimeError, "XLA-borrowed-comm"):
                ep_mod.ep_bootstrap(
                    world_size=2,
                    rank=0,
                    num_experts=2,
                    max_tokens_per_rank=4,
                    recv_capacity_per_rank=8,
                    hidden_dim=HIDDEN_DIM,
                )

    def test_ep1_does_not_require_borrowed_comm(self):
        import transformer_engine.jax.ep as ep_mod

        # EP=1 is local, so a mesh of several local devices needs no EP communicator.
        devices = np.asarray(jax.local_devices()).reshape(-1, 1)
        with mock.patch.object(ep_mod.jax, "local_device_count", return_value=2), mock.patch.object(
            ep_mod.tex.ep, "use_nccl_comm_from_xla", return_value=False
        ), Mesh(devices, ("fsdp", "ep")), global_shard_guard(
            MeshResource(fsdp_resource="fsdp", ep_resource="ep")
        ):
            try:
                ep_mod.ep_bootstrap(
                    world_size=devices.size,
                    rank=0,
                    num_experts=2,
                    max_tokens_per_rank=4,
                    recv_capacity_per_rank=8,
                    hidden_dim=HIDDEN_DIM,
                )
                self.assertEqual(get_ep_config().ep_size, 1)
            finally:
                ep_mod.ep_finalize()


@unittest.skipUnless(
    hasattr(transformer_engine_jax, "set_ep_bootstrap_params"), "requires an NCCL EP build"
)
class TestEpCommPathSwitchGuard(unittest.TestCase):
    """Reject communicator mode changes within a process."""

    def test_raises_on_comm_path_switch(self):
        import transformer_engine_jax
        from transformer_engine.jax.cpp_extensions.misc import jax_dtype_to_te_dtype

        max_token_dtype = int(jax_dtype_to_te_dtype(jnp.bfloat16))
        transformer_engine_jax.set_ep_bootstrap_params(
            bytes(128), 2, 0, 2, 4, 8, HIDDEN_DIM, max_token_dtype, False, borrowed_comm=True
        )
        try:
            with self.assertRaisesRegex(RuntimeError, "switching between self-hosted"):
                transformer_engine_jax.set_ep_bootstrap_params(
                    bytes(128),
                    2,
                    0,
                    2,
                    4,
                    8,
                    HIDDEN_DIM,
                    max_token_dtype,
                    False,
                    borrowed_comm=False,
                )
        finally:
            transformer_engine_jax.release_ep_resources()


def _ep_test_cases():
    """Select test classes for one communicator mode."""
    all_test_cases = {
        c.__name__: c
        for c in (
            TestEP,
            TestEPBorrowedComm,
            TestEPOverflowDrop,
            TestEpScanHandleRelocation,
            TestEpNonDeterministic,
            TestEpDomainGrouping,
            TestEpSingleProcessMultiDomain,
        )
    }
    names = os.environ.get("NVTE_TEST_EP_CLASSES")
    if names:
        requested = [name.strip() for name in names.split(",")]
        unknown = [name for name in requested if name not in all_test_cases]
        if unknown:
            raise ValueError(
                f"NVTE_TEST_EP_CLASSES: unknown test class(es) {unknown}; known:"
                f" {sorted(all_test_cases)}"
            )
        test_cases = tuple(all_test_cases[name] for name in requested)
    else:
        test_cases = (
            TestEP,
            TestEPOverflowDrop,
            TestEpScanHandleRelocation,
            TestEpNonDeterministic,
            TestEpDomainGrouping,
        )
    if len({c.USE_BORROWED_COMM for c in test_cases if hasattr(c, "USE_BORROWED_COMM")}) > 1:
        raise ValueError("Run borrowed-comm and self-hosted EP tests in separate processes.")
    return test_cases


# ── Entry point ──────────────────────────────────────────────────────────────


if __name__ == "__main__":
    if len(sys.argv) < 4:
        print(
            "Usage: python test_multi_process_ep.py <coord_addr> <proc_id> <num_procs>"
            " [devices_per_proc]"
        )
        sys.exit(1)

    coord_addr = sys.argv[1]
    proc_id = int(sys.argv[2])
    num_procs = int(sys.argv[3])
    devices_per_proc = int(sys.argv[4]) if len(sys.argv) > 4 else 1

    test_cases = _ep_test_cases()

    target = os.environ.get("TARGET_TEST")
    if target:
        name = target.split(".")[-1]
        if not any(
            hasattr(c, name)
            for c in (
                TestEP,
                TestEPBorrowedComm,
                TestEPOverflowDrop,
                TestEpScanHandleRelocation,
                TestEpNonDeterministic,
                TestEpDomainGrouping,
                TestEpSingleProcessMultiDomain,
            )
        ):
            raise ValueError(f"Unknown EP test: {target}")
        test_cases = tuple(c for c in test_cases if hasattr(c, name))
        if not test_cases:
            unittest.TextTestRunner(verbosity=2).run(unittest.TestSuite())
            sys.exit(0)

    jax.distributed.initialize(
        coordinator_address=coord_addr,
        num_processes=num_procs,
        process_id=proc_id,
        local_device_ids=list(range(proc_id * devices_per_proc, (proc_id + 1) * devices_per_proc)),
    )

    loader = unittest.TestLoader()
    if target:
        suite = unittest.TestSuite(loader.loadTestsFromName(name, c) for c in test_cases)
    else:
        suite = unittest.TestSuite(loader.loadTestsFromTestCase(c) for c in test_cases)
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    sys.exit(0 if result.wasSuccessful() else 1)
