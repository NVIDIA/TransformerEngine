# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""DistributedWeight dispatch in the fusible ``ops.GroupedLinear`` (unfused fallback path).

TE ships no DistributedWeight implementer (GTP etc. live in the caller), so this validates the
*dispatch wiring* with an in-repo fake. The fake applies a DISTINCT, observable scale in each
materialize hook so every plumbing point is independently checked -- a wiring bug fails a specific
assertion:

  * ``materialize_group_for_forward`` scales the weights by ``FWD_SCALE``  -> the fwd GEMM must use
    the materialized weights, so ``out == FWD_SCALE * plain_out``.
  * ``materialize_group_for_backward`` scales by ``BWD_SCALE``            -> dgrad must use the
    re-materialized weights, so ``dgrad == BWD_SCALE * plain_dgrad``.
  * ``finalize_group_grads`` reduce-scatters the wgrads into ``main_grad`` in-place and returns a
    None -> the real wgrad lands in ``main_grad`` and autograd leaves ``.grad`` unset
    (the ops path discards finalize's return; see DistributedWeight.finalize_group_grads).

Real all-gather / reduce-scatter math is exercised by the caller's distributed tests; here the fake
is single-process and only proves the ops.GroupedLinear integration routes weights/grads through
the hooks (and does not bypass them).
"""

import pytest
import torch

import transformer_engine.pytorch as te
from transformer_engine.common.recipe import MXFP8BlockScaling
from transformer_engine.pytorch.ops.basic import is_op_fuser_grouped_tensor_path_supported

mxfp8_available, reason_for_no_mxfp8 = te.is_mxfp8_available(return_reason=True)

# Distinct powers of two so each scale commutes exactly through the (possibly TF32) GEMM rounding,
# making the linear scale relations bit-exact under a tight tolerance.
FWD_SCALE = 2.0
BWD_SCALE = 4.0


class _FakeDistWeight(torch.nn.Parameter):
    """Single-process fake DistributedWeight leader for dispatch testing.

    Each materialize hook applies its own scale (see module docstring) so fwd/bwd routing is
    observable; ``finalize_group_grads`` models the real main-grad contract -- reduce-scatter (here
    an identity accumulate) the wgrads into each shard's ``main_grad`` in-place, flag
    ``grad_added_to_main_grad``, and return None.
    """

    is_distributed_weight = True

    def materialize_group_for_forward(self):
        self.calls["fwd"] += 1
        return [w * FWD_SCALE for w in self._group]

    def materialize_group_for_backward(self, **kwargs):
        self.calls["bwd"] += 1
        return [w * BWD_SCALE for w in self._group]

    def finalize_group_grads(self, wgrads, **kwargs):
        self.calls["finalize"] += 1
        wl = list(wgrads) if isinstance(wgrads, (list, tuple)) else [wgrads]
        # A real implementer reduce-scatters these as handed over, so their dtype is the
        # reduction dtype -- record it before the cast below papers over it.
        self.wgrad_dtypes = [g.dtype for g in wl]
        for w, g in zip(self._group, wl):
            w.main_grad.add_(g.to(w.main_grad.dtype))  # in-place accumulate into main_grad
            w.grad_added_to_main_grad = True
        return None  # real gradients are already in main_grad

    def grad_buffer(self):
        return self.data


def _make_fake_dist_leader(op, num_gemms, cls=_FakeDistWeight):
    """Replace ``op.weight0`` with a fake distributed leader referencing the whole group."""
    w0 = op.weight0
    leader = cls(w0.data)
    leader.calls = {"fwd": 0, "bwd": 0, "finalize": 0}
    leader.wgrad_dtypes = []
    leader._group = [leader] + [getattr(op, f"weight{i}") for i in range(1, num_gemms)]
    op.weight0 = leader
    return leader


@pytest.mark.parametrize("num_gemms", [2, 4])
def test_ops_grouped_linear_distributed_weight_dispatch(num_gemms):
    """Every DistributedWeight hook must be routed through the GEMM flow (and not bypassed).

    fwd/bwd use the scaled materialized weights; finalize reduce-scatters the wgrad into
    ``main_grad`` in-place, and autograd leaves ``.grad`` unset.
    """
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    torch.manual_seed(0)
    # fp32 with power-of-two scales: each scale commutes exactly through the GEMM rounding (even
    # TF32), so the linear scale relations below are bit-exact under a tight tolerance.
    in_f, out_f, total_tokens = 32, 64, num_gemms * 8
    dtype, device = torch.float32, "cuda"

    op = te.ops.GroupedLinear(num_gemms, in_f, out_f, bias=False, device=device, dtype=dtype)
    reference = te.ops.GroupedLinear(num_gemms, in_f, out_f, bias=False, device=device, dtype=dtype)
    reference.load_state_dict(op.state_dict())

    leader = _make_fake_dist_leader(op, num_gemms)
    for i in range(num_gemms):
        w = getattr(op, f"weight{i}")
        w.main_grad = torch.zeros((out_f, in_f), dtype=torch.float32, device=device)
        w.grad_added_to_main_grad = False  # DDP initializes this on every param

    m_splits = [total_tokens // num_gemms] * num_gemms
    m_splits[-1] += total_tokens - sum(m_splits)
    split_sizes = torch.tensor(m_splits, dtype=torch.int64, device=device)

    x = torch.randn(total_tokens, in_f, dtype=dtype, device=device, requires_grad=True)
    ref_x = x.detach().clone().requires_grad_(True)

    out = op(x, split_sizes)
    out.sum().backward()
    ref_out = reference(ref_x, split_sizes)
    ref_out.sum().backward()

    # All three dispatch hooks actually fired.
    assert leader.calls["fwd"] > 0 and leader.calls["bwd"] > 0 and leader.calls["finalize"] > 0

    tols = dict(rtol=1e-5, atol=1e-5)
    # fwd used the materialized (FWD_SCALE) weights.
    torch.testing.assert_close(out, FWD_SCALE * ref_out, **tols)
    # dgrad used the re-materialized (BWD_SCALE) weights.
    torch.testing.assert_close(x.grad, BWD_SCALE * ref_x.grad, **tols)
    for i in range(num_gemms):
        w = getattr(op, f"weight{i}")
        ref_w = getattr(reference, f"weight{i}")
        # The distributed op's grad of record is main_grad (finalize reduce-scattered the identity
        # wgrad there); compare it to the plain reference module's ordinary autograd .grad.
        torch.testing.assert_close(w.main_grad.to(dtype), ref_w.grad, **tols)
        # The real grad is in main_grad; autograd must leave .grad unset.
        assert w.grad_added_to_main_grad is True
        assert w.grad is None, f"weight{i} should not materialize .grad"


class _FakeDistWeightPlain(_FakeDistWeight):
    """``_FakeDistWeight`` without the observability scales.

    ``module.GroupedLinear`` reads ``requires_grad`` off the MATERIALIZED weight, and a tensor
    built inside ``autograd.Function.forward`` (grad mode off) has none -- so a scaling hook makes
    it skip the wgrad GEMM entirely. Hand back the group itself to keep both paths in play.
    """

    def materialize_group_for_forward(self):
        self.calls["fwd"] += 1
        return list(self._group)

    def materialize_group_for_backward(self, **kwargs):
        self.calls["bwd"] += 1
        return list(self._group)


@pytest.mark.parametrize("num_gemms", [2, 4])
@pytest.mark.parametrize("fused_ops", [True, False], ids=["ops", "module"])
def test_grouped_linear_distributed_weight_wgrad_dtype(num_gemms, fused_ops):
    """The wgrad handed to finalize must already carry ``main_grad``'s dtype.

    A distributed weight reduces its wgrad across the sharding axis BEFORE accumulating, so a
    compute-dtype wgrad rounds on every rank -- silently defeating fp32 grad accumulation. The
    weight cannot accumulate into a sharded ``main_grad``, so the GEMM epilogue is the only place
    to widen. Runs the module in bf16 while ``main_grad`` stays fp32, so the two dtypes differ.
    """
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    torch.manual_seed(0)
    in_f, out_f, total_tokens = 32, 64, num_gemms * 8
    dtype, device = torch.bfloat16, "cuda"

    if fused_ops:
        op = te.ops.GroupedLinear(num_gemms, in_f, out_f, bias=False, device=device, dtype=dtype)
    else:
        # fuse_wgrad_accumulation=False is the branch with no grad_buffer to take the dtype from.
        op = te.GroupedLinear(
            num_gemms,
            in_f,
            out_f,
            bias=False,
            device=device,
            params_dtype=dtype,
            fuse_wgrad_accumulation=False,
        )

    leader = _make_fake_dist_leader(op, num_gemms, cls=_FakeDistWeightPlain)
    for i in range(num_gemms):
        w = getattr(op, f"weight{i}")
        w.main_grad = torch.zeros((out_f, in_f), dtype=torch.float32, device=device)
        w.grad_added_to_main_grad = False

    m_splits = [total_tokens // num_gemms] * num_gemms
    m_splits[-1] += total_tokens - sum(m_splits)
    split_sizes = torch.tensor(m_splits, dtype=torch.int64, device=device)

    x = torch.randn(total_tokens, in_f, dtype=dtype, device=device, requires_grad=True)
    op(x, split_sizes).sum().backward()

    assert leader.calls["finalize"] > 0, "finalize_group_grads never fired"
    assert leader.wgrad_dtypes, "no wgrads were handed to finalize"
    assert set(leader.wgrad_dtypes) == {torch.float32}, (
        f"wgrad reduced in {set(leader.wgrad_dtypes)}, expected main_grad's torch.float32; "
        "the reduce-scatter would round on every rank"
    )


class _FakeDistWeightMXFP8(_FakeDistWeightPlain):
    """Materializes each pass's weights in MXFP8, holding only the usage that pass needs.

    This is what all-gathers of natively MXFP8 weight shards produce: forward gathers the rowwise
    form for the GEMM, and backward re-gathers the columnwise form for dgrad.
    """

    def _quantized_group(self, rowwise):
        quantizer = te.MXFP8Quantizer(te.DType.kFloat8E4M3, rowwise=rowwise, columnwise=not rowwise)
        return [quantizer(w.detach()) for w in self._group]

    def materialize_group_for_forward(self):
        self.calls["fwd"] += 1
        return self._quantized_group(rowwise=True)

    def materialize_group_for_backward(self, **kwargs):
        self.calls["bwd"] += 1
        return self._quantized_group(rowwise=False)


@pytest.mark.skipif(not mxfp8_available, reason=reason_for_no_mxfp8)
@pytest.mark.parametrize(
    "split_alignment", [128, 32], ids=["grouped_tensor_path", "split_quantize_path"]
)
@pytest.mark.parametrize(
    "weight_cls,reset_recipe",
    [
        (_FakeDistWeightMXFP8, False),
        (_FakeDistWeightPlain, False),
        (_FakeDistWeightPlain, True),
    ],
    ids=["native_mxfp8", "bf16", "bf16_reset_recipe"],
)
def test_ops_grouped_linear_distributed_mxfp8_compute(
    split_alignment, weight_cls, reset_recipe, monkeypatch
):
    """Both native MXFP8 and BF16 gathers must match the non-distributed op.

    Native weights provide only the layout for the current pass. BF16 weights
    need quantization on both passes, including when dgrad uses a fresh gather.
    """
    torch.manual_seed(0)
    num_gemms, in_f, out_f, tokens_per_gemm = 2, 128, 128, 128
    dtype, device = torch.bfloat16, "cuda"
    # The deprecated override forces both cases onto the same path.
    monkeypatch.delenv("NVTE_CUTEDSL_FUSED_GROUPED_MLP", raising=False)
    recipe = MXFP8BlockScaling()
    expect_grouped_tensor_path = split_alignment % 128 == 0
    if (
        is_op_fuser_grouped_tensor_path_supported(recipe, dtype, split_alignment)
        != expect_grouped_tensor_path
    ):
        pytest.skip("GroupedLinear path selection differs on this device")

    def make_op():
        return te.ops.GroupedLinear(
            num_gemms,
            in_f,
            out_f,
            bias=False,
            device=device,
            dtype=dtype,
            split_alignment=split_alignment,
        )

    op, reference = make_op(), make_op()
    reference.load_state_dict(op.state_dict())

    leader = _make_fake_dist_leader(op, num_gemms, cls=weight_cls)
    for i in range(num_gemms):
        w = getattr(op, f"weight{i}")
        w.main_grad = torch.zeros((out_f, in_f), dtype=torch.float32, device=device)
        w.grad_added_to_main_grad = False

    split_sizes = torch.full((num_gemms,), tokens_per_gemm, dtype=torch.int64, device=device)
    x = torch.randn(num_gemms * tokens_per_gemm, in_f, dtype=dtype, device=device)
    x.requires_grad_(True)
    ref_x = x.detach().clone().requires_grad_(True)
    dy = torch.randn(num_gemms * tokens_per_gemm, out_f, dtype=dtype, device=device)

    with te.autocast(enabled=True, recipe=recipe):
        out = op(x, split_sizes)
    if reset_recipe:
        # Reuse the op without FP8 before backward for the original MXFP8 graph.
        with torch.no_grad():
            op(x, split_sizes)
        assert op.get_quantizer("forward", 1) is None
    out.backward(dy)
    with te.autocast(enabled=True, recipe=recipe):
        ref_out = reference(ref_x, split_sizes)
    ref_out.backward(dy)

    assert leader.calls["fwd"] > 0 and leader.calls["bwd"] > 0 and leader.calls["finalize"] > 0
    torch.testing.assert_close(out, ref_out)
    torch.testing.assert_close(x.grad, ref_x.grad)
    for i in range(num_gemms):
        ref_grad = getattr(reference, f"weight{i}").grad
        torch.testing.assert_close(getattr(op, f"weight{i}").main_grad.to(dtype), ref_grad)


@pytest.mark.parametrize("num_gemms", [1, 2])
@pytest.mark.parametrize("accumulate_into_main_grad", [True, False])
def test_ops_grouped_linear_distributed_weight_uses_grad_buffer(
    num_gemms, accumulate_into_main_grad
):
    """With accumulate_into_main_grad=True, wgrad GEMM overwrites grad_buffer() directly;
    with accumulate_into_main_grad=False, it allocates a fresh buffer without calling grad_buffer().
    """
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    torch.manual_seed(0)
    in_f, out_f, total_tokens = 32, 64, num_gemms * 8
    dtype, device = torch.bfloat16, "cuda"

    class _GradBufWeight(_FakeDistWeightPlain):
        def finalize_group_grads(self, wgrads, **kwargs):
            wl = list(wgrads) if isinstance(wgrads, (list, tuple)) else [wgrads]
            self.finalized_ptrs = [g.data_ptr() for g in wl]
            return super().finalize_group_grads(wgrads, **kwargs)

        def grad_buffer(self):
            self.grad_buffer_calls += 1
            return self.wgrad_scratch

    op = te.ops.GroupedLinear(
        num_gemms,
        in_f,
        out_f,
        bias=False,
        device=device,
        dtype=dtype,
        accumulate_into_main_grad=accumulate_into_main_grad,
    )
    reference = te.ops.GroupedLinear(num_gemms, in_f, out_f, bias=False, device=device, dtype=dtype)
    reference.load_state_dict(op.state_dict())

    shards = []
    for i in range(num_gemms):
        if i == 0:
            shard = _GradBufWeight(getattr(op, f"weight{i}").data)
        else:
            # Mirror MoonEP's leader-only marker: only weight0 carries is_distributed_weight,
            # while every member binds grad_buffer().
            shard = torch.nn.Parameter(getattr(op, f"weight{i}").data)
            shard.grad_buffer = lambda s=shard: (
                setattr(s, "grad_buffer_calls", s.grad_buffer_calls + 1) or s.wgrad_scratch
            )
        shard.main_grad = torch.zeros((out_f, in_f), dtype=torch.float32, device=device)
        shard.wgrad_scratch = torch.full((out_f, in_f), 1234.0, dtype=torch.float32, device=device)
        shard.grad_buffer_calls = 0
        shard.grad_added_to_main_grad = False
        setattr(op, f"weight{i}", shard)
        shards.append(shard)
    leader = shards[0]
    leader.calls = {"fwd": 0, "bwd": 0, "finalize": 0}
    leader.wgrad_dtypes = []
    leader.finalized_ptrs = []
    leader._group = shards

    split_sizes = torch.full(
        (num_gemms,), total_tokens // num_gemms, dtype=torch.int64, device=device
    )
    x = torch.randn(total_tokens, in_f, dtype=dtype, device=device, requires_grad=True)
    ref_x = x.detach().clone().requires_grad_(True)

    op(x, split_sizes).sum().backward()
    reference(ref_x, split_sizes).sum().backward()

    assert leader.calls["finalize"] == 1
    if accumulate_into_main_grad:
        assert [w.grad_buffer_calls for w in shards] == [1] * num_gemms
        assert leader.finalized_ptrs == [w.wgrad_scratch.data_ptr() for w in shards]
    else:
        assert [w.grad_buffer_calls for w in shards] == [0] * num_gemms
        assert leader.finalized_ptrs != [w.wgrad_scratch.data_ptr() for w in shards]
        assert set(leader.wgrad_dtypes) == {torch.float32}
    for i in range(num_gemms):
        torch.testing.assert_close(
            getattr(op, f"weight{i}").main_grad.to(dtype),
            getattr(reference, f"weight{i}").grad,
            rtol=1e-2,
            atol=1e-2,
        )


@pytest.mark.parametrize("mode", ["follower_missing_grad_buffer", "grad_buffer_returns_none"])
def test_ops_grouped_linear_distributed_weight_grad_buffer_fallback(mode):
    """Under accumulate_into_main_grad=True, fall back to scratch wgrads in weight_grad_dtype
    when followers lack grad_buffer() or grad_buffer() returns None.
    """
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    torch.manual_seed(0)
    num_gemms, in_f, out_f, total_tokens = 2, 32, 64, 16
    dtype, device = torch.bfloat16, "cuda"

    class _TrackingLeader(_FakeDistWeightPlain):
        def grad_buffer(self):
            self.grad_buffer_calls += 1
            return None if mode == "grad_buffer_returns_none" else self.wgrad_scratch

    op = te.ops.GroupedLinear(
        num_gemms,
        in_f,
        out_f,
        bias=False,
        device=device,
        dtype=dtype,
        accumulate_into_main_grad=True,
    )
    reference = te.ops.GroupedLinear(num_gemms, in_f, out_f, bias=False, device=device, dtype=dtype)
    reference.load_state_dict(op.state_dict())

    leader = _make_fake_dist_leader(op, num_gemms, cls=_TrackingLeader)
    leader.grad_buffer_calls = 0
    leader.wgrad_scratch = torch.full((out_f, in_f), 1234.0, dtype=torch.float32, device=device)
    for i in range(num_gemms):
        w = getattr(op, f"weight{i}")
        w.main_grad = torch.zeros((out_f, in_f), dtype=torch.float32, device=device)
        w.grad_added_to_main_grad = False
        if i > 0 and mode == "grad_buffer_returns_none":
            w.grad_buffer = lambda: None

    split_sizes = torch.full(
        (num_gemms,), total_tokens // num_gemms, dtype=torch.int64, device=device
    )
    x = torch.randn(total_tokens, in_f, dtype=dtype, device=device, requires_grad=True)
    ref_x = x.detach().clone().requires_grad_(True)

    op(x, split_sizes).sum().backward()
    reference(ref_x, split_sizes).sum().backward()

    assert leader.calls["finalize"] == 1
    assert set(leader.wgrad_dtypes) == {torch.float32}
    if mode == "follower_missing_grad_buffer":
        assert leader.grad_buffer_calls == 0
    for i in range(num_gemms):
        torch.testing.assert_close(
            getattr(op, f"weight{i}").main_grad.to(dtype),
            getattr(reference, f"weight{i}").grad,
            rtol=1e-2,
            atol=1e-2,
        )
