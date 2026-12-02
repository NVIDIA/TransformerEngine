# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Grouped GEMM with custom (reference) quantizers.

These drive the custom-recipe grouped entry point with the reference NVFP4/MXFP4 quantizer, which
is the only in-tree way to reach the Python `qgemm` implementations: the module and ops grouped
paths only ever build custom operands for the discrete (list) form, and the reference quantizer is
what makes a `qgemm` callable without a compiled custom kernel.

Covered here, because nothing else in the suite reaches it:
  * `_custom_grouped_gemm` (list form) — operand roles, m_splits slicing, per-expert bias, and the
    `qresult_x`/`qresult_w` hand-off that non-pow-2 NVFP4 needs.
  * The refusals: dgrad/wgrad, non-TN layouts, malformed bias lists, and custom operands reaching
    the grouped-tensor entry point.
  * The reference quantizer's in-place update and fp32-epilogue-bias contracts.
  * The reference MXFP4 mode: exact quantize + GEMM on representable operands, and the 32-point
    randomized Hadamard transform on the columnwise operand.
"""

import pytest
import torch

import transformer_engine.pytorch as te
from transformer_engine.pytorch.cpp_extensions import (
    general_grouped_gemm,
    general_grouped_gemm_for_grouped_tensor,
)
from transformer_engine.pytorch.custom_recipes import reference_utils
from transformer_engine.pytorch.custom_recipes.gemm import GEMMType, MMParams
from transformer_engine.pytorch.custom_recipes.reference_nvfp4 import (
    NVFP4QuantizerRef,
    get_wgrad_sign_vector,
)
from transformer_engine.pytorch.tensor import nvfp4_tensor
from transformer_engine.pytorch.tensor.storage.grouped_tensor_storage import GroupedTensorStorage

DEVICE = "cuda"
DTYPE = torch.bfloat16
SPLITS = [16, 32, 8, 24]
K, N = 256, 128
TOTAL_M = sum(SPLITS)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="grouped GEMM requires a CUDA device"
)


def _quantizer(pow_2_scales: bool, with_rht: bool = False) -> NVFP4QuantizerRef:
    # MXFP4 (E8M0 scales) is defined on 1x32 tiles, NVFP4 on 1x16.
    return NVFP4QuantizerRef(
        dtype=reference_utils.Fp4Formats.E2M1,
        pow_2_scales=pow_2_scales,
        quant_tile_shape=(1, 32) if pow_2_scales else (1, 16),
        with_rht=with_rht,
    )


def _operands():
    torch.manual_seed(0)
    weights = [torch.randn(N, K, device=DEVICE, dtype=DTYPE) for _ in SPLITS]
    inputs = [torch.randn(m, K, device=DEVICE, dtype=DTYPE) for m in SPLITS]
    biases = [torch.randn(N, device=DEVICE, dtype=DTYPE) for _ in SPLITS]
    return weights, inputs, biases


def _per_group_reference(quantizer, qweights, qinputs, biases=None) -> torch.Tensor:
    """One qgemm per expert, placed at that expert's row offset: what the dispatch must produce."""
    expected = torch.empty(TOTAL_M, N, device=DEVICE, dtype=DTYPE)
    offset = 0
    for i, m in enumerate(SPLITS):
        expected[offset : offset + m] = quantizer.qgemm(
            qinputs[i].data[:m],
            qweights[i].data,
            MMParams(out_dtype=DTYPE, use_split_accumulator=False),
            DTYPE,
            qinputs[i].scale[:m],
            qweights[i].scale,
            biases[i] if biases is not None else None,
            gemm_type=GEMMType.FPROP,
            qresult_x=qinputs[i],
            qresult_w=qweights[i],
        )
        offset += m
    return expected


def _assert_close_to_unquantized(actual: torch.Tensor, weights, inputs, biases=None) -> None:
    """4-bit operands are coarse, so only gross (operand-role) mistakes are ruled out here."""
    offset = 0
    for i, m in enumerate(SPLITS):
        expected = torch.nn.functional.linear(
            inputs[i], weights[i], biases[i] if biases is not None else None
        )
        block = actual[offset : offset + m]
        deviation = (block - expected).norm() / expected.norm().clamp_min(1e-6)
        assert deviation < 0.25, f"expert {i}: quantized result deviates {deviation:.1%}"
        offset += m


@pytest.mark.parametrize("use_bias", [False, True], ids=["no-bias", "bias"])
@pytest.mark.parametrize("pow_2_scales", [True, False], ids=["mxfp4", "nvfp4"])
def test_custom_grouped_gemm_list_form(use_bias: bool, pow_2_scales: bool) -> None:
    """`general_grouped_gemm` dispatches per-expert custom operands to the quantizer's qgemm."""
    quantizer = _quantizer(pow_2_scales)
    weights, inputs, biases = _operands()
    qweights = [quantizer(w) for w in weights]
    qinputs = [quantizer(x) for x in inputs]

    out = torch.empty(TOTAL_M, N, device=DEVICE, dtype=DTYPE)
    general_grouped_gemm(
        qweights,
        qinputs,
        [out],
        [None] * len(SPLITS),
        DTYPE,
        single_output=True,
        m_splits=SPLITS,
        bias=biases if use_bias else None,
        use_bias=use_bias,
    )

    torch.testing.assert_close(
        out, _per_group_reference(quantizer, qweights, qinputs, biases if use_bias else None)
    )
    _assert_close_to_unquantized(out, weights, inputs, biases if use_bias else None)


def test_grouped_tensor_entry_point_refuses_custom_operands() -> None:
    """Custom operands must be refused, not handed to the native grouped GEMM.

    `GroupedTensorStorage.offsets` count elements (not rows) and the layout carries no per-group
    quantized tensor for `qresult_x`/`qresult_w`, so this entry point has no correct way to run a
    custom `qgemm`; the module and ops layers route custom recipes to the split-quantize path.
    """
    quantizer = _quantizer(pow_2_scales=True)
    weights = quantizer(torch.randn(N, K, device=DEVICE, dtype=DTYPE))
    grouped = GroupedTensorStorage(
        shape=(N, K),
        dtype=DTYPE,
        num_tensors=1,
        quantizer=quantizer,
        data=weights.data.reshape(-1),
        scale_inv=weights.scale.reshape(-1),
        offsets=[0, weights.data.numel()],
        scale_inv_offsets=[0, weights.scale.numel()],
    )
    with pytest.raises(NotImplementedError, match="custom quantizers"):
        general_grouped_gemm_for_grouped_tensor(grouped, grouped, grouped, layout="TN")


def test_custom_grouped_gemm_refuses_unsupported_contracts() -> None:
    """dgrad/wgrad, non-TN layouts and malformed bias lists are refused before any work."""
    quantizer = _quantizer(pow_2_scales=True)
    weights, inputs, biases = _operands()
    qweights = [quantizer(w) for w in weights]
    qinputs = [quantizer(x) for x in inputs]
    out = torch.empty(TOTAL_M, N, device=DEVICE, dtype=DTYPE)

    def call(**kwargs):
        general_grouped_gemm(
            qweights,
            qinputs,
            [out],
            [None] * len(SPLITS),
            DTYPE,
            single_output=True,
            m_splits=SPLITS,
            **kwargs,
        )

    with pytest.raises(NotImplementedError, match="fprop only"):
        call(grad=True)
    with pytest.raises(NotImplementedError, match="TN layout"):
        call(layout="NN")
    with pytest.raises(ValueError, match="per-group bias"):
        call(use_bias=True)
    with pytest.raises(ValueError, match="expected 4 biases"):
        call(bias=biases[:2], use_bias=True)


def test_reference_quantizer_in_place_update_contract() -> None:
    """`quantize_` refreshes every field a later GEMM reads, honours noop_flag, returns self."""
    quantizer = _quantizer(pow_2_scales=False)
    tensor = torch.randn(32, K, device=DEVICE, dtype=DTYPE)
    qresult = quantizer(tensor)
    before_amax = qresult.global_amax_row.clone()

    assert qresult.quantize_(tensor * 4.0) is qresult
    assert not torch.equal(before_amax, qresult.global_amax_row), "stale global amax after refresh"
    assert tuple(qresult.original_shape) == (32, K)

    snapshot = qresult.data.clone()
    qresult.quantize_(tensor * 0.25, noop_flag=torch.tensor([1.0], device=DEVICE))
    assert torch.equal(snapshot, qresult.data), "noop_flag was ignored"


def test_reference_qgemm_applies_bias_in_fp32_epilogue() -> None:
    """The bias is an epilogue term, so qgemm(bias=x) == qgemm() + x rather than an error."""
    quantizer = _quantizer(pow_2_scales=True)
    activations = quantizer(torch.randn(16, K, device=DEVICE, dtype=DTYPE))
    weights = quantizer(torch.randn(N, K, device=DEVICE, dtype=DTYPE))
    bias = torch.randn(N, device=DEVICE, dtype=DTYPE)
    params = MMParams(out_dtype=DTYPE, use_split_accumulator=False)

    plain = quantizer.qgemm(
        activations.data,
        weights.data,
        params,
        DTYPE,
        activations.scale,
        weights.scale,
        gemm_type=GEMMType.FPROP,
    )
    with_bias = quantizer.qgemm(
        activations.data,
        weights.data,
        params,
        DTYPE,
        activations.scale,
        weights.scale,
        bias,
        gemm_type=GEMMType.FPROP,
    )
    torch.testing.assert_close(with_bias, plain + bias, rtol=2e-2, atol=2e-2)


def _mxfp4_representable(rows: int, cols: int, seed: int) -> torch.Tensor:
    """BF16 tensor that MXFP4 represents exactly, both rowwise and columnwise.

    Each 32x32 tile holds E2M1 values times one power-of-two scale, with +-6 (the E2M1 maximum) on
    the tile diagonal, so every 1x32 block in either direction has amax == 6 * scale. Exponents
    stay in [-1, 1], which keeps every partial sum of a GEMM over these operands exact in fp32.
    """
    gen = torch.Generator(device=DEVICE).manual_seed(seed)
    e2m1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device=DEVICE)
    values = e2m1[torch.randint(0, len(e2m1), (rows, cols), device=DEVICE, generator=gen)]
    row_ids = torch.arange(rows, device=DEVICE)[:, None]
    col_ids = torch.arange(cols, device=DEVICE)[None, :]
    values = torch.where(row_ids % 32 == col_ids % 32, 6.0, values)
    signs = torch.randint(0, 2, (rows, cols), device=DEVICE, generator=gen) * 2 - 1
    exponents = torch.randint(-1, 2, (rows // 32, cols // 32), device=DEVICE, generator=gen)
    scales = torch.exp2(exponents.float()).repeat_interleave(32, 0).repeat_interleave(32, 1)
    return (values * signs * scales).to(DTYPE)


def test_reference_mxfp4_gemm_is_exact_on_representable_operands() -> None:
    """MXFP4 quantize + qgemm reproduce an fp32 GEMM exactly when MXFP4 represents the operands.

    Rowwise data feeds FPROP and columnwise data feeds WGRAD, so both directions are covered.
    """
    quantizer = _quantizer(pow_2_scales=True)
    m = 64
    x = _mxfp4_representable(m, K, seed=1)
    w = _mxfp4_representable(N, K, seed=2)
    dy = _mxfp4_representable(m, N, seed=3)
    qx, qw, qdy = quantizer(x), quantizer(w), quantizer(dy)
    for qresult in (qx, qw, qdy):
        # MXFP4 has no second-level (per-tensor) scale.
        assert qresult.global_amax_row is None and qresult.global_amax_col is None
    params = MMParams(out_dtype=torch.float32, use_split_accumulator=False)

    y = quantizer.qgemm(
        qx.data, qw.data, params, torch.float32, qx.scale, qw.scale, gemm_type=GEMMType.FPROP
    )
    torch.testing.assert_close(y, x.float() @ w.float().t(), rtol=0, atol=0)

    dw = quantizer.qgemm(
        qdy.data_t,
        qx.data_t,
        params,
        torch.float32,
        qdy.scale_t,
        qx.scale_t,
        gemm_type=GEMMType.WGRAD,
    )
    torch.testing.assert_close(dw, dy.float().t() @ x.float(), rtol=0, atol=0)


@pytest.mark.parametrize("size", [16, 32])
def test_reference_signed_hadamard_is_orthogonal(size: int) -> None:
    """The sign-flipped Hadamard matrix of each supported RHT size satisfies H @ H.T == size * I."""
    signed = NVFP4QuantizerRef._build_hadamard_matrix(size, DEVICE, torch.float32, True)
    unsigned = NVFP4QuantizerRef._build_hadamard_matrix(size, DEVICE, torch.float32, False)
    assert not torch.equal(signed, unsigned), "random signs were not applied"
    identity = size * torch.eye(size, device=DEVICE)
    torch.testing.assert_close(signed @ signed.t(), identity, rtol=0, atol=0)


def test_reference_rht_signs_match_native_nvfp4() -> None:
    """The reference 16-point RHT uses the same signs as the native NVFP4 kernels."""
    native = nvfp4_tensor.get_wgrad_sign_vector(device=torch.cuda.current_device())
    assert torch.equal(get_wgrad_sign_vector(16), native.cpu().to(torch.float32))


def test_reference_mxfp4_rht_transforms_columnwise_operand_only() -> None:
    """MXFP4 with RHT: rowwise data is unchanged and the transform cancels in WGRAD."""
    torch.manual_seed(0)
    m = 256
    x = torch.randn(m, K, device=DEVICE, dtype=DTYPE)
    dy = torch.randn(m, N, device=DEVICE, dtype=DTYPE)
    reference = dy.float().t() @ x.float()
    params = MMParams(out_dtype=torch.float32, use_split_accumulator=False)

    def wgrad_error(quantizer: NVFP4QuantizerRef) -> float:
        qx, qdy = quantizer(x), quantizer(dy)
        dw = quantizer.qgemm(
            qdy.data_t,
            qx.data_t,
            params,
            torch.float32,
            qdy.scale_t,
            qx.scale_t,
            gemm_type=GEMMType.WGRAD,
        )
        return ((dw - reference).norm() / reference.norm()).item()

    plain = _quantizer(pow_2_scales=True)
    rht = _quantizer(pow_2_scales=True, with_rht=True)
    plain_x, rht_x = plain(x), rht(x)
    assert torch.equal(rht_x.data, plain_x.data) and torch.equal(rht_x.scale, plain_x.scale)
    assert not torch.equal(rht_x.data_t, plain_x.data_t), "RHT was not applied columnwise"
    # The transform is orthogonal and applied to both WGRAD operands along the reduction
    # dimension, so it cancels in the product; only the 4-bit rounding differs. An uncancelled
    # transform gives an error of order 1.
    assert wgrad_error(rht) <= 1.1 * wgrad_error(plain)
