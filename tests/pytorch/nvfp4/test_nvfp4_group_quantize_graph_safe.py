# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.


import transformer_engine.pytorch as te
import transformer_engine_torch as tex
from transformer_engine.pytorch import NVFP4Quantizer
from transformer_engine.pytorch.custom_recipes.reference_nvfp4 import NVFP4QuantizerRef
from transformer_engine.pytorch.custom_recipes import reference_utils
from transformer_engine.common.recipe import NVFP4BlockScaling
from transformer_engine.pytorch.tensor.grouped_tensor import GroupedTensor

import pytest
import torch
import random
import math

from nvfp4_utils import (
    get_nvfp4_scale_shape_no_padding,
    swizzle_nvfp4_scale,
    generate_split_sections,
    assert_same_shape_and_dtype,
    reference_group_quantize,
)

recipe_available, reason_for_no_recipe = te.is_nvfp4_available(return_reason=True)


def fused_grouped_quantize(
    x: torch.Tensor, split_section_tensor: torch.Tensor, quantizer: NVFP4Quantizer
):

    # view x as a 2D tensor
    hidden_dim = x.shape[-1]
    x = x.view(-1, hidden_dim)
    num_tensors = split_section_tensor.shape[0]

    grouped_output = tex.group_quantize(x, quantizer, num_tensors, split_section_tensor)

    return grouped_output


@pytest.mark.skipif(not recipe_available, reason=reason_for_no_recipe)
@pytest.mark.parametrize(
    "return_transpose", [False, True], ids=["rowwise", "rowwise_and_columnwise"]
)
def test_grouped_disable_second_level_scale_matches_split_quantize(
    return_transpose: bool,
) -> None:
    """Grouped NVFP4 skips amax reduction and consumes framework-owned fixed amaxes."""
    split_sections = [128, 128]
    split_section_tensor = torch.tensor(split_sections, dtype=torch.int64, device="cuda")
    torch.manual_seed(0)
    x = torch.randn((sum(split_sections), 128), dtype=torch.bfloat16, device="cuda")
    quantizer = NVFP4Quantizer(
        rowwise=True,
        columnwise=return_transpose,
        with_rht=True,
        with_post_rht_amax=True,
        disable_second_level_scale=True,
    )

    grouped = fused_grouped_quantize(x, split_section_tensor, quantizer)
    actual = grouped.split_into_quantized_tensors()
    expected = tex.split_quantize(x, split_sections, [quantizer.copy() for _ in split_sections])

    for actual_tensor, expected_tensor in zip(actual, expected):
        torch.testing.assert_close(
            actual_tensor._rowwise_data, expected_tensor._rowwise_data, atol=0, rtol=0
        )
        torch.testing.assert_close(
            actual_tensor._rowwise_scale_inv,
            expected_tensor._rowwise_scale_inv,
            atol=0,
            rtol=0,
        )
        assert actual_tensor._amax_rowwise is None
        assert expected_tensor._amax_rowwise is None
        if return_transpose:
            torch.testing.assert_close(
                actual_tensor._columnwise_data,
                expected_tensor._columnwise_data,
                atol=0,
                rtol=0,
            )
            torch.testing.assert_close(
                actual_tensor._columnwise_scale_inv,
                expected_tensor._columnwise_scale_inv,
                atol=0,
                rtol=0,
            )
            assert actual_tensor._amax_columnwise is None
            assert expected_tensor._amax_columnwise is None


def check_grouped_tensor_nvfp4_versus_reference(
    x_dtype: torch.dtype,
    M: int,
    N: int,
    return_rowwise: bool,
    return_transpose: bool,
    split_sections: list[int],
    with_rht: bool = True,
    with_post_rht_amax: bool = True,
    with_random_sign_mask: bool = True,
    optimize_for_gemm: bool = False,
) -> None:

    te_dtype = te.DType.kFloat4E2M1

    split_section_tensor = torch.tensor(split_sections, dtype=torch.int64, device="cuda")

    # Setup device and random seed
    device = "cuda"
    seed = 0
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)

    # Input
    x = torch.randn((M, N), dtype=x_dtype, device=device)
    num_chunks = len(split_sections)

    x_splits = torch.split(x, split_sections)

    # Quantize
    quantizers = [
        NVFP4Quantizer(
            fp4_dtype=te_dtype,
            rowwise=return_rowwise,
            columnwise=return_transpose,
            with_amax_reduction=False,
            amax_reduction_group=None,
            with_rht=with_rht,
            with_post_rht_amax=with_post_rht_amax,
            with_random_sign_mask=with_random_sign_mask,
        )
        for _ in range(len(split_sections))
    ]

    grouped_quantizer = quantizers[0].copy()
    # configure grouped quantizer with swizzle fusion
    # and compare with reference without swizzle fusion
    grouped_quantizer.optimize_for_gemm = optimize_for_gemm

    x_qx_ref, x_sx_ref, x_amax_rowwise_ref, x_qx_t_ref, x_sx_t_ref, x_amax_colwise_ref = (
        reference_group_quantize(x, quantizers, split_sections, return_rowwise, return_transpose)
    )

    group_quantized_output = fused_grouped_quantize(x, split_section_tensor, grouped_quantizer)
    # get a list of nvfp4 quantized tensors for testing
    split_quantize_outputs = group_quantized_output.split_into_quantized_tensors()

    if return_rowwise:
        x_qx = [output._rowwise_data.view(dtype=torch.uint8) for output in split_quantize_outputs]
        x_sx = [output._rowwise_scale_inv for output in split_quantize_outputs]
        x_amax_rowwise = [output._amax_rowwise for output in split_quantize_outputs]

        for i in range(len(x_qx)):
            if split_sections[i] == 0:
                # then just assert the same shape and dtype because the buffer won't be zero out
                assert_same_shape_and_dtype(x_amax_rowwise[i], x_amax_rowwise_ref[i])
                assert_same_shape_and_dtype(x_qx[i], x_qx_ref[i])
                assert_same_shape_and_dtype(x_sx[i], x_sx_ref[i])
            else:
                torch.testing.assert_close(
                    x_amax_rowwise[i], x_amax_rowwise_ref[i], atol=0.0, rtol=0.0
                )
                torch.testing.assert_close(x_qx[i], x_qx_ref[i], atol=0.0, rtol=0.0)
                valid_scale_shape = get_nvfp4_scale_shape_no_padding(x_splits[i].shape, False)
                assert (
                    valid_scale_shape == x_sx[i].shape
                ), "The scale shape is not correctly aligned"
                x_sx_i = x_sx[i].clone()
                x_sx_ref_i = x_sx_ref[i].clone()
                if optimize_for_gemm:
                    x_sx_ref_i = swizzle_nvfp4_scale(
                        split_sections[i], N, x_sx_ref_i, columnwise=False
                    )
                torch.testing.assert_close(x_sx_i, x_sx_ref_i, atol=0.0, rtol=0.0)

    if return_transpose:
        x_qx_t = [
            output._columnwise_data.view(dtype=torch.uint8) for output in split_quantize_outputs
        ]
        x_sx_t = [output._columnwise_scale_inv for output in split_quantize_outputs]
        x_amax_colwise = [output._amax_columnwise for output in split_quantize_outputs]
        # assert with zero tolerance
        for i in range(len(x_qx_t)):
            if split_sections[i] == 0:
                # then just assert the same shape and dtype because the buffer won't be zero out
                assert_same_shape_and_dtype(x_amax_colwise[i], x_amax_colwise_ref[i])
                assert_same_shape_and_dtype(x_qx_t[i], x_qx_t_ref[i])
                assert_same_shape_and_dtype(x_sx_t[i], x_sx_t_ref[i])
            else:
                torch.testing.assert_close(
                    x_amax_colwise[i], x_amax_colwise_ref[i], atol=0.0, rtol=0.0
                )
                torch.testing.assert_close(x_qx_t[i], x_qx_t_ref[i], atol=0.0, rtol=0.0)
                valid_scale_shape = get_nvfp4_scale_shape_no_padding(x_splits[i].shape, True)
                assert (
                    valid_scale_shape == x_sx_t[i].shape
                ), "The scale shape is not correctly aligned"
                x_sx_t_i = x_sx_t[i].clone()
                x_sx_t_ref_i = x_sx_t_ref[i].clone()
                if optimize_for_gemm:
                    x_sx_t_ref_i = swizzle_nvfp4_scale(
                        split_sections[i], N, x_sx_t_ref_i, columnwise=True
                    )
                torch.testing.assert_close(x_sx_t_i, x_sx_t_ref_i, atol=0.0, rtol=0.0)


def check_grouped_tensor_nvfp4_with_paged_stashing(
    x_dtype: torch.dtype,
    M: int,
    N: int,
    return_rowwise: bool,
    return_transpose: bool,
    split_sections: list[int],
    with_rht: bool = True,
    with_post_rht_amax: bool = True,
    with_random_sign_mask: bool = True,
    valid_M: int = None,
    optimize_for_gemm: bool = False,
) -> None:

    te_dtype = te.DType.kFloat4E2M1

    assert valid_M is not None, "valid_M must be provided when with_paged_stashing is True"
    assert valid_M < M, "valid_M must be less than M when with_paged_stashing is True"

    split_section_tensor = torch.tensor(split_sections, dtype=torch.int64, device="cuda")

    # Setup device and random seed
    device = "cuda"
    seed = 0
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)

    # Input (fill the entire tensor with garbage too)
    x = torch.randn((M, N), dtype=x_dtype, device=device)
    valid_x = x[:valid_M, :].clone()
    num_chunks = len(split_sections)

    x_splits = torch.split(valid_x, split_sections)

    # Quantize
    quantizers = [
        NVFP4Quantizer(
            fp4_dtype=te_dtype,
            rowwise=return_rowwise,
            columnwise=return_transpose,
            with_amax_reduction=False,
            amax_reduction_group=None,
            with_rht=with_rht,
            with_post_rht_amax=with_post_rht_amax,
            with_random_sign_mask=with_random_sign_mask,
        )
        for _ in range(len(split_sections))
    ]

    grouped_quantizer = quantizers[0].copy()
    # configure grouped quantizer with swizzle fusion
    # and compare with reference without swizzle fusion
    grouped_quantizer.optimize_for_gemm = optimize_for_gemm

    x_qx_ref, x_sx_ref, x_amax_rowwise_ref, x_qx_t_ref, x_sx_t_ref, x_amax_colwise_ref = (
        reference_group_quantize(
            valid_x, quantizers, split_sections, return_rowwise, return_transpose
        )
    )

    # Note: for grouped quantize with paged stashing
    # it's expected that we can just pass in the regular input x, not the valid_x
    # the kernel is expected to porcess it correctly by becoming no-op for cuda graph
    group_quantized_output = fused_grouped_quantize(x, split_section_tensor, grouped_quantizer)

    # get a list of nvfp4 quantized tensors for testing
    split_quantize_outputs = group_quantized_output.split_into_quantized_tensors()

    if return_rowwise:
        x_qx = [output._rowwise_data.view(dtype=torch.uint8) for output in split_quantize_outputs]
        x_sx = [output._rowwise_scale_inv for output in split_quantize_outputs]
        x_amax_rowwise = [output._amax_rowwise for output in split_quantize_outputs]

        for i in range(len(x_qx)):
            if split_sections[i] == 0:
                # then just assert the same shape and dtype because the buffer won't be zero out
                assert_same_shape_and_dtype(x_amax_rowwise[i], x_amax_rowwise_ref[i])
                assert_same_shape_and_dtype(x_qx[i], x_qx_ref[i])
                assert_same_shape_and_dtype(x_sx[i], x_sx_ref[i])
            else:
                torch.testing.assert_close(
                    x_amax_rowwise[i], x_amax_rowwise_ref[i], atol=0.0, rtol=0.0
                )
                torch.testing.assert_close(x_qx[i], x_qx_ref[i], atol=0.0, rtol=0.0)
                valid_scale_shape = get_nvfp4_scale_shape_no_padding(x_splits[i].shape, False)
                assert (
                    valid_scale_shape == x_sx[i].shape
                ), "The scale shape is not correctly aligned"
                x_sx_i = x_sx[i].clone()
                x_sx_ref_i = x_sx_ref[i].clone()
                if optimize_for_gemm:
                    x_sx_ref_i = swizzle_nvfp4_scale(
                        split_sections[i], N, x_sx_ref_i, columnwise=False
                    )
                torch.testing.assert_close(x_sx_i, x_sx_ref_i, atol=0.0, rtol=0.0)

    if return_transpose:
        x_qx_t = [
            output._columnwise_data.view(dtype=torch.uint8) for output in split_quantize_outputs
        ]
        x_sx_t = [output._columnwise_scale_inv for output in split_quantize_outputs]
        x_amax_colwise = [output._amax_columnwise for output in split_quantize_outputs]
        # assert with zero tolerance
        for i in range(len(x_qx_t)):
            if split_sections[i] == 0:
                # then just assert the same shape and dtype because the buffer won't be zero out
                assert_same_shape_and_dtype(x_amax_colwise[i], x_amax_colwise_ref[i])
                assert_same_shape_and_dtype(x_qx_t[i], x_qx_t_ref[i])
                assert_same_shape_and_dtype(x_sx_t[i], x_sx_t_ref[i])
            else:
                torch.testing.assert_close(
                    x_amax_colwise[i], x_amax_colwise_ref[i], atol=0.0, rtol=0.0
                )
                torch.testing.assert_close(x_qx_t[i], x_qx_t_ref[i], atol=0.0, rtol=0.0)
                valid_scale_shape = get_nvfp4_scale_shape_no_padding(x_splits[i].shape, True)
                x_sx_t_i = x_sx_t[i].clone()
                x_sx_t_ref_i = x_sx_t_ref[i].clone()
                if optimize_for_gemm:
                    x_sx_t_ref_i = swizzle_nvfp4_scale(
                        split_sections[i], N, x_sx_t_ref_i, columnwise=True
                    )
                torch.testing.assert_close(x_sx_t_i, x_sx_t_ref_i, atol=0.0, rtol=0.0)


@pytest.mark.skipif(not recipe_available, reason=reason_for_no_recipe)
@pytest.mark.parametrize(
    "M, N",
    [
        # edge case, zero tokens for all
        (0, 512),
        # full tile cases
        (1024, 256),
        # larger sizes
        (8192, 1024),
        (16384, 8192),
        (16384, 16384),
    ],
)
@pytest.mark.parametrize("x_dtype", [torch.bfloat16], ids=str)
@pytest.mark.parametrize(
    "edge_cases",
    [
        "regular",
        "zero_tokens_front",
        "zero_tokens_end",
        "zero_tokens_middle",
        "random_uneven_split",
    ],
)
@pytest.mark.parametrize("quantize_mode", ["rowwise_only", "both_directions", "columnwise_only"])
@pytest.mark.parametrize(
    "with_random_sign_mask", [True, False], ids=["with_random_sign_mask", "no_random_sign_mask"]
)
@pytest.mark.parametrize("with_rht", [True], ids=["with_rht"])
@pytest.mark.parametrize(
    "optimize_for_gemm", [True, False], ids=["optimize_for_gemm", "no_optimize_for_gemm"]
)
def test_grouped_tensor_nvfp4_versus_reference(
    x_dtype: torch.dtype,
    M: int,
    N: int,
    edge_cases: str,
    quantize_mode: str,
    with_random_sign_mask: bool,
    with_rht: bool,
    optimize_for_gemm: bool,
) -> None:

    split_sections = generate_split_sections(M, N, edge_cases, least_multiple=128)

    # currently disable pre-RHT amax
    with_post_rht_amax = with_rht

    if quantize_mode == "rowwise_only":
        return_rowwise = True
        return_transpose = False
    elif quantize_mode == "both_directions":
        return_rowwise = True
        return_transpose = True
    elif quantize_mode == "columnwise_only":
        return_rowwise = False
        return_transpose = True
    else:
        raise ValueError(f"Invalid quantize mode: {quantize_mode}")

    check_grouped_tensor_nvfp4_versus_reference(
        x_dtype=x_dtype,
        M=M,
        N=N,
        return_rowwise=return_rowwise,
        return_transpose=return_transpose,
        split_sections=split_sections,
        with_rht=with_rht,
        with_post_rht_amax=with_post_rht_amax,
        with_random_sign_mask=with_random_sign_mask,
        optimize_for_gemm=optimize_for_gemm,
    )


@pytest.mark.skipif(not recipe_available, reason=reason_for_no_recipe)
@pytest.mark.parametrize(
    "M, N",
    [
        # M won't be empty in paged stashing
        # full tile cases
        (1024, 256),
        # larger sizes
        (8192, 1024),
        (16384, 8192),
        (16384, 16384),
    ],
)
@pytest.mark.parametrize("x_dtype", [torch.bfloat16], ids=str)
@pytest.mark.parametrize(
    "edge_cases",
    [
        "regular",
        # even if buffer is not empty, but the token splits are all zero
        "zero_tokens_all",
        # partially zero tokens
        "zero_tokens_front",
        "zero_tokens_end",
        "zero_tokens_middle",
        "random_uneven_split",
    ],
)
@pytest.mark.parametrize("quantize_mode", ["rowwise_only", "both_directions", "columnwise_only"])
@pytest.mark.parametrize(
    "with_random_sign_mask", [True, False], ids=["with_random_sign_mask", "no_random_sign_mask"]
)
@pytest.mark.parametrize("with_rht", [True], ids=["with_rht"])
@pytest.mark.parametrize(
    "optimize_for_gemm", [True, False], ids=["optimize_for_gemm", "no_optimize_for_gemm"]
)
def test_grouped_tensor_nvfp4_with_paged_stashing(
    x_dtype: torch.dtype,
    M: int,
    N: int,
    edge_cases: str,
    quantize_mode: str,
    with_random_sign_mask: bool,
    with_rht: bool,
    optimize_for_gemm: bool,
) -> None:

    # paged stashing means that the sum of total tokens is less than
    # or equal to the buffer size, you can have buffer [2048, 1024]
    # and when you only receive 1024 tokens, the last half is garbage
    # so input has shape [2048, 1024]
    # split sections can be [256, 256, 256, 256], sums to 1024
    valid_M = 0 if edge_cases == "zero_tokens_all" else M // 2
    split_sections = generate_split_sections(valid_M, N, edge_cases, least_multiple=128)

    # sanity check
    if edge_cases == "zero_tokens_all":
        assert valid_M == 0, "valid_M must be 0 when edge_cases is zero_tokens_all"
    else:
        assert valid_M == M // 2, "valid_M must be M // 2 when edge_cases is not zero_tokens_all"

    # currently disable pre-RHT amax
    with_post_rht_amax = with_rht

    if quantize_mode == "rowwise_only":
        return_rowwise = True
        return_transpose = False
    elif quantize_mode == "both_directions":
        return_rowwise = True
        return_transpose = True
    elif quantize_mode == "columnwise_only":
        return_rowwise = False
        return_transpose = True
    else:
        raise ValueError(f"Invalid quantize mode: {quantize_mode}")

    check_grouped_tensor_nvfp4_with_paged_stashing(
        x_dtype=x_dtype,
        M=M,
        N=N,
        return_rowwise=return_rowwise,
        return_transpose=return_transpose,
        split_sections=split_sections,
        with_rht=with_rht,
        with_post_rht_amax=with_post_rht_amax,
        with_random_sign_mask=with_random_sign_mask,
        valid_M=valid_M,
        optimize_for_gemm=optimize_for_gemm,
    )


@pytest.mark.skipif(not recipe_available, reason=reason_for_no_recipe)
@pytest.mark.parametrize("N", [2560, 5120, 6144])
@pytest.mark.parametrize("optimize_for_gemm", [False, True], ids=["compact", "swizzled"])
def test_grouped_rht_adaptive_k_tile_and_amax_edges(N: int, optimize_for_gemm: bool) -> None:
    """Cover grouped RHT adaptive k_tile_size boundary (N<=5120 vs N>5120) and amax edge values."""
    split_sections = [256, 0, 512, 128]
    M = sum(split_sections)
    buf_M = M + 256  # paged stashing tail filled with large garbage
    torch.manual_seed(42)
    x = torch.randn((buf_M, N), dtype=torch.bfloat16, device="cuda")
    # Expert 0: all zeros; Expert 2: single tail outlier; Stashed tail: huge garbage.
    x[: split_sections[0]].zero_()
    e2_start = split_sections[0] + split_sections[1]
    e2_end = e2_start + split_sections[2]
    x[e2_start:e2_end].zero_()
    x[e2_end - 1, N - 1] = -87.5
    x[M:].fill_(1000.0)

    split_section_tensor = torch.tensor(split_sections, dtype=torch.int64, device="cuda")
    quantizers = [
        NVFP4Quantizer(
            fp4_dtype=te.DType.kFloat4E2M1,
            rowwise=True,
            columnwise=True,
            with_amax_reduction=False,
            with_rht=True,
            with_post_rht_amax=True,
            with_random_sign_mask=True,
        )
        for _ in split_sections
    ]
    grouped_quantizer = quantizers[0].copy()
    grouped_quantizer.optimize_for_gemm = optimize_for_gemm

    x_qx_ref, x_sx_ref, x_amax_row_ref, x_qx_t_ref, x_sx_t_ref, x_amax_col_ref = (
        reference_group_quantize(x[:M], quantizers, split_sections, True, True)
    )
    outputs = fused_grouped_quantize(
        x, split_section_tensor, grouped_quantizer
    ).split_into_quantized_tensors()

    for i, m_i in enumerate(split_sections):
        if m_i == 0:
            continue
        torch.testing.assert_close(outputs[i]._amax_rowwise, x_amax_row_ref[i], atol=0.0, rtol=0.0)
        torch.testing.assert_close(
            outputs[i]._amax_columnwise, x_amax_col_ref[i], atol=0.0, rtol=0.0
        )
        torch.testing.assert_close(
            outputs[i]._rowwise_data.view(torch.uint8), x_qx_ref[i], atol=0.0, rtol=0.0
        )
        torch.testing.assert_close(
            outputs[i]._columnwise_data.view(torch.uint8), x_qx_t_ref[i], atol=0.0, rtol=0.0
        )
        sx_ref = x_sx_ref[i].clone()
        sx_t_ref = x_sx_t_ref[i].clone()
        if optimize_for_gemm:
            sx_ref = swizzle_nvfp4_scale(m_i, N, sx_ref, columnwise=False)
            sx_t_ref = swizzle_nvfp4_scale(m_i, N, sx_t_ref, columnwise=True)
        torch.testing.assert_close(outputs[i]._rowwise_scale_inv, sx_ref, atol=0.0, rtol=0.0)
        torch.testing.assert_close(outputs[i]._columnwise_scale_inv, sx_t_ref, atol=0.0, rtol=0.0)
