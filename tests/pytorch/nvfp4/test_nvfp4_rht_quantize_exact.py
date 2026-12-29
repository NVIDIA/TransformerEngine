# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

# NOTE: This file is dependent on the success of test_nvfp4_quantize_exact.py.
# Separate to make sure all the functionalities are working as expected.
# Otherwise reference implementation will get messy.

# Due to the structure of NVFP4Quantizer, we need to test the RHT functionality
# together with the quantization functionality.

import os

import transformer_engine.pytorch as te
import transformer_engine_torch as tex
from transformer_engine.pytorch import NVFP4Quantizer
from transformer_engine.pytorch.custom_recipes.reference_nvfp4 import NVFP4QuantizerRef
from transformer_engine.pytorch.custom_recipes import reference_utils
from transformer_engine.common.recipe import NVFP4BlockScaling

import pytest
import torch

recipe_available, reason_for_no_recipe = te.is_nvfp4_available(return_reason=True)


def unpack_fp4(x: torch.Tensor) -> torch.Tensor:
    repeated = x.repeat_interleave(2, dim=1)
    repeated[:, 0::2] &= 0x0F
    repeated[:, 1::2] >>= 4
    return repeated


def check_quantization_nvfp4_versus_reference(
    x_dtype: torch.dtype,
    M: int,
    N: int,
    contiguous: bool,
    return_rowwise: bool,
    return_transpose: bool,
    use_cpp_allocator: bool,
    swizzled_scale: bool = False,
    hadamard_dimension: int = 16,
    with_rht: bool = True,
    with_post_rht_amax: bool = True,
    with_random_sign_mask: bool = True,
    row_scaled: bool = False,
) -> None:
    assert with_rht and with_post_rht_amax, "RHT and post-RHT amax reduction must be enabled."

    te_dtype = te.DType.kFloat4E2M1

    # Setup device and random seed
    device = "cuda"
    seed = 0
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)

    # Input
    x = torch.randn((M, N), dtype=x_dtype, device=device)

    x = x.transpose(0, 1) if not contiguous else x

    # Quantize
    nvfp4_quantizer = NVFP4Quantizer(
        fp4_dtype=te_dtype,
        rowwise=return_rowwise,
        columnwise=return_transpose,
        with_amax_reduction=False,
        amax_reduction_group=None,
        with_rht=with_rht,
        with_post_rht_amax=with_post_rht_amax,
        with_random_sign_mask=with_random_sign_mask,
        row_scaled_nvfp4=row_scaled,
    )
    if use_cpp_allocator:
        x_nvfp4_sut = nvfp4_quantizer(x)
    else:
        x_nvfp4_sut = nvfp4_quantizer.make_empty(
            x.shape, dtype=x_dtype, device=device, requires_grad=False
        )
        x_nvfp4_sut = nvfp4_quantizer.update_quantized(x, x_nvfp4_sut)

    # Extract data from NVFP4Tensor
    qx: torch.Tensor = (
        x_nvfp4_sut._rowwise_data.view(dtype=torch.uint8)
        if x_nvfp4_sut._rowwise_data is not None
        else None
    )
    sx: torch.Tensor = x_nvfp4_sut._rowwise_scale_inv
    qx_t = (
        x_nvfp4_sut._columnwise_data.view(dtype=torch.uint8)
        if x_nvfp4_sut._columnwise_data is not None
        else None
    )
    sx_t = x_nvfp4_sut._columnwise_scale_inv
    amax_rowwise = x_nvfp4_sut._amax_rowwise
    amax_colwise = x_nvfp4_sut._amax_columnwise

    qx = unpack_fp4(qx) if qx is not None else None
    qx_t = unpack_fp4(qx_t) if qx_t is not None else None

    # Reference quantization using NVFP4QuantizerRef with built-in RHT
    ref_quantizer = NVFP4QuantizerRef(
        dtype=reference_utils.Fp4Formats.E2M1,
        rowwise=return_rowwise,
        columnwise=return_transpose,
        pow_2_scales=False,
        eps=0.0,
        quant_tile_shape=(1, 16),
        with_rht=with_rht,
        with_random_sign_mask=with_random_sign_mask,
        row_scaled_nvfp4=row_scaled,
    )
    x_nvfp4_ref = ref_quantizer.quantize(x)
    # Extract data from RefNVFP4Tensor
    qx_ref = (
        unpack_fp4(x_nvfp4_ref.data.view(dtype=torch.uint8))
        if x_nvfp4_ref.data is not None
        else None
    )
    sx_ref = x_nvfp4_ref.scale.view(dtype=torch.uint8) if x_nvfp4_ref.scale is not None else None
    ref_amax_rowwise = x_nvfp4_ref.global_amax_row

    if return_transpose:
        assert x_nvfp4_ref.data_t is not None
        assert x_nvfp4_ref.scale_t is not None
        qx_t_ref = unpack_fp4(x_nvfp4_ref.data_t.view(dtype=torch.uint8))
        sx_t_ref = x_nvfp4_ref.scale_t.view(dtype=torch.uint8)
        # Compute transpose amax using the same reference quantizer
        x_t_for_amax = (
            ref_quantizer._apply_rht(x.t().contiguous()) if with_rht else x.t().contiguous()
        )
        ref_amax_colwise_t = torch.max(torch.abs(x_t_for_amax)).to(torch.float32).view(1)
        if row_scaled:
            ref_amax_colwise_t = x_nvfp4_ref.global_amax_col

        # SM120/121 uses TE's native single-K=16 MMA Hadamard arithmetic. cuBLAS may
        # choose a different reduction order (and applies the random-sign matrix in
        # the ATen reference orientation), so use the unfused TE kernel as the exact
        # reference for the fused TE kernel on these architectures.
        if not row_scaled and torch.cuda.get_device_capability() in ((12, 0), (12, 1)):
            env_name = "NVTE_NVFP4_DISABLE_RHT_CAST_FUSION"
            old_value = os.environ.get(env_name)
            os.environ[env_name] = "1"
            try:
                native_quantizer = NVFP4Quantizer(
                    fp4_dtype=te_dtype,
                    rowwise=False,
                    columnwise=True,
                    with_amax_reduction=False,
                    with_rht=True,
                    with_post_rht_amax=True,
                    with_random_sign_mask=with_random_sign_mask,
                )
                native = native_quantizer(x)
            finally:
                if old_value is None:
                    os.environ.pop(env_name)
                else:
                    os.environ[env_name] = old_value
            qx_t_ref = unpack_fp4(native._columnwise_data.view(dtype=torch.uint8))
            sx_t_ref = native._columnwise_scale_inv.view(dtype=torch.uint8)[
                : sx_t_ref.shape[0], : sx_t_ref.shape[1]
            ]
            ref_amax_colwise_t = native._amax_columnwise
    else:
        qx_t_ref = None
        sx_t_ref = None
        ref_amax_colwise_t = None

    if return_rowwise:
        torch.testing.assert_close(
            amax_rowwise.reshape(-1), ref_amax_rowwise.reshape(-1), atol=0.0, rtol=0.0
        )

        torch.testing.assert_close(qx, qx_ref, atol=0.0, rtol=0.0)
        # Compare only the valid portion of scale tensors (reference may not have padding)
        ref_sx_shape = sx_ref.shape
        sx_valid = sx[: ref_sx_shape[0], : ref_sx_shape[1]]
        torch.testing.assert_close(sx_valid, sx_ref, atol=0.0, rtol=0.0)

    if return_transpose:
        torch.testing.assert_close(
            amax_colwise.reshape(-1), ref_amax_colwise_t.reshape(-1), atol=0.0, rtol=0.0
        )

        torch.testing.assert_close(qx_t, qx_t_ref, atol=0.0, rtol=0.0)

        # Compare only the valid portion of transpose scale tensors
        ref_sx_t_shape = sx_t_ref.shape
        sx_t_valid = sx_t[: ref_sx_t_shape[0], : ref_sx_t_shape[1]]
        torch.testing.assert_close(sx_t_valid, sx_t_ref, atol=0.0, rtol=0.0)


@pytest.mark.skipif(not recipe_available, reason=reason_for_no_recipe)
@pytest.mark.parametrize(
    "M, N",
    [
        # full tile cases
        (128, 128),
        (256, 256),
        (256, 1024),
        (1024, 256),
        # Padding required cases
        (256, 272),
        (304, 304),
        (320, 256),
        # Some larger tiles
        (2048, 2048),
        (1024, 2048),
        (2048, 1024),
        # Real shapes,
        (8192, 5120),
        (8192, 10240),
        (8192, 2560),
        (8192, 11328),
        (8192, 512),
        (8192, 3584),
        (5120, 8192),
        (10240, 8192),
        (2560, 8192),
        (11328, 8192),
        (512, 8192),
        (3584, 8192),
        (4096, 16384),
        (14336, 16384),
    ],
)
@pytest.mark.parametrize("x_dtype", [torch.bfloat16], ids=str)
@pytest.mark.parametrize("quantize_mode", ["rowwise_only", "both_directions", "columnwise_only"])
@pytest.mark.parametrize(
    "use_cpp_allocator", [True, False], ids=["cpp_allocator", "python_allocator"]
)
@pytest.mark.parametrize(
    "with_random_sign_mask", [True, False], ids=["with_random_sign_mask", "no_random_sign_mask"]
)
@pytest.mark.parametrize("row_scaled", [False, True], ids=["tensor_scaled", "row_scaled"])
def test_rht_with_quantization_block_tiling_versus_reference(
    x_dtype: torch.dtype,
    M: int,
    N: int,
    quantize_mode: str,
    use_cpp_allocator: bool,
    with_random_sign_mask: bool,
    row_scaled: bool,
) -> None:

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

    check_quantization_nvfp4_versus_reference(
        x_dtype=x_dtype,
        M=M,
        N=N,
        contiguous=True,
        return_rowwise=return_rowwise,
        return_transpose=return_transpose,
        use_cpp_allocator=use_cpp_allocator,
        with_random_sign_mask=with_random_sign_mask,
        row_scaled=row_scaled,
    )


@pytest.mark.skipif(not recipe_available, reason=reason_for_no_recipe)
@pytest.mark.parametrize(
    "M, N",
    [
        (32, 128),
    ],
)
@pytest.mark.parametrize("x_dtype", [torch.bfloat16], ids=str)
@pytest.mark.parametrize("quantize_mode", ["rowwise_only", "both_directions", "columnwise_only"])
@pytest.mark.parametrize(
    "use_cpp_allocator", [True, False], ids=["cpp_allocator", "python_allocator"]
)
@pytest.mark.parametrize(
    "with_random_sign_mask", [True, False], ids=["with_random_sign_mask", "no_random_sign_mask"]
)
def test_nvfp4_quantization_noncontiguous_inputs(
    x_dtype: torch.dtype,
    M: int,
    N: int,
    quantize_mode: str,
    use_cpp_allocator: bool,
    with_random_sign_mask: bool,
):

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

    check_quantization_nvfp4_versus_reference(
        x_dtype=x_dtype,
        M=M,
        N=N,
        contiguous=False,
        return_rowwise=return_rowwise,
        return_transpose=return_transpose,
        use_cpp_allocator=use_cpp_allocator,
        with_random_sign_mask=with_random_sign_mask,
    )


@pytest.mark.skipif(not recipe_available, reason=reason_for_no_recipe)
@pytest.mark.parametrize(
    "M, N",
    [
        (64, 64),
        (64, 192),
        (128, 192),
        (256, 320),
        (256, 61760),
    ],
)
@pytest.mark.parametrize("quantize_mode", ["rowwise_only", "both_directions", "columnwise_only"])
@pytest.mark.parametrize(
    "with_random_sign_mask", [True, False], ids=["with_random_sign_mask", "no_random_sign_mask"]
)
def test_rht_cast_fusion_64_aligned_columns(
    M: int,
    N: int,
    quantize_mode: str,
    with_random_sign_mask: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Single-tensor RHT cast-fusion supports 64-aligned columns (cols % 128 != 0) on SM100-110."""
    return_rowwise = quantize_mode in ("rowwise_only", "both_directions")
    return_transpose = quantize_mode in ("columnwise_only", "both_directions")

    check_quantization_nvfp4_versus_reference(
        x_dtype=torch.bfloat16,
        M=M,
        N=N,
        contiguous=True,
        return_rowwise=return_rowwise,
        return_transpose=return_transpose,
        use_cpp_allocator=True,
        with_random_sign_mask=with_random_sign_mask,
    )

    torch.manual_seed(0)
    x = torch.randn((M, N), dtype=torch.bfloat16, device="cuda")

    def make_quantizer() -> NVFP4Quantizer:
        return NVFP4Quantizer(
            fp4_dtype=te.DType.kFloat4E2M1,
            rowwise=return_rowwise,
            columnwise=return_transpose,
            with_amax_reduction=False,
            with_rht=True,
            with_post_rht_amax=True,
            with_random_sign_mask=with_random_sign_mask,
        )

    monkeypatch.delenv("NVTE_NVFP4_DISABLE_RHT_CAST_FUSION", raising=False)
    fused = make_quantizer()(x)

    if (10, 0) <= torch.cuda.get_device_capability() <= (11, 0) and (M, N) == (128, 192):
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
            make_quantizer()(x)
        names = [event.name for event in prof.events()]
        assert any("row_col_rht_gemm_device" in name for name in names), (
            "Expected fused row_col_rht_gemm_device for 64-aligned columns on SM100-110, "
            f"got kernels: {names}"
        )

    monkeypatch.setenv("NVTE_NVFP4_DISABLE_RHT_CAST_FUSION", "1")
    unfused = make_quantizer()(x)

    if return_rowwise:
        torch.testing.assert_close(fused._amax_rowwise, unfused._amax_rowwise, atol=0.0, rtol=0.0)
        torch.testing.assert_close(
            fused._rowwise_data.view(torch.uint8),
            unfused._rowwise_data.view(torch.uint8),
            atol=0.0,
            rtol=0.0,
        )
        torch.testing.assert_close(
            fused._rowwise_scale_inv[:M, : N // 16],
            unfused._rowwise_scale_inv[:M, : N // 16],
            atol=0.0,
            rtol=0.0,
        )
    if return_transpose:
        torch.testing.assert_close(
            fused._amax_columnwise, unfused._amax_columnwise, atol=0.0, rtol=0.0
        )
        torch.testing.assert_close(
            fused._columnwise_data.view(torch.uint8),
            unfused._columnwise_data.view(torch.uint8),
            atol=0.0,
            rtol=0.0,
        )
        torch.testing.assert_close(
            fused._columnwise_scale_inv[:N, : M // 16],
            unfused._columnwise_scale_inv[:N, : M // 16],
            atol=0.0,
            rtol=0.0,
        )


@pytest.mark.skipif(not recipe_available, reason=reason_for_no_recipe)
@pytest.mark.parametrize("pattern", ["zeros", "negative", "corner_outlier", "tail_outlier"])
@pytest.mark.parametrize("M, N", [(192, 192), (256, 5120), (256, 61760)])
def test_rht_amax_edge_cases(pattern: str, M: int, N: int) -> None:
    """Verify native-MMA HadamardAmaxTmaKernel with guarded atomics on edge-case distributions."""
    device = "cuda"
    if pattern == "zeros":
        x = torch.zeros((M, N), dtype=torch.bfloat16, device=device)
    elif pattern == "negative":
        torch.manual_seed(7)
        x = -torch.rand((M, N), dtype=torch.bfloat16, device=device) - 0.125
    elif pattern == "corner_outlier":
        x = torch.zeros((M, N), dtype=torch.bfloat16, device=device)
        x[0, 0] = 123.5
    else:
        x = torch.zeros((M, N), dtype=torch.bfloat16, device=device)
        x[M - 1, N - 1] = -97.25

    quantizer = NVFP4Quantizer(
        fp4_dtype=te.DType.kFloat4E2M1,
        rowwise=True,
        columnwise=True,
        with_amax_reduction=False,
        with_rht=True,
        with_post_rht_amax=True,
        with_random_sign_mask=True,
    )
    out = quantizer(x)

    ref_quantizer = NVFP4QuantizerRef(
        dtype=reference_utils.Fp4Formats.E2M1,
        rowwise=True,
        columnwise=True,
        pow_2_scales=False,
        eps=0.0,
        quant_tile_shape=(1, 16),
        with_rht=True,
        with_random_sign_mask=True,
    )
    ref_out = ref_quantizer.quantize(x)
    ref_col_amax = (
        torch.max(torch.abs(ref_quantizer._apply_rht(x.t().contiguous()))).to(torch.float32).view(1)
    )

    torch.testing.assert_close(
        out._amax_rowwise.reshape(-1), ref_out.global_amax_row.reshape(-1), atol=0.0, rtol=0.0
    )
    torch.testing.assert_close(
        out._amax_columnwise.reshape(-1), ref_col_amax.reshape(-1), atol=0.0, rtol=0.0
    )
