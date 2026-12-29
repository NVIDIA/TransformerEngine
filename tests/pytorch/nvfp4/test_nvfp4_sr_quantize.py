# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

from typing import List, Tuple

import pytest
import torch
import transformer_engine.pytorch as te

import transformer_engine_torch as tex

from transformer_engine.pytorch import NVFP4Quantizer

recipe_available, reason_for_no_recipe = te.is_nvfp4_available(return_reason=True)

seed = 12345
torch.manual_seed(seed)
torch.cuda.manual_seed(seed)


def unpack_fp4(x: torch.Tensor) -> torch.Tensor:
    repeated = x.repeat_interleave(2, dim=1)
    repeated[:, 0::2] &= 0x0F
    repeated[:, 1::2] >>= 4
    return repeated


_FP4_LUT = torch.tensor(
    [
        0.0,  # 0: 0000 - zero
        0.5,  # 1: 0001 - smallest positive normal
        1.0,  # 2: 0010
        1.5,  # 3: 0011
        2.0,  # 4: 0100
        3.0,  # 5: 0101
        4.0,  # 6: 0110
        6.0,  # 7: 0111 - largest positive normal
        -0.0,  # 8: 1000 - negative zero
        -0.5,  # 9: 1001 - smallest negative normal
        -1.0,  # 10: 1010
        -1.5,  # 11: 1011
        -2.0,  # 12: 1100
        -3.0,  # 13: 1101
        -4.0,  # 14: 1110
        -6.0,  # 15: 1111 - largest negative normal
    ],
    dtype=torch.float32,
)


def fp4_to_fp32(fp4: torch.Tensor) -> torch.Tensor:
    # Convert FP4 indices to their corresponding floating point values
    # Each index (0-15) represents a 4-bit FP4 value in E2M1 format
    # Values based on the FP4 E2M1 specification
    fp4_lut = _FP4_LUT.to(fp4.device)
    return fp4_lut[fp4.to(torch.long)]


def dequantize_fp4(qx: torch.Tensor, sx: torch.Tensor, amax: torch.Tensor) -> torch.Tensor:
    sf = sx.repeat_interleave(16, dim=1).view(torch.float8_e4m3fn).to(torch.float32)
    dqx = fp4_to_fp32(unpack_fp4(qx))
    sf = sf[: dqx.shape[0], : dqx.shape[1]]
    dequant = dqx * sf * (amax / (6.0 * 448))
    return dequant


def RHT(x: torch.Tensor) -> torch.Tensor:
    def get_wgrad_sign_vector() -> torch.Tensor:
        """Hard-coded signs for Hadamard transform"""
        return torch.tensor(
            [
                1.0,
                1.0,
                1.0,
                -1.0,
                1.0,
                -1.0,
                -1.0,
                -1.0,
                -1.0,
                -1.0,
                -1.0,
                1.0,
                -1.0,
                1.0,
                -1.0,
                -1.0,
            ],
            dtype=torch.float32,
        )

    def _build_hadamard_matrix(
        size: int, device: torch.device, dtype: torch.dtype, with_random_sign_mask: bool = True
    ) -> torch.Tensor:
        """Construct a Hadamard matrix of given power-of-two size with entries +-1.

        Uses Sylvester construction to avoid SciPy dependency.
        """
        assert (size & (size - 1)) == 0, "Hadamard size must be a power of two"
        h = torch.ones((1, 1), device=device, dtype=torch.float32)
        while h.shape[0] < size:
            h = torch.cat(
                [
                    torch.cat([h, h], dim=1),
                    torch.cat([h, -h], dim=1),
                ],
                dim=0,
            )
        if with_random_sign_mask:
            sign_mat = get_wgrad_sign_vector().to(device) * torch.eye(
                size, device=device, dtype=torch.float32
            )
            h = sign_mat @ h
        return h.to(dtype)

    rht_dim = 16
    # Build H and scale
    H = _build_hadamard_matrix(rht_dim, x.device, x.dtype)
    scale = 1.0 / float(rht_dim) ** 0.5

    # Perform blockwise transform along the last dimension
    original_shape = x.shape
    x_mat = x.contiguous().view(-1, rht_dim)
    # Random sign matrix is identity in this reference (no sign flipping)
    transform = H * scale
    out = x_mat @ transform
    return out.view(original_shape)


def amaxes(x_nvfp4) -> Tuple[torch.Tensor, torch.Tensor]:
    """Rowwise and columnwise amaxes: per-tensor, or per-row/column if row-scaled."""
    return x_nvfp4._amax_rowwise.reshape(-1, 1), x_nvfp4._amax_columnwise.reshape(-1, 1)


def quantize_fp4(
    x: torch.Tensor,
    use_stochastic_rounding: bool,
    use_2D: bool,
    use_RHT: bool,
    row_scaled: bool = False,
) -> Tuple[torch.Tensor, ...]:
    nvfp4_quantizer = NVFP4Quantizer(
        rowwise=True,
        columnwise=True,
        with_amax_reduction=False,
        amax_reduction_group=None,
        with_rht=use_RHT,
        with_post_rht_amax=True,
        stochastic_rounding=use_stochastic_rounding,
        with_2d_quantization=use_2D,
        row_scaled_nvfp4=row_scaled,
    )

    x_nvfp4_sut = nvfp4_quantizer(x)
    # Extract data from NVFP4Tensor
    assert x_nvfp4_sut._rowwise_data is not None
    qx: torch.Tensor = x_nvfp4_sut._rowwise_data.view(dtype=torch.uint8)
    assert x_nvfp4_sut._rowwise_scale_inv is not None
    sx: torch.Tensor = x_nvfp4_sut._rowwise_scale_inv
    assert x_nvfp4_sut._columnwise_data is not None
    qx_t: torch.Tensor = x_nvfp4_sut._columnwise_data.view(dtype=torch.uint8)
    assert x_nvfp4_sut._columnwise_scale_inv is not None
    sx_t: torch.Tensor = x_nvfp4_sut._columnwise_scale_inv

    return qx, sx, qx_t, sx_t, *amaxes(x_nvfp4_sut)


def group_quantize_fp4(
    x: torch.Tensor,
    use_stochastic_rounding: bool,
    use_2D: bool,
    use_RHT: bool,
    split_sections: list[int],
    use_tex_split_quantize: bool = True,
    row_scaled: bool = False,
) -> Tuple[List, ...]:
    """
    Group quantize function with toggle between tex.split_quantize and manual split/call methods.

    Args:
        x (torch.Tensor): Input tensor.
        use_stochastic_rounding (bool): Use stochastic rounding.
        use_2D (bool): Use 2D quantization.
        use_RHT (bool): Use RHT.
        split_sections (list[int]): Split sizes for inputs.
        use_tex_split_quantize (bool): Toggle method. If True, use tex.split_quantize, else use manual split and per-quantizer invocation.
        row_scaled (bool): Use row-scaled NVFP4.

    Returns:
        tuple: Lists of quantized tensors and scale tensors for all sections.
    """
    if use_tex_split_quantize and row_scaled:
        raise ValueError("tex.split_quantize does not support row-scaled NVFP4")
    num_tensors = len(split_sections)
    nvfp4_quantizers = [
        NVFP4Quantizer(
            rowwise=True,
            columnwise=True,
            with_amax_reduction=False,
            amax_reduction_group=None,
            with_rht=use_RHT,
            with_post_rht_amax=True,
            stochastic_rounding=use_stochastic_rounding,
            with_2d_quantization=use_2D,
            row_scaled_nvfp4=row_scaled,
        )
        for _ in range(num_tensors)
    ]

    if use_tex_split_quantize:
        outputs = tex.split_quantize(x, split_sections, nvfp4_quantizers)
        amax_list = [amaxes(output) for output in outputs]
        qx_list = [output._rowwise_data.view(dtype=torch.uint8) for output in outputs]
        sx_list = [output._rowwise_scale_inv for output in outputs]
        qx_t_list = [output._columnwise_data.view(dtype=torch.uint8) for output in outputs]
        sx_t_list = [output._columnwise_scale_inv for output in outputs]
    else:
        x_chunks = torch.split(x, split_sections)
        qx_list = []
        sx_list = []
        qx_t_list = []
        sx_t_list = []
        amax_list = []
        for i in range(num_tensors):
            x_chunk = x_chunks[i]
            x_nvfp4_sut = nvfp4_quantizers[i](x_chunk)
            assert x_nvfp4_sut._rowwise_data is not None
            qx = x_nvfp4_sut._rowwise_data.view(dtype=torch.uint8)
            assert x_nvfp4_sut._rowwise_scale_inv is not None
            sx = x_nvfp4_sut._rowwise_scale_inv
            assert x_nvfp4_sut._columnwise_data is not None
            qx_t = x_nvfp4_sut._columnwise_data.view(dtype=torch.uint8)
            assert x_nvfp4_sut._columnwise_scale_inv is not None
            sx_t = x_nvfp4_sut._columnwise_scale_inv
            qx_list.append(qx)
            sx_list.append(sx)
            qx_t_list.append(qx_t)
            sx_t_list.append(sx_t)
            amax_list.append(amaxes(x_nvfp4_sut))

    return qx_list, sx_list, qx_t_list, sx_t_list, amax_list


def check_quantization_nvfp4_versus_reference(
    x_dtype: torch.dtype, M: int, N: int, use_2D: bool, use_RHT: bool, row_scaled: bool = False
) -> None:
    device = "cuda"
    torch.manual_seed(seed)
    n_iters = 50

    x = torch.randn((M, N), dtype=x_dtype, device=device) * 2 - 1
    y = x.t().contiguous()
    if use_RHT:
        y = RHT(y)
    q_rn, s_rn, q_t_rn, s_t_rn, amax, amax_t = quantize_fp4(
        x, use_stochastic_rounding=False, use_2D=use_2D, use_RHT=use_RHT, row_scaled=row_scaled
    )
    dq_rn = dequantize_fp4(q_rn, s_rn, amax)
    dq_t_rn = dequantize_fp4(q_t_rn, s_t_rn, amax_t)
    error_rn = (dq_rn - x).float()
    me_rn = torch.sqrt((error_rn * error_rn).mean())
    error_t_rn = (dq_t_rn - y).float()
    me_t_rn = torch.sqrt((error_t_rn * error_t_rn).mean())
    sr_result = torch.zeros_like(x).float()
    sr_t_result = torch.zeros_like(x).float().t().contiguous()
    for i in range(n_iters):
        q_sr, s_sr, q_t_sr, s_t_sr, _, _ = quantize_fp4(
            x, use_stochastic_rounding=True, use_2D=use_2D, use_RHT=use_RHT, row_scaled=row_scaled
        )

        dq_sr = dequantize_fp4(q_sr, s_sr, amax)
        dq_t_sr = dequantize_fp4(q_t_sr, s_t_sr, amax_t)

        sr_result += dq_sr.float()
        sr_t_result += dq_t_sr.float()

        # sr_result_tmp = sr_result / (i + 1)
        # error_sr = (sr_result_tmp - x).float()
        # me_sr = torch.sqrt((error_sr * error_sr).mean())
        # sr_t_result_tmp = sr_t_result / (i + 1)
        # error_t_sr = (sr_t_result_tmp - y).float()
        # me_t_sr = torch.sqrt((error_t_sr * error_t_sr).mean())
        # print(f"Iteration {i}: RMSE SR: {me_sr:.3e} | RMSE RN: {me_rn:.3e}")
        # print(f"Iteration {i}: RMSE SR_t: {me_t_sr:.3e} | RMSE RN_t: {me_t_rn:.3e}")

    # Get the mean result of the stochastic rounding
    # It should be more accurate than the RN result
    sr_result /= n_iters
    error_sr = (sr_result - x).float()
    me_sr = torch.sqrt((error_sr * error_sr).mean())
    sr_t_result /= n_iters
    error_t_sr = (sr_t_result - y).float()
    me_t_sr = torch.sqrt((error_t_sr * error_t_sr).mean())

    print(f"RMSE SR: {me_sr:.3e} | RMSE RN: {me_rn:.3e}")
    print(f"RMSE SR_t: {me_t_sr:.3e} | RMSE RN_t: {me_t_rn:.3e}")
    assert me_sr < me_rn, "Stochastic rounding failed - error larger than the round to nearest."
    assert me_t_sr < me_t_rn, "Stochastic rounding failed - error larger than the round to nearest."


def check_group_quantization_nvfp4_versus_reference(
    x_dtype: torch.dtype,
    M: int,
    N: int,
    use_2D: bool,
    use_RHT: bool,
    num_splits: int,
    use_tex_split_quantize: bool = True,
    row_scaled: bool = False,
) -> None:
    device = "cuda"
    torch.manual_seed(seed)
    n_iters = 50

    split_sections = [M // num_splits] * num_splits
    x_total = torch.randn((M, N), dtype=x_dtype, device=device) * 2 - 1
    x_splits = torch.split(x_total, split_sections)

    q_rn_list, s_rn_list, q_t_rn_list, s_t_rn_list, amax_rn_list = group_quantize_fp4(
        x_total,
        use_stochastic_rounding=False,
        use_2D=use_2D,
        use_RHT=use_RHT,
        split_sections=split_sections,
        use_tex_split_quantize=use_tex_split_quantize,
        row_scaled=row_scaled,
    )
    sr_n_iter_results = []
    for i in range(n_iters):
        q_sr_list, s_sr_list, q_t_sr_list, s_t_sr_list, _ = group_quantize_fp4(
            x_total,
            use_stochastic_rounding=True,
            use_2D=use_2D,
            use_RHT=use_RHT,
            split_sections=split_sections,
            use_tex_split_quantize=use_tex_split_quantize,
            row_scaled=row_scaled,
        )
        sr_n_iter_results.append((q_sr_list, s_sr_list, q_t_sr_list, s_t_sr_list))

    for i, x in enumerate(x_splits):
        y = x.t().contiguous()
        if use_RHT:
            y = RHT(y)
        amax, amax_t = amax_rn_list[i]

        # fetch q_rn, s_rn, q_t_rn, s_t_rn
        q_rn = q_rn_list[i]
        s_rn = s_rn_list[i]
        q_t_rn = q_t_rn_list[i]
        s_t_rn = s_t_rn_list[i]

        dq_rn = dequantize_fp4(q_rn, s_rn, amax)
        dq_t_rn = dequantize_fp4(q_t_rn, s_t_rn, amax_t)
        error_rn = (dq_rn - x).float()
        me_rn = torch.sqrt((error_rn * error_rn).mean())
        error_t_rn = (dq_t_rn - y).float()
        me_t_rn = torch.sqrt((error_t_rn * error_t_rn).mean())
        sr_result = torch.zeros_like(x).float()
        sr_t_result = torch.zeros_like(x).float().t().contiguous()
        for iter_idx in range(n_iters):
            result_sr = sr_n_iter_results[iter_idx]
            q_sr = result_sr[0][i]
            s_sr = result_sr[1][i]
            q_t_sr = result_sr[2][i]
            s_t_sr = result_sr[3][i]

            dq_sr = dequantize_fp4(q_sr, s_sr, amax)
            dq_t_sr = dequantize_fp4(q_t_sr, s_t_sr, amax_t)
            sr_result += dq_sr.float()
            sr_t_result += dq_t_sr.float()

        # Get the mean result of the stochastic rounding
        # It should be more accurate than the RN result
        sr_result /= n_iters
        error_sr = (sr_result - x).float()
        me_sr = torch.sqrt((error_sr * error_sr).mean())
        sr_t_result /= n_iters
        error_t_sr = (sr_t_result - y).float()
        me_t_sr = torch.sqrt((error_t_sr * error_t_sr).mean())

        print(f"RMSE SR: {me_sr:.3e} | RMSE RN: {me_rn:.3e}")
        print(f"RMSE SR_t: {me_t_sr:.3e} | RMSE RN_t: {me_t_rn:.3e}")
        assert me_sr < me_rn, "Stochastic rounding failed - error larger than the round to nearest."
        assert (
            me_t_sr < me_t_rn
        ), "Stochastic rounding failed - error larger than the round to nearest."


@pytest.mark.skipif(not recipe_available, reason=reason_for_no_recipe)
@pytest.mark.parametrize(
    "M, N",
    [
        (8192, 8192),
        (8192, 8256),  # 64-aligned (fused on SM100-110, nonfused elsewhere)
        (8192, 8224),  # 32-aligned non-64-aligned (tests the nonfused RHT path)
    ],
)
@pytest.mark.parametrize("x_dtype", [torch.float32, torch.bfloat16], ids=str)
@pytest.mark.parametrize("use_2D", [False, True], ids=str)
@pytest.mark.parametrize("use_RHT", [False, True], ids=str)
@pytest.mark.parametrize("row_scaled", [False, True], ids=["tensor_scaled", "row_scaled"])
def test_quantization_block_tiling_versus_reference(
    x_dtype: torch.dtype,
    use_2D: bool,
    use_RHT: bool,
    row_scaled: bool,
    M: int,
    N: int,
) -> None:
    if x_dtype == torch.float32 and use_RHT:
        pytest.skip("RHT is only supported with bfloat16")
    if row_scaled and (use_2D or x_dtype != torch.bfloat16):
        pytest.skip("Row-scaled NVFP4 requires 1D quantization and bfloat16 input")
    check_quantization_nvfp4_versus_reference(
        x_dtype=x_dtype,
        use_2D=use_2D,
        use_RHT=use_RHT,
        row_scaled=row_scaled,
        M=M,
        N=N,
    )


@pytest.mark.skipif(not recipe_available, reason=reason_for_no_recipe)
@pytest.mark.parametrize(
    "M, N",
    [
        (8192, 8192),
        (4096, 7168),
        (16384, 2048),
        # 8 splits of 320 rows are not 128-aligned, which takes the columnwise-only
        # grouped RHT kernel instead of the fused rowwise + columnwise one
        (2560, 2048),
    ],
)
@pytest.mark.parametrize("x_dtype", [torch.bfloat16], ids=str)
@pytest.mark.parametrize("use_2D", [False], ids=str)
@pytest.mark.parametrize("use_RHT", [True], ids=str)
@pytest.mark.parametrize("num_splits", [4, 8], ids=str)
@pytest.mark.parametrize("use_tex_split_quantize", [True, False], ids=str)
@pytest.mark.parametrize("row_scaled", [False, True], ids=["tensor_scaled", "row_scaled"])
def test_group_stochastic_rounding_quantization_versus_reference(
    x_dtype: torch.dtype,
    use_2D: bool,
    use_RHT: bool,
    num_splits: int,
    use_tex_split_quantize: bool,
    row_scaled: bool,
    M: int,
    N: int,
) -> None:
    if x_dtype == torch.float32 and use_RHT:
        pytest.skip("RHT is only supported with bfloat16")
    if use_tex_split_quantize and row_scaled:
        pytest.skip("tex.split_quantize does not support row-scaled NVFP4")
    check_group_quantization_nvfp4_versus_reference(
        x_dtype=x_dtype,
        use_2D=use_2D,
        use_RHT=use_RHT,
        M=M,
        N=N,
        num_splits=num_splits,
        use_tex_split_quantize=use_tex_split_quantize,
        row_scaled=row_scaled,
    )


@pytest.mark.skipif(not recipe_available, reason=reason_for_no_recipe)
@pytest.mark.parametrize("x_dtype", [torch.float32, torch.bfloat16], ids=str)
@pytest.mark.parametrize("use_2D", [False, True], ids=str)
@pytest.mark.parametrize("row_scaled", [False, True], ids=["tensor_scaled", "row_scaled"])
def test_stochastic_rounding_picks_an_adjacent_fp4_value(
    x_dtype: torch.dtype, use_2D: bool, row_scaled: bool
) -> None:
    if row_scaled and (use_2D or x_dtype != torch.bfloat16):
        pytest.skip("Row-scaled NVFP4 requires 1D quantization and bfloat16 input")
    device = "cuda"
    torch.manual_seed(seed)
    M, N = 512, 1024
    x = torch.randn((M, N), dtype=x_dtype, device=device)
    q, s, q_t, s_t, amax, amax_t = quantize_fp4(
        x, use_stochastic_rounding=True, use_2D=use_2D, use_RHT=False, row_scaled=row_scaled
    )
    q_redraw, _, q_t_redraw, _, _, _ = quantize_fp4(
        x, use_stochastic_rounding=True, use_2D=use_2D, use_RHT=False, row_scaled=row_scaled
    )
    assert not torch.equal(q, q_redraw), "two stochastic rounding draws are identical"
    assert not torch.equal(q_t, q_t_redraw), "two stochastic rounding draws are identical"

    def check_adjacent(
        qx: torch.Tensor, sx: torch.Tensor, amax: torch.Tensor, reference: torch.Tensor
    ) -> None:
        # The kernel rounds reference / block_scale onto the E2M1 grid, so every
        # output has to be one of the two grid values that bracket it, i.e. within
        # one grid step. An all-zero output fails this everywhere the input is not
        # already near zero.
        block_scale = sx.repeat_interleave(16, dim=1).view(torch.float8_e4m3fn).to(torch.float32)
        block_scale = block_scale[: reference.shape[0], : reference.shape[1]] * (amax / (6.0 * 448))
        exact = (reference.float() / block_scale).clamp(-6.0, 6.0)
        magnitude = exact.abs()
        step = torch.where(magnitude >= 4.0, 2.0, torch.where(magnitude >= 2.0, 1.0, 0.5))
        gap = (fp4_to_fp32(unpack_fp4(qx)) - exact).abs()
        assert torch.all(gap <= step * 1.0001), f"largest gap to the exact value is {gap.max()}"

    check_adjacent(q, s, amax, x)
    check_adjacent(q_t, s_t, amax_t, x.t().contiguous())


@pytest.mark.skipif(not recipe_available, reason=reason_for_no_recipe)
def test_grouped_row_scaled_stochastic_rounding_capture_redraws() -> None:
    split_sections = [256, 128]
    N = 512
    x = torch.randn((sum(split_sections), N), dtype=torch.bfloat16, device="cuda")
    first_dims = torch.tensor(split_sections, dtype=torch.int64, device="cuda")
    quantizer = NVFP4Quantizer(stochastic_rounding=True, row_scaled_nvfp4=True)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        tex.group_quantize(x, quantizer, len(split_sections), first_dims)
    torch.cuda.current_stream().wait_stream(stream)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        grouped = tex.group_quantize(x, quantizer, len(split_sections), first_dims)

    graph.replay()
    first = grouped.rowwise_data.clone()
    graph.replay()
    torch.cuda.synchronize()
    assert not torch.equal(first, grouped.rowwise_data), "graph replays reuse the same SR draw"


def _assert_adjacent_fp4(
    qx: torch.Tensor, sx: torch.Tensor, amax: torch.Tensor, reference: torch.Tensor
) -> None:
    block_scale = sx.repeat_interleave(16, dim=1).view(torch.float8_e4m3fn).to(torch.float32)
    block_scale = block_scale[: reference.shape[0], : reference.shape[1]] * (amax / (6.0 * 448))
    exact = (reference.float() / block_scale).clamp(-6.0, 6.0)
    magnitude = exact.abs()
    step = torch.where(magnitude >= 4.0, 2.0, torch.where(magnitude >= 2.0, 1.0, 0.5))
    gap = (fp4_to_fp32(unpack_fp4(qx)) - exact).abs()
    assert torch.all(gap <= step * 1.0001), f"largest gap to the exact value is {gap.max()}"


@pytest.mark.skipif(not recipe_available, reason=reason_for_no_recipe)
@pytest.mark.parametrize("M, N", [(512, 576), (512, 1024), (512, 5120)])
def test_rht_fused_stochastic_rounding_adjacent_and_cuda_graph(M: int, N: int) -> None:
    """Fused RHT SR brackets exact values and redraws across CUDA graph replays."""
    torch.manual_seed(seed)
    x = torch.randn((M, N), dtype=torch.bfloat16, device="cuda")

    q, s, q_t, s_t, amax, amax_t = quantize_fp4(
        x, use_stochastic_rounding=True, use_2D=False, use_RHT=True
    )
    q2, _, q_t2, _, _, _ = quantize_fp4(x, use_stochastic_rounding=True, use_2D=False, use_RHT=True)
    assert not torch.equal(q, q2), "two fused RHT SR rowwise draws are identical"
    assert not torch.equal(q_t, q_t2), "two fused RHT SR columnwise draws are identical"

    _assert_adjacent_fp4(q, s, amax, x)
    _assert_adjacent_fp4(q_t, s_t, amax_t, RHT(x.t().contiguous()))

    quantizer = NVFP4Quantizer(
        rowwise=True,
        columnwise=True,
        with_amax_reduction=False,
        with_rht=True,
        with_post_rht_amax=True,
        stochastic_rounding=True,
    )
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        quantizer(x)
    torch.cuda.current_stream().wait_stream(stream)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = quantizer(x)

    graph.replay()
    row_first = out._rowwise_data.clone()
    col_first = out._columnwise_data.clone()
    graph.replay()
    torch.cuda.synchronize()
    assert not torch.equal(row_first, out._rowwise_data), "graph replay reused rowwise SR draw"
    assert not torch.equal(col_first, out._columnwise_data), "graph replay reused colwise SR draw"


@pytest.mark.skipif(not recipe_available, reason=reason_for_no_recipe)
@pytest.mark.parametrize("N", [1024, 5120, 6144])
@pytest.mark.parametrize("optimize_for_gemm", [False, True], ids=["compact", "swizzled"])
def test_graph_safe_group_rht_stochastic_rounding(N: int, optimize_for_gemm: bool) -> None:
    """Graph-safe grouped RHT SR (adaptive k_tile_size) is unbiased and redraws in CUDA graph."""
    torch.manual_seed(seed)
    split_sections = [256, 0, 384, 128]
    M = sum(split_sections)
    x = torch.randn((M, N), dtype=torch.bfloat16, device="cuda") * 2 - 1
    first_dims = torch.tensor(split_sections, dtype=torch.int64, device="cuda")

    def make_quantizer(sr: bool) -> NVFP4Quantizer:
        q = NVFP4Quantizer(
            rowwise=True,
            columnwise=True,
            with_amax_reduction=False,
            with_rht=True,
            with_post_rht_amax=True,
            stochastic_rounding=sr,
        )
        q.optimize_for_gemm = optimize_for_gemm
        return q

    def unswizzle_if_needed(scale: torch.Tensor) -> torch.Tensor:
        if not optimize_for_gemm:
            return scale
        padded_rows, padded_cols = scale.shape
        return (
            scale.view(torch.uint8)
            .reshape(padded_rows // 128, padded_cols // 4, 32, 4, 4)
            .permute(0, 3, 2, 1, 4)
            .reshape(padded_rows, padded_cols)
        )

    rn_splits = tex.group_quantize(
        x, make_quantizer(False), len(split_sections), first_dims
    ).split_into_quantized_tensors()

    n_iters = 40
    x_splits = torch.split(x, split_sections)
    sr_row_accum = [torch.zeros_like(xs, dtype=torch.float32) for xs in x_splits]
    sr_col_accum = [
        torch.zeros((N, xs.shape[0]), dtype=torch.float32, device="cuda") for xs in x_splits
    ]

    first_row = None
    first_col = None
    for it in range(n_iters):
        sr_out = tex.group_quantize(x, make_quantizer(True), len(split_sections), first_dims)
        if it == 0:
            first_row = sr_out.rowwise_data.clone()
            first_col = sr_out.columnwise_data.clone()
        elif it == 1:
            assert not torch.equal(first_row, sr_out.rowwise_data)
            assert not torch.equal(first_col, sr_out.columnwise_data)
        for idx, (m_i, out_i) in enumerate(
            zip(split_sections, sr_out.split_into_quantized_tensors())
        ):
            if m_i == 0:
                continue
            sx = unswizzle_if_needed(out_i._rowwise_scale_inv)
            sx_t = unswizzle_if_needed(out_i._columnwise_scale_inv)
            sr_row_accum[idx] += dequantize_fp4(
                out_i._rowwise_data.view(torch.uint8), sx, out_i._amax_rowwise
            )
            sr_col_accum[idx] += dequantize_fp4(
                out_i._columnwise_data.view(torch.uint8), sx_t, out_i._amax_columnwise
            )

    for idx, (m_i, xs, rn_i) in enumerate(zip(split_sections, x_splits, rn_splits)):
        if m_i == 0:
            continue
        sx_rn = unswizzle_if_needed(rn_i._rowwise_scale_inv)
        sx_t_rn = unswizzle_if_needed(rn_i._columnwise_scale_inv)
        dq_rn = dequantize_fp4(rn_i._rowwise_data.view(torch.uint8), sx_rn, rn_i._amax_rowwise)
        dq_t_rn = dequantize_fp4(
            rn_i._columnwise_data.view(torch.uint8), sx_t_rn, rn_i._amax_columnwise
        )
        y = RHT(xs.t().contiguous())
        rmse_rn = torch.sqrt(((dq_rn - xs).float() ** 2).mean())
        rmse_sr = torch.sqrt(((sr_row_accum[idx] / n_iters - xs).float() ** 2).mean())
        rmse_t_rn = torch.sqrt(((dq_t_rn - y).float() ** 2).mean())
        rmse_t_sr = torch.sqrt(((sr_col_accum[idx] / n_iters - y).float() ** 2).mean())
        assert rmse_sr < rmse_rn, f"split {idx} rowwise SR RMSE {rmse_sr} >= RN RMSE {rmse_rn}"
        assert (
            rmse_t_sr < rmse_t_rn
        ), f"split {idx} colwise SR RMSE {rmse_t_sr} >= RN RMSE {rmse_t_rn}"

    # Verify CUDA graph replay redraws distinct SR outputs for grouped RHT.
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    q_graph = make_quantizer(True)
    with torch.cuda.stream(stream):
        tex.group_quantize(x, q_graph, len(split_sections), first_dims)
    torch.cuda.current_stream().wait_stream(stream)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        grouped = tex.group_quantize(x, q_graph, len(split_sections), first_dims)

    graph.replay()
    g_row_0 = grouped.rowwise_data.clone()
    g_col_0 = grouped.columnwise_data.clone()
    graph.replay()
    torch.cuda.synchronize()
    assert not torch.equal(g_row_0, grouped.rowwise_data), "grouped graph replay reused row SR"
    assert not torch.equal(g_col_0, grouped.columnwise_data), "grouped graph replay reused col SR"
