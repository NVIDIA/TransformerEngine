# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

from typing import Tuple
import torch


def scale_from_amax_tensor(
    x_dtype: torch.dtype,
    amax: torch.Tensor,
    quant_dtype: torch.dtype,
    *,
    eps: float,
    pow_2_scales: bool,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Derives quantization and dequantization from amax and options.

    Reference implementation for scale calculation.

    Returns:
    - scale: quantization scales
    - scale_inv: dequantization scales
    - amax: Amax tensor with updates made for extrema values.
    """
    assert amax.dtype == torch.float, "amax must be a float tensor."
    fp8_max = torch.finfo(quant_dtype).max
    # Clamping amax to avoid division by small numbers
    amax = torch.max(amax, torch.tensor(eps))

    # Compute scale factor
    scale = torch.div(fp8_max, amax)
    # Note frexp doesn't give back inf for exponent with an inf input
    # We take care of inf before pow_2_scales
    scale = torch.where(scale == torch.inf, torch.finfo(x_dtype).max, scale)
    if pow_2_scales:
        # Calculate rounded down exponent
        _, exp = torch.frexp(scale)
        # Positive numbers are always returned as mant, exp with
        # a mantissa in [0.5, 1.0). Because a normal float has a mantissa with
        # hidden bit in [1.0, 2.0), the exponent will be off by exactly one because
        # of the shift. Subnormal and zero cases need not be considered because
        # the smallest possible result of fp8_max / amax is still normal.
        exp = exp - 1
        # No subnormals and zero.
        assert (exp > -127).all()
        unity = torch.tensor([1.0], device=exp.device)
        torch.ldexp(unity, exp, out=scale)
        # Case where amax is inf. The frexp, ldexp logic changes 0.0 scales
        # Return 0.0 for 0.0 scale for consistency with non-pow2 scale
        # calculation.
        scale = torch.where(amax == float("inf"), 0.0, scale)

    # Handle overflow cases for amax zero causing NaN
    scale = torch.where(amax == 0, 1.0, scale)

    # Compute scale_inv
    scale_inv = torch.reciprocal(scale)

    return scale, scale_inv, amax


def blockwise_scale_from_amax_tensor(
    amax: torch.Tensor,
    quant_dtype: torch.dtype,
    *,
    eps: float,
    pow_2_scales: bool,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Derives blockwise quantization and dequantization scales from amax.

    Computes the dequantization scale (scale_inv) first from amax / fp8_max
    (rounded up to a power of two when pow_2_scales is True), then derives
    the quantization scale as 1 / scale_inv.
    """
    assert amax.dtype == torch.float, "amax must be a float tensor."
    fp8_max = torch.tensor(torch.finfo(quant_dtype).max, dtype=torch.float32, device=amax.device)
    eps_tensor = torch.tensor(eps, dtype=torch.float32, device=amax.device)
    amax = torch.where(amax < eps_tensor, eps_tensor, amax)

    invalid_amax = (amax <= 0.0) | torch.isinf(amax) | torch.isnan(amax)
    min_normal_fp32 = torch.tensor(
        torch.finfo(torch.float32).tiny, dtype=torch.float32, device=amax.device
    )
    scale_inv = torch.maximum(torch.div(amax, fp8_max), min_normal_fp32)

    if pow_2_scales:
        scale_inv_bits = scale_inv.view(torch.int32)
        max_pow2_bits = 0x7F000000  # 2^127
        scale_inv_bits = (torch.clamp(scale_inv_bits, max=max_pow2_bits) + 0x7FFFFF) & 0x7F800000
        scale_inv = scale_inv_bits.view(torch.float32)

    ones = torch.ones_like(scale_inv)
    scale_inv = torch.where(invalid_amax, ones, scale_inv)
    scale = torch.div(ones, scale_inv)
    return scale, scale_inv, amax
