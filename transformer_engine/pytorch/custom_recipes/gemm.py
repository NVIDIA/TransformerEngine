# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""GEMM API that enables custom GEMM logic for custom quantization recipes."""

import dataclasses
import enum
from typing import Iterable, Optional, Sequence

import torch

from transformer_engine.pytorch.quantized_tensor import QuantizedTensorStorage, Quantizer
from transformer_engine.pytorch.tensor.utils import is_custom


@enum.unique
class GEMMType(enum.Enum):
    """Type of GEMM operation being performed."""

    FPROP = "fprop"
    DGRAD = "dgrad"
    WGRAD = "wgrad"


@dataclasses.dataclass(frozen=True)
class MMParams:
    """Matrix multiplication parameters."""

    out_dtype: torch.dtype | None = None
    # Use split accumulator for more accurate FP8 GEMM
    use_split_accumulator: bool = True


def _restore_activation_shape(
    result: torch.Tensor,
    original_shape: Optional[Sequence[int]],
    gemm_type: GEMMType,
) -> torch.Tensor:
    """Restore logical activation dimensions on FPROP and DGRAD outputs.

    Custom ``qgemm`` implementations operate on flattened matrix operands and
    may return a 2-D result. Shape restoration belongs to this adapter so user
    implementations do not need to duplicate TE's logical-shape handling.
    """
    if original_shape is None:
        raise ValueError(
            f"{gemm_type.value.upper()} GEMM: input original_shape is None, "
            "cannot determine output shape"
        )
    output_shape = (*original_shape[:-1], result.shape[-1])
    if tuple(result.shape) == output_shape:
        return result
    return result.view(output_shape)


def _place_result(
    result: torch.Tensor,
    out: Optional[torch.Tensor],
    accumulate: bool,
) -> torch.Tensor:
    """Write a ``qgemm`` result the way ``general_gemm`` does.

    The result goes into ``out`` when one is given (e.g. ``main_grad`` for fused wgrad
    accumulation), added to its contents when ``accumulate`` is set.
    """
    if out is None:
        if accumulate:
            raise ValueError("accumulate=True requires an output tensor")
        return result
    result = result.view(out.shape)
    if accumulate:
        out.add_(result)
    else:
        out.copy_(result)
    return out


def custom_gemm(
    A: QuantizedTensorStorage,
    B: QuantizedTensorStorage,
    workspace: torch.Tensor,  # pylint: disable=unused-argument
    out_dtype: Optional[torch.dtype] = None,
    quantization_params: Optional[Quantizer] = None,  # pylint: disable=unused-argument
    gelu: bool = False,  # pylint: disable=unused-argument
    gelu_in: torch.Tensor = None,  # pylint: disable=unused-argument
    accumulate: bool = False,
    layout: str = "TN",
    out: Optional[torch.Tensor] = None,
    bias: Optional[torch.Tensor] = None,
    use_split_accumulator: bool = False,
    grad: bool = False,
) -> Iterable[Optional[torch.Tensor]]:
    """Dispatch GEMM to quantizer's qgemm method."""
    if not (is_custom(A) and is_custom(B)):
        raise TypeError("A and B must be custom tensors")

    A, B = B, A

    # Determine GEMM type based on grad flag and layout
    if not grad:
        gemm_type = GEMMType.FPROP
    else:
        if layout == "NN":
            gemm_type = GEMMType.DGRAD
        elif layout == "NT":
            gemm_type = GEMMType.WGRAD
        else:
            # Default to FPROP for other layouts
            gemm_type = GEMMType.FPROP

    # Extract quantizer from QuantizedTensor to get qgemm logic
    # TODO(etsykunov): make it more flexible, what if we might want to use gemm logic from B._quantizer?
    quantizer = None
    if hasattr(A, "_quantizer") and A._quantizer is not None:
        quantizer = A._quantizer
    elif hasattr(B, "_quantizer") and B._quantizer is not None:
        quantizer = B._quantizer
    else:
        raise ValueError("No quantizer found in QuantizedTensor objects")

    # Create MMParams
    m_params = MMParams(
        out_dtype=out_dtype,
        use_split_accumulator=use_split_accumulator,
    )
    out_dtype = A.dtype if m_params.out_dtype is None else m_params.out_dtype

    if gemm_type == GEMMType.FPROP:
        qx, sx = A.data, A.scale
        qw, sw = B.data, B.scale
        if qx is None:
            raise ValueError("FPROP GEMM: quantized activation data (A.data) is None")
        if sx is None:
            raise ValueError("FPROP GEMM: activation scale (A.scale) is None")
        if qw is None:
            raise ValueError("FPROP GEMM: quantized weight data (B.data) is None")
        if sw is None:
            raise ValueError("FPROP GEMM: weight scale (B.scale) is None")
        # Call quantizer's qgemm method
        result = quantizer.qgemm(
            qx,
            qw,
            m_params,
            out_dtype,
            sx,
            sw,
            bias,
            gemm_type=GEMMType.FPROP,
            qresult_x=A,
            qresult_w=B,
        )
        result = _restore_activation_shape(result, A.original_shape, gemm_type)
    elif gemm_type == GEMMType.DGRAD:
        qdy, sdy = A.data, A.scale
        qw_t, sw_t = B.data_t, B.scale_t
        if qdy is None:
            raise ValueError("DGRAD GEMM: quantized gradient data (A.data) is None")
        if sdy is None:
            raise ValueError("DGRAD GEMM: gradient scale (A.scale) is None")
        if qw_t is None:
            raise ValueError("DGRAD GEMM: transposed quantized weight data (B.data_t) is None")
        if sw_t is None:
            raise ValueError("DGRAD GEMM: transposed weight scale (B.scale_t) is None")

        result = quantizer.qgemm(
            qdy,
            qw_t,
            m_params,
            out_dtype,
            sdy,
            sw_t,
            None,
            gemm_type=GEMMType.DGRAD,
            qresult_x=A,
            qresult_w=B,
        )
        result = _restore_activation_shape(result, A.original_shape, gemm_type)
    elif gemm_type == GEMMType.WGRAD:
        qdy_t, sdy_t = A.data_t, A.scale_t
        qx_t, sx_t = B.data_t, B.scale_t
        if qdy_t is None:
            raise ValueError("WGRAD GEMM: transposed quantized gradient data (A.data_t) is None")
        if sdy_t is None:
            raise ValueError("WGRAD GEMM: transposed gradient scale (A.scale_t) is None")
        if qx_t is None:
            raise ValueError("WGRAD GEMM: transposed quantized activation data (B.data_t) is None")
        if sx_t is None:
            raise ValueError("WGRAD GEMM: transposed activation scale (B.scale_t) is None")

        result = quantizer.qgemm(
            qdy_t,
            qx_t,
            m_params,
            out_dtype,
            sdy_t,
            sx_t,
            None,
            gemm_type=GEMMType.WGRAD,
            qresult_x=A,
            qresult_w=B,
        )

    # Return in the same format as general_gemm
    return _place_result(result, out, accumulate), None, None, None


def custom_grouped_gemm(
    A: Sequence[QuantizedTensorStorage],
    B: Sequence[QuantizedTensorStorage],
    out: Sequence[torch.Tensor],
    quantization_params: Sequence[Optional[Quantizer]],
    out_dtype: Optional[torch.dtype],  # pylint: disable=unused-argument
    *,
    m_splits: Sequence[int],
    layout: str = "TN",
    single_output: bool = False,
    grad: bool = False,
    accumulate: bool = False,
    bias: Optional[Sequence[torch.Tensor]] = None,
    use_bias: bool = False,
    use_split_accumulator: bool = False,
) -> Iterable[Sequence[Optional[torch.Tensor]]]:
    """Grouped GEMM as one ``custom_gemm`` per group.

    The operand order and layouts are those of ``general_grouped_gemm``, so each group
    runs exactly the GEMM that ``general_gemm`` would run for a single ``Linear``.
    FPROP and DGRAD groups own ``m_splits[i]`` rows of the output: a row slice of
    ``out[0]`` when ``single_output`` is set, ``out[i]`` otherwise. WGRAD groups write
    ``out[i]``. As in ``general_grouped_gemm``, results take the dtype of the output
    tensors (e.g. fp32 ``main_grad``), not ``out_dtype``.
    """
    num_groups = len(m_splits)
    if len(A) != num_groups or len(B) != num_groups:
        raise ValueError(
            f"Expected {num_groups} operands per side for m_splits, got {len(A)} and {len(B)}"
        )
    if use_bias:
        if grad:
            raise NotImplementedError("Custom grouped GEMM does not compute bias gradients")
        if bias is None or len(bias) != num_groups:
            raise ValueError(
                f"Expected {num_groups} biases, got {0 if bias is None else len(bias)}"
            )
    is_wgrad = grad and layout == "NT"
    if single_output and (is_wgrad or len(out) != 1):
        raise ValueError("single_output requires a single FPROP or DGRAD output tensor")
    if not single_output and len(out) != num_groups:
        raise ValueError(f"Expected {num_groups} output tensors, got {len(out)}")

    row_offset = 0
    for i, rows in enumerate(m_splits):
        dst = out[0][row_offset : row_offset + rows] if single_output else out[i]
        row_offset += rows
        if rows == 0:
            # An empty group contributes nothing; a weight gradient is still zero.
            if is_wgrad and not accumulate:
                dst.zero_()
            continue
        custom_gemm(
            A[i],
            B[i],
            None,
            dst.dtype,
            quantization_params[i] if quantization_params is not None else None,
            accumulate=accumulate,
            layout=layout,
            out=dst,
            bias=bias[i] if use_bias else None,
            use_split_accumulator=use_split_accumulator,
            grad=grad,
        )
    return out, [None] * num_groups, None
