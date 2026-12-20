# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Batch-invariant GEMM for TE block-scaled rowwise operands."""

import atexit
import math

import torch

from ..constants import DType
from ..tensor.storage import (
    Float8BlockwiseQTensorStorage,
    MXFP4TensorStorage,
    MXFP8TensorStorage,
    NVFP4TensorStorage,
)
from ..utils import round_up_to_nearest_multiple as round_up
from ._batch_invariant_gemm import (
    A_UID,
    B_UID,
    A_SCALE_UID,
    B_SCALE_UID,
    OUT_UID,
    ALPHA_UID,
    cudnn,
    _binding_layout,
    _check_disjoint,
    _LayoutCache,
    _execute_gemm,
    _finalize_graph,
    _graph_key,
    _on_input_device,
    _output_matrix,
)

_SCALED_UIDS = (A_UID, B_UID, A_SCALE_UID, B_SCALE_UID, OUT_UID)
_SCALED_ALPHA_UIDS = (*_SCALED_UIDS, ALPHA_UID)
_direct_layouts = _LayoutCache()
_unit_alphas = {}


def _format(tensor):
    if isinstance(tensor, MXFP4TensorStorage):
        return "mxfp4"
    if isinstance(tensor, NVFP4TensorStorage):
        if tensor._row_scaled_nvfp4 or tensor._scale_dtype != DType.kFloat8E4M3:
            raise ValueError("NVFP4 requires E4M3 block scales and a scalar or unit global scale")
        return "nvfp4"
    if isinstance(tensor, (Float8BlockwiseQTensorStorage, MXFP8TensorStorage)):
        if tensor._fp8_dtype != DType.kFloat8E4M3:
            raise ValueError("Block-scaled FP8 requires E4M3 data")
        return "fp8_block" if isinstance(tensor, Float8BlockwiseQTensorStorage) else "mxfp8"
    raise ValueError("Expected TE block-scaled FP8 or FP4 operands")


def _nvfp4_alpha(inp, weight):
    # Match TE's FP32 evaluation order. An absent amax represents a unit global scale.
    a, b = inp._amax_rowwise, weight._amax_rowwise
    if a is None and b is None:
        return None
    for amax, tensor in ((a, inp), (b, weight)):
        if amax is not None and (
            amax.numel() != 1 or amax.dtype != torch.float32 or amax.device != tensor.device
        ):
            raise ValueError("Expected one FP32 NVFP4 amax on the operand device")
    max_a = 6 * (inp._nvfp4_e4m3_max or 448)
    max_b = 6 * (weight._nvfp4_e4m3_max or 448)
    product = (max_a if a is None else a) * (max_b if b is None else b)
    return (product * (1.0 / (max_a * max_b))).reshape(1)


def _unit_alpha(device):
    alpha = _unit_alphas.get(device)
    if alpha is not None:
        return alpha
    if torch.cuda.is_current_stream_capturing():
        return torch.ones(1, dtype=torch.float32, device=device)
    # Finish the scalar upload before publishing it to other streams.
    alpha = torch.ones(1, dtype=torch.float32, device="cpu").to(device)
    return _unit_alphas.setdefault(device, alpha)


def _storage_reads(inp, weight):
    return tuple(
        buf
        for tensor in (inp, weight)
        for buf in (
            tensor._rowwise_data,
            tensor._rowwise_scale_inv,
            getattr(tensor, "_amax_rowwise", None),
        )
        if buf is not None
    )


def _direct_layout(tensor, fmt, shape, alignment):
    amax_layout = None
    if fmt == "nvfp4":
        max_value = tensor._nvfp4_e4m3_max
        if not isinstance(max_value, int):
            raise TypeError("Expected a scalar NVFP4 format setting")
        amax = tensor._amax_rowwise
        amax_layout = (max_value, None if amax is None else _binding_layout(amax))
    # TE requires the exact padded scale shape, including for contiguous buffers.
    return (
        type(tensor),
        fmt,
        shape,
        _binding_layout(tensor._rowwise_data, alignment),
        _binding_layout(tensor._rowwise_scale_inv),
        amax_layout,
    )


def _data_view(data, fmt, rows, k):
    fp4 = fmt in ("nvfp4", "mxfp4")
    width = k // 2 if fp4 else k
    if data.shape != (rows, width):
        data = data.view(rows, width)
    return data if fp4 else data.view(torch.float8_e4m3fn)


def _operand(tensor, fmt, rows, k, *, weight):
    data, scales = tensor._rowwise_data, tensor._rowwise_scale_inv
    if scales is None:
        raise ValueError("Expected rowwise inverse scales")
    if data.element_size() != 1 or not data.is_contiguous() or scales.device != data.device:
        raise ValueError("Expected contiguous rowwise quantized data and scales on the same device")
    data = _data_view(data, fmt, rows, k)
    if weight:
        data = data.T

    if fmt == "fp8_block":
        if tensor._is_2D_scaled != weight or scales.dtype != torch.float32:
            raise ValueError("FP8 requires FP32 scales for 1x128 input and 128x128 weight blocks")
        blocks = k // 128
        if weight:
            scales = scales[: (rows + 127) // 128, :blocks].T
        else:
            # TE stores one column of scales for each activation row.
            scales = scales[:blocks, :rows].T
        return data, scales

    block = 16 if fmt == "nvfp4" else 32
    block_cols = round_up(k // block, 4)
    padded_rows = round_up(rows, 128)
    if (
        scales.shape != (padded_rows, block_cols)
        or not scales.is_contiguous()
        or scales.element_size() != 1
    ):
        raise ValueError("Expected TE's padded rowwise block-scale buffer")
    if not tensor._with_gemm_swizzled_scales:
        # F8_128x4 interleaves four groups of 32 rows with four K-block scales.
        scales = scales.view(padded_rows // 128, 4, 32, block_cols // 4, 4)
        scales = scales.permute(0, 3, 2, 1, 4).contiguous().view(padded_rows, block_cols)
    return data, scales


@cudnn.graph_cache(key_fn=_graph_key)
def _build_block_scaled_graph(m, n, k, a_fmt, b_fmt, sa_stride, sb_stride, out_dtype):
    dt = cudnn.data_type
    out_type = dt.BFLOAT16 if out_dtype == torch.bfloat16 else dt.HALF
    groupwise = a_fmt == "fp8_block"
    block = 128 if groupwise else 16 if a_fmt == "nvfp4" else 32
    with cudnn.graph(handle=None, io_data_type=out_type) as (graph, _):

        def dequantize(rows, fmt, uid, scale_uid, scale_stride, transpose):
            qtype = dt.FP4_E2M1 if fmt in ("nvfp4", "mxfp4") else dt.FP8_E4M3
            data = graph.tensor(
                dim=(1, k, rows) if transpose else (1, rows, k),
                stride=(rows * k, 1, k) if transpose else (rows * k, k, 1),
                data_type=qtype,
            ).set_uid(uid)
            row_group = 128 if groupwise and transpose else 1
            if groupwise:
                shape = ((rows + row_group - 1) // row_group, k // block)
                kwargs = {"data_type": dt.FLOAT}
            else:
                shape = (round_up(rows, 128), round_up(k // block, 4))
                kwargs = {
                    "data_type": dt.FP8_E4M3 if fmt == "nvfp4" else dt.FP8_E8M0,
                    "reordering_type": cudnn.tensor_reordering.F8_128x4,
                }
                scale_stride = (1, shape[1]) if transpose else (shape[1], 1)
            dims = shape[::-1] if transpose else shape
            scale = graph.tensor(
                dim=(1, *dims), stride=(shape[0] * shape[1], *scale_stride), **kwargs
            ).set_uid(scale_uid)
            return graph.block_scale_dequantize(
                input=data,
                descale=scale,
                block_size=[block, row_group] if transpose else [row_group, block],
            ).set_data_type(dt.FLOAT)

        a = dequantize(m, a_fmt, A_UID, A_SCALE_UID, sa_stride, False)
        b = dequantize(n, b_fmt, B_UID, B_SCALE_UID, sb_stride, True)
        pdl = {"enable_pdl": True} if a_fmt != b_fmt else {}
        y = graph.matmul(A=a, B=b, compute_data_type=dt.FLOAT, **pdl)
        if b_fmt in ("mxfp4", "nvfp4"):
            factor = graph.tensor(dim=(1, 1, 1), stride=(1, 1, 1), data_type=dt.FLOAT).set_uid(
                ALPHA_UID
            )
            y = graph.mul(a=y.set_data_type(dt.FLOAT), b=factor)
        y.set_output(True).set_data_type(out_type).set_uid(OUT_UID)
        return _finalize_graph(graph)


atexit.register(globals().pop, "_build_block_scaled_graph", None)


def _quantized_gemm(a, b, sa, sb, alpha, out, geometry, a_fmt, b_fmt, workspace, reads):
    """Execute the cuDNN graph with prepared data and scale buffers."""
    m, n, k = geometry
    graph, size = _build_block_scaled_graph(
        m,
        n,
        k,
        a_fmt,
        b_fmt,
        sa.stride() if a_fmt == "fp8_block" else None,
        sb.stride() if a_fmt == "fp8_block" else None,
        out.dtype,
    )
    if alpha is None and b_fmt in ("mxfp4", "nvfp4"):
        alpha = _unit_alpha(out.device)
    if alpha is None:
        buffers, uids = (a, b, sa, sb, out), _SCALED_UIDS
    else:
        buffers, uids = (a, b, sa, sb, out, alpha), _SCALED_ALPHA_UIDS
    _execute_gemm(graph, size, buffers, uids, out, workspace, reads)


@_on_input_device
def _batch_invariant_block_scaled_mm(inp, weight, out_dtype, out=None, workspace=None):
    """Apply a block-scaled TN projection while preserving leading input dimensions."""
    a_fmt, b_fmt = _format(inp), _format(weight)
    if inp._rowwise_data is None or weight._rowwise_data is None:
        raise ValueError("Expected rowwise quantized input and weight data")
    shape, w_shape = inp.shape, weight.shape
    if out_dtype is None:
        out_dtype = torch.float16 if inp._dtype == torch.float16 else torch.bfloat16

    key = geometry = None
    if (
        a_fmt != "fp8_block"
        and b_fmt != "fp8_block"
        and (inp._with_gemm_swizzled_scales and weight._with_gemm_swizzled_scales)
    ):
        try:
            a_layout = _direct_layout(inp, a_fmt, shape, 16)
            b_layout = _direct_layout(weight, b_fmt, w_shape, 32 if a_fmt != b_fmt else 16)
            out_layout = None if out is None else _binding_layout(out)
            key = (a_layout, b_layout, out_dtype, out_layout)
            geometry = _direct_layouts.get(key)
        except (AttributeError, RuntimeError, TypeError):
            key = None

    if geometry is None:
        if a_fmt != b_fmt and (a_fmt, b_fmt) != ("mxfp8", "mxfp4"):
            raise ValueError("Unsupported block-scaled activation and weight format pair")
        if not shape or len(w_shape) != 2 or shape[-1] != w_shape[1]:
            raise ValueError("Expected quantized weight [N,K] and input [...,K]")
        if inp.device.type != "cuda" or weight.device != inp.device:
            raise ValueError("Expected quantized operands on one CUDA device")
        if out_dtype not in (torch.bfloat16, torch.float16):
            raise ValueError("Block-scaled batch-invariant output must be BF16 or FP16")
        m, (n, k) = math.prod(shape[:-1]), w_shape
        if min(m, n, k) == 0:
            result_shape = (*shape[:-1], n)
            if out is None:
                return torch.zeros(result_shape, dtype=out_dtype, device=inp.device)
            _output_matrix(out, result_shape, out_dtype, inp.device)
            _check_disjoint(out, _storage_reads(inp, weight))
            out.zero_()
            return out
        if k % (128 if a_fmt == "fp8_block" else 32):
            raise ValueError("K must contain complete aligned blocks for block-scaled GEMM")
        a, sa = _operand(inp, a_fmt, m, k, weight=False)
        b, sb = _operand(weight, b_fmt, n, k, weight=True)
    else:
        m, n, k = geometry
        a = _data_view(inp._rowwise_data, a_fmt, m, k)
        b = _data_view(weight._rowwise_data, b_fmt, n, k).T
        sa, sb = inp._rowwise_scale_inv, weight._rowwise_scale_inv

    alpha = _nvfp4_alpha(inp, weight) if a_fmt == "nvfp4" else None
    result = (
        torch.empty((m, n), dtype=out_dtype, device=inp.device)
        if out is None
        else _output_matrix(out, (*shape[:-1], n), out_dtype, inp.device)
    )
    reads = ()
    if out is not None or workspace is not None:
        # cuDNN checks the bound buffers. Include scales sliced, reordered or folded into alpha.
        if sa is not inp._rowwise_scale_inv:
            reads += (inp._rowwise_scale_inv,)
        if sb is not weight._rowwise_scale_inv:
            reads += (weight._rowwise_scale_inv,)
        if a_fmt == "nvfp4":
            reads += (inp._amax_rowwise, weight._amax_rowwise)
    _quantized_gemm(a, b, sa, sb, alpha, result, (m, n, k), a_fmt, b_fmt, workspace, reads)
    # TE quantizers store packed data and pre-swizzled scales as byte tensors.
    if (
        key is not None
        and geometry is None
        and all(
            buf.dtype == torch.uint8 for buf in (inp._rowwise_data, weight._rowwise_data, sa, sb)
        )
    ):
        _direct_layouts.remember(key, (m, n, k))
    if out is not None:
        return out
    return result if len(shape) == 2 else result.view(*shape[:-1], n)
