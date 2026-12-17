# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Batch-invariant GEMM for TE block-scaled rowwise operands."""

import atexit
import math
from contextlib import nullcontext
from functools import lru_cache

import torch

from ..constants import DType
from ..tensor.storage import (
    Float8BlockwiseQTensorStorage,
    MXFP4TensorStorage,
    MXFP8TensorStorage,
    NVFP4TensorStorage,
)
from ..utils import round_up_to_nearest_multiple as round_up
from ._batch_invariant_gemm import _bucket_rows, _cudnn
from .cudnn_wrappers import _build_cudnn_pygraph, _execute_cudnn_graph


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


def _operand(tensor, fmt, rows, k, bucket, *, weight):
    data, scales = tensor._rowwise_data, tensor._rowwise_scale_inv
    if scales is None:
        raise ValueError("Expected rowwise inverse scales")
    fp4 = fmt in ("nvfp4", "mxfp4")
    width = k // 2 if fp4 else k
    if data.element_size() != 1 or not data.is_contiguous() or scales.device != data.device:
        raise ValueError("Expected contiguous rowwise quantized data and scales on the same device")
    if data.shape != (rows, width):
        data = data.view(rows, width)
    if bucket != rows:
        # Repeat existing rows to fill the static plan. Only the first rows are returned.
        data = torch.cat((data, data[: bucket - rows]))
    if not fp4:
        data = data.view(torch.float8_e4m3fn)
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
            scales = scales[:blocks]
            if scales.size(1) < bucket:
                scales = torch.cat((scales, scales[:, : bucket - scales.size(1)]), dim=1)
            scales = scales[:, :bucket].T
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
    extra = round_up(bucket, 128) - padded_rows
    if extra:
        scales = torch.cat((scales, scales[:extra]))
    return data, scales


@lru_cache(maxsize=256)
def _block_scaled_plan(device, m, n, k, a_fmt, b_fmt, out_dtype, sa_stride, sb_stride, alpha):
    cudnn = _cudnn()
    dt = cudnn.data_type
    graph = _build_cudnn_pygraph(out_dtype, device)
    groupwise = a_fmt == "fp8_block"
    block = 128 if groupwise else 16 if a_fmt == "nvfp4" else 32

    def dequantize(rows, fmt, uid, scale_stride, transpose):
        qtype = dt.FP4_E2M1 if fmt in ("nvfp4", "mxfp4") else dt.FP8_E4M3
        data = graph.tensor(
            dim=(k, rows) if transpose else (rows, k),
            stride=(1, k) if transpose else (k, 1),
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
        scale = graph.tensor(
            dim=shape[::-1] if transpose else shape, stride=scale_stride, **kwargs
        ).set_uid(uid + 2)
        return graph.block_scale_dequantize(
            input=data,
            descale=scale,
            block_size=[block, row_group] if transpose else [row_group, block],
        ).set_data_type(dt.FLOAT)

    a = dequantize(m, a_fmt, 1, sa_stride, False)
    b = dequantize(n, b_fmt, 2, sb_stride, True)
    y = graph.matmul(A=a, B=b)
    if alpha:
        factor = graph.tensor(dim=(1,), stride=(1,), data_type=dt.FLOAT).set_uid(5)
        y = graph.mul(a=y.set_data_type(dt.FLOAT), b=factor)
    y.set_output(True).set_data_type(
        dt.BFLOAT16 if out_dtype == torch.bfloat16 else dt.HALF
    ).set_uid(6)
    graph.select_numeric_notes([cudnn.numerical_note.BATCH_INVARIANT])
    graph.build()
    return graph, graph.get_workspace_size()


atexit.register(_block_scaled_plan.cache_clear)


def _batch_invariant_block_scaled_mm(weight, inp, out_dtype):
    """Apply a block-scaled TN projection while preserving leading input dimensions."""
    a_fmt, b_fmt = _format(inp), _format(weight)
    if a_fmt != b_fmt and (a_fmt, b_fmt) != ("mxfp8", "mxfp4"):
        raise ValueError("Unsupported block-scaled activation and weight format pair")
    if inp._rowwise_data is None or weight._rowwise_data is None:
        raise ValueError("Expected rowwise quantized input and weight data")
    shape, w_shape = inp.shape, weight.shape
    if not shape or len(w_shape) != 2 or shape[-1] != w_shape[1]:
        raise ValueError("Expected quantized weight [N,K] and input [...,K]")
    device = inp.device
    if device.type != "cuda" or weight.device != device:
        raise ValueError("Expected quantized operands on one CUDA device")
    if out_dtype is None:
        out_dtype = torch.float16 if inp._dtype == torch.float16 else torch.bfloat16
    if out_dtype not in (torch.bfloat16, torch.float16):
        raise ValueError("Block-scaled batch-invariant output must be BF16 or FP16")
    m, (n, k) = math.prod(shape[:-1]), w_shape
    if min(m, n, k) == 0:
        return torch.zeros((*shape[:-1], n), dtype=out_dtype, device=device)
    if k % (128 if a_fmt == "fp8_block" else 32):
        raise ValueError("K must contain complete aligned blocks for block-scaled GEMM")

    bucket = _bucket_rows(m)
    a, sa = _operand(inp, a_fmt, m, k, bucket, weight=False)
    b, sb = _operand(weight, b_fmt, n, k, n, weight=True)
    alpha = _nvfp4_alpha(inp, weight) if a_fmt == "nvfp4" else None
    out = torch.empty((bucket, n), dtype=out_dtype, device=device)
    with (
        nullcontext() if device.index == torch.cuda.current_device() else torch.cuda.device(device)
    ):
        graph, size = _block_scaled_plan(
            device,
            bucket,
            n,
            k,
            a_fmt,
            b_fmt,
            out_dtype,
            sa.stride() if a_fmt == "fp8_block" else None,
            sb.stride() if a_fmt == "fp8_block" else None,
            alpha is not None,
        )
        if alpha is None:
            bindings, uids = (a, b, sa, sb, out), (1, 2, 3, 4, 6)
        else:
            bindings, uids = (a, b, sa, sb, alpha, out), (1, 2, 3, 4, 5, 6)
        _execute_cudnn_graph(graph, bindings, size, device, tensor_uids=uids)
    if m == bucket and len(shape) == 2:
        return out
    return out[:m].view(*shape[:-1], n)
