# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""V900 dense GEMMs via the single-group TE CUTLASS RTC backend."""

import math
import os

import torch
import transformer_engine_torch as tex

from ..tensor.storage.mxfp8_tensor_storage import MXFP8TensorStorage
from ..utils import is_ppu_device


def is_enabled(device=None):
    """Use the same automatic V900 dispatch and opt-outs as TE grouped GEMM."""
    return (
        (not isinstance(device, torch.device) or device.type == "cuda")
        and is_ppu_device(device)
        and torch.cuda.get_device_capability(device) == (9, 0)
        and os.getenv("NVTE_USE_CUTLASS_GROUPED_GEMM", "-1") != "0"
        and os.getenv("NVTE_USE_CUTLASS_GROUPED_GEMM_RTC", "1") == "1"
    )


def _plain(t):
    # Quantized tensor subclasses may also report a logical BF16 dtype.
    return type(t) in (torch.Tensor, torch.nn.Parameter)


def _mx_data(t, col):
    data, scale = (
        (t._columnwise_data, t._columnwise_scale_inv)
        if col
        else (t._rowwise_data, t._rowwise_scale_inv)
    )
    if data is None or scale is None:
        raise ValueError("Missing MXFP8 data or scales for the requested reduction axis")
    if (
        not scale.is_contiguous()
        or scale.device != data.device
        or scale.data_ptr() % 4
        or not data.is_contiguous()
        or data.data_ptr() % 16
        or data.size(-1) % 16
    ):
        raise ValueError("Invalid MXFP8 storage or scale alignment for V900 RTC")
    return data


def dense_gemm(a, b, layout, dtype, out, alpha, beta, grad, fused):
    """Return None to retain the regular TE implementation for ineligible calls."""
    from .gemm import general_grouped_gemm

    mx = isinstance(a, MXFP8TensorStorage) and isinstance(b, MXFP8TensorStorage)
    if mx:
        formats = (tex.DType.kFloat8E4M3, tex.DType.kFloat8E5M2)
        if a._fp8_dtype not in formats or b._fp8_dtype not in formats:
            return None
    elif not (_plain(a) and _plain(b) and a.dtype == b.dtype == torch.bfloat16):
        return None
    if a.device != b.device:
        raise ValueError("GEMM inputs must be on the same device")
    if fused or torch.cuda.is_current_stream_capturing():
        if mx:
            raise NotImplementedError("V900 MXFP8 RTC requires an unfused eager GEMM")
        return None

    transa, transb = layout[0] == "T", layout[1] == "T"
    w = _mx_data(a, not transa) if mx else a
    x = _mx_data(b, transb) if mx else b
    wr, wc = math.prod(w.shape[:-1]), w.size(-1)
    xr, xc = math.prod(x.shape[:-1]), x.size(-1)
    m, k = (xc, xr) if transb else (xr, xc)
    n, wk = (wr, wc) if transa else (wc, wr)
    if k != wk or (mx and k % 32):
        raise ValueError(f"Invalid V900 {layout} GEMM dimensions {w.shape} and {x.shape}")
    # Match TE's dense output shape, flattening only the matrix views passed to RTC.
    shape = (m, n) if transb else (*x.shape[:-1], n)
    if out is not None:
        if not _plain(out):
            return None
        # Earlier V900 MXFP8 callers could supply an explicitly flattened buffer.
        if mx and out.shape == (m, n):
            shape = (m, n)
        if out.device != x.device or not out.is_contiguous() or out.shape != shape:
            raise ValueError(f"Expected a contiguous output of shape {shape} on {x.device}")
        if dtype is not None and dtype != out.dtype:
            raise ValueError("Output dtype does not match out_dtype")
        dtype = out.dtype
    elif beta:
        raise ValueError("Accumulation requires an output buffer")
    dtype = dtype or torch.bfloat16
    if mx:
        if dtype not in (torch.bfloat16, torch.float16, torch.float32) or n % 2:
            raise ValueError("Unsupported output type or width for V900 MXFP8 RTC")
    elif (
        dtype not in (torch.bfloat16, torch.float32)
        or any(not t.is_contiguous() or t.size(-1) % 8 or t.data_ptr() % 16 for t in (w, x))
        or n % 8
    ):
        return None

    if out is None:
        out = torch.empty(shape, dtype=dtype, device=x.device)
    if not m or not n:
        return out
    if not k:
        return out.mul_(beta) if beta else out.zero_()
    # The list epilogue supports unit alpha and beta in {0,1}. For other scales
    # (or an offset output view) accumulate in FP32 and cast once at the end.
    direct = alpha == 1 and beta in (0, 1) and out.data_ptr() % 16 == 0
    dst = out.view(m, n) if direct else torch.empty((m, n), dtype=torch.float32, device=x.device)
    general_grouped_gemm(
        [a if w.ndim == 2 else a.view((wr, wc))],
        [b if x.ndim == 2 else b.view((xr, xc))],
        [dst],
        [None],
        dst.dtype,
        layout=layout,
        m_splits=[xr],
        grad=grad,
        accumulate=direct and bool(beta),
    )
    if not direct:
        dst.mul_(alpha)
        if beta:
            dst.add_(out.view(m, n), alpha=beta)
        out.copy_(dst.view(shape))
    return out


def mx_storage(data, scales, groups, shape, *, first_dims=None, last_dims=None):
    """Wrap a private RTC operand whose scales were written in GEMM order."""
    from ..tensor.mxfp8_tensor import MXFP8Quantizer
    from ..tensor.storage.grouped_tensor_storage import GroupedTensorStorage

    q = MXFP8Quantizer(tex.DType.kFloat8E4M3, rowwise=True, columnwise=False)
    q.optimize_for_gemm = True
    return GroupedTensorStorage(
        shape,
        torch.bfloat16,
        num_tensors=groups,
        quantizer=q,
        data=data,
        scale_inv=scales,
        with_gemm_swizzled_scales=True,
        first_dims=first_dims,
        last_dims=last_dims,
    )


def _quant(x, both):
    from ..tensor.mxfp8_tensor import MXFP8Quantizer

    return MXFP8Quantizer(tex.DType.kFloat8E4M3, rowwise=True, columnwise=both)(x.contiguous())


class _Projection(torch.autograd.Function):
    """A group of the V4.1 output projection for TE builds without BatchedLinear."""

    @staticmethod
    def forward(ctx, x, w, mxfp8):
        from .gemm import general_gemm

        ctx.mxfp8 = mxfp8
        x, w = (_quant(x, True), _quant(w, True)) if mxfp8 else (x.contiguous(), w.contiguous())
        ctx.save_for_backward(x, w)
        return general_gemm(w, x, out_dtype=x.dtype)[0]

    @staticmethod
    def backward(ctx, dy):
        from .gemm import general_gemm

        x, w = ctx.saved_tensors
        g = _quant(dy, True) if ctx.mxfp8 else dy.contiguous()
        dx = general_gemm(w, g, layout="NN", out_dtype=dy.dtype, grad=True)[0]
        dw = general_gemm(x, g, layout="NT", out_dtype=dy.dtype, grad=True)[0]
        return dx, dw, None


def has_main_grad(w):
    """Opt in only for MCore-owned FP32 accumulation buffers on V900."""
    if os.getenv("NVTE_V900_MAIN_GRAD") != "1" or not hasattr(w, "grad_added_to_main_grad"):
        return False
    dst = getattr(w, "main_grad", None)
    return (
        w.requires_grad
        and w.dtype == torch.bfloat16
        and not getattr(w, "zero_out_wgrad", False)
        and not getattr(w, "overwrite_main_grad", False)
        and isinstance(dst, torch.Tensor)
        and dst.dtype == torch.float32
        and w.shape == dst.shape
        and dst.device == w.device
        and dst.is_contiguous()
        and dst.data_ptr() % 16 == 0
        and is_enabled(w.device)
        and not torch.cuda.is_current_stream_capturing()
    )


def mark_accumulated(w):
    """MCore's overlap hook needs a grad, but skips the add for marked weights."""
    from ..module.base import get_dummy_wgrad

    w.grad_added_to_main_grad = True
    return get_dummy_wgrad(list(w.shape), w.dtype)


def _project_tn(a, b, groups, m, n, k, out=None):
    from ..tensor.storage.grouped_tensor_storage import GroupedTensorStorage
    from .gemm import general_grouped_gemm_for_grouped_tensor

    accumulate = out is not None
    if not accumulate:
        out = torch.empty((groups, m, n), device=a[0].device, dtype=torch.bfloat16)
    target = GroupedTensorStorage(
        (groups * m, n), out.dtype, num_tensors=groups, data=out.flatten()
    )
    general_grouped_gemm_for_grouped_tensor(
        mx_storage(*a, groups, (groups * n, k)),
        mx_storage(*b, groups, (groups * m, k)),
        target,
        layout="TN",
        accumulate=accumulate,
    )
    return out


class _PackedProjection(torch.autograd.Function):
    """Run all output groups together, retaining only the two backward operands."""

    @staticmethod
    def forward(ctx, x, weight):
        groups, k = x.shape[-2:]
        m, n = x.numel() // (groups * k), weight.size(0) // groups
        a, at, sa, sat = tex._v900_mxfp8_quantize_transpose(x.view(m, groups, k).transpose(0, 1))
        w, wt, sw, swt = tex._v900_mxfp8_quantize_transpose(weight.view(groups, n, k))
        ctx.save_for_backward(at, sat, wt, swt, weight if has_main_grad(weight) else None)
        ctx.shape = x.shape
        out = _project_tn((w, sw), (a, sa), groups, m, n, k)
        return out.transpose(0, 1).contiguous().view(*x.shape[:-1], n)

    @staticmethod
    def backward(ctx, dy):
        at, sat, wt, swt, weight = ctx.saved_tensors
        groups, k = ctx.shape[-2:]
        m, n = math.prod(ctx.shape[:-2]), dy.size(-1)
        grad = dy.reshape(m, groups, n).transpose(0, 1)
        if (
            not (grad.is_contiguous() or grad.transpose(0, 1).is_contiguous())
            or grad.data_ptr() % 16
        ):
            grad = grad.clone(memory_format=torch.contiguous_format)
        g, gt, sg, sgt = tex._v900_mxfp8_quantize_transpose(grad)
        dx = _project_tn((wt, swt), (g, sg), groups, m, k, n)
        dst = weight.main_grad if weight is not None else None
        dw = _project_tn((at, sat), (gt, sgt), groups, n, k, m, dst)
        if weight is not None:
            dw = mark_accumulated(weight)
        return dx.transpose(0, 1).contiguous().view(ctx.shape), dw.view(groups * n, k)


def grouped_projection(x, weight, *, mxfp8):
    """Retain the flat optimizer parameter and split the views by projection group."""
    groups, width = x.shape[-2:]
    if (
        mxfp8
        and os.getenv("NVTE_V900_MX_PACKED_PROJECTION", "1") != "0"
        and hasattr(tex, "_v900_mxfp8_quantize_transpose")
        and 0 < groups <= 65535
        and weight.ndim == 2
        and weight.size(1) == width
        and 0 < weight.size(0)
        and weight.size(0) % (128 * groups) == 0
        and width > 0
        and width % 128 == 0
        and x.device == weight.device
        and is_enabled(x.device)
        and not torch.cuda.is_current_stream_capturing()
        and all(
            t.dtype == torch.bfloat16 and t.is_contiguous() and t.data_ptr() % 16 == 0
            for t in (x, weight)
        )
    ):
        m, n = math.prod(x.shape[:-2]), weight.size(0) // groups
        if (
            0 < m
            and m % 128 == 0
            and max(m, n) <= 65535 * 32
            and max(x.numel(), weight.numel(), m * groups * n) <= 2147483647
        ):
            return _PackedProjection.apply(x, weight)
    xs = x.reshape(-1, groups, width).unbind(1)
    ws = weight.view(groups, -1, width).unbind(0)
    ys = [_Projection.apply(a, b, mxfp8) for a, b in zip(xs, ws, strict=True)]
    return torch.stack(ys, dim=1).view(*x.shape[:-1], -1)


@torch.no_grad()
def indexer_scores(q, k, scaled_weights):
    """Score the SBHD selection path in MXFP8 without changing the KL backward."""
    from .gemm import general_gemm

    s, b, h, d = q.shape
    if k.shape[1:] != (b, d) or d % 32:
        raise ValueError("Expected SBHD queries and TBD keys with D divisible by 32")
    outputs = []
    for batch in range(b):
        x = q[:, batch].reshape(s * h, d)
        y = k[:, batch]
        qx = _quant(torch.nn.functional.pad(x, (0, 0, 0, -x.size(0) % 32)), False)
        qk = _quant(torch.nn.functional.pad(y, (0, 0, 0, -y.size(0) % 32)), False)
        dots = general_gemm(qk, qx, out_dtype=torch.float32)[0][: s * h, : y.size(0)]
        dots = dots.view(s, h, y.size(0))
        if (
            os.getenv("NVTE_V900_INDEXER") == "1"
            and h == 32
            and y.size(0) in (2048, 4096)
            and scaled_weights.dtype == torch.float32
            and is_enabled(x.device)
        ):
            from .v900_indexer import reduce_scores

            scores = reduce_scores(dots, scaled_weights[:, batch])
            if b == 1:
                return scores.unsqueeze(0)
            outputs.append(scores)
        else:
            outputs.append((dots.relu_() * scaled_weights[:, batch, :, None]).sum(dim=1))
    return torch.stack(outputs)
