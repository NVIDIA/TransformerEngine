# Copyright (c) 2026, Alibaba Group.
# SPDX-License-Identifier: Apache-2.0
"""Dense GEMM dispatch to DeepGEMM.

The hook receives the raw operands of ``general_gemm`` before TE unwraps
quantized storages, so MXFP8 scale tensors are still available. Anything that
does not match the contract below returns ``None`` and the caller proceeds with
the native TE path.

TE layout -> canonical DeepGEMM operation
-----------------------------------------
* ``layout="TN"`` (fprop)             -> ``nt``: ``B @ A.T``
* ``layout="NN"`` + ``grad`` (dgrad)  -> ``tn``: ``(B.T).T @ A``
* ``layout="NT"`` + ``grad`` (wgrad)  -> ``tn``: ``B.T @ A``

For MXFP8 the operand usage follows TE's ``_unwrap_tensor`` rule (A rowwise if
``transa`` else columnwise; B columnwise if ``transb`` else rowwise) and all
layouts are normalized to ``op="nt"`` with explicit operands.

Operands may have leading dimensions; TE folds them with
``flat_2d_dims = (prod(shape[:-1]), shape[-1])``. The row-major output shape is
``(n, m)`` for ``transb=True`` and ``(*B.shape[:-1], m)`` otherwise, where
``m = A0 if transa else A1`` and ``n = B1 if transb else B0`` on the folded
2-D shapes.

Backend-specific capabilities live in ``backends/``; this module only performs
the shared contract checks and operand normalization.

Diagnostics:
* ``NVTE_DEEPGEMM_DEBUG=1`` prints each rejected call reason once.
* ``NVTE_DEEPGEMM_MISSING_REPORT=<path>`` writes rank 0's rejected-call
  signatures and counts (JSON) on exit.
* ``NVTE_DEEPGEMM_STRICT=1`` raises ``RuntimeError`` with the call signature
  instead of falling back (the missing report is flushed before raising).
"""

import atexit
import json
import os

import torch

from . import env
from .availability import backend
from .scale_layout import (
    MXFP8_BLOCK,
    columnwise_scales_to_compact,
    dense_columnwise_prepacked,
    dense_rowwise_prepacked,
    packed_scales_int32,
)

_MXFP8_DTYPE = torch.float8_e4m3fn
_WARNED = set()

# Simple hit counters for tests and debugging.
STATS = {"bf16": 0, "mxfp8": 0}
# Aggregated rejected calls: key -> {"reason", "signature", "count"}.
MISSING = {}


def _dump_missing() -> None:
    path = env.missing_report_path()
    if not path or os.environ.get("RANK", "0") != "0":
        return
    payload = {
        "hits": dict(STATS),
        "missing_total": sum(entry["count"] for entry in MISSING.values()),
        "missing": list(MISSING.values()),
    }
    parent = os.path.dirname(os.path.abspath(path))
    os.makedirs(parent, exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False, default=str)
    os.replace(tmp, path)


if env.stats_enabled():
    atexit.register(lambda: print(f"[NVTE deepgemm] hit stats: {STATS}", flush=True))
if env.missing_report_path():
    atexit.register(_dump_missing)


def _warn(reason: str) -> None:
    if env.debug() and reason not in _WARNED:
        _WARNED.add(reason)
        print(f"[NVTE deepgemm] fallback: {reason}", flush=True)


def _is_mxfp8(x) -> bool:
    return hasattr(x, "_rowwise_data") and hasattr(x, "_rowwise_scale_inv")


def _shape(x):
    shape = getattr(x, "shape", None)
    if shape is None and _is_mxfp8(x):
        shape = x._rowwise_data.shape
    return tuple(shape) if shape is not None else None


def _device(x):
    device = getattr(x, "device", None)
    if device is None and _is_mxfp8(x):
        device = x._rowwise_data.device
    return device


def _flat2d_dims(shape):
    rows = 1
    for dim in shape[:-1]:
        rows *= dim
    return rows, shape[-1]


def _flat2d(x, shape):
    if len(shape) == 2:
        return x
    rows, cols = _flat2d_dims(shape)
    return x.reshape(rows, cols)


def _mxfp8_swizzled(x) -> bool:
    meta = getattr(x, "get_metadata", None)
    if callable(meta):
        try:
            return bool(meta().get("with_gemm_swizzled_scales", False))
        except Exception:
            return True
    return False


def _mxfp8_operand(x, usage: str, prepack: bool = False):
    """Return DeepGEMM ``(data, packed_scale)`` for an MXFP8 storage operand.

    ``rowwise`` serves the tensor as-is (``[rows, cols]``); ``columnwise``
    serves its transposed view (``[cols, rows]``), matching TE's operand
    selection in ``general_gemm``. On PPU DeepGEMM (``prepack=True``), TE's
    E8M0 scales are passed as PPU prepacked UE8M0 int32 instead of being
    unpacked and repacked by DeepGEMM.
    """
    shape = getattr(x, "shape", None)
    if shape is None:
        shape = x.size()
    shape = tuple(shape)
    if len(shape) < 2:
        raise ValueError("MXFP8 operands must have at least 2 dims")
    rows, cols = _flat2d_dims(shape)
    if rows % MXFP8_BLOCK != 0 or cols % MXFP8_BLOCK != 0:
        raise ValueError("MXFP8 operands require 32-aligned dimensions")
    swizzled = _mxfp8_swizzled(x)
    if usage == "rowwise":
        data = x._rowwise_data
        scale_inv = x._rowwise_scale_inv
        if data is None or scale_inv is None:
            raise ValueError("missing MXFP8 rowwise data or scales")
        if data.dtype != torch.uint8 or not data.is_contiguous():
            raise ValueError("MXFP8 rowwise data must be contiguous uint8")
        data_2d = _flat2d(data, tuple(data.shape))
        if prepack:
            scale = dense_rowwise_prepacked(scale_inv, rows, cols, swizzled)
            if scale is None:
                raise ValueError("cannot prepack TE rowwise MXFP8 scales")
            return data_2d.view(_MXFP8_DTYPE), scale
        return data_2d.view(_MXFP8_DTYPE), packed_scales_int32(scale_inv, rows, cols, swizzled)
    if usage == "columnwise":
        data = x._columnwise_data
        scale_inv = x._columnwise_scale_inv
        if data is None or scale_inv is None:
            raise ValueError("missing MXFP8 columnwise data or scales")
        if data.dtype != torch.uint8 or not data.is_contiguous():
            raise ValueError("MXFP8 columnwise data must be contiguous uint8")
        data_2d = _flat2d(data, tuple(data.shape)).view(_MXFP8_DTYPE)
        if prepack:
            scale = dense_columnwise_prepacked(scale_inv, rows, cols, swizzled)
            if scale is None:
                raise ValueError("cannot prepack TE columnwise MXFP8 scales")
            return data_2d.transpose(0, 1), scale
        compact = columnwise_scales_to_compact(scale_inv, rows, cols, swizzled)
        scale = packed_scales_int32(
            compact.transpose(0, 1).contiguous(), rows=cols, k=rows, swizzled=False
        )
        return data_2d.transpose(0, 1), scale
    raise ValueError(f"unknown MXFP8 usage: {usage!r}")


def _kind(x) -> str:
    if _is_mxfp8(x):
        return "mxfp8"
    if isinstance(x, torch.Tensor):
        return str(x.dtype).replace("torch.", "")
    return type(x).__name__


def _signature(A, B, out_dtype, layout, grad, accumulate, alpha, bias, gelu, qp, ub, extra, bulk):
    def shp(x):
        s = _shape(x)
        return list(s) if s is not None else None

    return {
        "layout": layout,
        "grad": bool(grad),
        "accumulate": bool(accumulate),
        "alpha": float(alpha) if isinstance(alpha, (int, float)) else str(alpha),
        "bias": None
        if bias is None
        else {
            "shape": list(getattr(bias, "shape", [])),
            "dtype": str(getattr(bias, "dtype", None)).replace("torch.", ""),
        },
        "gelu": bool(gelu),
        "output_quantizer": None if qp is None else type(qp).__name__,
        "A": {"kind": _kind(A), "shape": shp(A)},
        "B": {"kind": _kind(B), "shape": shp(B)},
        "out_dtype": None if out_dtype is None else str(out_dtype).replace("torch.", ""),
        "ub": ub is not None,
        "extra_output": extra is not None,
        "bulk_overlap": bool(bulk),
    }


def _reject(reason: str, sig) -> None:
    key = json.dumps([reason, sig], sort_keys=True, default=str)
    entry = MISSING.get(key)
    if entry is None:
        MISSING[key] = entry = {"reason": reason, "signature": sig, "count": 0}
    entry["count"] += 1
    _warn(f"{reason} :: {json.dumps(sig, sort_keys=True, default=str)}")
    if env.strict():
        _dump_missing()
        raise RuntimeError(
            "[NVTE deepgemm][strict] unsupported GEMM call: "
            f"reason={reason} signature={json.dumps(sig, sort_keys=True, default=str)}"
        )
    return None


def try_gemm(
    A,
    B,
    out,
    out_dtype,
    quantization_params,
    gelu,
    gelu_in,
    alpha,
    beta,
    accumulate,
    layout,
    bias,
    grad,
    ub,
    extra_output,
    bulk_overlap,
):
    """Attempt a DeepGEMM launch; return TE's 4-tuple or ``None``."""
    if not env.enabled():
        return None
    sig = _signature(
        A, B, out_dtype, layout, grad, accumulate, alpha, bias, gelu,
        quantization_params, ub, extra_output, bulk_overlap,
    )
    if ub is not None or extra_output is not None or bulk_overlap:
        return _reject("userbuffers/extra_output/bulk_overlap", sig)
    if gelu or bias is not None or quantization_params is not None:
        return _reject("epilogue (gelu/bias/output-quant)", sig)
    if alpha != 1.0:
        return _reject(f"alpha={alpha}", sig)
    if beta is not None and ((not accumulate and beta != 0.0) or (accumulate and beta != 1.0)):
        return _reject(f"beta={beta} accumulate={accumulate}", sig)
    if (layout, bool(grad)) not in (("TN", False), ("NN", True), ("NT", True)):
        return _reject(f"layout/grad ({layout}, {grad})", sig)

    shape_a, shape_b = _shape(A), _shape(B)
    if shape_a is None or shape_b is None or min(len(shape_a), len(shape_b)) < 2:
        return _reject(f"shape ({shape_a}, {shape_b})", sig)

    transa = layout[0] == "T"
    transb = layout[1] == "T"
    a0, a1 = _flat2d_dims(shape_a)
    b0, b1 = _flat2d_dims(shape_b)
    k = a1 if transa else a0
    m = a0 if transa else a1
    n = b1 if transb else b0
    if (b0 if transb else b1) != k or k <= 0 or m <= 0 or n <= 0:
        return _reject(f"incompatible dims a={shape_a} b={shape_b}", sig)

    out_shape = (n, m) if transb else tuple(shape_b[:-1]) + (m,)
    device = _device(A)
    if device is None or device != _device(B):
        return _reject("device mismatch", sig)
    dtype = out_dtype if out_dtype is not None else torch.bfloat16
    if dtype not in (torch.bfloat16, torch.float32):
        return _reject(f"out dtype {dtype}", sig)

    is_mxfp8 = _is_mxfp8(A) and _is_mxfp8(B)
    if is_mxfp8:
        is_bf16 = False
    else:
        is_bf16 = (
            isinstance(A, torch.Tensor)
            and isinstance(B, torch.Tensor)
            and A.dtype == torch.bfloat16
            and B.dtype == torch.bfloat16
        )
    if not is_mxfp8 and not is_bf16:
        return _reject(f"input dtype unsupported ({getattr(A, 'dtype', None)})", sig)
    if is_mxfp8 and (not env.mxfp8_enabled() or k % 32 != 0):
        return _reject("mxfp8 gate (disabled/k%32)", sig)
    if is_bf16 and not env.bf16_enabled():
        return _reject("bf16 disabled", sig)

    if out is None:
        out = torch.empty(out_shape, dtype=dtype, device=device)
    elif (
        tuple(out.shape) != out_shape
        or not out.is_contiguous()
        or out.device != device
    ):
        return _reject(
            f"out mismatch shape={tuple(out.shape)} want={out_shape} contig={out.is_contiguous()}",
            sig,
        )

    bk = backend()
    if bk is None:
        return _reject("backend unavailable", sig)

    dtype_name = "mxfp8" if is_mxfp8 else "bf16"
    try:
        out_2d = out.reshape(n, m)
        if is_bf16:
            a_2d = _flat2d(A, shape_a)
            b_2d = _flat2d(B, shape_b)
            if layout == "TN":
                op, lhs, rhs = "nt", b_2d, a_2d
            elif layout == "NN":
                op, lhs, rhs = "tn", b_2d.transpose(0, 1), a_2d
            else:  # NT
                op, lhs, rhs = "tn", b_2d, a_2d
            if not bk.supports(op=op, dtype=dtype_name, grad=bool(grad)):
                return _reject(f"{bk.name} does not support op={op} dtype={dtype_name} grad={grad}", sig)
            bk.gemm(op=op, dtype=dtype_name, a=lhs, b=rhs, out=out_2d, accumulate=accumulate)
        else:
            op = "nt"
            if not bk.supports(op=op, dtype=dtype_name, grad=bool(grad)):
                return _reject(f"{bk.name} does not support op={op} dtype={dtype_name} grad={grad}", sig)
            usage_a = "rowwise" if transa else "columnwise"
            usage_b = "columnwise" if transb else "rowwise"
            prepack = bool(getattr(bk, "prepacked_te_scales", lambda: False)())
            a_data, a_scale = _mxfp8_operand(B, usage_b, prepack)
            b_data, b_scale = _mxfp8_operand(A, usage_a, prepack)
            bk.gemm(
                op=op,
                dtype=dtype_name,
                a=(a_data, a_scale),
                b=(b_data, b_scale),
                out=out_2d,
                accumulate=accumulate,
            )
    except Exception as exc:  # fall back on any shape/layout/kernel mismatch
        return _reject(f"{type(exc).__name__}: {exc}", sig)

    STATS[dtype_name] += 1
    op_key = f"{dtype_name}_{op}"
    STATS[op_key] = STATS.get(op_key, 0) + 1
    return out, None, None, None
