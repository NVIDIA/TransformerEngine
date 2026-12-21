# Copyright (c) 2026, Alibaba Group.
# SPDX-License-Identifier: Apache-2.0
"""Optional DeepGEMM backend for TE grouped-tensor GEMMs.

Hooks ``general_grouped_gemm_for_grouped_tensor`` and serves both operand
representations used by TE's grouped-tensor path:

* ``GroupedTensorStorage`` (packed contiguous buffer + per-group first dims)
* per-expert lists (discrete weights in fprop/dgrad, discrete wgrad outputs)

Layout mapping (TE layout -> DeepGEMM grouped kernel):

* ``TN`` (fprop): ``m_grouped_*_gemm_nt_contiguous``
* ``NN`` (dgrad): ``m_grouped_*_gemm_nn_contiguous``
* ``NT`` (wgrad): ``k_grouped_*_gemm_tn_contiguous`` (supports accumulate)

MXFP8 weights are accepted from both per-expert MXFP8 tensors (discrete
weights) and grouped MXFP8 storages. On DeepGEMM-for-sail (PPU), TE's swizzled
E8M0 uint8 scales are passed directly as prepacked UE8M0 int32; compact scales
are packed with one whole-buffer permutation. Other backends receive FP32
powers of two so DeepGEMM performs UE8M0 packing itself.
"""

import atexit

import torch

from . import dispatch as _dispatch
from . import env
from .availability import backend
from .scale_layout import (
    MXFP8_BLOCK,
    columnwise_scales_to_compact,
    dense_columnwise_prepacked,
    dense_rowwise_prepacked,
    grouped_activation_columnwise_prepacked,
    grouped_activation_columnwise_prepacked_parts,
    grouped_activation_rowwise_prepacked,
    grouped_weights_columnwise_prepacked,
    grouped_weights_rowwise_prepacked,
    unswizzle_128x4,
)

_GROUPED_STATS = {"bf16": 0, "mxfp8": 0}
_ROWS_CACHE = {}
_PSUM_CACHE = {}
_CACHE_LIMIT = 128


def _cache_store(cache, key, value):
    if len(cache) >= _CACHE_LIMIT:
        cache.clear()
    cache[key] = value


def _print_stats():
    if _GROUPED_STATS["bf16"] or _GROUPED_STATS["mxfp8"]:
        print(f"[NVTE deepgemm] grouped hit stats: {_GROUPED_STATS}", flush=True)


if env.stats_enabled():
    atexit.register(_print_stats)


class _Rejected(Exception):
    """Internal control-flow signal after a grouped call was recorded as unsupported."""


def grouped_path_supported(recipe, dtype) -> bool:
    """Whether DeepGEMM can replace TE's native grouped-tensor GEMM path.

    TE's own gate requires cuBLASLt 13.3+ for grouped GEMM. When DeepGEMM
    serves all three layouts, the caller may opt in with
    ``NVTE_DEEPGEMM_GROUPED_FORCE_PATH=1``.
    """
    if not (env.enabled() and env.grouped_enabled() and env.grouped_force_path()):
        return False
    if dtype != torch.bfloat16:
        return False
    if recipe is not None and not recipe.mxfp8():
        return False
    bk = backend()
    if bk is None:
        return False
    dtype_name = "mxfp8" if recipe is not None else "bf16"
    return all(
        bk.supports_grouped(layout=layout, dtype=dtype_name)
        for layout in ("TN", "NN", "NT")
    )


def _reject(reason: str, sig) -> None:
    _dispatch._reject(f"grouped: {reason}", sig)
    raise _Rejected()


def _is_grouped(x) -> bool:
    return hasattr(x, "num_tensors") and hasattr(x, "logical_shape")


def _is_seq(x) -> bool:
    return isinstance(x, (list, tuple))


def _kind(x) -> str:
    if _is_seq(x):
        e = x[0] if x else None
        return f"list[{_kind(e) if e is not None else 'empty'}]"
    if _is_grouped(x):
        rw = getattr(x, "rowwise_data", None)
        cw = getattr(x, "columnwise_data", None)
        d = rw if rw is not None else cw
        if d is None:
            return f"grouped({x.num_tensors})"
        if d.dtype == torch.uint8:
            return f"grouped_mxfp8({x.num_tensors})"
        return f"grouped_{str(d.dtype).replace('torch.', '')}({x.num_tensors})"
    if "MXFP8" in type(x).__name__:
        return f"mxfp8({type(x).__name__})"
    if isinstance(x, torch.Tensor):
        return str(x.dtype).replace("torch.", "")
    return type(x).__name__


def _sig(A, B, out, layout, accumulate, bias, alpha, beta) -> dict:
    def desc(x):
        if _is_seq(x):
            return {"kind": _kind(x), "len": len(x)}
        if _is_grouped(x):
            fd = getattr(x, "first_dims", None)
            info = {"kind": _kind(x), "shape": list(x.logical_shape)}
            if fd is not None:
                info["first_dims"] = {"present": True, "numel": int(fd.numel())}
            return info
        return {"kind": _kind(x), "shape": list(getattr(x, "shape", []) or [])}

    return {
        "interface": "general_grouped_gemm_for_grouped_tensor",
        "layout": layout,
        "accumulate": bool(accumulate),
        "bias": bias is not None,
        "alpha": alpha is not None,
        "beta": beta is not None,
        "A": desc(A),
        "B": desc(B),
        "out": desc(out),
    }


def _num_groups(x, name, sig):
    if _is_seq(x):
        return len(x)
    if _is_grouped(x):
        return int(x.num_tensors)
    _reject(f"{name} is not grouped or a list", sig)
    return None


def _grouped_rows(x, sig):
    g = int(x.num_tensors)
    shape = tuple(x.logical_shape)
    if len(shape) != 2:
        _reject(f"grouped operand must be 2-D logical shape, got {shape}", sig)
        return g, None, None
    last = int(shape[1])
    tensor_shapes = getattr(x, "tensor_shapes", None)
    first_dims = getattr(x, "first_dims", None)
    if tensor_shapes is not None and len(tensor_shapes) == g:
        rows = [int(shape[0]) for shape in tensor_shapes]
    elif first_dims is not None:
        key = id(first_dims)
        version = getattr(first_dims, "_version", None)
        cached = _ROWS_CACHE.get(key)
        if (
            cached is not None
            and cached[0] is first_dims
            and cached[1] == version
            and cached[2] == first_dims.numel()
        ):
            rows = cached[3]
        else:
            rows = [int(v) for v in first_dims.detach().cpu().tolist()]
            _cache_store(_ROWS_CACHE, key, (first_dims, version, first_dims.numel(), rows))
    else:
        if shape[0] % g != 0:
            _reject(f"uniform grouped shape {shape} not divisible by groups={g}", sig)
            return g, None, None
        rows = [int(shape[0] // g)] * g
    return g, rows, last


def _seq_rows(x, sig):
    g = len(x)
    rows, lasts = [], []
    for i, t in enumerate(x):
        shape = tuple(getattr(t, "shape", ()) or ())
        if len(shape) != 2:
            d = _data_tensor(t)
            shape = tuple(d.shape) if d is not None else ()
        if len(shape) != 2:
            _reject(f"list operand element {i} must be 2-D, got {shape}", sig)
            return g, None, None
        rows.append(int(shape[0]))
        lasts.append(int(shape[1]))
    if any(v != lasts[0] for v in lasts):
        _reject(f"list operand has non-uniform last dim {lasts}", sig)
        return g, None, None
    return g, rows, lasts[0]


def _row_data(x, columnwise: bool):
    names = (
        ("_columnwise_data", "columnwise_data")
        if columnwise
        else ("_rowwise_data", "rowwise_data")
    )
    for name in names:
        d = getattr(x, name, None)
        if d is not None:
            return d
    return None


def _data_tensor(x):
    if _is_grouped(x):
        d = _row_data(x, columnwise=False)
        if d is None:
            d = _row_data(x, columnwise=True)
        return d
    d = _row_data(x, columnwise=False)
    if d is not None:
        return d
    d = _row_data(x, columnwise=True)
    if d is not None:
        return d
    if isinstance(x, torch.Tensor):
        return x
    return None


def _device_of(x):
    if _is_seq(x):
        return _device_of(x[0]) if x else None
    d = _data_tensor(x)
    if d is not None:
        return d.device
    fd = getattr(x, "first_dims", None)
    return fd.device if fd is not None else None


def _is_mxfp8_operand(x) -> bool:
    if _is_seq(x):
        return bool(x) and _is_mxfp8_operand(x[0])
    if _is_grouped(x):
        q = getattr(x, "quantizer", None)
        if q is not None:
            return type(q).__name__ == "MXFP8Quantizer"
        if "MXFP8" in type(x).__name__:
            return True
        sf = getattr(x, "scale_inv", None)
        if sf is None:
            sf = getattr(x, "columnwise_scale_inv", None)
        return sf is not None and sf.dtype == torch.uint8 and getattr(x, "fake_dtype", None) != torch.float32
    if "MXFP8" in type(x).__name__:
        return True
    return False


def _is_bf16_operand(x) -> bool:
    if _is_seq(x):
        return bool(x) and all(_is_bf16_operand(t) for t in x)
    if _is_grouped(x):
        d = getattr(x, "rowwise_data", None)
        if d is None:
            d = getattr(x, "columnwise_data", None)
        return d is not None and d.dtype == torch.bfloat16
    return isinstance(x, torch.Tensor) and x.dtype == torch.bfloat16


def _swizzled(x) -> bool:
    flag = getattr(x, "_with_gemm_swizzled_scales", None)
    meta = getattr(x, "get_metadata", None)
    if callable(meta):
        try:
            flag = meta().get("with_gemm_swizzled_scales", flag)
        except Exception:
            pass
    return bool(flag)


def _scale_attr(x, columnwise: bool):
    names = (
        ("_columnwise_scale_inv", "columnwise_scale_inv")
        if columnwise
        else ("_rowwise_scale_inv", "rowwise_scale_inv", "scale_inv")
    )
    for n in names:
        v = getattr(x, n, None)
        if v is not None:
            return v
    return None


def _round_up(v: int, m: int) -> int:
    return ((v + m - 1) // m) * m


def _to_fp32_pow2(u8: torch.Tensor) -> torch.Tensor:
    """Unpack E8M0 bytes to FP32 powers of two for DeepGEMM's scale packer.

    TE emits byte 0 (2^-127, a float32 subnormal) for all-zero padding rows and
    byte 255 for NaN. DeepGEMM's FP32 -> UE8M0 pack kernel faults on those
    values, so clamp them into the normal E8M0 range; the corresponding data is
    zero (or already non-finite) either way.
    """
    safe = u8.clone()
    safe = torch.where(safe == 0, torch.ones_like(safe), safe)
    safe = torch.where(safe == 255, torch.full_like(safe, 127), safe)
    return torch.pow(2.0, safe.to(torch.int32).to(torch.float32) - 127.0)


def _rowwise_group_scales(sf_flat: torch.Tensor, rows: list, k: int, swizzled: bool, sig):
    """Split flat TE rowwise E8M0 scales into per-group FP32 [rows_i, k/32]."""
    kb = (k + MXFP8_BLOCK - 1) // MXFP8_BLOCK
    padded_kb = _round_up(kb, 4)
    out = []
    off = 0
    for i, r in enumerate(rows):
        padded_r = _round_up(r, 128)
        numel = padded_r * padded_kb
        if sf_flat.numel() < off + numel:
            _reject(
                f"rowwise scale buffer too small at group {i}: need {off + numel}, "
                f"have {sf_flat.numel()}",
                sig,
            )
            return None
        chunk = sf_flat[off: off + numel]
        if swizzled:
            unswizzled = unswizzle_128x4(chunk, r, k)
        else:
            unswizzled = chunk.reshape(padded_r, padded_kb)[:r, :kb]
        out.append(_to_fp32_pow2(unswizzled).contiguous())
        off += numel
    return (
        torch.cat(out, dim=0)
        if out
        else torch.empty((0, kb), dtype=torch.float32, device=sf_flat.device)
    )


def _columnwise_group_scales(sf_flat: torch.Tensor, rows: list, k: int, swizzled: bool, sig):
    """Split flat TE columnwise E8M0 scales into per-group FP32 [rows_i/32, k]."""
    out = []
    off = 0
    for i, r in enumerate(rows):
        n_blocks = (r + MXFP8_BLOCK - 1) // MXFP8_BLOCK
        padded_blocks = _round_up(n_blocks, 4)
        padded_k = _round_up(k, 128)
        numel = padded_blocks * padded_k
        if sf_flat.numel() < off + numel:
            _reject(
                f"columnwise scale buffer too small at group {i}: need {off + numel}, "
                f"have {sf_flat.numel()}",
                sig,
            )
            return None
        chunk = sf_flat[off: off + numel].reshape(padded_blocks, padded_k)
        compact = columnwise_scales_to_compact(chunk, r, k, swizzled)
        out.append(_to_fp32_pow2(compact).contiguous())
        off += numel
    return (
        torch.cat(out, dim=0)
        if out
        else torch.empty((0, k), dtype=torch.float32, device=sf_flat.device)
    )


def _per_tensor_row_scales(t, rows: int, k: int, sig, prepack: bool = False):
    sf = _scale_attr(t, columnwise=False)
    if sf is None:
        _reject("missing MXFP8 rowwise scales", sig)
        return None
    swizzled = _swizzled(t)
    if prepack:
        prepacked = dense_rowwise_prepacked(sf, rows, k, swizzled)
        if prepacked is not None:
            return prepacked
    return _rowwise_group_scales(sf.reshape(-1), [rows], k, swizzled, sig)


def _per_tensor_col_scales(t, rows: int, k: int, sig, prepack: bool = False):
    sf = _scale_attr(t, columnwise=True)
    if sf is None:
        _reject("missing MXFP8 columnwise scales", sig)
        return None
    swizzled = _swizzled(t)
    if prepack and sf.dim() == 2:
        prepacked = dense_columnwise_prepacked(sf, rows, k, swizzled)
        if prepacked is not None:
            return prepacked
    if sf.dim() == 2:
        compact = columnwise_scales_to_compact(sf, rows, k, swizzled)
        return _to_fp32_pow2(compact).contiguous()
    return _columnwise_group_scales(sf.reshape(-1), [rows], k, swizzled, sig)


def _per_tensor_list_scales(x, rows, k, sig, *, columnwise, prepack):
    fn = _per_tensor_col_scales if columnwise else _per_tensor_row_scales
    if prepack:
        scales = []
        for i, t in enumerate(x):
            sf = fn(t, rows[i], k, sig, True)
            if sf is None:
                return None
            if sf.dtype != torch.int32:
                scales = None
                break
            scales.append(sf)
        if scales is not None:
            return scales
    scales = []
    for i, t in enumerate(x):
        sf = fn(t, rows[i], k, sig, False)
        if sf is None:
            return None
        scales.append(sf)
    return scales


def _extract_activation_rowwise(x, dtype: str, sig, prepack: bool = False):
    """Return (rows, last, data2d, scales2d or None)."""
    if _is_seq(x):
        _, rows, last = _seq_rows(x, sig)
        if rows is None:
            return None
        if dtype == "bf16":
            data = torch.cat([t.contiguous() for t in x], dim=0)
            return rows, last, data, None
        parts = []
        for i, t in enumerate(x):
            d = _row_data(t, columnwise=False)
            if d is None or d.dtype != torch.uint8:
                _reject(f"list operand element {i} missing uint8 rowwise data", sig)
                return None
            parts.append(d.reshape(rows[i], last))
        use_prepack = prepack and all(r % 128 == 0 for r in rows)
        scales = _per_tensor_list_scales(
            x, rows, last, sig, columnwise=False, prepack=use_prepack
        )
        if scales is None:
            return None
        data = torch.cat(parts, dim=0).view(torch.float8_e4m3fn)
        return rows, last, data, torch.cat(scales, dim=0)

    _, rows, last = _grouped_rows(x, sig)
    if rows is None:
        return None
    if dtype == "bf16":
        d = getattr(x, "rowwise_data", None)
        if d is None or d.dtype != torch.bfloat16:
            _reject("grouped operand missing bf16 rowwise data", sig)
            return None
        if not d.is_contiguous():
            _reject("grouped rowwise data must be contiguous", sig)
            return None
        return rows, last, d.reshape(-1).view(sum(rows), last), None
    d = _row_data(x, columnwise=False)
    if d is None or d.dtype != torch.uint8:
        _reject("grouped MXFP8 operand missing uint8 rowwise data", sig)
        return None
    if not d.is_contiguous():
        _reject("grouped MXFP8 rowwise data must be contiguous", sig)
        return None
    data = d.reshape(-1).view(sum(rows), last).view(torch.float8_e4m3fn)
    sf = _scale_attr(x, columnwise=False)
    if sf is None:
        _reject("grouped MXFP8 operand missing rowwise scales", sig)
        return None
    swizzled = _swizzled(x)
    if prepack:
        prepacked = grouped_activation_rowwise_prepacked(
            sf.reshape(-1), rows, last, swizzled
        )
        if prepacked is not None:
            return rows, last, data, prepacked
    scales = _rowwise_group_scales(sf.reshape(-1), rows, last, swizzled, sig)
    if scales is None:
        return None
    return rows, last, data, scales


def _extract_activation_columnwise(x, dtype: str, sig, prepack: bool = False):
    """Return (rows, last, data2d, scales2d or None).

    ``scales2d`` is compact ``[sum(rows_i / 32), last]`` FP32 for MXFP8, or a
    prepacked int32 scale tensor on PPU DeepGEMM.
    """
    if _is_seq(x):
        _, rows, last = _seq_rows(x, sig)
        if rows is None:
            return None
        if dtype == "bf16":
            data = torch.cat([t.contiguous() for t in x], dim=0)
            return rows, last, data, None
        parts = []
        for i, t in enumerate(x):
            d = _row_data(t, columnwise=True)
            if d is None or d.dtype != torch.uint8:
                _reject(f"list operand element {i} missing uint8 columnwise data", sig)
                return None
            parts.append(d.reshape(rows[i], last))
        scales = _per_tensor_list_scales(
            x, rows, last, sig, columnwise=True, prepack=prepack
        )
        if scales is None:
            return None
        data = torch.cat(parts, dim=0).view(torch.float8_e4m3fn)
        if scales and scales[0].dtype == torch.int32:
            merged = grouped_activation_columnwise_prepacked_parts(
                scales, rows, last
            )
            if merged is not None:
                return rows, last, data, merged
            scales = _per_tensor_list_scales(
                x, rows, last, sig, columnwise=True, prepack=False
            )
            if scales is None:
                return None
        return rows, last, data, torch.cat(scales, dim=0)

    _, rows, last = _grouped_rows(x, sig)
    if rows is None:
        return None
    if any(r % MXFP8_BLOCK != 0 for r in rows):
        _reject(f"columnwise operand rows not {MXFP8_BLOCK}-aligned: {rows}", sig)
        return None
    if dtype == "bf16":
        d = _row_data(x, columnwise=True)
        if d is None or d.dtype != torch.bfloat16:
            d = _row_data(x, columnwise=False)
        if d is None or d.dtype != torch.bfloat16:
            _reject("grouped operand missing bf16 columnwise data", sig)
            return None
        if not d.is_contiguous():
            _reject("grouped bf16 data must be contiguous", sig)
            return None
        return rows, last, d.reshape(-1).view(sum(rows), last), None
    d = _row_data(x, columnwise=True)
    if d is None or d.dtype != torch.uint8:
        _reject("grouped MXFP8 operand missing uint8 columnwise data", sig)
        return None
    if not d.is_contiguous():
        _reject("grouped MXFP8 columnwise data must be contiguous", sig)
        return None
    data = d.reshape(-1).view(sum(rows), last).view(torch.float8_e4m3fn)
    sf = _scale_attr(x, columnwise=True)
    if sf is None:
        _reject("grouped MXFP8 operand missing columnwise scales", sig)
        return None
    swizzled = _swizzled(x)
    if prepack:
        prepacked = grouped_activation_columnwise_prepacked(
            sf.reshape(-1), rows, last, swizzled
        )
        if prepacked is not None:
            return rows, last, data, prepacked
    scales = _columnwise_group_scales(sf.reshape(-1), rows, last, swizzled, sig)
    if scales is None:
        return None
    return rows, last, data, scales


def _weight_group_dims(x, sig):
    if _is_seq(x):
        return _seq_rows(x, sig)
    return _grouped_rows(x, sig)


def _extract_weights_rowwise(x, dtype: str, sig, prepack: bool = False):
    """Stacked weights [G, rows, last] with rowwise data/scales (TN)."""
    g, rows, last = _weight_group_dims(x, sig)
    if rows is None:
        return None
    if any(r != rows[0] for r in rows):
        _reject(f"weights require uniform rows, got {rows}", sig)
        return None
    if dtype == "bf16":
        if _is_seq(x):
            data = torch.stack([t.contiguous() for t in x], dim=0)
        else:
            d = getattr(x, "rowwise_data", None)
            if d is None or d.dtype != torch.bfloat16 or not d.is_contiguous():
                _reject("grouped weights missing contiguous bf16 rowwise data", sig)
                return None
            data = d.reshape(-1).view(g, rows[0], last)
        return rows, last, data, None
    if _is_seq(x):
        parts = []
        for i, t in enumerate(x):
            d = _row_data(t, columnwise=False)
            if d is None or d.dtype != torch.uint8:
                _reject(f"weight element {i} missing uint8 rowwise data", sig)
                return None
            parts.append(d.reshape(rows[i], last))
        scales = _per_tensor_list_scales(
            x, rows, last, sig, columnwise=False, prepack=prepack
        )
        if scales is None:
            return None
        data = torch.stack(parts, dim=0).view(torch.float8_e4m3fn)
        return rows, last, data, torch.stack(scales, dim=0)
    d = getattr(x, "rowwise_data", None)
    if d is None or d.dtype != torch.uint8 or not d.is_contiguous():
        _reject("grouped weights missing contiguous uint8 rowwise data", sig)
        return None
    data = d.reshape(-1).view(g, rows[0], last).view(torch.float8_e4m3fn)
    sf = _scale_attr(x, columnwise=False)
    if sf is None:
        _reject("grouped weights missing rowwise scales", sig)
        return None
    swizzled = _swizzled(x)
    if prepack:
        prepacked = grouped_weights_rowwise_prepacked(
            sf.reshape(-1), rows, last, swizzled
        )
        if prepacked is not None:
            return rows, last, data, prepacked
    scales = _rowwise_group_scales(sf.reshape(-1), rows, last, swizzled, sig)
    if scales is None:
        return None
    return rows, last, data, scales.view(g, rows[0], -1)


def _extract_weights_columnwise(x, dtype: str, sig, prepack: bool = False):
    """Stacked weights [G, K, N] with columnwise data/scales (NN).

    TE stores weight shape [K, N]; DeepGEMM ``m_grouped_nn`` consumes that
    shape directly and transposes internally. Columnwise scale is
    ``[G, K/32, N]`` FP32 (or prepacked int32 on PPU DeepGEMM).
    """
    g, rows, last = _weight_group_dims(x, sig)
    if rows is None:
        return None
    if any(r != rows[0] for r in rows):
        _reject(f"weights require uniform rows, got {rows}", sig)
        return None
    if dtype == "bf16":
        if _is_seq(x):
            data = torch.stack([t.contiguous() for t in x], dim=0)
        else:
            d = _row_data(x, columnwise=True)
            if d is None or d.dtype != torch.bfloat16:
                d = _row_data(x, columnwise=False)
            if d is None or d.dtype != torch.bfloat16 or not d.is_contiguous():
                _reject("grouped weights missing contiguous bf16 data", sig)
                return None
            data = d.reshape(-1).view(g, rows[0], last)
        return rows, last, data, None
    if _is_seq(x):
        parts = []
        for i, t in enumerate(x):
            d = _row_data(t, columnwise=True)
            if d is None or d.dtype != torch.uint8:
                _reject(f"weight element {i} missing uint8 columnwise data", sig)
                return None
            parts.append(d.reshape(rows[i], last))
        scales = _per_tensor_list_scales(
            x, rows, last, sig, columnwise=True, prepack=prepack
        )
        if scales is None:
            return None
        data = torch.stack(parts, dim=0).view(torch.float8_e4m3fn)
        return rows, last, data, torch.stack(scales, dim=0)
    d = getattr(x, "columnwise_data", None)
    if d is None or d.dtype != torch.uint8 or not d.is_contiguous():
        _reject("grouped weights missing contiguous uint8 columnwise data", sig)
        return None
    data = d.reshape(-1).view(g, rows[0], last).view(torch.float8_e4m3fn)
    sf = _scale_attr(x, columnwise=True)
    if sf is None:
        _reject("grouped weights missing columnwise scales", sig)
        return None
    swizzled = _swizzled(x)
    if prepack:
        prepacked = grouped_weights_columnwise_prepacked(
            sf.reshape(-1), rows, last, swizzled
        )
        if prepacked is not None:
            return rows, last, data, prepacked
    scales = _columnwise_group_scales(sf.reshape(-1), rows, last, swizzled, sig)
    if scales is None:
        return None
    return rows, last, data, scales.view(g, -1, last)


def _out_grouped_2d(out, rows: list, last: int, sig):
    if not _is_grouped(out):
        _reject("grouped output expected for TN/NN layout", sig)
        return None
    _, orows, olast = _grouped_rows(out, sig)
    if orows is None:
        return None
    if orows != rows or olast != last:
        _reject(
            f"output group geometry mismatch: got rows={orows} last={olast}, "
            f"expected rows={rows} last={last}",
            sig,
        )
        return None
    d = getattr(out, "rowwise_data", None)
    if d is None or d.dtype != torch.bfloat16:
        _reject("grouped output must be bf16 rowwise data", sig)
        return None
    if not d.is_contiguous():
        _reject("grouped output buffer must be contiguous", sig)
        return None
    return d.reshape(-1).view(sum(rows), last)


def _prepare_k_grouped_out(out, g: int, m: int, n: int, sig):
    """Return (d3d [G, m, n], writeback list or None)."""
    if _is_seq(out):
        if len(out) != g:
            _reject(f"output list length {len(out)} != groups {g}", sig)
            return None
        shapes = [tuple(t.shape) for t in out]
        if any(s != (m, n) for s in shapes):
            _reject(f"output list shapes {shapes} != expected {(m, n)}", sig)
            return None
        if any(t.dtype not in (torch.bfloat16, torch.float32) or not t.is_contiguous() for t in out):
            _reject("output list tensors must be contiguous bf16/fp32", sig)
            return None
        numel = m * n
        base = out[0]
        elem = base.element_size()
        is_packed = all(
            t.data_ptr() == base.data_ptr() + i * numel * elem for i, t in enumerate(out)
        )
        if is_packed:
            return torch.as_strided(base, (g, m, n), (numel, n, 1)), None
        buf = torch.empty((g, m, n), dtype=torch.bfloat16, device=base.device)
        for i, t in enumerate(out):
            buf[i].copy_(t)
        return buf, out
    if _is_grouped(out):
        og, orows, olast = _grouped_rows(out, sig)
        if orows is None:
            return None
        if og != g or any(r != m for r in orows) or olast != n:
            _reject(
                f"grouped output shape mismatch: groups={og} rows={orows} last={olast}, "
                f"expected groups={g} rows={m} last={n}",
                sig,
            )
            return None
        d = getattr(out, "rowwise_data", None)
        if d is None or d.dtype not in (torch.bfloat16, torch.float32) or not d.is_contiguous():
            _reject("grouped output must be contiguous bf16/fp32 rowwise data", sig)
            return None
        return d.reshape(-1).view(g, m, n), None
    _reject("unsupported output type for NT layout", sig)
    return None


def _psum_layout(rows, device):
    key = (tuple(rows), str(device))
    cached = _PSUM_CACHE.get(key)
    if cached is not None:
        return cached
    total = 0
    ends = []
    for r in rows:
        total += r
        ends.append(total)
    out = torch.tensor(ends, dtype=torch.int32, device=device).contiguous()
    _cache_store(_PSUM_CACHE, key, out)
    return out


def _check_alignment(bk, rows, sig):
    getter = getattr(bk.module, "get_mk_alignment_for_contiguous_layout", None)
    if getter is None:
        return True
    align = int(getter())
    if align > 0 and any(r % align != 0 for r in rows):
        _reject(f"grouped rows {rows} not aligned to DeepGEMM alignment {align}", sig)
        return False
    return True


def try_grouped_gemm(
    A,
    B,
    out,
    *,
    layout: str = "TN",
    accumulate: bool = False,
    use_split_accumulator: bool = False,
    bias=None,
    bias_scale=None,
    grad: bool = False,
    alpha=None,
    beta=None,
):
    """Attempt a DeepGEMM grouped-tensor launch; return ``out`` or ``None``."""
    del use_split_accumulator
    if not env.enabled() or not env.grouped_enabled():
        return None
    sig = _sig(A, B, out, layout, accumulate, bias, alpha, beta)
    try:
        return _try_grouped_gemm_impl(
            A, B, out, layout, accumulate, bias, bias_scale, grad, alpha, beta, sig
        )
    except _Rejected:
        return None
    except Exception as exc:  # fall back on any layout/shape/kernel mismatch
        if isinstance(exc, RuntimeError) and "[NVTE deepgemm][strict]" in str(exc):
            raise
        _dispatch._reject(f"grouped: {type(exc).__name__}: {exc}", sig)
        return None


def _try_grouped_gemm_impl(
    A, B, out, layout, accumulate, bias, bias_scale, grad, alpha, beta, sig
):
    if grad:
        _reject("grad=True is not supported by grouped-tensor DeepGEMM", sig)
    if bias is not None or bias_scale is not None:
        _reject("bias is not supported for grouped-tensor DeepGEMM", sig)
    if alpha is not None or beta is not None:
        _reject("explicit alpha/beta tensors are not supported", sig)
    if layout not in ("TN", "NN", "NT"):
        _reject(f"unsupported layout {layout}", sig)
    if accumulate and layout != "NT":
        _reject(f"accumulate is only supported for NT (wgrad), layout={layout}", sig)

    g_a = _num_groups(A, "A", sig)
    g_b = _num_groups(B, "B", sig)
    g_o = _num_groups(out, "out", sig)
    if g_a is None or g_b is None or g_o is None:
        return None
    if not (g_a == g_b == g_o):
        _reject(f"group count mismatch A={g_a} B={g_b} out={g_o}", sig)
    g = g_a
    if g <= 0:
        _reject("empty grouped GEMM", sig)

    a_mx = _is_mxfp8_operand(A)
    b_mx = _is_mxfp8_operand(B)
    if a_mx != b_mx:
        _reject("mixed BF16/MXFP8 grouped operands are unsupported", sig)
    if a_mx:
        if not env.mxfp8_enabled():
            _reject("mxfp8 disabled", sig)
        dtype = "mxfp8"
    else:
        if not env.bf16_enabled():
            _reject("bf16 disabled", sig)
        if not (_is_bf16_operand(A) and _is_bf16_operand(B)):
            _reject(f"unsupported input dtypes A={_kind(A)} B={_kind(B)}", sig)
        dtype = "bf16"

    device = _device_of(B)
    if device is None or device != _device_of(A) or device != _device_of(out):
        _reject("device mismatch", sig)

    bk = backend()
    if bk is None:
        _reject("backend unavailable", sig)
    if not bk.supports_grouped(layout=layout, dtype=dtype):
        _reject(f"{bk.name} does not support grouped layout={layout} dtype={dtype}", sig)
    prepack = dtype == "mxfp8" and getattr(bk, "prepacked_te_scales", lambda: False)()

    if layout == "TN":
        rows, k, act_data, act_scales = _extract_activation_rowwise(
            B, dtype, sig, prepack
        )
        a_rows, a_last, w_data, w_scales = _extract_weights_rowwise(
            A, dtype, sig, prepack
        )
        if a_last != k:
            _reject(f"TN K mismatch: weights last={a_last} vs activation last={k}", sig)
        n_out = a_rows[0]
        if dtype == "mxfp8" and (k % MXFP8_BLOCK != 0 or n_out % MXFP8_BLOCK != 0):
            _reject(f"MXFP8 TN requires 32-aligned dims, got n={n_out} k={k}", sig)
        d = _out_grouped_2d(out, rows, n_out, sig)
        if d is None:
            return None
        _check_alignment(bk, rows, sig)
        a_arg = act_data if dtype == "bf16" else (act_data, act_scales)
        b_arg = w_data if dtype == "bf16" else (w_data, w_scales)
        psum = _psum_layout(rows, device)
        bk.grouped_gemm(
            layout="TN",
            dtype=dtype,
            a=a_arg,
            b=b_arg,
            out=d,
            grouped_layout=psum,
            accumulate=False,
        )
    elif layout == "NN":
        rows, k, dy_data, dy_scales = _extract_activation_rowwise(
            B, dtype, sig, prepack
        )
        a_rows, m_out, w_data, w_scales = _extract_weights_columnwise(
            A, dtype, sig, prepack
        )
        if a_rows[0] != k:
            _reject(f"NN K mismatch: weights rows={a_rows[0]} vs grad_out last={k}", sig)
        if dtype == "mxfp8" and (k % MXFP8_BLOCK != 0 or m_out % MXFP8_BLOCK != 0):
            _reject(f"MXFP8 NN requires 32-aligned dims, got out={k} in={m_out}", sig)
        d = _out_grouped_2d(out, rows, m_out, sig)
        if d is None:
            return None
        _check_alignment(bk, rows, sig)
        a_arg = dy_data if dtype == "bf16" else (dy_data, dy_scales)
        b_arg = w_data if dtype == "bf16" else (w_data, w_scales)
        psum = _psum_layout(rows, device)
        bk.grouped_gemm(
            layout="NN",
            dtype=dtype,
            a=a_arg,
            b=b_arg,
            out=d,
            grouped_layout=psum,
            accumulate=False,
        )
    else:  # NT (wgrad)
        a_rows, n_in, x_data, x_scales = _extract_activation_columnwise(
            A, dtype, sig, prepack
        )
        b_rows, m_out, dy_data, dy_scales = _extract_activation_columnwise(
            B, dtype, sig, prepack
        )
        if a_rows != b_rows:
            _reject(f"NT token split mismatch: A={a_rows} B={b_rows}", sig)
        rows = a_rows
        if dtype == "mxfp8" and (m_out % MXFP8_BLOCK != 0 or n_in % MXFP8_BLOCK != 0):
            _reject(f"MXFP8 NT requires 32-aligned dims, got out={m_out} in={n_in}", sig)
        d, writeback = _prepare_k_grouped_out(out, g, m_out, n_in, sig)
        if d is None:
            return None
        _check_alignment(bk, rows, sig)
        a_arg = dy_data if dtype == "bf16" else (dy_data, dy_scales)
        b_arg = x_data if dtype == "bf16" else (x_data, x_scales)
        psum = _psum_layout(rows, device)
        bk.grouped_gemm(
            layout="NT",
            dtype=dtype,
            a=a_arg,
            b=b_arg,
            out=d,
            grouped_layout=psum,
            accumulate=accumulate,
        )
        if writeback is not None:
            for i, t in enumerate(writeback):
                t.copy_(d[i])

    key = f"grouped_{dtype}"
    _dispatch.STATS[key] = _dispatch.STATS.get(key, 0) + 1
    lit = f"{key}_{layout.lower()}"
    _dispatch.STATS[lit] = _dispatch.STATS.get(lit, 0) + 1
    _GROUPED_STATS[dtype] += 1
    return out
