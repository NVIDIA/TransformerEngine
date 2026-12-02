# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Python interface for GEMM extensions"""

from typing import Iterable, Literal, Optional, Tuple, Union, List
import itertools
import os
import functools
import warnings
import torch
import transformer_engine_torch as tex
from transformer_engine.pytorch.device import te_device_type
from ..constants import TE_DType, DType
from ..utils import (
    get_cached_ones_tensor,
    get_device_compute_capability,
    get_sm_count,
    _empty_tensor,
)

from ..quantized_tensor import QuantizedTensorStorage, Quantizer
from ..tensor.float8_blockwise_tensor import Float8BlockQuantizer
from ..tensor.float8_tensor import Float8CurrentScalingQuantizer, Float8Quantizer
from ..tensor.mxfp8_tensor import MXFP8Quantizer
from ..tensor.nvfp4_tensor import NVFP4Quantizer
from ..tensor.storage.float8_blockwise_tensor_storage import Float8BlockwiseQTensorStorage
from ..tensor.storage.float8_tensor_storage import Float8TensorStorage
from ..tensor.storage.grouped_tensor_storage import GroupedTensorStorage
from ..tensor.storage.hybrid_tensor_storage import HybridQuantizedTensorStorage
from ..tensor.storage.mxfp4_tensor_storage import MXFP4TensorStorage
from ..tensor.storage.mxfp8_tensor_storage import MXFP8TensorStorage
from ..tensor.storage.nvfp4_tensor_storage import NVFP4TensorStorage
from ..tensor.utils import is_custom
from ..custom_recipes.gemm import custom_gemm, GEMMType, MMParams
from ...debug.pytorch.debug_quantization import DebugQuantizedTensor, DebugQuantizer

__all__ = [
    "general_gemm",
    "strided_batched_gemm",
    "general_grouped_gemm",
    "general_grouped_gemm_for_grouped_tensor",
    "get_cublas_workspace",
]


_NUM_MAX_UB_STREAMS = 3


def get_cublas_workspace_size_bytes() -> None:
    """Return 32 MiB if using hopper, 4 MiB for all other architectures."""
    if torch.cuda.get_device_properties(torch.cuda.current_device()).major >= 9:
        # 32 MiB for NVFP4 GEMM, plus additional 1024 B for alignment and misc scales
        return 32 * 1024 * 1024 + 1024
    return 4_194_304


@functools.lru_cache(maxsize=None)
def get_cublas_workspace(device: int, ub: bool, grouped_gemm: bool) -> torch.Tensor:
    """Returns workspace for cublas GEMM."""
    assert not (ub and grouped_gemm), "UB is unsupported for grouped GEMM."

    if ub:
        return torch.empty(
            get_cublas_workspace_size_bytes() * _NUM_MAX_UB_STREAMS,
            dtype=torch.uint8,
            device=device,
        )
    if grouped_gemm:
        _multi_stream_cublas_workspace = []
        for _ in range(tex.get_num_cublas_streams()):
            _multi_stream_cublas_workspace.append(
                torch.empty(get_cublas_workspace_size_bytes(), dtype=torch.uint8, device=device)
            )
        return _multi_stream_cublas_workspace

    return torch.empty(get_cublas_workspace_size_bytes(), dtype=torch.uint8, device=device)


def validate_gemm_scale(scale: Optional[float], required: bool) -> float:
    """Validate whether a GEMM scaling factor is consistent with its usage"""
    if required:
        return scale if scale is not None else 1.0
    if scale not in (0.0, None):
        raise ValueError("scale must be zero")
    return 0.0


def _is_nvfp4_row_scaled_tensor(tensor: torch.Tensor) -> bool:
    """Whether tensor carries row-scaled NVFP4 global amax metadata."""
    return isinstance(tensor, NVFP4TensorStorage) and tensor._row_scaled_nvfp4


def _nvfp4_unit_amax_alias(
    tensor: NVFP4TensorStorage, amax_key: str
) -> Tuple[NVFP4TensorStorage, torch.Tensor]:
    """Return a per-tensor alias with unit ``amax_key`` and the replaced FP32 amax."""
    metadata = tensor.get_metadata()
    amax = metadata[amax_key]
    assert amax is not None and amax.dtype == torch.float32
    metadata[amax_key] = get_cached_ones_tensor(1, dtype=torch.float32, device=amax.device)
    metadata["row_scaled_nvfp4"] = False
    return NVFP4TensorStorage(**metadata), amax


def _nvfp4_row_scaled_gemm_inputs(
    A: NVFP4TensorStorage,
    B: NVFP4TensorStorage,
    *,
    transa: bool,
    transb: bool,
) -> Tuple[NVFP4TensorStorage, NVFP4TensorStorage, torch.Tensor, torch.Tensor]:
    """Return per-tensor GEMM aliases and row/column FP32 output scales."""
    gemm_A, output_col_scales = _nvfp4_unit_amax_alias(
        A, "amax_rowwise" if transa else "amax_columnwise"
    )
    gemm_B, output_row_scales = _nvfp4_unit_amax_alias(
        B, "amax_columnwise" if transb else "amax_rowwise"
    )
    return gemm_A, gemm_B, output_row_scales.view(-1, 1), output_col_scales.view(1, -1)


_NATIVE_GEMM_INPUT_STORAGES = (
    Float8TensorStorage,
    MXFP8TensorStorage,
    Float8BlockwiseQTensorStorage,
    NVFP4TensorStorage,
    MXFP4TensorStorage,
)


def _unwrap_tensor(
    tensor: Union[torch.Tensor, QuantizedTensorStorage],
    usage: Literal["rowwise", "columnwise"],
) -> Union[torch.Tensor, QuantizedTensorStorage]:
    """Prepare a tensor for native or custom GEMM dispatch."""
    if usage not in ("rowwise", "columnwise"):
        raise ValueError(f"Unsupported GEMM tensor usage ({usage})")

    # Hybrid and debug wrappers may omit a representation that is not needed
    # by their configured GEMMs. Fail here if a caller requests that missing
    # direction instead of passing ``None`` deeper into GEMM preparation.
    if tensor is None:
        raise RuntimeError(
            f"GEMM requested the {usage} representation, but it is unavailable. "
            f"Ensure {usage}_usage is enabled and the representation has not "
            "been dropped by update_usage()."
        )

    # Plain PyTorch tensor
    if not isinstance(tensor, QuantizedTensorStorage):
        return tensor

    # Select the requested representation from a debug wrapper, then process
    # the wrapped tensor normally (it may itself be hybrid or TE-native).
    if isinstance(tensor, DebugQuantizedTensor):
        return _unwrap_tensor(tensor.get_tensor(usage == "columnwise"), usage)

    # Select the direction of a hybrid tensor, then process its sub-storage.
    if isinstance(tensor, HybridQuantizedTensorStorage):
        sub_storage = (
            tensor.rowwise_sub_storage if usage == "rowwise" else tensor.columnwise_sub_storage
        )
        return _unwrap_tensor(sub_storage, usage)

    # Preserve custom tensors for custom_gemm dispatch.
    if is_custom(tensor):
        return tensor

    # Quantized tensor formats with native GEMM support
    if isinstance(tensor, _NATIVE_GEMM_INPUT_STORAGES):
        return tensor

    # Fall back to high-precision GEMM for other quantized tensor formats.
    return tensor.dequantize()


_NATIVE_GEMM_OUTPUT_QUANTIZERS = (
    Float8Quantizer,
    Float8CurrentScalingQuantizer,
    MXFP8Quantizer,
    Float8BlockQuantizer,
    NVFP4Quantizer,
)


def _validate_native_gemm_output_quantizer(quantization_params):
    """Validate that the native C++ GEMM path can convert an output quantizer."""
    if quantization_params is not None and not isinstance(
        quantization_params, _NATIVE_GEMM_OUTPUT_QUANTIZERS
    ):
        raise NotImplementedError(
            f"{type(quantization_params).__name__} is not supported as a native "
            "GEMM output quantizer. "
            "Return a TE-native quantizer for output/grad_input roles or disable "
            "quantized GEMM output for this boundary."
        )


def validate_or_alloc_output(
    buffer: Optional[torch.Tensor],
    shape: tuple[int, ...] | list[int],
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    """Return the caller's output buffer, or allocate one if it is None.

    The buffer must be a contiguous tensor matching the required
    shape, dtype, and device.

    """
    shape = tuple(shape)
    if buffer is None:
        return torch.empty(shape, dtype=dtype, device=device)
    if tuple(buffer.shape) != shape:
        raise ValueError(f"Output buffer shape {tuple(buffer.shape)} does not match {shape}.")
    if buffer.dtype != dtype:
        raise ValueError(f"Output buffer dtype {buffer.dtype} does not match {dtype}.")
    if buffer.device != device:
        raise ValueError(f"Output buffer device {buffer.device} does not match {device}.")
    if not buffer.is_contiguous():
        raise ValueError("Output buffer must be contiguous.")
    return buffer


def general_gemm(
    A: torch.Tensor,
    B: torch.Tensor,
    out_dtype: Optional[torch.dtype] = None,
    quantization_params: Optional[Quantizer] = None,
    gelu: bool = False,
    gelu_in: torch.Tensor = None,
    alpha: float = 1.0,
    beta: Optional[float] = None,
    accumulate: bool = False,
    layout: str = "TN",
    out: Optional[torch.Tensor] = None,
    bias: Optional[torch.Tensor] = None,
    use_split_accumulator: bool = False,
    grad: bool = False,
    ub: Union[tex.CommOverlap, tex.CommOverlapP2P] = None,
    ub_type: tex.CommOverlapType = None,
    extra_output: Optional[torch.Tensor] = None,
    bulk_overlap: bool = False,
) -> Iterable[Optional[torch.Tensor]]:
    """GEMM supporting fp8 inputs."""

    assert layout in ("TN", "NN", "NT"), f"GEMM layout {layout} not supported."
    transa = layout[0] == "T"
    transb = layout[1] == "T"

    debug_quantizer = None
    if isinstance(quantization_params, DebugQuantizer):
        debug_quantizer = quantization_params
        quantization_params = quantization_params.parent_quantizer

    A = _unwrap_tensor(A, "rowwise" if transa else "columnwise")
    B = _unwrap_tensor(B, "columnwise" if transb else "rowwise")

    alpha = validate_gemm_scale(alpha, True)
    beta = validate_gemm_scale(beta, accumulate)
    workspace = get_cublas_workspace(A.device.index, ub is not None, False)

    if ub_type is not None:
        assert ub is not None, (
            f"{'AG+GEMM' if ub_type == tex.CommOverlapType.AG else 'GEMM+RS'} overlap requires"
            + "a valid `ub` communicator object."
        )

    if ub is not None:
        assert ub_type is not None, "Comm+GEMM overlap requires a valid `comm_type` argument."
        if ub_type == tex.CommOverlapType.RS:
            if not (bulk_overlap and not ub.is_fp8_ubuf()):
                assert extra_output is not None, "GEMM+RS overlap requires extra output tensor."

    if out is not None:
        if not out.is_contiguous():
            raise ValueError("Output tensor is not contiguous.")

    # If A or B are custom tensors -> dispatch to quantizers's qgemm implementation
    if is_custom(A) or is_custom(B):
        return custom_gemm(
            A,
            B,
            workspace,
            out_dtype,
            quantization_params,
            gelu,
            gelu_in,
            accumulate,
            layout,
            out,
            bias,
            use_split_accumulator,
            grad,
        )

    _validate_native_gemm_output_quantizer(quantization_params)

    # Use bfloat16 as default bias_dtype
    bias_dtype = TE_DType[torch.bfloat16 if bias is None else bias.dtype]

    if isinstance(A, Float8BlockwiseQTensorStorage) or isinstance(B, Float8BlockwiseQTensorStorage):
        # FP8 block-scaling requires split accumulator
        use_split_accumulator = True

    args = (
        A,
        transa,  # transa
        B,
        transb,  # transb
        out,
        quantization_params,
        TE_DType[out_dtype] if out_dtype is not None else None,
        bias,
        bias_dtype,
        gelu,
        gelu_in,
        grad,  # grad
        workspace,
        workspace.shape[0],
        accumulate,
        use_split_accumulator,
    )
    kwargs = {
        "comm_overlap": ub,
        "comm_type": ub_type,
        "extra_output": extra_output,
        "bulk_overlap": bulk_overlap,
        "alpha": alpha,
        "beta": beta,
    }

    if not _is_nvfp4_row_scaled_tensor(A) and not _is_nvfp4_row_scaled_tensor(B):
        out, bias_grad, gelu_input, extra_output = tex.generic_gemm(*args, **kwargs)
    else:
        assert not gelu, "Row-scaled NVFP4 GEMM currently does not support fused GELU."
        assert (
            quantization_params is None
        ), "Row-scaled NVFP4 GEMM currently does not support output quantization."
        assert ub is None, "Row-scaled NVFP4 GEMM currently does not support CommOverlap."
        assert (
            extra_output is None
        ), "Row-scaled NVFP4 GEMM currently does not support extra output."
        assert not bulk_overlap, "Row-scaled NVFP4 GEMM currently does not support bulk overlap."
        assert out is None or (
            isinstance(out, torch.Tensor) and not is_custom(out)
        ), "Row-scaled NVFP4 GEMM currently supports only plain torch.Tensor outputs."
        assert isinstance(
            A, NVFP4TensorStorage
        ), "Row-scaled NVFP4 GEMM currently requires NVFP4 A."
        assert isinstance(
            B, NVFP4TensorStorage
        ), "Row-scaled NVFP4 GEMM currently requires NVFP4 B."
        # Reuse the per-tensor GEMM and apply selected row/column global scales
        # to the FP32 output. This extends #2931 without a dedicated GEMM kernel.
        gemm_A, gemm_B, output_row_scales, output_col_scales = _nvfp4_row_scaled_gemm_inputs(
            A, B, transa=transa, transb=transb
        )

        requested_out, requested_out_dtype = out, out_dtype
        fp32_out = (
            torch.empty_like(requested_out, dtype=torch.float32)
            if requested_out is not None
            else None
        )
        gemm_args = list(args)
        gemm_args[0] = gemm_A  # A
        gemm_args[2] = gemm_B  # B
        gemm_args[4] = fp32_out  # out
        gemm_args[5] = None  # quantization_params
        gemm_args[6] = TE_DType[torch.float32]  # out_dtype
        gemm_args[7] = None  # bias
        gemm_args[14] = False  # accumulate after applying the outer scales
        gemm_kwargs = dict(kwargs)
        gemm_kwargs["beta"] = 0.0
        out, bias_grad, gelu_input, extra_output = tex.generic_gemm(*gemm_args, **gemm_kwargs)
        out_2d = out.reshape(-1, out.shape[-1])

        assert output_row_scales.numel() in (1, out_2d.shape[0])
        assert output_col_scales.numel() in (1, out_2d.shape[1])
        assert out.dtype == torch.float32
        # When one side is a scalar global amax (e.g. fprop weight), fold both
        # scales into a single factor before the multiply. This reproduces
        # #2931's fused `out * (row_amax * col_amax)` arithmetic bit-for-bit;
        # only the true bilateral case (both per-row and per-col) needs the
        # two-step outer-product scaling.
        if output_col_scales.numel() == 1:
            out_2d.mul_(output_row_scales * output_col_scales)
        elif output_row_scales.numel() == 1:
            out_2d.mul_(output_col_scales * output_row_scales)
        else:
            out_2d.mul_(output_row_scales)
            out_2d.mul_(output_col_scales)
        if bias is not None:
            assert not grad, "Row-scaled NVFP4 backward does not support fused bias gradient."
            out_2d.add_(bias.to(dtype=torch.float32))

        if requested_out is not None:
            if accumulate:
                requested_out.add_(out.to(dtype=requested_out.dtype))
            else:
                requested_out.copy_(out.to(dtype=requested_out.dtype))
            out = requested_out
        elif requested_out_dtype is not None and requested_out_dtype != torch.float32:
            out = out.to(dtype=requested_out_dtype)

    if debug_quantizer is not None:
        out = debug_quantizer.process_gemm_output(out)

    return out, bias_grad, gelu_input, extra_output


def strided_batched_gemm(
    A: torch.Tensor,
    B: torch.Tensor,
    out: torch.Tensor,
    *,
    batch_dim_a: int = 0,
    batch_dim_b: int = 0,
    batch_dim_out: int = 0,
    layout: str = "TN",
    accumulate: bool = False,
    use_split_accumulator: bool = False,
    alpha: float = 1.0,
    beta: Optional[float] = None,
) -> torch.Tensor:
    """Experimental strided batched GEMM.

    Each tensor holds a batch of matrices and is flattened to 3D based on
    its batch dim: with ``batch_dim=0``, ``[G, ..., C]`` is interpreted as
    ``[G, R, C]``, and with ``batch_dim=-2``, ``[..., G, C]`` is interpreted
    as ``[R, G, C]``. Following the same convention as ``general_gemm``,
    this computes per batch entry (e.g. for ``layout="TN"``):
    ``out[i] = B[i] @ A[i].T``. ``out`` serves as both the C and D
    matrices, so accumulation applies ``beta`` to the existing contents of
    ``out`` in place.

    MXFP8 inputs must use compact scales. The extension packs and
    GEMM-swizzles the required scaling direction for each operand before
    launching cuBLASLt. A 2D MXFP8 tensor with ``batch_dim=-2`` is always
    interpreted as a ``[R, G*C]`` view of a ``[R, G, C]`` tensor, which is
    required for column-wise MXFP8 data with ``batch_dim=-2``. A 2D
    ``[G, C]`` tensor (one row per batch entry) has the same layout with
    ``batch_dim=0``, so pass ``batch_dim=0`` or a 3D tensor in that case.
    Other input formats fall back to a high-precision GEMM.
    """
    assert layout in ("TN", "NN", "NT"), f"GEMM layout {layout} not supported."

    # Output dtype
    dtype = out.dtype
    if dtype not in (torch.float32, torch.float16, torch.bfloat16):
        raise ValueError(f"Strided batched GEMM requires a high-precision output (got {dtype}).")

    # Make sure data is in supported format
    if isinstance(A, MXFP8TensorStorage) and isinstance(B, MXFP8TensorStorage):
        # MXFP8 GEMM
        if A._with_gemm_swizzled_scales or B._with_gemm_swizzled_scales:
            raise ValueError("Strided batched GEMM expects compact MXFP8 scales.")
    else:
        # Fallback to high-precision GEMM
        A_is_quantized = isinstance(A, QuantizedTensorStorage)
        B_is_quantized = isinstance(B, QuantizedTensorStorage)
        if A_is_quantized or B_is_quantized:
            warnings.warn(
                "Strided batched GEMM does not support this quantization format "
                f"(A is {A.__class__.__name__}, B is {B.__class__.__name__}). "
                "Falling back to high-precision GEMM."
            )
        if A_is_quantized:
            A = A.dequantize(dtype=dtype)
        elif A.dtype != dtype:
            A = A.to(dtype=dtype)
        if B_is_quantized:
            B = B.dequantize(dtype=dtype)
        elif B.dtype != dtype:
            B = B.to(dtype=dtype)

    transa = layout[0] == "T"
    transb = layout[1] == "T"
    beta = validate_gemm_scale(beta, accumulate)
    workspace = get_cublas_workspace(out.device.index, False, False)
    sm_count = get_sm_count()
    return tex.strided_batched_gemm(
        A,
        transa,
        batch_dim_a,
        B,
        transb,
        batch_dim_b,
        out,
        batch_dim_out,
        workspace,
        accumulate,
        use_split_accumulator,
        sm_count - int(os.getenv("NVTE_EXT_MARGIN_SM", str(sm_count))),
        alpha,
        beta,
    )


# Custom-recipe dispatch for the LIST-based grouped GEMM. The operand roles are taken from
# GroupedLinear's fprop call site:
#
#     out = _validate_or_alloc_output(out, sum(m_splits), weights_fp8[0].size(0), ...)
#     general_grouped_gemm(weights_fp8, inputmats, [out], ..., single_output=True, m_splits=m_splits)
#
#   A    = list of weights   (one per expert)
#   B    = list of inputs    (per-expert activation buffers, padded)
#   out  = [single tensor]   of shape [sum(m_splits), A[0].size(0)]
#   m_splits[i] = VALID activation rows for expert i
#
# So for each expert: activation rows are B[i][0:m_splits[i]], the weight is A[i], and the result
# is written to out[0][offset : offset+m_splits[i]].


def _custom_grouped_gemm(
    A,
    B,
    out,
    quantization_params,
    out_dtype,
    layout="TN",
    m_splits=None,
    gelu=False,
    grad=False,
    accumulate=False,
    bias=None,
    use_bias=False,
    use_split_accumulator=False,
    D_dtype=None,
    single_output=False,
):
    """Grouped GEMM over per-expert weight/activation lists using a custom quantizer's qgemm."""
    if gelu:
        raise NotImplementedError("custom grouped GEMM does not define GELU outputs")
    # dgrad/wgrad use different operand roles and a transposed weight; only TN fprop is
    # implemented here, so they are refused instead of computing the wrong product.
    if grad:
        raise NotImplementedError("custom grouped GEMM implements fprop only")
    if layout != "TN":
        raise NotImplementedError(
            f"custom grouped GEMM supports the TN layout only, got {layout!r}"
        )
    if D_dtype is not None:
        raise NotImplementedError("custom grouped GEMM does not define D_dtype")
    if quantization_params is not None and any(q is not None for q in quantization_params):
        raise NotImplementedError("custom grouped GEMM does not define output quantization")
    if not A or not B:
        raise ValueError("A and B must both be non-empty")
    if not all(is_custom(x) for x in (*A, *B)):
        raise TypeError("custom grouped GEMM cannot mix custom and ordinary tensors")
    if m_splits is None:
        raise ValueError("m_splits is required for the per-expert layout")
    # Two output layouts occur: a single concatenated buffer (`single_output=True`) or one tensor
    # per group. Both are supported; the earlier version refused the list form, which is the one
    # TEGroupedLinear actually uses.
    if single_output and len(out) != 1:
        raise ValueError("single_output=True requires exactly one output tensor")
    if not single_output and len(out) != len(m_splits):
        raise ValueError(f"expected {len(m_splits)} outputs, got {len(out)}")

    n = len(m_splits)
    if len(A) != n or len(B) != n:
        raise ValueError(f"expected {n} weights and {n} inputs, got {len(A)} and {len(B)}")
    total_rows = sum(m_splits)

    quantizer = None
    for candidate in (*A, *B):
        q = getattr(candidate, "_quantizer", None)
        if q is not None and callable(getattr(q, "qgemm", None)):
            quantizer = q
            break
    if quantizer is None:
        raise TypeError("no quantizer with a callable qgemm on the grouped operands")

    m_params = MMParams(out_dtype=out_dtype, use_split_accumulator=use_split_accumulator)

    dst_full = out[0] if single_output else None
    if single_output:
        if dst_full.shape[0] < total_rows:
            raise ValueError(f"output has {dst_full.shape[0]} rows but sum(m_splits)={total_rows}")
        width = dst_full.shape[-1]
    else:
        width = out[0].shape[-1]
        for i, o in enumerate(out):
            if o.shape[-1] != width:
                raise ValueError(f"out[{i}] width {o.shape[-1]} != {width}")

    if use_bias and bias is None:
        raise ValueError("use_bias=True requires a per-group bias list")
    if use_bias and len(bias) != n:
        raise ValueError(f"expected {n} biases, got {len(bias)}")

    # NOTE (known cost, not a correctness gap): this issues one single-group GEMM per expert group, so a
    # step pays ~40x more kernel launches than it has GEMMs of work (~40,000 launches for ~1,000 GEMMs,
    # measured on a real training step 2026-11). Per-launch cost is small (~0.05 ms of device time), which
    # is why it never shows up in a per-phase average, but the sum is now the largest identified item in
    # the custom-recipe path. Replacing this loop with a grouped GEMM kernel (one launch for all groups)
    # is the intended fix and is what the surviving difference to the native FP4 path is made of.
    offset = 0
    for i in range(n):
        rows = m_splits[i]
        if rows == 0:
            continue
        w, act = A[i], B[i]
        if w.data is None or act.data is None:
            raise ValueError(f"group {i}: missing quantized data (weight or activation)")
        if w.scale is None or act.scale is None:
            raise ValueError(f"group {i}: missing scale_inv (weight or activation)")

        qw = w.data
        sw = w.scale
        qx = act.data[:rows]
        sx = act.scale
        # Activation scales are per-row, so slice the same prefix as the data.
        if hasattr(sx, "shape") and sx.ndim >= 1 and sx.shape[0] >= rows:
            sx = sx[:rows]

        # The quantized tensors themselves carry the global scales that a non-pow-2 (NVFP4)
        # recipe turns into the GEMM alpha, so they go along with the packed data.
        result = quantizer.qgemm(
            qx,
            qw,
            m_params,
            out_dtype,
            sx,
            sw,
            bias[i] if use_bias else None,
            gemm_type=GEMMType.FPROP,
            qresult_x=act,
            qresult_w=w,
        )
        if tuple(result.shape) != (rows, width):
            raise ValueError(
                f"group {i}: qgemm returned {tuple(result.shape)}, expected {(rows, width)} "
                f"(qx={tuple(qx.shape)} qw={tuple(qw.shape)} sx={tuple(sx.shape)} "
                f"sw={tuple(sw.shape)} widths={width})"
            )
        dst = dst_full[offset : offset + rows] if single_output else out[i]
        if tuple(dst.shape) != (rows, width):
            raise ValueError(
                f"group {i}: output segment is {tuple(dst.shape)}, expected {(rows, width)}"
            )
        with torch.no_grad():
            if accumulate:
                dst.add_(result)
            else:
                dst.copy_(result)
        offset += rows

    ref = dst_full if single_output else out[0]
    bias_output = [torch.empty(0, dtype=ref.dtype, device=ref.device)]
    gelu_input = [torch.empty(0, dtype=ref.dtype, device=ref.device)]
    return out, bias_output, gelu_input


def general_grouped_gemm(
    A: List[torch.Tensor],
    B: List[torch.Tensor],
    out: List[torch.Tensor],
    quantization_params: List[Optional[Quantizer]],
    out_dtype: torch.dtype,
    layout: str = "TN",
    m_splits: Optional[List[int]] = None,
    gelu: bool = False,
    grad=False,
    accumulate: bool = False,
    bias: Optional[List[torch.Tensor]] = None,
    use_bias: bool = False,
    use_split_accumulator: bool = False,
    D_dtype: Optional[DType] = None,
    single_output=False,
) -> Tuple[List[torch.Tensor], ...]:
    """
    TN layout Grouped GEMM with fp8 inputs.
    """
    if any(is_custom(a) for a in A) or any(is_custom(b) for b in B):
        return _custom_grouped_gemm(
            A,
            B,
            out,
            quantization_params,
            out_dtype,
            layout,
            m_splits,
            gelu,
            grad,
            accumulate,
            bias,
            use_bias,
            use_split_accumulator,
            D_dtype,
            single_output,
        )

    num_gemms = len(A)

    transa = layout[0] == "T"
    transb = layout[1] == "T"

    A = [_unwrap_tensor(a, "rowwise" if transa else "columnwise") for a in A]
    B = [_unwrap_tensor(b, "columnwise" if transb else "rowwise") for b in B]

    empty_tensor = _empty_tensor()
    empty_tensors = [empty_tensor] * num_gemms

    # Use bfloat16 as default bias_dtype
    gelu_input = empty_tensors
    out_dtype = TE_DType[out[0].dtype] if D_dtype is None else D_dtype

    sm_count = get_sm_count()
    workspaces = get_cublas_workspace(A[0].device.index, False, True)

    if grad and use_bias:
        grad_bias = [
            torch.empty(B[i].size(1), dtype=out[0].dtype, device=te_device_type())
            for i in range(num_gemms)
        ]
    else:
        grad_bias = empty_tensors
    bias = bias if use_bias else empty_tensors
    if use_bias:
        bias_dtype = TE_DType[grad_bias[0].dtype] if grad else TE_DType[bias[0].dtype]
    else:
        bias_dtype = TE_DType[torch.bfloat16]

    # Determine whether to repeatedly call general_gemm
    use_general_gemm_impl = False
    if isinstance(quantization_params[0], DebugQuantizer):
        use_general_gemm_impl = True
    elif any(_is_nvfp4_row_scaled_tensor(tensor) for tensor in itertools.chain(A, B)):
        has_unsupported_epilogue = gelu or (grad and use_bias) or D_dtype is not None
        if (
            has_unsupported_epilogue
            or any(q is not None for q in quantization_params)
            or not all(isinstance(t, NVFP4TensorStorage) for t in itertools.chain(A, B))
        ):
            use_general_gemm_impl = True
        else:
            out = _general_grouped_gemm_row_scaled_nvfp4(
                A,
                B,
                out,
                layout=layout,
                m_splits=m_splits,
                grad=grad,
                accumulate=accumulate,
                bias=bias if use_bias else None,
                use_split_accumulator=use_split_accumulator,
                single_output=single_output,
            )
            return out, grad_bias if grad else bias, gelu_input
    elif any(isinstance(tensor, MXFP4TensorStorage) for tensor in A):
        use_general_gemm_impl = True

    # Repeatedly call general_gemm if needed
    if use_general_gemm_impl:
        out_views = out
        if single_output:
            start_idx = 0
            out = out[0]
            out_views = [None] * num_gemms
            for i in range(num_gemms):
                size = m_splits[i]
                out_views[i] = out[start_idx : start_idx + size]
                start_idx += size
        for i in range(num_gemms):
            _, bias_or_grad, gelu_input_i, _ = general_gemm(
                A[i],
                B[i],
                quantization_params=quantization_params[i],
                out_dtype=out_views[i].dtype,
                layout=layout,
                accumulate=accumulate,
                out=out_views[i],
                gelu=gelu,
                bias=bias[i] if use_bias else None,
                use_split_accumulator=use_split_accumulator,
                grad=grad,
            )
            if grad and use_bias:
                grad_bias[i] = bias_or_grad
            if gelu:
                gelu_input[i] = gelu_input_i
        return out, grad_bias if grad else bias, gelu_input

    if gelu:
        gelu_input = [
            torch.empty_like(o, dtype=bias_dtype, memory_format=torch.contiguous_format)
            for o in out
        ]  # this should differ with respect to single output

    bias = tex.te_general_grouped_gemm(
        A,
        transa,
        B,
        transb,
        out,
        out_dtype,
        m_splits,
        grad_bias if grad else bias,
        bias_dtype,
        single_output,
        gelu_input,  # this is pre_gelu_out
        grad,  # grad
        workspaces,
        workspaces[0].shape[0],
        accumulate,
        use_split_accumulator,
        sm_count - int(os.getenv("NVTE_EXT_MARGIN_SM", str(sm_count))),
    )

    return out, bias, gelu_input


def _general_grouped_gemm_row_scaled_nvfp4(
    A: List[NVFP4TensorStorage],
    B: List[NVFP4TensorStorage],
    out: List[torch.Tensor],
    *,
    layout: str,
    m_splits: Optional[List[int]],
    grad: bool,
    accumulate: bool,
    bias: Optional[List[torch.Tensor]],
    use_split_accumulator: bool,
    single_output: bool,
) -> Union[torch.Tensor, List[torch.Tensor]]:
    """Grouped GEMM with row-scaled NVFP4 operands.

    Runs the grouped GEMM with unit global scales into FP32 buffers, then applies
    the per-row scales of B to the output rows and the per-column scales of A to the
    output columns, then adds the bias. Matches calling ``general_gemm`` per group.
    """
    num_gemms = len(A)
    transa = layout[0] == "T"
    transb = layout[1] == "T"

    # Cache row and column scales
    gemm_A, gemm_B, row_scales, col_scales = map(
        list,
        zip(
            *(
                _nvfp4_row_scaled_gemm_inputs(a, b, transa=transa, transb=transb)
                for a, b in zip(A, B)
            )
        ),
    )
    # Like general_gemm, fold both scales into one factor when either side is scalar
    fold_scales = all(s.numel() == 1 for s in row_scales) or all(s.numel() == 1 for s in col_scales)

    # Tensor-scaled NVFP4 grouped GEMM
    if single_output:
        fp32_out = [torch.empty_like(out[0], dtype=torch.float32)]
    else:
        # Groups with an empty contraction dimension must read back as zeros.
        fp32_out = [torch.zeros_like(o, dtype=torch.float32) for o in out]
    general_grouped_gemm(
        gemm_A,
        gemm_B,
        fp32_out,
        [None] * num_gemms,
        torch.float32,
        layout=layout,
        m_splits=m_splits,
        grad=grad,
        use_split_accumulator=use_split_accumulator,
        single_output=single_output,
    )

    # Multiply out by row and column scales, then add bias
    if single_output:
        flat = fp32_out[0].view(-1, fp32_out[0].shape[-1])
        num_cols = max(s.numel() for s in col_scales)
        row_factor = torch.cat([s.expand(m, 1) for s, m in zip(row_scales, m_splits)])
        col_factor = torch.cat([s.expand(m, num_cols) for s, m in zip(col_scales, m_splits)])
        if not fold_scales:
            flat.mul_(row_factor)
            flat.mul_(col_factor)
        elif num_cols == 1:
            flat.mul_(row_factor.mul_(col_factor))
        else:
            flat.mul_(col_factor.mul_(row_factor))
        if bias is not None:
            flat.add_(
                torch.cat([b.view(1, -1).expand(m, -1) for b, m in zip(bias, m_splits)]).to(
                    dtype=torch.float32
                )
            )
        if accumulate:
            out[0].add_(fp32_out[0].to(dtype=out[0].dtype))
        else:
            out[0].copy_(fp32_out[0])
        return out[0]

    if fold_scales:
        torch._foreach_mul_(fp32_out, torch._foreach_mul(row_scales, col_scales))
    else:
        torch._foreach_mul_(fp32_out, row_scales)
        torch._foreach_mul_(fp32_out, col_scales)
    if bias is not None:
        torch._foreach_add_(fp32_out, list(torch.stack(bias).to(dtype=torch.float32)))
    converted = [src.to(dtype=dst.dtype) for src, dst in zip(fp32_out, out)]
    if accumulate:
        torch._foreach_add_(out, converted)
    else:
        torch._foreach_copy_(out, converted)
    return out


@functools.lru_cache(maxsize=None)
def get_grouped_gemm_setup_workspace_size(num_tensors: int) -> int:
    """Return workspace size for grouped GEMM pointer setup."""
    return tex.get_grouped_gemm_setup_workspace_size(num_tensors)


@functools.lru_cache(maxsize=None)
def _get_fp32_ones_tensor(num_tensors: int, device: torch.device) -> torch.Tensor:
    """Cached ones tensor."""
    return torch.ones(num_tensors, dtype=torch.float32, device=device)


@functools.lru_cache(maxsize=None)
def _get_fp32_zeros_tensor(num_tensors: int, device: torch.device) -> torch.Tensor:
    """Cached zeros tensor."""
    return torch.zeros(num_tensors, dtype=torch.float32, device=device)


@functools.lru_cache(maxsize=None)
def _get_grouped_gemm_setup_workspace(device: int, num_tensors: int) -> torch.Tensor:
    """Persistent setup workspace (per-group pointer/dim arrays) for grouped-tensor GEMM."""
    return torch.empty(
        get_grouped_gemm_setup_workspace_size(num_tensors),
        dtype=torch.uint8,
        device=device,
    )


@functools.lru_cache(maxsize=None)
def _get_grouped_cublas_workspace(device: int, layout: str) -> torch.Tensor:
    """Persistent cuBLAS workspace for the grouped-tensor GEMM path, one per GEMM layout.

    Grouped cuBlasLt GEMM kernels in cuBLAS versions <= 13.7 leave behind stale descriptors in the
    workspace that cause back-to-back GEMM kernels to crash/deadlock on 2nd CUDA-graph replay. As a
    workaround, we allocate a different workspace for each GEMM layout (TN, NN, NT) to avoid
    contamination between subsequent GEMM calls (when there is no other graph node between GEMM
    kernels).
    """
    assert layout in ("TN", "NN", "NT"), f"unexpected grouped GEMM layout {layout}"
    return torch.empty(get_cublas_workspace_size_bytes(), dtype=torch.uint8, device=device)


# Custom quantizers are not dispatched here: this entry point receives grouped storages, whose
# `offsets` count elements rather than rows and which carry no per-group QuantizedTensorStorage
# to hand a quantizer as `qresult_x`/`qresult_w`. Both admission predicates
# (`is_module_grouped_tensor_path_supported`, `is_op_fuser_grouped_tensor_path_supported`)
# return False for custom recipes, so GroupedLinear runs the split-quantize path instead and
# reaches the custom dispatch through `general_grouped_gemm`. Refuse rather than fall through
# to the native kernel with custom operands.


def _grouped_operand_is_custom(x) -> bool:
    """Whether a grouped-GEMM operand is routed to a custom quantizer.

    Operands of `general_grouped_gemm_for_grouped_tensor` are `GroupedTensorStorage`
    containers or discrete lists of tensors, and `is_custom` raises on any type that is
    neither a `Quantizer`/`QuantizedTensorStorage` nor a `torch.Tensor`. Handing it a
    container therefore turned every grouped-tensor GEMM, native ones included, into an
    `AssertionError`; the quantizer (or the list members) have to be inspected instead.
    """
    if isinstance(x, (list, tuple)):
        return any(_grouped_operand_is_custom(item) for item in x)
    if isinstance(x, (Quantizer, QuantizedTensorStorage)):
        return is_custom(x)
    return is_custom(getattr(x, "quantizer", None))


def general_grouped_gemm_for_grouped_tensor(
    A,
    B,
    out,
    *,
    layout: str = "TN",
    accumulate: bool = False,
    use_split_accumulator: bool = False,
    bias=None,
    bias_scale: Optional[torch.Tensor] = None,
    grad: bool = False,
    alpha: Optional[torch.Tensor] = None,
    beta: Optional[torch.Tensor] = None,
) -> Union[torch.Tensor, List[torch.Tensor]]:
    """
    Grouped GEMM using GroupedTensor inputs.

    This uses nvte_grouped_gemm and supports different per-matrix shapes.

    The caller must ensure that GroupedTensor metadata is already compatible with the
    underlying GEMM implementation (e.g., aligned offsets and output metadata layout).
    """
    if any(_grouped_operand_is_custom(x) for x in (A, B, out)):
        raise NotImplementedError(
            "custom quantizers are not supported by the grouped-tensor GEMM entry point; a custom "
            "recipe runs the split-quantize path, which dispatches per expert through "
            "general_grouped_gemm"
        )

    assert layout in ("TN", "NN", "NT"), f"GEMM layout {layout} not supported."
    if grad:
        raise NotImplementedError("grad is not supported for grouped_tensor GEMM yet.")
    transa = layout[0] == "T"
    transb = layout[1] == "T"
    is_discrete_out = isinstance(out, list)
    is_discrete_in = isinstance(A, list)
    if is_discrete_in and is_discrete_out:
        raise ValueError("Both A and out are discrete. This is not supported yet.")

    if _is_row_scaled_nvfp4(A) or _is_row_scaled_nvfp4(B):
        return _grouped_gemm_row_scaled_nvfp4(
            A,
            B,
            out,
            layout=layout,
            accumulate=accumulate,
            use_split_accumulator=use_split_accumulator,
            bias=bias,
            bias_scale=bias_scale,
            beta=beta,
            alpha=alpha,
        )

    # Discrete expert tensors share a scaling mode, so inspect only the first one.
    is_fp8_blockwise_A = (
        isinstance(A[0], Float8BlockwiseQTensorStorage)
        if is_discrete_in
        else isinstance(A.quantizer, Float8BlockQuantizer)
    )
    if is_fp8_blockwise_A or isinstance(B.quantizer, Float8BlockQuantizer):
        # The fused grouped FP8 block-scaling GEMM only supports split accumulation,
        # so force it on and intentionally override any caller-supplied value. This
        # matches the Float8BlockScaling recipe, which fixes use_split_accumulator=True
        # for all of fprop/dgrad/wgrad, so no user-configurable setting is discarded.
        # On Blackwell and newer the binding emulates this GEMM with MXFP8 (as for
        # non-grouped GEMM); the setting is passed through unchanged.
        use_split_accumulator = True

    if is_discrete_out:
        # wgrad case.
        grouped_gemm_impl = tex.te_general_grouped_gemm_for_discrete_out
    elif is_discrete_in:
        # Use-case: forward pass with list of weights.
        grouped_gemm_impl = tex.te_general_grouped_gemm_for_discrete_in
    else:
        # Use-case: Single Grouped Parameter for Weight/ Weight Grads.
        grouped_gemm_impl = tex.te_general_grouped_gemm_for_grouped_tensor

    if is_discrete_out and bias is not None:
        raise ValueError(
            "Bias is not supported when out is a list (discrete_out mode) yet. "
            "Apply bias manually after the GEMM."
        )

    if bias_scale is not None and bias is None:
        raise ValueError("bias_scale requires bias to be provided.")

    num_tensors = B.num_tensors
    rowwise = B.rowwise_data
    device = rowwise.device if rowwise is not None else B.columnwise_data.device

    # Hopper (SM90) uses a single shared alpha/beta scalar;
    # Blackwell+ (SM100) supports per-group alpha/beta arrays.
    per_group = get_device_compute_capability(device) >= (10, 0)
    num_alphabeta = num_tensors if per_group else 1

    if alpha is None:
        alpha = _get_fp32_ones_tensor(num_alphabeta, device)
    if beta is None:
        if accumulate:
            beta = _get_fp32_ones_tensor(num_alphabeta, device)
        else:
            beta = _get_fp32_zeros_tensor(num_alphabeta, device)

    if not alpha.is_cuda or not beta.is_cuda:
        raise ValueError("alpha and beta must be CUDA tensors.")

    workspace_setup = _get_grouped_gemm_setup_workspace(device.index, num_tensors)
    # Each grouped-GEMM layout gets its own persistent cuBLAS workspace: two grouped
    # GEMMs sharing one workspace can deadlock under CUDA-graph replay (see
    # _get_grouped_cublas_workspace). wgrad (NT) is the case seen in TE; fprop (TN) and
    # dgrad (NN) have also been reported to conflict, so all three layouts are isolated.
    workspace_cublas = _get_grouped_cublas_workspace(device.index, layout)

    sm_count = get_sm_count()
    sm_count = sm_count - int(os.getenv("NVTE_EXT_MARGIN_SM", str(sm_count)))

    return grouped_gemm_impl(
        A,
        transa,
        B,
        transb,
        out,
        bias,
        bias_scale,
        alpha,
        beta,
        workspace_setup,
        workspace_cublas,
        use_split_accumulator,
        sm_count,
    )


def _is_row_scaled_nvfp4(tensors) -> bool:
    """Whether a grouped GEMM operand carries row-scaled NVFP4 data."""
    if isinstance(tensors, GroupedTensorStorage):
        return tensors.row_scaled_nvfp4
    if isinstance(tensors, (list, tuple)):
        return any(_is_nvfp4_row_scaled_tensor(t) for t in tensors)
    return False


def _grouped_gemm_row_scaled_nvfp4(
    A,
    B,
    out,
    *,
    layout: str,
    accumulate: bool,
    use_split_accumulator: bool,
    bias,
    bias_scale: Optional[torch.Tensor],
    beta: Optional[torch.Tensor],
    alpha: Optional[torch.Tensor],
) -> Union[torch.Tensor, List[torch.Tensor]]:
    """Grouped GEMM with row-scaled NVFP4 operands.

    Runs the grouped GEMM with unit global scales into an FP32 buffer, then applies
    the per-row scales of B to the output rows and the per-column scales of A to the
    output columns, then adds the bias.
    """
    if bias_scale is not None and bias is None:
        raise ValueError("bias_scale requires bias to be provided.")
    if beta is not None:
        raise NotImplementedError(
            "Row-scaled NVFP4 grouped GEMM does not support explicit beta; use accumulate."
        )
    if isinstance(B, (list, tuple)) and _is_row_scaled_nvfp4(B):
        raise NotImplementedError(
            "Row-scaled NVFP4 B operands passed as a list are not supported; pass a GroupedTensor."
        )
    transa = layout[0] == "T"
    transb = layout[1] == "T"

    col_scales = None
    if isinstance(A, (list, tuple)):
        if _is_row_scaled_nvfp4(A):
            if not all(_is_nvfp4_row_scaled_tensor(a) for a in A):
                raise NotImplementedError("Row-scaled NVFP4 A operands must all be row-scaled.")
            amax_key = "amax_rowwise" if transa else "amax_columnwise"
            A, a_amaxes = zip(*(_nvfp4_unit_amax_alias(a, amax_key) for a in A))
            A = list(A)
            col_scales = torch.cat([s.view(-1) for s in a_amaxes])
    elif _is_row_scaled_nvfp4(A):
        A = A.copy()
        if transa:
            col_scales = A.amax
            A.amax = col_scales.new_ones(A.num_tensors)
        else:
            col_scales = A.columnwise_amax
            A.columnwise_amax = col_scales.new_ones(A.num_tensors)
        A.row_scaled_nvfp4 = False

    row_scales = None
    if _is_row_scaled_nvfp4(B):
        B = B.copy()
        if transb:
            row_scales = B.columnwise_amax
            B.columnwise_amax = row_scales.new_ones(B.num_tensors)
        else:
            row_scales = B.amax
            B.amax = row_scales.new_ones(B.num_tensors)
        B.row_scaled_nvfp4 = False

    is_discrete_out = isinstance(out, list)
    if is_discrete_out and bias is not None:
        raise ValueError(
            "Bias is not supported when out is a list (discrete_out mode) yet. "
            "Apply bias manually after the GEMM."
        )
    # Groups with an empty contraction dimension must read back as zeros.
    if is_discrete_out:
        scratch = [torch.zeros_like(o, dtype=torch.float32) for o in out]
    else:
        scratch = out.copy()
        scratch.rowwise_data = torch.zeros_like(out.rowwise_data, dtype=torch.float32)
        scratch.fake_dtype = torch.float32
    general_grouped_gemm_for_grouped_tensor(
        A,
        B,
        scratch,
        layout=layout,
        accumulate=False,
        use_split_accumulator=use_split_accumulator,
        alpha=alpha,
    )

    def _store(dst: torch.Tensor, src: torch.Tensor) -> None:
        if accumulate:
            dst.add_(src.to(dst.dtype))
        else:
            dst.copy_(src.to(dst.dtype))

    num_tensors = B.num_tensors
    if is_discrete_out:
        row_offset = 0
        col_offset = 0
        for i in range(num_tensors):
            scaled = scratch[i]
            rows = scaled.shape[-2]
            cols = scaled.shape[-1]
            if row_scales is not None:
                row_scale_i = row_scales[row_offset : row_offset + rows]
                scaled = scaled.mul_(row_scale_i.reshape((1,) * (scaled.dim() - 2) + (rows, 1)))
            if col_scales is not None:
                col_scale_i = col_scales[col_offset : col_offset + cols]
                scaled = scaled.mul_(col_scale_i.reshape((1,) * (scaled.dim() - 1) + (cols,)))
            _store(out[i], scaled)
            row_offset += rows
            col_offset += cols
    else:
        if out.last_dims is not None:
            raise NotImplementedError(
                "Row-scaled grouped GEMM does not support a varying per-expert output width."
            )
        last_dim = out.logical_shape[-1]
        live_rows = out.logical_shape[0]
        flat = scratch.rowwise_data.view(-1, last_dim)[:live_rows]
        dst = out.rowwise_data.view(-1, last_dim)[:live_rows]
        live_mask = None
        if out.first_dims is None:
            rows = live_rows // num_tensors
            repeats = torch.full((num_tensors,), rows, dtype=torch.int64, device=flat.device)
        else:
            # Spare capacity rows past sum(first_dims) form a trailing group so that
            # repeat_interleave can use output_size without a host sync.
            used_rows = out.first_dims.sum()
            repeats = torch.cat((out.first_dims, (live_rows - used_rows).view(1)))
            live_mask = (torch.arange(live_rows, device=flat.device) < used_rows).view(-1, 1)

        def _per_row(per_group: torch.Tensor) -> torch.Tensor:
            if live_mask is not None:
                per_group = torch.cat((per_group, per_group.new_zeros(1, last_dim)))
            return per_group.repeat_interleave(repeats, dim=0, output_size=live_rows)

        if row_scales is not None:
            flat.mul_(row_scales.view(-1, 1))
        if col_scales is not None:
            flat.mul_(_per_row(col_scales.view(num_tensors, last_dim)))
        if bias is not None:
            bias_rows = _per_row(bias.rowwise_data.view(num_tensors, last_dim))
            if bias_scale is not None:
                bias_rows = bias_rows * bias_scale.view(-1, 1)[:live_rows]
            flat.add_(bias_rows)
        if live_mask is not None:
            fill = 0.0 if accumulate else dst.to(flat.dtype)
            flat = torch.where(live_mask, flat, fill)
        _store(dst, flat)
    return out
