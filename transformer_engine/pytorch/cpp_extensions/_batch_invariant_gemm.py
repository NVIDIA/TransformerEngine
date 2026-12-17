# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Forward-only BF16 GEMM using cuDNN's batch-invariant numerical note."""

import atexit
import math
from collections import OrderedDict
from functools import wraps
from threading import Lock

import torch

from transformer_engine.common.cudnn.graph import import_cudnn

cudnn = import_cudnn()
if not hasattr(cudnn.numerical_note, "BATCH_INVARIANT"):
    raise RuntimeError("Install a cuDNN Frontend with batch-invariant GEMM support")

# Tensor UIDs
A_UID, B_UID, ALPHA_UID = 0, 1, 2
A_SCALE_UID, B_SCALE_UID, BIAS_UID, OUT_UID = 3, 4, 7, 8
_DENSE_UIDS = (A_UID, B_UID, OUT_UID)
_BIASED_UIDS = (*_DENSE_UIDS, BIAS_UID)
_captured_graphs = set()


class _LayoutCache(OrderedDict):
    """Validated geometry, shared by buffers with the same binding layout."""

    def __init__(self):
        super().__init__()
        self._lock = Lock()

    def remember(self, key, geometry):
        with self._lock:
            self[key] = geometry
            if len(self) > 512:
                self.popitem(last=False)


def _binding_layout(tensor, alignment=16):
    return (
        type(tensor),
        tensor.shape,
        tensor.stride(),
        tensor.dtype,
        tensor.device,
        tensor.data_ptr() % alignment,
    )


_dense_layouts = _LayoutCache()


def _graph_key(*geometry):
    return torch.cuda.current_device(), geometry


def _finalize_graph(graph):
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("Warm up batch-invariant GEMM with this shape before CUDA Graph capture")
    graph.select_numeric_notes([cudnn.numerical_note.BATCH_INVARIANT])
    graph.validate()
    graph.build_operation_graph()
    graph.create_execution_plans([cudnn.heur_mode.A, cudnn.heur_mode.FALLBACK])
    graph.check_support()
    graph.build_plans(cudnn.build_plan_policy.HEURISTICS_CHOICE)
    return graph, graph.get_workspace_size()


@cudnn.graph_cache(key_fn=_graph_key)
def _build_dense_graph(a_shape, a_stride, b_shape, b_stride, bias_shape, bias_stride):
    dt = cudnn.data_type
    with cudnn.graph(handle=None, io_data_type=dt.BFLOAT16) as (graph, _):
        a = graph.tensor(name="a", dim=a_shape, stride=a_stride, data_type=dt.BFLOAT16).set_uid(
            A_UID
        )
        b = graph.tensor(name="b", dim=b_shape, stride=b_stride, data_type=dt.BFLOAT16).set_uid(
            B_UID
        )
        y = graph.matmul(A=a, B=b, compute_data_type=dt.FLOAT)
        if bias_shape:
            bias = graph.tensor(
                name="bias", dim=bias_shape, stride=bias_stride, data_type=dt.BFLOAT16
            ).set_uid(BIAS_UID)
            y = graph.add(a=y.set_data_type(dt.FLOAT), b=bias)
        y.set_output(True).set_data_type(dt.BFLOAT16).set_uid(OUT_UID)
        return _finalize_graph(graph)


def _on_input_device(gemm):
    @wraps(gemm)
    def launch(inp, *args):
        device = inp.device
        if device.type == "cuda" and device.index != torch.cuda.current_device():
            with torch.cuda.device(device):
                return gemm(inp, *args)
        return gemm(inp, *args)

    return launch


def _output_matrix(out, shape, dtype, device):
    if (
        not isinstance(out, torch.Tensor)
        or out.shape != shape
        or out.dtype != dtype
        or out.device != device
    ):
        raise ValueError("Expected out with the result shape, dtype and device")
    if not out.is_contiguous() or out.data_ptr() % 16:
        raise ValueError("Expected a contiguous, 16-byte-aligned output")
    m, n = math.prod(shape[:-1]), shape[-1]
    matrix = out if out.ndim == 2 else out.view(m, n)
    if m and n and matrix.stride(1) != 1:
        raise ValueError("Expected unit inner stride for out")
    if m == 1 and matrix.stride(0) != n:
        return matrix.as_strided((1, n), (n, 1))
    return matrix


def _byte_range(tensor):
    start = tensor.data_ptr()
    extent = tensor.numel()
    if extent and not tensor.is_contiguous():
        extent = 1 + sum((n - 1) * stride for n, stride in zip(tensor.shape, tensor.stride()))
    return start, start + extent * tensor.element_size()


def _check_disjoint(written, reads):
    lo, hi = _byte_range(written)
    if lo == hi:
        return
    for tensor in reads:
        if tensor is not None and tensor.device == written.device and tensor.numel():
            start, end = _byte_range(tensor)
            if lo < end and start < hi:
                raise ValueError(
                    "Output and workspace must be disjoint from the original input buffers"
                )


def _execute_gemm(graph, size, buffers, uids, out, workspace=None, extra_reads=()):
    if not size:
        workspace = None
    elif workspace is None:
        workspace = out.new_empty((size,), dtype=torch.uint8)
    elif (
        not isinstance(workspace, torch.Tensor)
        or workspace.device != out.device
        or workspace.dtype != torch.float32
        or not workspace.is_contiguous()
        or workspace.nbytes < size
        or workspace.data_ptr() % 16
    ):
        raise ValueError(
            f"Expected a contiguous 16-byte-aligned FP32 workspace of at least {size} bytes on the"
            " input device"
        )
    if extra_reads:
        _check_disjoint(out, extra_reads)
        if workspace is not None:
            _check_disjoint(workspace.reshape(-1).view(torch.uint8)[:size], extra_reads)
    if torch.cuda.is_current_stream_capturing():
        _captured_graphs.add(graph)
    graph.execute(buffers, workspace, tensor_uids=uids)
    return out


# Release compiled kernels before the cuDNN runtime shuts down.
atexit.register(globals().pop, "_build_dense_graph", None)
atexit.register(_captured_graphs.clear)


def _prepare_dense(a, b, bias):
    m, k = a.shape
    if b.ndim != 2 or k != b.shape[0]:
        raise ValueError("Expected input [..., K] and weight [N, K]")
    n = b.shape[1]
    if not a.is_cuda or a.dtype != torch.bfloat16 or b.dtype != torch.bfloat16:
        raise ValueError("Expected BF16 input and weight")
    if bias is not None and (bias.shape != (n,) or bias.dtype != torch.bfloat16):
        raise ValueError("Expected a BF16 column bias on the input device")
    if not m or not n or not k:
        if b.device != a.device or (bias is not None and bias.device != a.device):
            raise ValueError("Expected BF16 operands on one CUDA device")
        if k % 8 or n % 8:
            raise ValueError("Batch-invariant BF16 GEMM requires K and N divisible by eight")
    else:
        if bias is not None and bias.stride(0) != 1:
            raise ValueError("Bias must have unit stride")
        row, col = a.stride()
        aligned = a.data_ptr() % 16 == 0
        if col != 1 or row < k or row % 8 or not aligned:
            if m == 1 and col == 1 and aligned:
                a = a.as_strided((1, k), (k, 1))
            else:
                a = a.clone(memory_format=torch.contiguous_format)
    return a, (
        a.shape,
        a.stride(),
        b.shape,
        b.stride(),
        () if bias is None else bias.shape,
        () if bias is None else bias.stride(),
    )


def _bf16_gemm(a, b, out, bias, workspace):
    try:
        key = (
            _binding_layout(a),
            _binding_layout(b),
            None if bias is None else _binding_layout(bias),
            None if out is None else _binding_layout(out),
        )
        geometry = _dense_layouts.get(key)
    except (AttributeError, RuntimeError, TypeError):
        key = geometry = None

    original_a, original_out = a, out
    if geometry is None:
        a, geometry = _prepare_dense(a, b, bias)
        m, k = a.shape
        n = b.shape[1]
        if out is not None:
            out = _output_matrix(out, (m, n), torch.bfloat16, a.device)
        if not m or not k or not n:
            if out is None:
                out = a.new_empty((m, n))
            else:
                _check_disjoint(out, (a, b, bias))
            if bias is None:
                out.detach().zero_()
            else:
                out.detach().copy_(bias.detach().expand(m, n))
            return out
        remember = key is not None and a is original_a and out is original_out
    else:
        remember = False

    a_shape, _, b_shape, _, _, _ = geometry
    extra_reads = (
        (original_a,) if a is not original_a and (out is not None or workspace is not None) else ()
    )
    if out is None:
        out = a.new_empty((a_shape[0], b_shape[1]))
    graph, size = _build_dense_graph(*geometry)
    if bias is None:
        buffers, uids = (a, b, out), _DENSE_UIDS
    else:
        buffers, uids = (a, b, out, bias), _BIASED_UIDS
    _execute_gemm(graph, size, buffers, uids, out, workspace, extra_reads)
    if remember:
        _dense_layouts.remember(key, geometry)
    return out


@_on_input_device
def _batch_invariant_mm(inp, weight, bias, out=None, workspace=None):
    """Map a TE projection to FlashInfer's two-dimensional A @ B convention."""
    if weight.ndim != 2:
        raise ValueError("Expected weight [N, K]")
    if inp.ndim == 2:
        result = _bf16_gemm(inp, weight.T, out, bias, workspace)
        return result if out is None else out
    if inp.ndim == 0:
        raise ValueError("Expected input [..., K]")
    leading = inp.shape[:-1]
    rows = math.prod(leading)
    a = inp.view(rows, inp.shape[-1])
    n = weight.shape[0]
    if out is None:
        return _bf16_gemm(a, weight.T, None, bias, workspace).view(*leading, n)
    matrix = _output_matrix(out, (*leading, n), torch.bfloat16, inp.device)
    _bf16_gemm(a, weight.T, matrix, bias, workspace)
    return out
