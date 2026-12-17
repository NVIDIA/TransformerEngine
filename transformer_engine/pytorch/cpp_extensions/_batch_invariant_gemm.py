# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Forward-only BF16 GEMM using cuDNN's batch-invariant numerical note."""

import atexit
import math
from collections import OrderedDict
from functools import wraps
from threading import Lock
from typing import Optional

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
def _build_dense_graph(m, k, n, a_stride, b_stride, biased):
    dt = cudnn.data_type
    with cudnn.graph(handle=None, io_data_type=dt.BFLOAT16) as (graph, _):
        a = graph.tensor(name="a", dim=(m, k), stride=a_stride, data_type=dt.BFLOAT16).set_uid(
            A_UID
        )
        b = graph.tensor(name="b", dim=(k, n), stride=b_stride, data_type=dt.BFLOAT16).set_uid(
            B_UID
        )
        y = graph.matmul(A=a, B=b, compute_data_type=dt.FLOAT)
        if biased:
            bias = graph.tensor(name="bias", dim=(n,), stride=(1,), data_type=dt.BFLOAT16).set_uid(
                BIAS_UID
            )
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


def _execute_gemm(graph, size, buffers, uids, out):
    if torch.cuda.is_current_stream_capturing():
        _captured_graphs.add(graph)
    workspace = out.new_empty((size,), dtype=torch.uint8) if size else None
    graph.execute(buffers, workspace, tensor_uids=uids)
    return out


# Release compiled kernels before the cuDNN runtime shuts down.
atexit.register(globals().pop, "_build_dense_graph", None)
atexit.register(_captured_graphs.clear)


def _prepare_dense(inp, weight, bias):
    m, k = inp.shape
    w_shape = weight.shape
    if len(w_shape) != 2 or k != w_shape[1]:
        raise ValueError("Expected input [..., K] and weight [N, K]")
    if not inp.is_cuda or inp.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16:
        raise ValueError("Expected BF16 input and weight")
    n = w_shape[0]
    a = inp
    if bias is not None and (bias.shape != (n,) or bias.dtype != torch.bfloat16):
        raise ValueError("Expected a BF16 column bias on the input device")
    if m == 0 or k == 0 or n == 0:
        # Empty products bypass cuDNN's binding checks.
        if weight.device != inp.device or (bias is not None and bias.device != inp.device):
            raise ValueError("Expected BF16 operands on one CUDA device")
        if k % 8 or n % 8:
            raise ValueError("Batch-invariant BF16 GEMM requires K and N divisible by eight")
    else:
        row, col = a.stride()
        aligned = a.data_ptr() % 16 == 0
        if col != 1 or row < k or row % 8 or not aligned:
            if m == 1 and col == 1 and aligned:
                a = a.as_strided((1, k), (k, 1))
            else:
                a = a.clone(memory_format=torch.contiguous_format)
    return a, (m, k, n, a.stride(), weight.stride()[::-1], bias is not None)


@_on_input_device
def _batch_invariant_mm(
    inp: torch.Tensor, weight: torch.Tensor, bias: Optional[torch.Tensor]
) -> torch.Tensor:
    """Apply a BF16 projection to the final input dimension."""
    leading = None
    if inp.ndim != 2:
        shape = inp.shape
        if not shape:
            raise ValueError("Expected input [..., K] and weight [N, K]")
        leading = shape[:-1]
        inp = inp.view(math.prod(leading), shape[-1])

    try:
        key = (
            _binding_layout(inp),
            _binding_layout(weight),
            _binding_layout(bias) if bias is not None else None,
        )
        geometry = _dense_layouts.get(key)
    except (AttributeError, RuntimeError, TypeError):
        key = geometry = None

    a = inp
    if geometry is None:
        a, geometry = _prepare_dense(inp, weight, bias)
        m, k, n = geometry[:3]
        if m == 0 or k == 0 or n == 0:
            shape = (m, n) if leading is None else (*leading, n)
            return inp.new_zeros(shape) if bias is None else bias.detach().expand(shape).clone()
        remember = key is not None and a is inp
    else:
        remember = False

    m, n = geometry[0], geometry[2]
    out = a.new_empty((m, n))
    b = weight.T
    if bias is None:
        buffers, uids = (a, b, out), _DENSE_UIDS
    else:
        buffers, uids = (a, b, out, bias), _BIASED_UIDS
    graph, size = _build_dense_graph(*geometry)
    _execute_gemm(graph, size, buffers, uids, out)
    if remember:
        _dense_layouts.remember(key, geometry)
    return out if leading is None else out.view(*leading, n)
