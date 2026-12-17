# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Forward-only BF16 GEMM using cuDNN's batch-invariant numerical note."""

import atexit
import math
from functools import wraps
from typing import Optional

import torch

from transformer_engine.common.cudnn.graph import import_cudnn

cudnn = import_cudnn()
if not hasattr(cudnn.numerical_note, "BATCH_INVARIANT"):
    raise RuntimeError("Install a cuDNN Frontend with batch-invariant GEMM support")

# Tensor UIDs follow the FlashInfer cuDNN GEMM convention.
A_UID, B_UID, ALPHA_UID = 0, 1, 2
A_SCALE_UID, B_SCALE_UID, BIAS_UID, OUT_UID = 3, 4, 7, 8
_DENSE_UIDS = (A_UID, B_UID, OUT_UID)
_BIASED_UIDS = (*_DENSE_UIDS, BIAS_UID)
_captured_graphs = set()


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
    if a_stride[1] != 1 or a_stride[0] < k or a_stride[0] % 8:
        raise ValueError("Expected aligned row-major strides for the input")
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


@_on_input_device
def _batch_invariant_mm(
    inp: torch.Tensor, weight: torch.Tensor, bias: Optional[torch.Tensor]
) -> torch.Tensor:
    """Apply a BF16 projection to the final input dimension."""
    shape, w_shape = inp.shape, weight.shape
    if not shape or len(w_shape) != 2 or shape[-1] != w_shape[1]:
        raise ValueError("Expected input [..., K] and weight [N, K]")
    if not inp.is_cuda or inp.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16:
        raise ValueError("Expected BF16 input and weight")
    n, k = w_shape
    m = shape[0] if len(shape) == 2 else math.prod(shape[:-1])
    a = inp if len(shape) == 2 else inp.view(m, k)
    if bias is not None and (bias.shape != (n,) or bias.dtype != torch.bfloat16):
        raise ValueError("Expected a BF16 column bias on the input device")
    if m == 0 or k == 0 or n == 0:
        # Empty products bypass cuDNN's binding checks.
        if weight.device != inp.device:
            raise ValueError("Expected BF16 operands on one CUDA device")
        if bias is not None and bias.device != inp.device:
            raise ValueError("Expected a BF16 column bias on the input device")
        if k % 8 or n % 8:
            raise ValueError("Batch-invariant BF16 GEMM requires K and N divisible by eight")
        if bias is None:
            return inp.new_zeros((*shape[:-1], n))
        return bias.detach().expand(*shape[:-1], n).clone()

    b = weight.T
    out = a.new_empty((m, n))
    if bias is None:
        buffers, uids = (a, b, out), _DENSE_UIDS
    else:
        buffers, uids = (a, b, out, bias), _BIASED_UIDS
    graph, size = _build_dense_graph(m, k, n, a.stride(), b.stride(), bias is not None)
    _execute_gemm(graph, size, buffers, uids, out)
    return out if len(shape) == 2 else out.view(*shape[:-1], n)
