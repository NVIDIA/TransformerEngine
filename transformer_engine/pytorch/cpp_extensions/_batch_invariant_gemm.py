# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Forward-only BF16 GEMM using cuDNN's batch-invariant numerical note."""

import atexit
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
    a: torch.Tensor, b: torch.Tensor, bias: Optional[torch.Tensor]
) -> torch.Tensor:
    """Compute BF16 [M,K] @ [K,N], with an optional column bias."""
    if not a.is_cuda or b.device != a.device or a.dtype != torch.bfloat16 or b.dtype != a.dtype:
        raise ValueError("Expected BF16 operands on one CUDA device")
    m, k = a.shape
    n = b.shape[1]
    if bias is not None and (
        bias.shape != (n,) or bias.dtype != a.dtype or bias.device != a.device
    ):
        raise ValueError("Expected a BF16 column bias on the input device")
    if min(m, k, n) == 0:
        if k % 8 or n % 8:
            raise ValueError("Batch-invariant BF16 GEMM requires K and N divisible by eight")
        if bias is None:
            return a.new_zeros((m, n))
        return bias.detach().expand(m, n).clone()

    out = a.new_empty((m, n))
    if bias is None:
        buffers, uids = (a, b, out), _DENSE_UIDS
    else:
        buffers, uids = (a, b, out, bias), _BIASED_UIDS
    graph, size = _build_dense_graph(m, k, n, a.stride(), b.stride(), bias is not None)
    return _execute_gemm(graph, size, buffers, uids, out)
