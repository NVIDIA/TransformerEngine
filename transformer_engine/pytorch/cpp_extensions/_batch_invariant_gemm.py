# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Forward-only BF16 GEMM using cuDNN's batch-invariant numerical note."""

import atexit
from contextlib import nullcontext
from functools import cache, lru_cache
from typing import Optional

import torch

from transformer_engine.common.cudnn.graph import import_cudnn, round_up
from .cudnn_wrappers import _build_cudnn_pygraph, _execute_cudnn_graph


@cache
def _cudnn():
    cudnn = import_cudnn()
    if not hasattr(cudnn.numerical_note, "BATCH_INVARIANT"):
        raise RuntimeError("Install a cuDNN Frontend with batch-invariant GEMM support")

    atexit.register(_plan.cache_clear)
    return cudnn


def _bucket_rows(m):
    """Use powers of two through eight rows, then four buckets per doubling above 32."""
    if m <= 8:
        return 1 << (m - 1).bit_length() if m else 0
    step = max(8, 1 << ((m - 1).bit_length() - 3))
    return round_up(m, step)


@lru_cache(maxsize=256)
def _plan(device, m, k, n, a_stride, b_stride, biased):
    cudnn = _cudnn()
    bf16 = cudnn.data_type.BFLOAT16
    fp32 = cudnn.data_type.FLOAT
    graph = _build_cudnn_pygraph(bf16, device)
    a = graph.tensor(dim=(m, k), stride=a_stride, data_type=bf16).set_uid(1)
    b = graph.tensor(dim=(k, n), stride=b_stride, data_type=bf16).set_uid(2)
    y = graph.matmul(A=a, B=b)
    if biased:
        bias = graph.tensor(dim=(1, n), stride=(n, 1), data_type=bf16).set_uid(3)
        y = graph.add(a=y.set_data_type(fp32), b=bias)
    y.set_output(True).set_data_type(bf16).set_uid(4)
    graph.select_numeric_notes([cudnn.numerical_note.BATCH_INVARIANT])
    graph.build()
    return graph, graph.get_workspace_size()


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
    if a.stride(1) != 1 or a.stride(0) < k or a.stride(0) % 8 or a.data_ptr() % 16:
        raise ValueError("Expected a 16-byte-aligned input with aligned row-major strides")
    # A cuDNN plan fixes M. Duplicate valid rows for padding and discard their outputs.
    rows = _bucket_rows(m)
    if rows != m:
        a = torch.cat((a, a[: rows - m]))
    out = a.new_empty((rows, n))
    if bias is None:
        buffers, uids = (a, b, out), (1, 2, 4)
    else:
        buffers, uids = (a, b, bias, out), (1, 2, 3, 4)
    # cuDNN builds and launches on the operand device. Switch only for a cross-device call.
    device = a.device
    with (
        nullcontext() if device.index == torch.cuda.current_device() else torch.cuda.device(device)
    ):
        graph, size = _plan(device, rows, k, n, a.stride(), b.stride(), bias is not None)
        _execute_cudnn_graph(graph, buffers, size, device, tensor_uids=uids)
    return out if rows == m else out[:m]
