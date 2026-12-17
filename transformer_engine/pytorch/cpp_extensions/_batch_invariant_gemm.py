# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Forward-only BF16 GEMM using cuDNN's batch-invariant numerical note."""

import atexit
from functools import cache, lru_cache
from typing import Optional

import torch

from transformer_engine.common.cudnn.graph import create_graph, import_cudnn
from .cudnn_wrappers import _get_cudnn_current_stream_handle


@cache
def _cudnn():
    cudnn = import_cudnn()
    if not hasattr(cudnn.numerical_note, "BATCH_INVARIANT"):
        raise RuntimeError("Install a cuDNN Frontend with batch-invariant GEMM support")

    atexit.register(_compiled_plan.cache_clear)
    return cudnn


@lru_cache(maxsize=256)
def _compiled_plan(handle, describe, dtype, args):
    cudnn = _cudnn()
    # A cuDNN plan belongs to the GPU of its execution handle.
    out_type = cudnn.data_type.BFLOAT16 if dtype == torch.bfloat16 else cudnn.data_type.HALF
    graph = create_graph(cudnn, out_type, handle)
    describe(cudnn, graph, out_type, *args)
    graph.select_numeric_notes([cudnn.numerical_note.BATCH_INVARIANT])
    graph.build()
    return graph, graph.get_workspace_size()


def _execute_gemm(describe, args, buffers, uids):
    out = buffers[-1]
    handle = _get_cudnn_current_stream_handle(_cudnn(), out.device)
    graph, size = _compiled_plan(handle, describe, out.dtype, args)
    workspace = out.new_empty((size,), dtype=torch.uint8) if size else None
    graph.execute(buffers, workspace, handle=handle, tensor_uids=uids)


def _describe_dense(cudnn, graph, bf16, m, k, n, a_stride, b_stride, biased):
    fp32 = cudnn.data_type.FLOAT
    a = graph.tensor(dim=(m, k), stride=a_stride, data_type=bf16).set_uid(1)
    b = graph.tensor(dim=(k, n), stride=b_stride, data_type=bf16).set_uid(2)
    y = graph.matmul(A=a, B=b)
    if biased:
        bias = graph.tensor(dim=(1, n), stride=(n, 1), data_type=bf16).set_uid(3)
        y = graph.add(a=y.set_data_type(fp32), b=bias)
    y.set_output(True).set_data_type(bf16).set_uid(4)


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
    out = a.new_empty((m, n))
    if bias is None:
        buffers, uids = (a, b, out), (1, 2, 4)
    else:
        buffers, uids = (a, b, bias, out), (1, 2, 3, 4)
    _execute_gemm(
        _describe_dense, (m, k, n, a.stride(), b.stride(), bias is not None), buffers, uids
    )
    return out
