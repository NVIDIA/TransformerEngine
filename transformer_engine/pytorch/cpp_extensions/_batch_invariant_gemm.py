# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Forward-only BF16 GEMM using cuDNN's batch-invariant numerical note."""

import atexit
from functools import cache, lru_cache
from typing import Optional

import torch

from transformer_engine.common.cudnn.graph import import_cudnn
from .cudnn_wrappers import _build_cudnn_pygraph, _execute_cudnn_graph


@cache
def _cudnn():
    cudnn = import_cudnn()
    if not hasattr(cudnn.numerical_note, "BATCH_INVARIANT"):
        raise RuntimeError("Install a cuDNN Frontend with batch-invariant GEMM support")

    atexit.register(_plan.cache_clear)
    return cudnn


@lru_cache(maxsize=256)
def _plan(device, m, k, n, a_stride, b_stride, biased):
    cudnn = _cudnn()
    with torch.cuda.device(device):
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


@torch.library.custom_op("te::_batch_invariant_mm", mutates_args=())
def _batch_invariant_mm(
    a: torch.Tensor, b: torch.Tensor, bias: Optional[torch.Tensor]
) -> torch.Tensor:
    """Compute BF16 [M,K] @ [K,N], with an optional column bias."""
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[0]:
        raise ValueError("Expected [M,K] and [K,N] operands")
    if not a.is_cuda or b.device != a.device or a.dtype != torch.bfloat16 or b.dtype != a.dtype:
        raise ValueError("Expected BF16 operands on one CUDA device")
    m, k = a.shape
    n = b.shape[1]
    if bias is not None and (
        bias.shape != (n,) or bias.dtype != a.dtype or bias.device != a.device
    ):
        raise ValueError("Expected a BF16 column bias on the input device")
    if k % 8 or n % 8:
        raise ValueError("Batch-invariant BF16 GEMM requires K and N divisible by eight")
    if min(m, k, n) == 0:
        out = a.new_zeros((m, n))
        return out if bias is None else out + bias
    if a.stride(1) != 1 or a.stride(0) < k or a.stride(0) % 8 or a.data_ptr() % 16:
        a = a.clone(memory_format=torch.contiguous_format)
    if not (b.is_contiguous() or b.T.is_contiguous()) or b.data_ptr() % 16:
        b = b.clone(memory_format=torch.contiguous_format)
    out = a.new_empty((m, n))
    bindings = {1: a, 2: b, 4: out}
    if bias is not None:
        if not bias.is_contiguous() or bias.data_ptr() % 16:
            bias = bias.clone(memory_format=torch.contiguous_format)
        bindings[3] = bias.view(1, n)
    with torch.cuda.device(a.device):
        graph, size = _plan(a.device, m, k, n, a.stride(), b.stride(), bias is not None)
        _execute_cudnn_graph(graph, bindings, size, a.device)
    return out


@_batch_invariant_mm.register_fake
def _batch_invariant_mm_fake(a, b, bias):  # pylint: disable=unused-argument
    return a.new_empty((a.shape[0], b.shape[1]))


def _setup_context(ctx, inputs, output):  # pylint: disable=unused-argument
    a, b, _ = inputs
    ctx.save_for_backward(a, b)


def _backward(ctx, grad_output):
    a, b = ctx.saved_tensors
    da = grad_output @ b.T if ctx.needs_input_grad[0] else None
    db = a.T @ grad_output if ctx.needs_input_grad[1] else None
    dbias = grad_output.sum(dim=0) if ctx.needs_input_grad[2] else None
    return da, db, dbias


_batch_invariant_mm.register_autograd(_backward, setup_context=_setup_context)
