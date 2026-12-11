# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Forward-only BF16 GEMM using cuDNN's batch-invariant numerical note."""

from functools import lru_cache

import torch


@lru_cache(maxsize=256)
def _plan(device, m, k, n, a_stride, b_stride, biased):
    import cudnn

    with torch.cuda.device(device):
        bf16 = cudnn.data_type.BFLOAT16
        fp32 = cudnn.data_type.FLOAT
        graph = cudnn.pygraph(
            io_data_type=bf16, intermediate_data_type=fp32, compute_data_type=fp32
        )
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


def batch_invariant_mm(a, b, bias=None):
    """Compute BF16 [M,K] @ [K,N], with optional BF16 column bias."""
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[0]:
        raise ValueError("Expected [M,K] and [K,N] operands")
    if (
        not a.is_cuda
        or b.device != a.device
        or a.dtype != torch.bfloat16
        or b.dtype != a.dtype
    ):
        raise ValueError("Expected BF16 operands on one CUDA device")
    m, k = a.shape
    n = b.shape[1]
    if bias is not None and (
        bias.shape != (n,) or bias.dtype != a.dtype or bias.device != a.device
    ):
        raise ValueError("Expected a BF16 column bias on the input device")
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
        graph.execute(bindings, torch.empty(size, dtype=torch.uint8, device=a.device))
    return out
