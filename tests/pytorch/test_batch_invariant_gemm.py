# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

import pytest
import torch

from transformer_engine.pytorch.cpp_extensions.batch_invariant_gemm import (
    batch_invariant_mm,
)


@pytest.mark.parametrize("biased", [False, True])
@pytest.mark.parametrize("transposed", [False, True])
def test_batch_invariant_bf16(biased, transposed):
    cudnn = pytest.importorskip("cudnn")
    if not hasattr(cudnn.numerical_note, "BATCH_INVARIANT"):
        pytest.skip("Requires a cuDNN Frontend build with batch-invariant GEMM")
    if torch.cuda.get_device_capability() not in ((10, 0), (10, 3), (10, 7)):
        pytest.skip("Requires a supported Blackwell GPU")

    g = torch.Generator().manual_seed(42)
    a = torch.randn(65, 512, generator=g).bfloat16().cuda()
    w = torch.randn(256, 512, generator=g).bfloat16().cuda()
    b = w.T if transposed else w.T.contiguous()
    bias = torch.randn(256, generator=g).bfloat16().cuda() if biased else None
    full = batch_invariant_mm(a, b, bias)
    single = batch_invariant_mm(a[32:33], b, bias)
    assert torch.equal(full[32:33].view(torch.int16), single.view(torch.int16))
    expected = a.cpu().double() @ b.cpu().double()
    if biased:
        expected += bias.cpu().double()
    torch.testing.assert_close(full.cpu().double(), expected, rtol=0.005, atol=0.01)
