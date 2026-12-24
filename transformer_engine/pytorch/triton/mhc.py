# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""PyTorch wrapper functions for mHC (manifold Hyper-Connection) Triton kernels."""

import os
from typing import Optional
import torch
import triton

from transformer_engine.common.triton.mhc import (
    _mhc_bwd_fused_dx_dphi,
    bwd_fused_grid,
    bwd_fused_num_psi_rows,
    _mhc_projection_bwd_fused_dphi,
    _mhc_projection_bwd_fused_dx,
    _mhc_scale_fwd_fused,
    _mhc_scale_bwd_fused,
    _mhc_expand_combine_fwd,
    _mhc_expand_combine_bwd,
    _mhc_aggregate_fwd,
    _mhc_aggregate_bwd,
    _mhc_projection_fwd_fused,
    _mhc_sinkhorn_fwd_fused_recompute,
    _mhc_sinkhorn_bwd_fused_recompute,
    _mhc_sinkhorn_fwd_fused,
    _mhc_sinkhorn_bwd_fused,
)
from transformer_engine.pytorch.cpp_extensions.gemm import general_gemm
from transformer_engine.pytorch.device import te_device_type

ENFORCE_DETERMINISTIC = os.environ.get("NVTE_ALLOW_NONDETERMINISTIC_ALGO", "1") == "0"


def _support_tma(x: torch.Tensor):
    # get_device_capability returns a (major, minor) tuple; TMA needs Hopper+ (major >= 9)
    return torch.cuda.get_device_capability(x.device)[0] >= 9


def _tma_aligned(t):
    return (t.stride(0) * t.element_size()) % 16 == 0 and t.data_ptr() % 16 == 0


_tma_allocator_initialized = False


def _init_tma_allocator():
    # TMA descriptors require a global memory allocation. Registered once on first use.
    global _tma_allocator_initialized  # pylint: disable=global-statement
    if _tma_allocator_initialized:
        return

    def alloc_fn(
        size: int, alignment: int, stream: Optional[int]
    ):  # pylint: disable=unused-argument
        return torch.empty(size, device=te_device_type(), dtype=torch.int8)

    triton.set_allocator(alloc_fn)
    _tma_allocator_initialized = True


def check_deterministic(operator: str, use_split_k: bool = False):
    """
    If the user enforces determinism (NVTE_ALLOW_NONDETERMINISTIC_ALGO=0), split-K/M/C reductions
    are disallowed because they reduce via atomic add, which is non-associative in floating point.
    The default (use_split_k=False) uses deterministic store/workspace reductions instead.
    """
    if use_split_k:
        assert not ENFORCE_DETERMINISTIC, (
            f"[{operator}]: use_split_k=True uses atomic add which violates determinism. Either set"
            " use_split_k=False or unset NVTE_ALLOW_NONDETERMINISTIC_ALGO=0."
        )


class _FusedBackward:
    """Links the mHCAggregateOp and mHCProjectionOp of one `mhc_generate_mix_and_aggregate` call
    so that their x gradients are written by one fused kernel.

    The projection forward also returns a zero-stride "link" tensor of shape (M, C), an input of
    the aggregate. The aggregate backward skips its grad_x = grad_out * H_pre write and returns
    grad_out as the link's gradient, so autograd hands it to the projection backward of the same
    backward call only (None if the aggregate did not run in it). The projection backward adds
    that term in `_mhc_bwd_fused_dx_dphi`, which also computes dphi in the same pass over x and,
    with a `fused_grad_x_acc_buffer`, adds the buffer (by then holding the x gradient of
    `mhc_fused_expand_combine`). Only the forward value H_pre is kept here.
    """

    __slots__ = ("h_pre",)

    def __init__(self):
        self.h_pre = None


def mhc_generate_mix_and_aggregate(
    x: torch.Tensor,
    phi: torch.Tensor,
    alpha: torch.Tensor,
    beta: torch.Tensor,
    norm_weight: Optional[torch.Tensor] = None,
    use_tf32: bool = True,
    fused_grad_x_acc_buffer: Optional[torch.Tensor] = None,
    use_split_k: bool = False,
):
    """
    Generate the mix matrix H_pre, H_post, H_res and apply H_pre to x to aggregate n streams
    This wraps projection, scale, sinkhorn, and aggregate operations into one function.

    To use mHC in your model:
    ```
    layer_input, H_post, H_res = mhc_generate_mix_and_aggregate(x, phi, alpha, beta)
    layer_output = layer(layer_input) # Attn / FFN layer
    x = mhc_fused_expand_combine(layer_output, bias, H_post, x, H_res)
    ```

    This API accepts both BF16 and FP32 parameters, though the DeepSeek V4 recipe is:
    - x: BF16
    - phi, alpha, beta: FP32

    Parameters
    ----------
    x : torch.Tensor,
        input tensor of shape (s, b, C, n), where s is the sequence length, b is the batch size, C is the hidden dimension per hyper connection, and n is the number of hyper connections,
        dtype is torch.bfloat16 or torch.float32
        Note that C is equal to the original hidden dimension divided by n.
    phi : torch.Tensor
        projection matrix of shape (N, nC), where N=2n+n*n (=24 for n=4), and nC is the hidden dimension after expansion (n times of C),
        dtype is torch.bfloat16 or torch.float32
    alpha : torch.Tensor
        scaling factor for H, of shape (3,), where
        alpha[0] is applied to H[:, 0:n] for H_pre
        alpha[1] is applied to H[:, n:2n] for H_post
        alpha[2] is applied to H[:, 2n:2n+n*n] for H_res
        dtype: torch.bfloat16 or torch.float32
    beta : torch.Tensor
        bias term for H, of shape (1, 2*n+n*n), where
        beta[0, 0:n] is applied to H[:, 0:n] for H_pre
        beta[0, n:2n] is applied to H[:, n:2n] for H_post
        beta[0, 2n:2n+n*n] is applied to H[:, 2n:2n+n*n] for H_res
        dtype is torch.bfloat16 or torch.float32
    norm_weight : torch.Tensor or None
        optional, the weight for RMSNorm, of shape (K,), which is the learnable per-element affine parameters (gamma) applied to RMSNorm
        dtype is torch.bfloat16 or torch.float32
    use_tf32 : bool
        whether to use TF32 for matrix multiplications
    fused_grad_x_acc_buffer : Optional[torch.Tensor]
        A pre-allocated buffer for inplace gradient accumulation to avoid PyTorch autograd overhead.
        If not None, triton kernels will accumulate the gradient of x into this same buffer to avoid copying the gradient by PyTorch, which should be reused
        during the backward of mhc_fused_aggregate, mhc_fused_expand_combine and mhc_fused_projection operations
        Note: the buffer must have dtype float32, and it will be cast to the activation's dtype and be returned in mhc_fused_projection
    use_split_k : bool
        whether to use split-K reduction with atomic adds in the projection. Faster for large K, but
        non-deterministic; requires NVTE_ALLOW_NONDETERMINISTIC_ALGO=1

    Returns
    -------
    out : torch.Tensor
        out of shape (s, b, C), which is the aggregated result after applying H_pre to x, which will be fed into attention / FFN
        with the same dtype as x
    H_post : torch.Tensor
        H_post of shape (s, b, n), which will be used in the post-processing after attention / FFN in `mhc_fused_expand_combine`
        with dtype float32
    H_res : torch.Tensor
        H_res of shape (s, b, n, n), which will be used to mix the residual connection in `mhc_fused_expand_combine`
        with dtype float32
    """
    check_deterministic("mhc_generate_mix_and_aggregate", use_split_k)
    s, b, C, n = x.shape
    assert (
        n == 4
    ), "Only n=4 is supported in this implementation, where n is the Hyper Connection number"
    if fused_grad_x_acc_buffer is not None:
        assert (
            fused_grad_x_acc_buffer.dtype == torch.float32
        ), "fused_grad_x_acc_buffer must be fp32"
        assert (
            fused_grad_x_acc_buffer.numel() == x.numel()
        ), "fused_grad_x_acc_buffer.numel() must match x.numel()"
    nC = n * C
    # One fused backward kernel writes the x gradients of the projection and the aggregate.
    fused_bwd = _FusedBackward()
    H, ms, link = mHCProjectionOp.apply(
        x.view(s * b, nC),
        phi,
        norm_weight,
        use_tf32,
        fused_grad_x_acc_buffer,
        use_split_k,
        fused_bwd,
    )
    H_pre, H_post, H_res = mhc_fused_scale(H, alpha, beta, ms, n)
    H_pre = H_pre.contiguous()  # done by mHCAggregateOp otherwise
    fused_bwd.h_pre = H_pre.detach()  # detached: no reference cycle through the graph
    H_res = mhc_fused_sinkhorn(H_res.view(s, b, n, n), n, recompute_hist=True, iters=20)
    out = mHCAggregateOp.apply(x, H_pre.view(s, b, n), n, use_tf32, fused_grad_x_acc_buffer, link)
    return out, H_post.view(s, b, n), H_res


def mhc_fused_sinkhorn(
    H_res: torch.Tensor, n: int = 4, recompute_hist: bool = True, iters: int = 20
):
    """
    Sinkhorn operation to compute the final H_res matrix (see eq. 19, section 4.3.1 of the DeepSeek mHC paper):

    The Sinkhorn operation conducts an iterative normalization process that alternately rescales rows and columns to sum to 1.
    This kernel performs this operation in the log space for numerical stability.

    Parameters
    ----------
    H_res : torch.Tensor
        input H_res matrix of shape (s, b, n, n) that needs to be normalized into a doubly stochastic matrix.
        dtype is torch.bfloat16 or torch.float32
    n : int
        number of hyper connections, where only n=4 is supported in the current implementation
    recompute_hist : bool
        whether to recompute the intermediate history in the backward pass to save memory
    iters : int
        number of Sinkhorn iterations, according to the DeepSeek paper 20 is enough for convergence

    Returns
    -------
    out : torch.Tensor
        out of shape (s, b, n, n), which is the final H_res after Sinkhorn normalization
        with the same dtype as H_res
    """
    assert n == 4, "Only n=4 is supported in this implementation"
    out = mHCSinkhornOp.apply(H_res, n, recompute_hist, iters)
    return out


def mhc_fused_scale(
    H: torch.Tensor,
    alpha: torch.Tensor,
    beta: torch.Tensor,
    ms: torch.Tensor,
    n: int,
):
    """
    Fused scale operation to compute the scaled H matrices (see eq. 16-18, section 4.3.1 of the DeepSeek mHC paper):

    H_pre = H[:, 0:n] * alpha[0] / sqrt(ms) + beta[0:n]
    H_post = H[:, n:2n] * alpha[1] / sqrt(ms) + beta[n:2n]
    H_res = H[:, 2n:2n+n*n] * alpha[2] / sqrt(ms) + beta[2n:2n+n*n]

    H_pre = sigmoid(H_pre)
    H_post = 2*sigmoid(H_post)

    Parameters
    ----------
    H : torch.Tensor
        input H matrix of shape (M, 32), where M=s*b, and only the first N elements in the last dimension are valid
    alpha : torch.Tensor
        scaling factor for H, of shape (3,), where
        alpha[0] is applied to H[:, 0:n] for H_pre
        alpha[1] is applied to H[:, n:2n] for H_post
        alpha[2] is applied to H[:, 2n:2n+n*n] for H_res
    beta : torch.Tensor
        bias term for H, of shape (1, 2*n+n*n), where
        beta[0, 0:n] is applied to H[:, 0:n] for H_pre
        beta[0, n:2n] is applied to H[:, n:2n] for H_post
        beta[0, 2n:2n+n*n] is applied to H[:, 2n:2n+n*n] for H_res
        Note: we assume alpha and beta have the same dtype, and according to the DeepSeek paper they should be fp32
    ms : torch.Tensor
        mean square for each row of H from the projection kernel, of shape (M,), used for RMSNorm scaling
    n : int
        number of hyper connections, where only n=4 is supported in the current implementation

    Returns
    -------
    h_pre : torch.Tensor
        Scaled H_pre of shape (M, n), which aggregates (s, b, C, n) input of a Hyper Connection block into (s, b, n) as the input of attention / MLP,
        with the same dtype as H
    h_post : torch.Tensor
        Scaled H_post of shape (M, n), which expands the output of attention / MLP of shape (s, b, n) back to (s, b, C, n) for the residual connection,
        with the same dtype as H
    h_res : torch.Tensor
        Scaled H_res of shape (M, n*n), which mixes the n streams of the (s, b, C, n) input of a Hyper Connection block,
        with the same dtype as H

    """
    assert n == 4, "Only n=4 is supported in this implementation"
    out = mHCScaleFusedOp.apply(H, alpha, beta, ms, n)
    h_pre = out[..., :n]
    h_post = out[..., n : 2 * n]
    h_res = out[..., 2 * n : n * n + 2 * n]
    return h_pre, h_post, h_res


def mhc_fused_aggregate(
    x: torch.Tensor,
    H_pre: torch.Tensor,
    n: int,
    use_tf32: bool = True,
    fused_grad_x_acc_buffer: Optional[torch.Tensor] = None,
):
    """
    Aggregate operation to merge n activation streams into one (see section 4.3.1 of the DeepSeek mHC paper):
    out = x @ H_pre: (s, b, C, n) @ (s, b, n, 1) -> (s, b, C, 1) -> (s, b, C) after squeezing the last dimension

    Parameters
    ----------
    x : torch.Tensor
        input activation tensor of shape (s, b, C, n),
        where s is the sequence length, b is the batch size, C is the hidden dimension per hyper connection, and n is the number of hyper connections. Note that C is equal to the original hidden dimension divided by n.
        dtype is torch.bfloat16 or torch.float32
    H_pre: torch.Tensor
        input H_pre matrix of shape (s, b, n)
        dtype is torch.bfloat16 or torch.float32
    n: int
        number of hyper connections, where only n=4 is supported in the current implementation
    use_tf32: bool
        whether to use TF32 precision for matmul operations. If False, it will use ieee for better precision.
        This is mainly used by our unittests since TF32 precision will introduce some errors and cause tests to fail
    fused_grad_x_acc_buffer : Optional[torch.Tensor]
        A pre-allocated buffer for inplace gradient accumulation to avoid PyTorch autograd overhead.
        If not None, triton kernels will accumulate the gradient of x into this same buffer to avoid copying the gradient by PyTorch.
        This optimization requires the operation order to be mhc_fused_projection -> mhc_fused_aggregate -> mhc_fused_expand_combine.
        Note: the buffer must have dtype float32, and it will be cast to the activation's dtype and be returned in mhc_fused_projection

    Returns
    -------
    out: torch.Tensor
         output activation tensor of shape (s, b, C), which is the aggregated output after merging n hyper connections,
         with the same dtype as x
    """
    assert n == 4, "Only n=4 is supported in this implementation"
    if fused_grad_x_acc_buffer is not None:
        assert (
            fused_grad_x_acc_buffer.dtype == torch.float32
        ), "fused_grad_x_acc_buffer must be fp32"
        assert (
            fused_grad_x_acc_buffer.numel() == x.numel()
        ), "fused_grad_x_acc_buffer.numel() must match x.numel()"
    out = mHCAggregateOp.apply(x, H_pre, n, use_tf32, fused_grad_x_acc_buffer)
    return out


def mhc_fused_expand_combine(
    f: torch.Tensor,
    bias: torch.Tensor,
    H_post: torch.Tensor,
    x: torch.Tensor,
    H_res: torch.Tensor,
    n: int,
    use_tf32: bool = True,
    fused_grad_x_acc_buffer: Optional[torch.Tensor] = None,
):
    """
    Expand and combine operation for merging n hyper connections (see section 4.3.1 of the DeepSeek mHC paper):

    out = (f [+ bias]) @ H_post + x @ H_res: (s, b, C, 1) @ (s, b, 1, n) + (s, b, C, n) @ (s, b, n, n) -> (s, b, C, n)

    Parameters
    ----------
    f : torch.Tensor
        input activation tensor of shape (s, b, C), which is the output from the attention / FFN sub-layer in a transformer block
        dtype is torch.bfloat16 or torch.float32
    bias : torch.Tensor or None
        optional bias tensor of shape (C,) from the last linear layer, where f + bias is fused in this kernel for better performance
        dtype is torch.bfloat16 or torch.float32
    H_post : torch.Tensor
        input H_post matrix of shape (s, b, n)
        dtype is torch.bfloat16 or torch.float32
    x : torch.Tensor
        input activation tensor of shape (s, b, C, n), which is the hyper connection input before the aggregation operation
        dtype is torch.bfloat16 or torch.float32
    H_res : torch.Tensor
        input H_res matrix of shape (s, b, n, n)
        dtype is torch.bfloat16 or torch.float32
    n : int
        number of hyper connections, where only n=4 is supported in the current implementation
    use_tf32 : bool
        whether to use TF32 precision for matmul operations. If False, it will use IEEE or TF32x3 for better precision.
        Due to a triton bug (https://github.com/triton-lang/triton/issues/10176), we will use TF32x3 if x is bf16 and phi is fp32, or use IEEE if otherwise.
        This is mainly used by our unittests since TF32 precision will introduce some errors and cause tests to fail
    fused_grad_x_acc_buffer : Optional[torch.Tensor]
        A pre-allocated buffer for inplace gradient accumulation to avoid PyTorch autograd overhead.
        If not None, triton kernels will accumulate the gradient of x into this same buffer to avoid copying the gradient by PyTorch.
        This optimization requires the operation order to be mhc_fused_projection -> mhc_fused_aggregate -> mhc_fused_expand_combine.
        Note: the buffer must have dtype float32, and it will be cast to the activation's dtype and be returned in mhc_fused_projection

    Returns
    -------
    out : torch.Tensor
        out of shape (s, b, C, n), which is the expanded and combined output after merging n hyper connections,
        with the same dtype as x
    """
    assert n == 4, "Only n=4 is supported in this implementation"
    if fused_grad_x_acc_buffer is not None:
        assert (
            fused_grad_x_acc_buffer.dtype == torch.float32
        ), "fused_grad_x_acc_buffer must be fp32"
        assert (
            fused_grad_x_acc_buffer.numel() == x.numel()
        ), "fused_grad_x_acc_buffer.numel() must match x.numel()"
    out = mHCExpandCombineOp.apply(
        f,
        bias,
        H_post,
        x,
        H_res,
        n,
        use_tf32,
        fused_grad_x_acc_buffer,
    )
    return out


def mhc_fused_projection(
    x: torch.Tensor,
    phi: torch.Tensor,
    use_tf32: bool = True,
    norm_weight: Optional[torch.Tensor] = None,
    fused_grad_x_acc_buffer: Optional[torch.Tensor] = None,
    use_split_k: bool = False,
):
    """
    Fused projection operation to compute H matrices and mean square for RMSNorm (see eq. 14-15, section 4.3.1 of the DeepSeek mHC paper):

    H = x @ phi^T: (M, K) @ (K, N) -> (M, N), which is padded to (M, 32) for better memory access pattern in the next kernels.
    ms = mean(x^2, dim=-1): (M,)

    If norm_weight is provided, it will be absorbed into phi. In this case, the operation becomes:
    Projection:
    - H = x @ (phi.T * norm_weight) = x @ phi.T * norm_weight
    - ms = mean(x^2, dim=-1)
    - H = H / sqrt(ms) = x @ (phi.T * norm_weight) / sqrt(ms), where this step is fused into `mhc_fused_scale`
    which is equivalent to performing the computation in the normal order:
    - x_normalized = RMSNorm(x) = x * norm_weight / sqrt(ms)
    - H = x_normalized @ phi.T = (x / sqrt(ms) @ phi.T) * norm_weight

    Note: the current implementation only supports n=4

    Parameters
    ----------
    x : torch.Tensor
        input tensor of shape (M, K), where M=s*b is the batch size and K=nC is the hidden dimension after expansion.
        dtype is torch.bfloat16 or torch.float32
    phi : torch.Tensor
        projection matrix of shape (N, K), where N=2n+n*n (=24 for n=4)
        dtype is torch.bfloat16 or torch.float32
    use_tf32 : bool
        whether to use TF32 precision for matmul operations. If False, it will use IEEE or TF32x3 for better precision.
        Due to a triton bug (https://github.com/triton-lang/triton/issues/10176), `mhc_fused_projection` will use TF32x3 if x is bf16 and phi is fp32, or use IEEE if otherwise.
        This is mainly used by our unittests since TF32 precision will introduce some errors and cause tests to fail.
    norm_weight : torch.Tensor or None
        optional, the weight for RMSNorm, of shape (K,), which is the learnable per-element affine parameters (gamma) applied to RMSNorm
        dtype is torch.bfloat16 or torch.float32
    fused_grad_x_acc_buffer : Optional[torch.Tensor]
        A pre-allocated buffer for inplace gradient accumulation to avoid PyTorch autograd overhead.
        If not None, triton kernels will accumulate the gradient of x into this same buffer to avoid copying the gradient by PyTorch.
        This optimization requires the operation order to be mhc_fused_projection -> mhc_fused_aggregate -> mhc_fused_expand_combine.
        Note: the buffer must have dtype float32, and it will be cast to the activation's dtype and be returned in mhc_fused_projection
    use_split_k : bool
        whether to use split-K reduction with atomic adds for the projection. Faster for large K, but
        non-deterministic; requires NVTE_ALLOW_NONDETERMINISTIC_ALGO=1

    Returns
    -------
    H : torch.Tensor
        Projected matrix of shape (M, 32), where only the first N elements in the last dimension are valid,
        with dtype float32
    ms : torch.Tensor
        Mean square of shape (M,), which is used for RMSNorm in the next kernel,
        with dtype float32
    """
    assert (
        phi.shape[0] == 24
    ), "Currently only n=4 is supported, which means phi should have 24 in its first dimension"
    check_deterministic("mhc_fused_projection", use_split_k)
    if fused_grad_x_acc_buffer is not None:
        assert (
            fused_grad_x_acc_buffer.dtype == torch.float32
        ), "fused_grad_x_acc_buffer must be fp32"
        assert (
            fused_grad_x_acc_buffer.numel() == x.numel()
        ), "fused_grad_x_acc_buffer.numel() must match x.numel()"
    H, ms = mHCProjectionOp.apply(
        x, phi, norm_weight, use_tf32, fused_grad_x_acc_buffer, use_split_k
    )
    return H, ms


class mHCProjectionOp(torch.autograd.Function):
    """
    PyTorch operator for the fused projection operation in mHC, whose wrapper API is mhc_fused_projection.
    """

    @staticmethod
    def forward(
        ctx,
        x,
        phi,
        norm_weight=None,
        use_tf32=True,
        fused_grad_x_acc_buffer=None,
        use_split_k=False,
        fused_bwd=None,
    ):
        """
        The forward pass of the fused projection operation. Computes H = x @ phi^T and the mean
        If norm_weight is provided, it will be absorbd by phi
        square ms = mean(x^2, dim=-1) for RMSNorm in a single fused kernel.

        Parameters:
        ctx : The context object.
        x (tensor): The input tensor of shape (M, K), where M=s*b is the flattened batch dimension and K=nC is the hidden dimension after expansion.
        phi (tensor): The projection matrix of shape (N, K), where N=2n+n*n (=24 for n=4).
        norm_weight (tensor or None): Optional, or tensor of shape (K,). RMSNorm's learnable per-element affine parameters
        use_tf32 (bool): Whether to use TF32 precision for matmul operations. If False, uses IEEE or TF32x3 for better precision.
                         Due to a triton bug (https://github.com/triton-lang/triton/issues/10176), we will use TF32x3 if x is bf16 and phi is fp32, or use IEEE if otherwise.
        n (int): Number of hyper connections, where only n=4 is supported in the current implementation.
        fused_grad_x_acc_buffer (torch.Tensor or None): A pre-allocated buffer for inplace gradient accumulation to avoid PyTorch autograd overhead.
        fused_bwd (_FusedBackward or None): Set by `mhc_generate_mix_and_aggregate` to compute the backward with `_mhc_bwd_fused_dx_dphi`.

        Returns:
        tuple: A tuple of (H, ms) where H is the projected matrix of shape (M, 32) padded for memory alignment (only the first N elements are valid), and ms is the mean square of shape (M,) in FP32.
        With fused_bwd, also a zero-stride (M, K // 4) link tensor for the linked mHCAggregateOp (see _FusedBackward).
        """
        x = x.contiguous()
        phi = phi.contiguous()

        ctx.use_tf32 = use_tf32
        ctx.dtype = x.dtype

        M, K = x.shape
        device = x.device

        N = phi.shape[0]

        # Pad H to (s, b, 32) for better memory access pattern in the kernel, but only the first N elements in the last dimension are valid
        H = torch.zeros((M, 32), device=device, dtype=torch.float32)
        ms = torch.zeros((M,), device=device, dtype=torch.float32)

        # pylint: disable=unnecessary-lambda-assignment
        grid = lambda META: (
            triton.cdiv(M, META["BLOCK_SIZE_M"]),
            triton.cdiv(K, META["BLOCK_SIZE_K"]),
        )

        ctx.save_for_backward(x, phi, ms, norm_weight)
        ctx.phi_dtype = phi.dtype
        ctx.fused_grad_x_acc_buffer = fused_grad_x_acc_buffer
        ctx.use_split_k = use_split_k
        ctx.fused_bwd = fused_bwd
        if fused_bwd is not None:
            # The link's gradient must stay None when the aggregate backward does not run.
            ctx.set_materialize_grads(False)

        if norm_weight is not None:
            phi = phi * norm_weight.to(torch.float32)
        elif not use_tf32 and x.dtype == torch.bfloat16 and phi.dtype == torch.bfloat16:
            # tl.dot ignores input_precision when both operands are bf16 and always uses the
            # bf16 MMA, Upcast phi so the dot becomes fp32 x fp32 and honors the tf32x3 precision selected below.
            phi = phi.to(torch.float32)

        use_tma = _support_tma(x) and _tma_aligned(x) and _tma_aligned(phi)
        if use_tma:
            _init_tma_allocator()

        precision = "tf32" if ctx.use_tf32 else "ieee"
        # If upcasting from bf16 to fp32 takes place inside the triton kernel, triton will ignore "ieee" precision and use tf32 anyway
        # See https://github.com/triton-lang/triton/issues/10176 for detail.
        # Therefore, we need to use tf32x3 instead which at least has better accuracy than tf32 just to make the tests pass. In production
        # precision should be tf32 so it's not affected.
        if precision == "ieee" and x.dtype == torch.bfloat16 and phi.dtype == torch.float32:
            precision = "tf32x3"
        ctx.precision = precision

        _mhc_projection_fwd_fused[grid](
            x_ptr=x,  # (M, K)
            phi_ptr=phi,  # (N, K)
            h_ptr=H,  # (M, 32)
            ms_ptr=ms,  # (M,)
            M=M,
            N=N,
            K=K,
            stride_xm=K,
            stride_xk=1,
            stride_phin=K,
            stride_phik=1,
            stride_hm=32,
            stride_hn=1,
            stride_ms=1,
            stride_norm_weight=1,
            BLOCK_SIZE_N=32,
            precision=precision,
            USE_SPLIT_K=use_split_k,
            USE_TMA=use_tma,
        )

        if fused_bwd is not None:
            # Carries the aggregate's grad_out to this op's backward through autograd; no memory.
            link = torch.empty_strided((M, K // 4), (0, 0), device=device, dtype=x.dtype)
            return H, ms, link
        return H, ms  # Keep both in fp32, which will be passed to sigmoid in mHCScaleFusedOp

    @staticmethod
    def backward(ctx, grad_H, grad_ms, grad_link=None):
        """
        The backward pass of the fused projection operation. Computes gradients for x and phi.

        - grad_psi = grad_H^T @ x: (2n + n^2, M) @ (M, nC) = (2n + n^2, nC), where grad_H's last dim is padded to 32
        If norm_weight is None:
        - grad_phi = grad_psi
        Otherwise,
        - grad_phi = grad_psi * norm_weight: (2n + n^2, nC) * (nC,) = (2n + n^2, nC)
        - grad_norm_weight = sum(grad_psi * phi, dim=0): ((2n + n^2, nC) * (2n + n^2, nC)).sum(dim=0) -> (nC,)
        Reorder a bit:
        - grad_phi = grad_H^T @ x * norm_weight
        - grad_norm_weight = sum((grad_H^T @ x) * phi, dim=0)

        - grad_x = grad_H @ phi + 2 * x * grad_ms / K, where the second term is the gradient contribution from
        the mean square computation fused in the forward pass.

        Parameters:
        ctx : The context object with saved tensors.
        grad_H (tensor): The gradient of the loss with respect to H, of shape (M, 32).
        grad_ms (tensor): The gradient of the loss with respect to the mean square, of shape (M,).

        Returns:
        tuple: A tuple with the gradients (grad_x, grad_phi, grad_norm_weight, None).
        """
        x, phi, ms, norm_weight = ctx.saved_tensors
        M, K = x.shape
        device = x.device

        N = phi.shape[0]

        if ctx.fused_bwd is not None:  # gradients are not materialized
            if grad_H is None:
                grad_H = torch.zeros((M, 32), device=device, dtype=torch.float32)
            if grad_ms is None:
                grad_ms = torch.zeros((M,), device=device, dtype=torch.float32)

        grad_H = grad_H.contiguous().view(M, -1)
        grad_ms = grad_ms.contiguous().view(
            M,
        )
        ms = ms.contiguous().view(
            M,
        )

        if ctx.fused_bwd is not None:
            return mHCProjectionOp._fused_backward(
                ctx, x, phi, norm_weight, grad_H, grad_ms, grad_link
            )

        if ctx.fused_grad_x_acc_buffer is not None:
            grad_x = ctx.fused_grad_x_acc_buffer.view_as(x)
        else:
            grad_x = torch.empty((M, K), device=device, dtype=x.dtype)

        if norm_weight is not None:
            # With norm_weight, we need a fused kernel to perform GEMM and output both phi & norm_weight gradients
            # pylint: disable=unnecessary-lambda-assignment
            grid = lambda META: (
                triton.cdiv(K, META["BLOCK_SIZE_K"]),
                triton.cdiv(M, META["BLOCK_SIZE_M"]),
            )

            # For reduction over M, we should prefer parallelizing over M since it's likely to be better, unless determinism is enforced
            if ctx.use_split_k:
                # atomic_add accumulation needs zeroed fp32 accumulators
                grad_phi = torch.zeros_like(phi, dtype=torch.float32)
                grad_norm_weight = torch.zeros_like(norm_weight, dtype=torch.float32)
            else:
                # Otherwise we don't need zeroed fp32 buffer since we don't do atomic add in this path
                grad_phi = torch.empty_like(phi)
                grad_norm_weight = torch.empty_like(norm_weight)

            _mhc_projection_bwd_fused_dphi[grid](
                x_ptr=x,  # (M, K)
                grad_H_ptr=grad_H,  # (M, 32)
                phi_ptr=phi,  # (N, K)
                norm_weight_ptr=norm_weight,  # (K,)
                grad_phi_ptr=grad_phi,  # (N, K)
                grad_norm_weight_ptr=grad_norm_weight,  # (K,)
                M=M,
                N=N,
                K=K,
                stride_xm=K,
                stride_xk=1,
                stride_grad_Hm=32,
                stride_grad_Hn=1,
                stride_phin=K,
                stride_phik=1,
                stride_norm_weight=1,
                stride_grad_phin=K,
                stride_grad_phik=1,
                stride_grad_norm_weight=1,
                BLOCK_SIZE_N=32,
                precision="tf32" if ctx.use_tf32 else "ieee",
                USE_SPLIT_M=ctx.use_split_k,
            )

            grad_phi = grad_phi.to(phi.dtype)
            grad_norm_weight = grad_norm_weight.to(norm_weight.dtype)
        else:
            # Without norm_weight, this is only a GEMM with no fusion needed so we let cuBLAS handle it
            grad_phi = general_gemm(
                x.to(grad_H.dtype), grad_H, out_dtype=torch.float32, layout="NT"
            )[0][:N, :]
            grad_phi = grad_phi.to(phi.dtype)
            grad_norm_weight = None

        # pylint: disable=unnecessary-lambda-assignment
        grid = lambda META: (
            triton.cdiv(M, META["BLOCK_SIZE_M"]),
            triton.cdiv(K, META["BLOCK_SIZE_K"]),
        )

        _mhc_projection_bwd_fused_dx[grid](
            x_ptr=x,
            grad_x_ptr=grad_x,  # (M, K)
            phi_ptr=phi,  # (N, K)
            norm_weight_ptr=norm_weight,  # (K,)
            grad_h_ptr=grad_H,  # (M, 32)
            grad_ms_ptr=grad_ms,  # (M,)
            M=M,
            N=N,
            K=K,
            stride_xm=K,
            stride_xk=1,
            stride_grad_xm=K,
            stride_grad_xk=1,
            stride_phin=K,
            stride_phik=1,
            stride_norm_weight=1,
            stride_grad_phin=K,
            stride_grad_phik=1,
            stride_grad_hm=32,
            stride_grad_hn=1,
            stride_grad_ms=1,
            BLOCK_SIZE_N=32,
            precision=ctx.precision,
            FUSE_GRAD_X_ACC=ctx.fused_grad_x_acc_buffer is not None,
            HAS_NORM_WEIGHT=norm_weight is not None,
        )

        return grad_x.to(x.dtype), grad_phi, grad_norm_weight, None, None, None, None

    @staticmethod
    def _fused_backward(ctx, x, phi, norm_weight, grad_H, grad_ms, grad_agg):
        """
        Backward with `_mhc_bwd_fused_dx_dphi`: one pass over x writes
        grad_x = grad_H @ (phi * norm_weight) + 2 * x * grad_ms / K
                 [+ grad_agg * H_pre of the linked mHCAggregateOp] [+ fused_grad_x_acc_buffer]
        and the partial grad_psi = grad_H^T @ x, reduced here into grad_phi and grad_norm_weight.
        """
        M, K = x.shape
        N = phi.shape[0]
        n = 4
        has_agg = grad_agg is not None  # None if the aggregate backward did not run
        H_pre = ctx.fused_bwd.h_pre
        grad_x_add = ctx.fused_grad_x_acc_buffer
        if grad_x_add is not None:
            grad_x_add = grad_x_add.view(M, K)

        grad_x = torch.empty((M, K), device=x.device, dtype=x.dtype)
        num_sms = torch.cuda.get_device_properties(x.device).multi_processor_count
        num_psi_rows = bwd_fused_num_psi_rows(M, K, num_sms)
        grad_psi = torch.empty((num_psi_rows, 32, K), device=x.device, dtype=torch.float32)

        use_tma = (
            _support_tma(x) and _tma_aligned(x) and (grad_x_add is None or _tma_aligned(grad_x_add))
        )
        if use_tma:
            # TMA descriptors require a global memory allocation. triton.set_allocator stores the
            # allocator in a ContextVar, so it is set here, in the autograd engine's thread.
            triton.set_allocator(
                lambda size, alignment, stream: torch.empty(size, device=x.device, dtype=torch.int8)
            )
        if ctx.use_tf32 and x.dtype == torch.bfloat16:
            # grad_H is split into bf16 hi + lo parts for two bf16 MMAs on the bf16 x tile.
            precision_dphi = "bf16x2"
        elif ctx.use_tf32 and norm_weight is not None:
            precision_dphi = "tf32"
        elif ctx.use_tf32:
            # Without norm_weight the per-op backward computes dphi with an fp32 cuBLAS GEMM; tf32x3
            # keeps the fused path as accurate for fp32 x.
            precision_dphi = "tf32x3"
        else:
            # See https://github.com/triton-lang/triton/issues/10176 and mHCProjectionOp.forward.
            precision_dphi = "tf32x3" if x.dtype == torch.bfloat16 else "ieee"

        _mhc_bwd_fused_dx_dphi[bwd_fused_grid(M, K, num_sms)](
            x_ptr=x,
            phi_ptr=phi,
            norm_weight_ptr=norm_weight,
            grad_h_ptr=grad_H,
            grad_ms_ptr=grad_ms,
            grad_agg_ptr=grad_agg.view(M, K // n) if has_agg else None,
            h_pre_ptr=H_pre.to(torch.float32).view(M, n) if has_agg else None,
            grad_x_add_ptr=grad_x_add,
            grad_x_ptr=grad_x,
            grad_psi_ptr=grad_psi,
            num_psi_rows=num_psi_rows,
            M=M,
            N=N,
            K=K,
            n=n,
            BLOCK_SIZE_N=32,
            precision=ctx.precision,
            precision_dphi=precision_dphi,
            HAS_NORM_WEIGHT=norm_weight is not None,
            HAS_AGG=has_agg,
            HAS_ADD=grad_x_add is not None,
            USE_TMA=use_tma,
        )

        grad_psi = grad_psi.sum(dim=0)[:N]  # Deterministic reduction of the partials
        if norm_weight is not None:
            grad_phi = (grad_psi * norm_weight.to(torch.float32)[None, :]).to(phi.dtype)
            grad_norm_weight = (grad_psi * phi.to(torch.float32)).sum(dim=0).to(norm_weight.dtype)
        else:
            grad_phi, grad_norm_weight = grad_psi.to(phi.dtype), None
        return grad_x, grad_phi, grad_norm_weight, None, None, None, None


class mHCScaleFusedOp(torch.autograd.Function):
    """
    PyTorch operator for the fused scale operation in mHC, whose wrapper API is mhc_fused_scale.
    """

    @staticmethod
    def forward(ctx, H, alpha, beta, ms, n):
        """
        The forward pass of the fused scale operation. Applies RMSNorm scaling, bias, and activation
        functions to produce H_pre, H_post, and H_res:

        H_pre  = sigmoid(H[:, 0:n] * alpha[0] / sqrt(ms) + beta[0:n])
        H_post = 2 * sigmoid(H[:, n:2n] * alpha[1] / sqrt(ms) + beta[n:2n])
        H_res  = H[:, 2n:2n+n*n] * alpha[2] / sqrt(ms) + beta[2n:2n+n*n]

        Parameters:
        ctx : The context object.
        H (tensor): The input H matrix of shape (M, 32), where only the first N=2n+n*n elements are valid.
        alpha (tensor): The scaling factors of shape (3,), one for each of H_pre, H_post, H_res.
        beta (tensor): The bias terms of shape (1, 2n+n*n).
        ms (tensor): The mean square from the projection kernel, of shape (M,), used for RMSNorm scaling.
        n (int): The number of hyper connections (only n=4 is supported).

        Returns:
        tensor: The scaled output of shape (M, 32), where only the first N elements are valid.
        """

        ctx.dtype = H.dtype
        H = H.to(torch.float32)
        alpha = alpha.to(torch.float32)
        beta = beta.to(torch.float32)
        ms = ms.to(torch.float32)

        M, _ = H.shape

        H = H.contiguous()
        beta = beta.contiguous()
        ms = ms.contiguous()

        out = torch.empty(
            (M, 32), device=H.device, dtype=H.dtype
        )  # Pad the output to 32 in the last dimension

        # pylint: disable=unnecessary-lambda-assignment
        grid = lambda META: (triton.cdiv(M, META["BLOCK_SIZE_M"]),)

        _mhc_scale_fwd_fused[grid](
            h_ptr=H,  # (M, N), which is padded to (M, 32)
            b_ptr=beta,  # (N,)
            a_ptr=alpha,  # (N,)
            ms_ptr=ms,  # (M,)
            out_ptr=out,  # (M, N), which is padded to (M, 32)
            M=M,
            n=n,
            stride_hm=32,
            stride_hn=1,
            stride_a=1,
            stride_b=1,
            stride_ms=1,
            stride_out_m=32,
            stride_out_n=1,  # strides for out, which is padded to 32 in the last dimension
            BLOCK_SIZE_N=32,
            eps=torch.finfo(ms.dtype).eps,
        )

        ctx.save_for_backward(H, alpha, ms, out)
        ctx.n = n

        return out.to(ctx.dtype)  # Cast back to the original dtype of H

    @staticmethod
    def backward(ctx, grad_out):
        """
        The backward pass of the fused scale operation. Computes gradients for H, alpha, beta, and ms
        by backpropagating through the sigmoid activations, RMSNorm scaling, and bias additions.

        Parameters:
        ctx : The context object with saved tensors.
        grad_out (tensor): The gradient of the loss with respect to the output, of shape (M, 32).

        Returns:
        tuple: A tuple with the gradients (grad_H, grad_alpha, grad_beta, grad_ms, None).
        """
        H, alpha, ms, out = ctx.saved_tensors
        n = ctx.n

        grad_out = grad_out.contiguous()
        grad_out = grad_out.to(torch.float32)

        M, _ = grad_out.shape
        N = 2 * n + n * n

        grad_h = torch.zeros(
            (M, 32), device=grad_out.device, dtype=grad_out.dtype
        )  # Pad the grad_h to 32 in the last dimension
        grad_ms = torch.zeros((M,), device=grad_out.device, dtype=grad_out.dtype)

        # grad_a and grad_b are reductions over the M dimension, which is split across grid blocks.
        # scale_config fixes BLOCK_SIZE_M=128, so the grid over M is deterministic.
        BLOCK_SIZE_M = 128
        grid_m = triton.cdiv(M, BLOCK_SIZE_M)

        grad_alpha = torch.zeros((3,), device=grad_out.device, dtype=grad_out.dtype)
        grad_beta_padded = torch.zeros((1, 32), device=grad_out.device, dtype=grad_out.dtype)
        grad_beta = grad_beta_padded[
            :, :N
        ]  # Use only the first N elements for grad_beta, the rest are just padding
        if ENFORCE_DETERMINISTIC:
            ws_grad_a = torch.empty((grid_m, 4), device=grad_out.device, dtype=torch.float32)
            ws_grad_b = torch.empty((grid_m, 32), device=grad_out.device, dtype=torch.float32)
        else:
            ws_grad_a = None
            ws_grad_b = None

        # pylint: disable=unnecessary-lambda-assignment
        grid = lambda META: (triton.cdiv(M, META["BLOCK_SIZE_M"]),)

        _mhc_scale_bwd_fused[grid](
            grad_out_ptr=grad_out,
            out_ptr=out,
            grad_h_ptr=grad_h,
            h_ptr=H,
            grad_a_ptr=grad_alpha,
            a_ptr=alpha,
            grad_b_ptr=grad_beta,
            grad_ms_ptr=grad_ms,
            ms_ptr=ms,
            ws_grad_a_ptr=ws_grad_a,
            ws_grad_b_ptr=ws_grad_b,
            M=M,
            n=n,
            stride_grad_out_m=32,
            stride_grad_out_n=1,
            stride_out_m=32,
            stride_out_n=1,
            stride_grad_hm=32,
            stride_grad_hn=1,
            stride_hm=32,
            stride_hn=1,
            stride_grad_a=1,
            stride_a=1,
            stride_grad_b=1,
            stride_grad_ms=1,
            stride_ms=1,
            BLOCK_SIZE_N=32,
            eps=torch.finfo(ms.dtype).eps,
            DETERMINISTIC=ENFORCE_DETERMINISTIC,
        )

        if ENFORCE_DETERMINISTIC:
            grad_alpha = ws_grad_a.sum(dim=0)[:3]  # Sum partials across blocks; first 3 are grad_a
            grad_beta_padded = ws_grad_b.sum(dim=0, keepdim=True)  # Sum partials across blocks
            grad_beta = grad_beta_padded[:, :N]

        return (
            grad_h,
            grad_alpha.to(alpha.dtype),
            grad_beta.to(alpha.dtype),  # We assume alpha and beta have the same dtype
            grad_ms,
            None,
        )


class mHCSinkhornOp(torch.autograd.Function):
    """
    PyTorch operator for the Sinkhorn operation in mHC, whose wrapper API is mhc_fused_sinkhorn.
    """

    @staticmethod
    def forward(ctx, H_res, n=4, recompute_hist=True, iters=20):
        """
        The forward pass of the Sinkhorn operation. Performs iterative row-column normalization
        in log space to convert H_res into a doubly stochastic matrix. Each iteration alternately
        rescales rows and columns to sum to 1:

        f = log_mu - logsumexp(H_res + g, dim=cols)
        g = log_nu - logsumexp(H_res + f, dim=rows)
        output = exp(f + H_res + g)

        Parameters:
        ctx : The context object.
        H_res (tensor): The input H_res matrix of shape (s, b, n, n).
        n (int): The number of hyper connections (only n=4 is supported).
        recompute_hist (bool): Whether to recompute the intermediate f/g history in the backward pass to save memory. If False, stores history buffers of shape (iters+1, s, b, n).
        iters (int): The number of Sinkhorn iterations (20 is enough for convergence per the DeepSeek paper).

        Returns:
        tensor: The doubly stochastic matrix of shape (s, b, n, n).
        """

        s, b, _, _ = H_res.shape

        ctx.dtype = H_res.dtype
        H_res = H_res.to(torch.float32)

        H_res = H_res.contiguous().view(s * b, n * n)

        hist_f, hist_g = None, None
        if not recompute_hist:
            # History buffers: (iters+1, s, b, n)
            hist_f = torch.empty((iters + 1, s, b, n), device=H_res.device, dtype=H_res.dtype)
            hist_g = torch.empty((iters + 1, s, b, n), device=H_res.device, dtype=H_res.dtype)
        H_res_out = torch.empty_like(H_res)  # (s*b, n*n)

        # pylint: disable=unnecessary-lambda-assignment
        grid = lambda META: (triton.cdiv(s * b * n * n, META["BLOCK_SIZE"]),)

        if recompute_hist:
            _mhc_sinkhorn_fwd_fused_recompute[grid](
                x_ptr=H_res,
                output_ptr=H_res_out,
                stride_xm=n * n,
                stride_xn=1,
                stride_out_m=n * n,
                stride_out_n=1,
                M=s * b,
                n=n,
                iters=iters,
            )
        else:
            _mhc_sinkhorn_fwd_fused[grid](
                x_ptr=H_res,
                output_ptr=H_res_out,
                hist_f_ptr=hist_f,
                hist_g_ptr=hist_g,
                stride_xm=n * n,
                stride_xn=1,
                stride_out_m=n * n,
                stride_out_n=1,
                M=s * b,
                n=n,
                iters=iters,
            )

        if recompute_hist:
            ctx.save_for_backward(H_res, H_res_out)
        else:
            ctx.save_for_backward(H_res, H_res_out, hist_f, hist_g)
        ctx.recompute_hist = recompute_hist
        ctx.iters = iters
        ctx.n = n

        H_res_out = H_res_out.view(s, b, n, n)
        return H_res_out.to(ctx.dtype)  # Cast back to the original dtype of H

    @staticmethod
    def backward(ctx, grad_out):
        """
        The backward pass of the Sinkhorn operation. Backpropagates through the iterative
        normalization by reversing through the f/g update steps. If recompute_hist is True,
        the forward pass history is recomputed to save memory.

        Parameters:
        ctx : The context object with saved tensors.
        grad_out (tensor): The gradient of the loss with respect to the output, of shape (s, b, n, n).

        Returns:
        tuple: A tuple with the gradients (grad_H_res, None, None, None).
        """

        s, b, n, _ = grad_out.shape
        M = s * b

        hist_f, hist_g = None, None
        recompute_hist = ctx.recompute_hist
        iters = ctx.iters
        if recompute_hist:
            H_res, H_res_out = ctx.saved_tensors
            hist_f = torch.empty((iters + 1, s, b, n), device=H_res.device, dtype=H_res.dtype)
            hist_g = torch.empty((iters + 1, s, b, n), device=H_res.device, dtype=H_res.dtype)
        else:
            H_res, H_res_out, hist_f, hist_g = ctx.saved_tensors

        n = ctx.n

        grad_res_out = grad_out.clone().contiguous().view(M, n * n)

        grad_res = torch.empty_like(H_res)

        # pylint: disable=unnecessary-lambda-assignment
        grid = lambda META: (triton.cdiv(M * n * n, META["BLOCK_SIZE"]),)

        if recompute_hist:
            _mhc_sinkhorn_bwd_fused_recompute[grid](
                grad_out_ptr=grad_res_out,
                output_ptr=H_res_out,
                grad_x_ptr=grad_res,
                x_ptr=H_res,
                hist_f_ptr=hist_f,
                hist_g_ptr=hist_g,
                stride_grad_out_m=n * n,
                stride_grad_out_n=1,
                stride_out_m=n * n,
                stride_out_n=1,
                stride_grad_xm=n * n,
                stride_grad_xn=1,
                stride_xm=n * n,
                stride_xn=1,
                M=M,
                n=n,
                iters=iters,
            )
        else:
            _mhc_sinkhorn_bwd_fused[grid](
                grad_out_ptr=grad_res_out,
                output_ptr=H_res_out,
                grad_x_ptr=grad_res,
                x_ptr=H_res,
                hist_f_ptr=hist_f,
                hist_g_ptr=hist_g,
                stride_grad_out_m=n * n,
                stride_grad_out_n=1,
                stride_out_m=n * n,
                stride_out_n=1,
                stride_grad_xm=n * n,
                stride_grad_xn=1,
                stride_xm=n * n,
                stride_xn=1,
                M=M,
                n=n,
                iters=iters,
            )

        grad_res = grad_res.view(s, b, n, n)
        return grad_res.to(ctx.dtype), None, None, None


class mHCAggregateOp(torch.autograd.Function):
    """
    PyTorch operator for the aggregate operation in mHC, whose wrapper API is mhc_fused_aggregate.
    """

    @staticmethod
    def forward(ctx, x, H_pre, n, use_tf32=True, fused_grad_x_acc_buffer=None, link=None):
        """
        The forward pass of the aggregate operation. Merges n activation streams into one by
        computing a weighted sum using H_pre:

        out = x @ H_pre: (s, b, C, n) @ (s, b, n, 1) -> (s, b, C)

        Parameters:
        ctx : The context object.
        x (tensor): The input activation tensor of shape (s, b, C, n).
        H_pre (tensor): The pre-connection matrix of shape (s, b, n), used as weights for aggregation.
        n (int): The number of hyper connections (only n=4 is supported).
        use_tf32 (bool): Whether to use TF32 precision for matmul operations.
        fused_grad_x_acc_buffer (torch.Tensor or None): A pre-allocated buffer for inplace gradient accumulation to avoid PyTorch autograd overhead.
        link (torch.Tensor or None): The link output of a fused mHCProjectionOp (see _FusedBackward). If set, the backward leaves the x gradient to that op.

        Returns:
        tensor: The aggregated output of shape (s, b, C).
        """

        x = x.contiguous()
        H_pre = H_pre.contiguous()

        s, b, C, n = x.shape
        nC = n * C
        M = s * b

        out = torch.empty((s, b, C), device=x.device, dtype=x.dtype)

        # pylint: disable=unnecessary-lambda-assignment
        grid = lambda META: (
            triton.cdiv(C, META["BLOCK_SIZE_C"]),
            triton.cdiv(M, META["BLOCK_SIZE_M"]),
        )

        _mhc_aggregate_fwd[grid](
            x_ptr=x,
            H_pre_ptr=H_pre,
            output_ptr=out,
            M=M,
            C=C,
            n=n,
            stride_xm=nC,
            stride_xCn=1,
            stride_output_m=C,
            stride_output_c=1,
        )

        ctx.save_for_backward(x, H_pre)
        ctx.n = n
        ctx.use_tf32 = use_tf32
        ctx.fused_grad_x_acc_buffer = fused_grad_x_acc_buffer
        ctx.fused = link is not None

        return out

    @staticmethod
    def backward(ctx, grad_output):
        """
        The backward pass of the aggregate operation. Computes gradients for x and H_pre:

        grad_x[:, :, :, i] = grad_output * H_pre[:, :, i] for each stream i
        grad_H_pre[:, :, i] = sum_C(grad_output * x[:, :, :, i]) for each stream i

        Parameters:
        ctx : The context object with saved tensors.
        grad_output (tensor): The gradient of the loss with respect to the output, of shape (s, b, C).

        Returns:
        tuple: A tuple with the gradients (grad_x, grad_H_pre, None, None).
        """
        grad_output = grad_output.contiguous()

        x, H_pre = ctx.saved_tensors
        n = ctx.n

        s, b, C, n = x.shape
        nC = n * C
        assert n == 4, "Only n=4 is supported in this implementation"
        M = s * b

        write_grad_x = not ctx.fused
        if not write_grad_x:
            # The linked mHCProjectionOp backward adds grad_output * H_pre to its x gradient.
            grad_x = torch.empty(1, device=x.device, dtype=x.dtype)  # not written
        elif ctx.fused_grad_x_acc_buffer is not None:
            grad_x = ctx.fused_grad_x_acc_buffer.view_as(x)
        else:
            grad_x = torch.empty_like(x)

        grad_H_pre = torch.zeros(
            (s, b, n), dtype=torch.float32, device=H_pre.device
        )  # We need to use atomic_add for this so we need higher precision

        # pylint: disable=unnecessary-lambda-assignment
        grid = lambda META: (
            triton.cdiv(C, META["BLOCK_SIZE_C"]),
            triton.cdiv(M, META["BLOCK_SIZE_M"]),
        )

        _mhc_aggregate_bwd[grid](
            grad_output_ptr=grad_output,
            H_pre_ptr=H_pre,
            grad_H_pre_ptr=grad_H_pre,
            x_ptr=x,
            grad_x_ptr=grad_x,
            M=M,
            C=C,
            n=n,
            stride_grad_output_m=C,
            stride_grad_output_c=1,
            stride_xm=nC,
            stride_xCn=1,
            stride_grad_xm=nC,
            stride_grad_xCn=1,
            precision="tf32" if ctx.use_tf32 else "ieee",
            FUSE_GRAD_X_ACC=write_grad_x and ctx.fused_grad_x_acc_buffer is not None,
            WRITE_GRAD_X=write_grad_x,
        )

        grad_H_pre = grad_H_pre.to(H_pre.dtype)  # Cast back to the original dtype of H_pre

        if ctx.fused_grad_x_acc_buffer is not None or not write_grad_x:
            grad_x = None

        # grad_output goes to the linked mHCProjectionOp's backward as the link's gradient.
        grad_link = None if write_grad_x else grad_output.view(M, C)
        return grad_x, grad_H_pre, None, None, None, grad_link


class mHCExpandCombineOp(torch.autograd.Function):
    """
    PyTorch operator for the expand and combine operation in mHC, whose wrapper API is mhc_fused_expand_combine.
    """

    @staticmethod
    def forward(ctx, f, bias, H_post, x, H_res, n, use_tf32=True, fused_grad_x_acc_buffer=None):
        """
        The forward pass of the expand and combine operation. Expands the sub-layer output f back
        to n streams using H_post, and combines with the residual connections using H_res:

        out = (f [+ bias]) @ H_post + x @ H_res: (s, b, C, 1) @ (s, b, 1, n) + (s, b, C, n) @ (s, b, n, n) -> (s, b, C, n)

        Parameters:
        ctx : The context object.
        f (tensor): The sub-layer output tensor of shape (s, b, C).
        bias (tensor or None): Optional bias tensor of shape (C,) from the last linear layer, fused in this kernel.
        H_post (tensor): The post-connection matrix of shape (s, b, n).
        x (tensor): The hyper connection input tensor of shape (s, b, C, n) before aggregation.
        H_res (tensor): The residual connection matrix of shape (s, b, n, n).
        n (int): The number of hyper connections (only n=4 is supported).
        use_tf32 (bool): Whether to use TF32 precision for matmul operations.
        fused_grad_x_acc_buffer (torch.Tensor or None): A pre-allocated buffer for inplace gradient accumulation to avoid PyTorch autograd overhead.

        Returns:
        tensor: The expanded and combined output of shape (s, b, C, n).
        """

        x = x.contiguous()
        f = f.contiguous()
        if bias is not None:
            bias = bias.contiguous()
        H_post = H_post.contiguous()
        H_res = H_res.contiguous()

        s, b, C, n = x.shape
        Cn = C * n
        M = s * b

        out = torch.empty((s, b, C, n), device=x.device, dtype=x.dtype)

        # pylint: disable=unnecessary-lambda-assignment
        grid = lambda META: (
            triton.cdiv(C, META["BLOCK_SIZE_C"]),
            triton.cdiv(M, META["BLOCK_SIZE_M"]),
        )

        _mhc_expand_combine_fwd[grid](
            f_ptr=f,
            bias_ptr=bias,
            H_post_ptr=H_post,
            x_ptr=x,
            H_res_ptr=H_res,
            output_ptr=out,
            M=M,
            C=C,
            n=n,
            stride_fm=C,
            stride_fc=1,
            stride_bias=1,
            stride_xm=Cn,
            stride_xCn=1,
            stride_output_m=Cn,
            stride_output_Cn=1,
            HAS_BIAS=bias is not None,
        )

        ctx.n = n
        ctx.have_bias = bias is not None
        ctx.fused_grad_x_acc_buffer = fused_grad_x_acc_buffer
        if bias is not None:
            ctx.save_for_backward(f, bias, H_post, x, H_res)
        else:
            ctx.save_for_backward(f, H_post, x, H_res)
        ctx.use_tf32 = use_tf32

        return out

    @staticmethod
    def backward(ctx, grad_output):
        """
        The backward pass of the expand and combine operation. Computes gradients for f, bias,
        H_post, x, and H_res by backpropagating through the outer product and matrix multiply:

        grad_f = sum_n(grad_output * H_post) [+ reduce grad_bias over (s, b)]
        grad_H_post[:, :, i] = sum_C(grad_output[:, :, :, i] * (f [+ bias]))
        grad_x = grad_output @ H_res^T
        grad_H_res[:, :, i, j] = sum_C(grad_output[:, :, :, j] * x[:, :, :, i])

        Parameters:
        ctx : The context object with saved tensors.
        grad_output (tensor): The gradient of the loss with respect to the output, of shape (s, b, C, n).

        Returns:
        tuple: A tuple with the gradients (grad_f, grad_bias, grad_H_post, grad_x, grad_H_res, None, None).
        """
        grad_output = grad_output.contiguous()
        s, b, C, n = grad_output.shape

        if ctx.have_bias:
            f, bias, H_post, x, H_res = ctx.saved_tensors
        else:
            bias = None
            f, H_post, x, H_res = ctx.saved_tensors
        M = s * b

        grad_f = torch.empty_like(f)
        if ctx.fused_grad_x_acc_buffer is not None:
            grad_x = ctx.fused_grad_x_acc_buffer.view_as(x)
        else:
            grad_x = torch.empty_like(x)

        # Since triton's autotune will reset grad_bias pointer when tuning, we need an empty placeholder here
        grad_bias = torch.empty(1, device=grad_output.device, dtype=grad_output.dtype)
        grad_H_post = torch.empty_like(H_post)
        grad_H_res = torch.empty_like(H_res)

        # grad_bias is a reduction over M. In deterministic mode each block writes its partial to a
        # workspace row (reduced in torch); otherwise it is atomic-added into grad_bias directly.
        # The deterministic (non-split) path fixes BLOCK_SIZE_M=4, so the grid over M is cdiv(M, 4).
        grad_bias_ws = None
        if bias is not None:
            grad_bias = torch.zeros_like(bias, dtype=torch.float32)
            if ENFORCE_DETERMINISTIC:
                grad_bias_ws = torch.empty(
                    (triton.cdiv(M, 4), C), device=grad_output.device, dtype=torch.float32
                )

        # pylint: disable=unnecessary-lambda-assignment
        grid = lambda META: (
            triton.cdiv(C, META["BLOCK_SIZE_C"]),
            triton.cdiv(M, META["BLOCK_SIZE_M"]),
        )

        _mhc_expand_combine_bwd[grid](
            grad_output_ptr=grad_output,
            f_ptr=f,
            bias_ptr=bias,
            H_post_ptr=H_post,
            x_ptr=x,
            H_res_ptr=H_res,
            grad_H_post_ptr=grad_H_post,
            grad_f_ptr=grad_f,
            grad_bias_ptr=grad_bias,
            grad_bias_ws_ptr=grad_bias_ws,
            grad_H_res_ptr=grad_H_res,
            grad_x_ptr=grad_x,
            M=M,
            C=C,
            n=n,
            stride_grad_output_m=n * C,
            stride_grad_output_Cn=1,
            stride_fm=C,
            stride_fc=1,
            stride_bias=1,
            stride_xm=n * C,
            stride_xCn=1,
            stride_grad_fm=C,
            stride_grad_fc=1,
            stride_grad_bias=1,
            stride_grad_bias_ws_m=C,
            stride_grad_bias_ws_c=1,
            stride_grad_xm=n * C,
            stride_grad_xCn=1,
            precision="tf32" if ctx.use_tf32 else "ieee",
            HAS_BIAS=bias is not None,
            FUSE_GRAD_X_ACC=ctx.fused_grad_x_acc_buffer is not None,
            DETERMINISTIC=ENFORCE_DETERMINISTIC,
        )

        grad_H_post = grad_H_post.to(H_post.dtype)  # Cast back to the original dtype of H_post
        grad_H_res = grad_H_res.to(H_res.dtype)  # Cast back to the original dtype of H_res
        if bias is None:
            # If no bias, replace the grad_bias placeholder with None
            grad_bias = None
        elif ENFORCE_DETERMINISTIC:
            grad_bias = grad_bias_ws.sum(dim=0).to(bias.dtype)  # Sum partials across blocks
        else:
            grad_bias = grad_bias.to(bias.dtype)

        if ctx.fused_grad_x_acc_buffer is not None:
            grad_x = None

        return grad_f, grad_bias, grad_H_post, grad_x, grad_H_res, None, None, None
