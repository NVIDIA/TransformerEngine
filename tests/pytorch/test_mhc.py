# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

from dataclasses import dataclass
import pytest
import torch
import torch.nn.functional as F

from utils import reset_rng_states
from transformer_engine.pytorch.triton.mhc import (
    ENFORCE_DETERMINISTIC,
    mhc_fused_sinkhorn,
    mhc_fused_scale,
    mhc_fused_aggregate,
    mhc_fused_expand_combine,
    mhc_fused_projection,
    mhc_generate_mix_and_aggregate,
)

# Disable TF32 for matmul to ensure consistency between the fused and reference implementations
torch.backends.cuda.matmul.allow_tf32 = False


def mhc_projection_ref(x, phi, norm_weight):
    """
    Reference operator for mHC's projection building operation.

    x: (M, nC) where M = s * b
    phi: (2n + n^2, nC), which consists of the following matrices
        - phi_pre: (n, nC)
        - phi_post: (n, nC)
        - phi_res: (n^2, nC)
    norm_weight: (nC,) or None, if not None, apply element-wise multiplication to phi before projection
    n: number of Hyper Connection streams
    C: hidden dimension per stream
    """

    x_fp64 = x.to(torch.float64)
    ms = (x_fp64 * x_fp64).mean(dim=1)

    phi_fp64 = phi.to(torch.float64)
    if norm_weight is not None:
        phi_fp64 = phi_fp64 * norm_weight.to(torch.float64)[None, :]
    Hs = x_fp64 @ phi_fp64.T  # (M, 2n + n^2)

    return Hs, ms


def mhc_scale_ref(H, alpha, beta, ms, n):
    """
    Reference operator for mHC's H matrices scaling operation

    :param: H: (M, 2n + n^2), the unprocessed H matrices where M = s * b
    :param: alpha: (3,), three scalar parameters
    :param: beta: (1, 2n + n^2), bias term
    :param: r: (M,), the denominator for RMSNorm
    :param: n: int, the width of Hyper-Connection

    :return Hs: (M, 2n + n^2), the processed H matrices
    """

    input_dtype = H.dtype
    H = H.to(torch.float32)
    alpha = alpha.to(torch.float32)
    beta = beta.to(torch.float32)
    eps = torch.finfo(torch.float32).eps
    rms = torch.sqrt(ms + eps)  # (M,)
    rms = rms.to(torch.float32)

    H_pre = H[:, :n]  # (M, n)
    H_post = H[:, n : 2 * n]  # (M, n)
    H_res = H[:, 2 * n :]  # (M, n^2)

    beta_pre = beta[0, :n]
    beta_post = beta[0, n : 2 * n]
    beta_res = beta[0, 2 * n : 2 * n + n * n]

    alpha_pre, alpha_post, alpha_res = alpha[0], alpha[1], alpha[2]

    H_pre = H_pre * alpha_pre
    H_post = H_post * alpha_post
    H_res = H_res * alpha_res

    H_pre = H_pre / rms[:, None]
    H_post = H_post / rms[:, None]
    H_res = H_res / rms[:, None]

    H_pre = H_pre + beta_pre
    H_post = H_post + beta_post
    H_res = H_res + beta_res

    H_pre = F.sigmoid(H_pre)
    H_post = 2 * F.sigmoid(H_post)

    return H_pre.to(input_dtype), H_post.to(input_dtype), H_res.to(input_dtype)


def mhc_sinkhorn_ref(H_res, n=4, iterations=20):
    """
    Reference operator for mHC's Sinkhorn-Knopp algorithm to convert a matrix into a doubly stochastic matrix.
    Calculated in log space for numerical stability.

    :param H_res: a tensor of shape (s, b, n, n)
    :return: a tensor of shape (s, b, n, n)
    """
    s, b = H_res.shape[:2]
    device = H_res.device
    dtype = H_res.dtype

    H_res_f = H_res.to(
        torch.float32
    ).clone()  # Use float32 for better numerical stability during Sinkhorn iterations

    log_mu = torch.zeros(s, b, n, device=device, dtype=torch.float32)
    log_nu = torch.zeros(s, b, n, device=device, dtype=torch.float32)

    f = torch.zeros(s, b, n, device=device, dtype=torch.float32)
    g = torch.zeros(s, b, n, device=device, dtype=torch.float32)

    for _ in range(iterations):
        # Update f: logsumexp over the column dimension (3)
        f = log_mu - torch.logsumexp(H_res_f + g.unsqueeze(2), dim=3)
        # Update g: logsumexp over the row dimension (2)
        g = log_nu - torch.logsumexp(H_res_f + f.unsqueeze(3), dim=2)

    log_P = f.unsqueeze(3) + H_res_f + g.unsqueeze(2)
    H_res_out = torch.exp(log_P).to(dtype)  # Convert back to original dtype

    return H_res_out


def mhc_aggregate_ref(x, H_pre, n):
    """
    Reference operator for applying mHC's aggregation transformation

    x: (s, b, C, n)
    H_pre: (s, b, n)
    """
    H_pre = H_pre.contiguous()

    s, b, C, n = x.shape
    H_pre = H_pre.view(s, b, n, 1)

    out = (x.to(H_pre.dtype) @ H_pre).view(s, b, C)

    return out.to(x.dtype)


def mhc_expand_combine_ref(f, bias, H_post, x, H_res, n):
    """
    Reference operator for applying mHC's expansion and combination transformation

    f: (s, b, C)
    bias: (C,) or None
    H_post: (s, b, n)
    x: (s, b, C, n)
    H_res: (s, b, n, n)
    """

    s, b, C, n = x.shape

    # My triton kernels use FMA and MMA instructions with fp32 accumulator for bf16 test cases
    # which has better numerical stability than this pytorch implementation
    # To match the kernel's accuracy we need to cast to fp32 here to match kernels' result
    input_dtype = f.dtype
    f = f.to(torch.float32)
    bias = bias.to(torch.float32) if bias is not None else None
    H_post = H_post.to(torch.float32)
    x = x.to(torch.float32)
    H_res = H_res.to(torch.float32)

    if bias is not None:
        f = f + bias[None, None, :]

    f = f.view(s, b, C, 1)
    H_post = H_post.view(s, b, 1, n)

    out = f @ H_post + x @ H_res  # (s, b, C, n)

    return out.to(input_dtype)


@dataclass
class MHCConfig:
    s: int = 2048  # Sequence length
    b: int = 32  # Batch size
    C: int = 1024  # Hidden dimension
    n: int = 4  # Number of Hyper Connection streams

    allow_n = [
        4,
    ]

    def __init__(self, b, s, C, n=4):
        assert n in self.allow_n, f"n must be one of {self.allow_n}"
        self.b = b
        self.s = s
        self.C = C
        self.n = n

    @staticmethod
    def desc(cfg):
        return f"b{cfg.b}_s{cfg.s}_C{cfg.C}_n{cfg.n}"


mhc_configs = [
    MHCConfig(8, 32, 32),
    MHCConfig(8, 128, 16 * 64),
    MHCConfig(
        4,
        128,
        16 * 64,
    ),
    MHCConfig(2, 2048, 24 * 128),
    MHCConfig(
        1,
        2048,
        24 * 128,
    ),
    MHCConfig(
        13,
        1,
        16 * 128,
    ),
    MHCConfig(
        7,
        1,
        16 * 256,
    ),
    MHCConfig(
        8,
        1,
        16 * 192,
    ),
    MHCConfig(
        8,
        128,
        5129,
    ),
    MHCConfig(
        8,
        512,
        8000,
    ),
    MHCConfig(
        4,
        1024,
        8192,
    ),
    MHCConfig(
        2,
        4096,
        8192,
    ),
    MHCConfig(
        8,
        128,
        16384,
    ),
]


def get_tols(dtype):
    if dtype == torch.bfloat16:
        tols = dict(atol=2.5e-2, rtol=2.5e-2)
    else:
        tols = dict(atol=5e-3, rtol=5e-3)
    return tols


@pytest.mark.parametrize("cfg", mhc_configs, ids=MHCConfig.desc)
@pytest.mark.parametrize(
    "dtypes",
    [
        (torch.float32, torch.float32),
        (torch.bfloat16, torch.bfloat16),
        (torch.bfloat16, torch.float32),
    ],
    ids=["x_fp32_phi_fp32", "x_bf16_phi_bf16", "x_bf16_phi_fp32"],
)
@pytest.mark.parametrize("has_norm_weight", [False, True], ids=["no_norm_weight", "norm_weight"])
@pytest.mark.parametrize("use_split_k", [True, False], ids=["split_k", "no_split_k"])
def test_mhc_projection(cfg: MHCConfig, dtypes, has_norm_weight, use_split_k):
    reset_rng_states()

    if ENFORCE_DETERMINISTIC and use_split_k:
        pytest.skip("Split-K is not deterministic, skip the test under deterministic mode")

    s, b, C, n = cfg.s, cfg.b, cfg.C, cfg.n
    nC = n * C
    N = 2 * n + n * n

    x_dtype = dtypes[0]
    phi_dtype = dtypes[1]
    tols = get_tols(x_dtype)
    use_tf32 = False

    x = torch.randn(s * b, nC, device="cuda", requires_grad=True, dtype=x_dtype)
    phi = torch.randn(N, nC, dtype=phi_dtype, requires_grad=True, device="cuda")
    x_ref = x.detach().clone().requires_grad_(True)
    phi_ref = phi.detach().clone().requires_grad_(True)

    if has_norm_weight:
        norm_weight = torch.randn(nC, device="cuda", requires_grad=True, dtype=x_dtype)
        norm_weight_ref = norm_weight.detach().clone().requires_grad_(True)
    else:
        norm_weight = None
        norm_weight_ref = None

    ref_out_Hs, ref_out_ms = mhc_projection_ref(x_ref, phi_ref, norm_weight_ref)
    fused_out_Hs_padded, fused_out_ms = mhc_fused_projection(
        x, phi, norm_weight=norm_weight, use_tf32=use_tf32, use_split_k=use_split_k
    )
    fused_out_Hs = fused_out_Hs_padded[:, :N]

    torch.testing.assert_close(fused_out_Hs.double(), ref_out_Hs, **tols)
    torch.testing.assert_close(fused_out_ms.double(), ref_out_ms, **tols)
    (ref_out_Hs.sum() + ref_out_ms.sum()).backward()
    (fused_out_Hs.sum() + fused_out_ms.sum()).backward()

    torch.testing.assert_close(x.grad, x_ref.grad, **tols)
    torch.testing.assert_close(phi.grad, phi_ref.grad, **tols)
    if has_norm_weight:
        torch.testing.assert_close(norm_weight.grad, norm_weight_ref.grad, **tols)


@pytest.mark.skipif(
    torch.cuda.get_device_capability()[0] < 9, reason="TMA requires a Hopper or newer GPU"
)
@pytest.mark.parametrize(
    "cfg",
    [
        MHCConfig(8, 128, 16 * 64),
        MHCConfig(13, 1, 16 * 128),
        MHCConfig(2, 2048, 24 * 128),
        MHCConfig(1, 4096, 4096),  # DeepSeek-V4 hidden size, K = 16384
    ],
    ids=MHCConfig.desc,
)
@pytest.mark.parametrize("has_norm_weight", [False, True], ids=["no_norm_weight", "norm_weight"])
def test_mhc_projection_tma_vs_pointer(cfg: MHCConfig, has_norm_weight, monkeypatch):
    """The TMA and pointer paths of the projection kernels (forward, dx, dphi) agree."""
    import transformer_engine.pytorch.triton.mhc as mhc_module

    reset_rng_states()
    s, b, C, n = cfg.s, cfg.b, cfg.C, cfg.n
    nC = n * C
    N = 2 * n + n * n

    x0 = torch.randn(s * b, nC, device="cuda", dtype=torch.bfloat16)
    phi0 = torch.randn(N, nC, device="cuda", dtype=torch.float32) * nC**-0.5
    norm_weight0 = 1 + 0.1 * torch.randn(nC, device="cuda") if has_norm_weight else None
    grad_H = torch.randn(s * b, 32, device="cuda")
    grad_ms = torch.randn(s * b, device="cuda")

    def run():
        x = x0.clone().requires_grad_(True)
        phi = phi0.clone().requires_grad_(True)
        norm_weight = norm_weight0.clone().requires_grad_(True) if has_norm_weight else None
        H, ms = mhc_fused_projection(x, phi, use_tf32=True, norm_weight=norm_weight)
        torch.autograd.backward((H, ms), (grad_H, grad_ms))
        grads = [x.grad, phi.grad] + ([norm_weight.grad] if has_norm_weight else [])
        return [H[:, :N], ms] + grads

    tma = run()
    monkeypatch.setattr(mhc_module, "_support_tma", lambda _: False)
    pointer = run()

    # grad_x is a per-element dot over N, the same in both paths. The other outputs are
    # reductions over K or M whose order can differ between the configs the two paths autotune to.
    torch.testing.assert_close(tma[2], pointer[2], rtol=0, atol=0)
    for a, b_ in zip(tma[:2] + tma[3:], pointer[:2] + pointer[3:]):
        torch.testing.assert_close(a, b_, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize(
    "cfg", [MHCConfig(8, 128, 16 * 64), MHCConfig(1, 4096, 4096)], ids=MHCConfig.desc
)
@pytest.mark.parametrize("has_norm_weight", [False, True], ids=["no_norm_weight", "norm_weight"])
@pytest.mark.parametrize("use_tma", [False, True], ids=["pointer", "tma"])
def test_mhc_projection_grad_h_padding(cfg: MHCConfig, has_norm_weight, use_tma, monkeypatch):
    """NaN in the padding columns (>= N) of grad_H does not reach any gradient."""
    import transformer_engine.pytorch.triton.mhc as mhc_module

    if use_tma and torch.cuda.get_device_capability()[0] < 9:
        pytest.skip("TMA requires a Hopper or newer GPU")
    if not use_tma:
        monkeypatch.setattr(mhc_module, "_support_tma", lambda _: False)
    reset_rng_states()
    s, b, C, n = cfg.s, cfg.b, cfg.C, cfg.n
    nC = n * C
    N = 2 * n + n * n

    x0 = torch.randn(s * b, nC, device="cuda", dtype=torch.bfloat16)
    phi0 = torch.randn(N, nC, device="cuda", dtype=torch.float32) * nC**-0.5
    norm_weight0 = 1 + 0.1 * torch.randn(nC, device="cuda") if has_norm_weight else None
    grad_H = torch.zeros(s * b, 32, device="cuda")
    grad_H[:, :N] = torch.randn(s * b, N, device="cuda")
    grad_ms = torch.randn(s * b, device="cuda")

    def grads(grad_H):
        x = x0.clone().requires_grad_(True)
        phi = phi0.clone().requires_grad_(True)
        norm_weight = norm_weight0.clone().requires_grad_(True) if has_norm_weight else None
        H, ms = mhc_fused_projection(x, phi, use_tf32=True, norm_weight=norm_weight)
        torch.autograd.backward((H, ms), (grad_H, grad_ms))
        return [x.grad, phi.grad] + ([norm_weight.grad] if has_norm_weight else [])

    ref = grads(grad_H)
    grad_H[:, N:] = float("nan")
    for g, g_ref in zip(grads(grad_H), ref):
        assert torch.isfinite(g).all()
        torch.testing.assert_close(g, g_ref, rtol=0, atol=0)


@pytest.mark.parametrize("cfg", mhc_configs, ids=MHCConfig.desc)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
def test_mhc_scale(cfg: MHCConfig, dtype):
    reset_rng_states()

    s, b, C, n = cfg.s, cfg.b, cfg.C, cfg.n
    N = 2 * n + n * n

    tols = get_tols(dtype)

    H_padded = torch.randn(s * b, 32, device="cuda", requires_grad=True, dtype=dtype)
    H = H_padded[:, :N]
    alpha = torch.randn(3, device="cuda", requires_grad=True, dtype=dtype)
    beta = torch.randn(1, 2 * n + n * n, device="cuda", requires_grad=True, dtype=dtype)
    ms_raw = torch.randn(s * b, device="cuda", dtype=dtype).abs() + 1.0
    ms = ms_raw.detach().clone().requires_grad_(True)

    H_ref = H.detach().clone().requires_grad_(True)
    alpha_ref = alpha.detach().clone().requires_grad_(True)
    beta_ref = beta.detach().clone().requires_grad_(True)
    ms_ref = ms.detach().clone().requires_grad_(True)

    ref_out = mhc_scale_ref(H_ref[:, :N], alpha_ref, beta_ref, ms_ref, n)
    fused_out = mhc_fused_scale(H_padded, alpha, beta, ms, n)

    for i in range(3):
        torch.testing.assert_close(fused_out[i], ref_out[i], **tols)

    torch.cat([ref_out[i] for i in range(3)], dim=-1).sum().backward()
    torch.cat([fused_out[i] for i in range(3)], dim=-1).sum().backward()

    torch.testing.assert_close(H_padded.grad[:, :N], H_ref.grad, **tols)
    torch.testing.assert_close(ms.grad, ms_ref.grad, **tols)
    torch.testing.assert_close(alpha.grad, alpha_ref.grad, **tols)
    torch.testing.assert_close(beta.grad, beta_ref.grad, **tols)


@pytest.mark.parametrize("cfg", mhc_configs, ids=MHCConfig.desc)
@pytest.mark.parametrize(
    "dtypes",
    [
        (torch.float32, torch.float32),
        (torch.bfloat16, torch.bfloat16),
        (torch.bfloat16, torch.float32),
    ],
    ids=["x_fp32_phi_fp32", "x_bf16_phi_bf16", "x_bf16_phi_fp32"],
)
@pytest.mark.parametrize("has_norm_weight", [False, True], ids=["no_norm_weight", "norm_weight"])
@pytest.mark.parametrize("use_split_k", [True, False], ids=["split_k", "no_split_k"])
def test_mhc_rmsnorm(cfg: MHCConfig, dtypes, has_norm_weight, use_split_k):
    # Validate the fused (split-order) kernel against RMSNorm applied in the correct order,
    # computed in fp64 via F.rms_norm as the oracle. In exact arithmetic the kernel's
    # "matmul then divide by rms" equals "rms_norm(x) then matmul", so fp64 correct-order is
    # ground truth for the fp32 kernel and is independent of the kernel's own reimplementation.
    reset_rng_states()

    if ENFORCE_DETERMINISTIC and use_split_k:
        pytest.skip("Split-K is not deterministic, skip the test under deterministic mode")

    s, b, C, n = cfg.s, cfg.b, cfg.C, cfg.n
    N = 2 * n + n * n
    nC = n * C

    x_dtype = dtypes[0]
    phi_dtype = dtypes[1]
    tols = get_tols(x_dtype)
    use_tf32 = False

    x = torch.randn(s * b, nC, device="cuda", requires_grad=True, dtype=x_dtype)
    phi = torch.randn(N, nC, dtype=phi_dtype, requires_grad=True, device="cuda")
    alpha = torch.randn(3, device="cuda", requires_grad=True, dtype=phi_dtype)
    beta = torch.randn(1, 2 * n + n * n, device="cuda", requires_grad=True, dtype=phi_dtype)

    x_ref = x.detach().clone().requires_grad_(True)
    phi_ref = phi.detach().clone().requires_grad_(True)
    alpha_ref = alpha.detach().clone().requires_grad_(True)
    beta_ref = beta.detach().clone().requires_grad_(True)

    if has_norm_weight:
        norm_weight = torch.randn(nC, device="cuda", requires_grad=True, dtype=x_dtype)
        norm_weight_ref = norm_weight.detach().clone().requires_grad_(True)
    else:
        norm_weight = None
        norm_weight_ref = None

    fused_out_H_padded, fused_out_r = mhc_fused_projection(
        x, phi, norm_weight=norm_weight, use_tf32=use_tf32, use_split_k=use_split_k
    )
    fused_H_pre, fused_H_post, fused_H_res = mhc_fused_scale(
        fused_out_H_padded, alpha, beta, fused_out_r, n
    )

    def mhc_combined(x_ref, phi_ref, alpha_ref, beta_ref, norm_weight_ref):
        # Check if after spliting RMSNorm to two steps in projection and scaling,
        # the result is close to applying RMSNorm in the correct order.
        # Run RMSNorm in fp32 so the bf16 case has the same precision pattern as the
        # kernel/ref (F.rms_norm on bf16 input would round x_rmsnorm back to bf16).
        eps = torch.finfo(torch.float64).eps
        norm_weight_fp64 = (
            norm_weight_ref.to(torch.float64) if norm_weight_ref is not None else None
        )
        x_rmsnorm = F.rms_norm(
            x_ref.to(torch.float64), normalized_shape=(nC,), weight=norm_weight_fp64, eps=eps
        )
        H = x_rmsnorm @ phi_ref.T.to(torch.float64)
        H_pre = H[:, :n]
        H_post = H[:, n : 2 * n]
        H_res = H[:, 2 * n :]

        out_pre = H_pre * alpha_ref[0] + beta_ref[:, :n]
        out_post = H_post * alpha_ref[1] + beta_ref[:, n : 2 * n]
        out_res = H_res * alpha_ref[2] + beta_ref[:, 2 * n :]

        out_pre = out_pre.sigmoid()
        out_post = 2 * out_post.sigmoid()
        out_res = out_res

        return out_pre, out_post, out_res  # Return in FP32 to match the kernel's behavior

    combined_H_pre, combined_H_post, combined_H_res = mhc_combined(
        x_ref, phi_ref, alpha_ref, beta_ref, norm_weight_ref
    )

    # We only need to compare F.rmsnorm and our fused implementation where we split RMSNorm into two steps
    torch.testing.assert_close(combined_H_pre, fused_H_pre.to(torch.float64), **tols)
    torch.testing.assert_close(combined_H_post, fused_H_post.to(torch.float64), **tols)
    torch.testing.assert_close(combined_H_res, fused_H_res.to(torch.float64), **tols)


@pytest.mark.skipif(
    not ENFORCE_DETERMINISTIC,
    reason=(
        "Skipped when NVTE_ALLOW_NONDETERMINISTIC_ALGO=0 due to atomic_add nondeterminism"
        " introducing too much error across multiple ops."
    ),
)
@pytest.mark.parametrize("cfg", mhc_configs, ids=MHCConfig.desc)
@pytest.mark.parametrize("dtype", [torch.float32], ids=["fp32"])
def test_mhc_fuse_grad_acc(cfg: MHCConfig, dtype):
    # Skip bf16 tests since in the unfused path the we accumulate 3 bf16 gradients, whereas in the fused path
    # we accumulate 3 fp32 gradients and then cast to bf16 in the end, which causes two paths to have different precision patterns

    reset_rng_states()

    s, b, C, n = cfg.s, cfg.b, cfg.C, cfg.n
    N = 2 * n + n * n
    nC = n * C

    # For non-deterministic tests, we use a looser tolerance since atomic add introduces greater error
    tols = dict(atol=1e-4, rtol=1e-4) if ENFORCE_DETERMINISTIC else dict(atol=5e-2, rtol=5e-2)
    use_tf32 = False

    x = torch.randn(s, b, C, n, device="cuda", requires_grad=True, dtype=dtype)
    phi = torch.randn(N, nC, dtype=dtype, requires_grad=True, device="cuda")

    alpha = torch.randn(3, device="cuda", requires_grad=True, dtype=dtype)
    beta = torch.randn(1, 2 * n + n * n, device="cuda", requires_grad=True, dtype=dtype)
    x_ref = x.detach().clone().requires_grad_(True)
    phi_ref = phi.detach().clone().requires_grad_(True)

    alpha_ref = alpha.detach().clone().requires_grad_(True)
    beta_ref = beta.detach().clone().requires_grad_(True)

    def end_to_end(x, phi, alpha, beta, fused_grad_x_acc):
        fused_grad_x_acc_buffer = None
        if fused_grad_x_acc:
            fused_grad_x_acc_buffer = torch.empty_like(x, dtype=torch.float32)
        aggregated, H_post, H_res = mhc_generate_mix_and_aggregate(
            x, phi, alpha, beta, None, use_tf32, fused_grad_x_acc_buffer
        )
        expanded_combined = mhc_fused_expand_combine(
            aggregated,
            None,
            H_post,
            x,
            H_res,
            n,
            False,
            fused_grad_x_acc_buffer,
        )

        return expanded_combined

    expanded_combined_fuse_grad = end_to_end(
        x_ref, phi_ref, alpha_ref, beta_ref, fused_grad_x_acc=True
    )
    expanded_combined_no_fuse_grad = end_to_end(x, phi, alpha, beta, fused_grad_x_acc=False)

    grad_output = torch.randn_like(expanded_combined_fuse_grad)
    expanded_combined_fuse_grad.backward(grad_output)
    expanded_combined_no_fuse_grad.backward(grad_output)

    torch.testing.assert_close(x.grad, x_ref.grad, **tols)


@pytest.mark.parametrize("cfg", mhc_configs, ids=MHCConfig.desc)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
@pytest.mark.parametrize("recompute", [False, True], ids=["no_recompute", "recompute"])
def test_mhc_sinkhorn(cfg: MHCConfig, dtype, recompute):
    reset_rng_states()

    s, b, C, n = cfg.s, cfg.b, cfg.C, cfg.n

    tols = get_tols(dtype)

    x = torch.randn(s, b, n, n, device="cuda", requires_grad=True, dtype=dtype)
    x_ref = x.detach().clone().requires_grad_(True)

    ref_out = mhc_sinkhorn_ref(x_ref, n)
    fused_out = mhc_fused_sinkhorn(x, n, recompute)

    torch.testing.assert_close(fused_out, ref_out, **tols)

    ref_out.sum().backward()
    fused_out.sum().backward()

    torch.testing.assert_close(x.grad, x_ref.grad, **tols)


@pytest.mark.parametrize("cfg", mhc_configs, ids=MHCConfig.desc)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
def test_mhc_aggregate(cfg: MHCConfig, dtype):
    reset_rng_states()

    s, b, C, n = cfg.s, cfg.b, cfg.C, cfg.n

    tols = get_tols(dtype)

    x = torch.randn(s, b, C, n, device="cuda", requires_grad=True, dtype=dtype)
    H_pre = torch.randn(s, b, n, device="cuda", requires_grad=True, dtype=dtype)

    x_ref = x.detach().clone().requires_grad_(True)
    H_pre_ref = H_pre.detach().clone().requires_grad_(True)

    ref_out = mhc_aggregate_ref(x_ref, H_pre_ref, n)
    fused_out = mhc_fused_aggregate(x, H_pre, n, use_tf32=False)

    torch.testing.assert_close(fused_out, ref_out, **tols)

    ref_out.sum().backward()
    fused_out.sum().backward()

    torch.testing.assert_close(x.grad, x_ref.grad, **tols)
    torch.testing.assert_close(H_pre.grad, H_pre_ref.grad, **tols)


@pytest.mark.parametrize("cfg", mhc_configs, ids=MHCConfig.desc)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
@pytest.mark.parametrize("with_bias", [True, False], ids=["with_bias", "no_bias"])
def test_mhc_expand_combine(cfg: MHCConfig, dtype, with_bias):
    reset_rng_states()

    s, b, C, n = cfg.s, cfg.b, cfg.C, cfg.n

    tols = get_tols(dtype)

    f = torch.randn(s, b, C, device="cuda", requires_grad=True, dtype=dtype)
    bias = None
    if with_bias:
        bias = torch.randn(C, device="cuda", requires_grad=True, dtype=dtype)
    H_post = torch.randn(s, b, n, device="cuda", requires_grad=True, dtype=dtype)
    x = torch.randn(s, b, C, n, device="cuda", requires_grad=True, dtype=dtype)
    H_res = torch.randn(s, b, n, n, device="cuda", requires_grad=True, dtype=dtype)

    f_ref = f.detach().clone().requires_grad_(True)
    bias_ref = None if bias is None else bias.detach().clone().requires_grad_(True)
    H_post_ref = H_post.detach().clone().requires_grad_(True)
    x_ref = x.detach().clone().requires_grad_(True)
    H_res_ref = H_res.detach().clone().requires_grad_(True)

    ref_out = mhc_expand_combine_ref(f_ref, bias_ref, H_post_ref, x_ref, H_res_ref, n)
    fused_out = mhc_fused_expand_combine(f, bias, H_post, x, H_res, n=n, use_tf32=False)

    torch.testing.assert_close(fused_out, ref_out, **tols)

    ref_out.sum().backward()
    fused_out.sum().backward()

    torch.testing.assert_close(f.grad, f_ref.grad, **tols)
    torch.testing.assert_close(H_post.grad, H_post_ref.grad, **tols)
    torch.testing.assert_close(x.grad, x_ref.grad, **tols)
    torch.testing.assert_close(H_res.grad, H_res_ref.grad, **tols)
    if bias is not None:
        torch.testing.assert_close(bias.grad, bias_ref.grad, **tols)
