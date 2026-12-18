# pylint: disable=missing-function-docstring

# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""triton kernels for mHC (manifold Hyper-Connection) operations"""

import itertools
import os

import triton
import triton.language as tl

MAX_GRID_DIM_Y = 65535  # Maximum grid dimension in Y direction for current CUDA architectures


def align_to(x, alignment):
    return ((x + alignment - 1) // alignment) * alignment


def projection_config_fwd():
    block_m = [64, 128]
    block_k = [1024]
    step_k = [32, 64]
    warps = [4]
    stages = [3, 4]

    configs = []
    for m, bk, sk, w, s in itertools.product(block_m, block_k, step_k, warps, stages):
        configs.append(
            triton.Config(
                {"BLOCK_SIZE_M": m, "BLOCK_SIZE_K": bk, "STEP_SIZE_K": sk},
                num_warps=w,
                num_stages=s,
            )
        )
    return configs


def projection_prune_fwd(configs, named_args, **kwargs):
    USE_SPLIT_K = named_args.get("USE_SPLIT_K", kwargs.get("USE_SPLIT_K", None))

    if USE_SPLIT_K:
        pruned_configs = configs
    else:
        # Deterministic path: a single K block covers the whole reduction, so each program
        # stores its result instead of atomic-adding across split-K blocks.
        K = named_args.get("K", kwargs.get("K", None))
        block_m_and_warps = [(16, 2), (16, 8), (64, 8)]
        block_k = align_to(K, 32)
        step_k = [256]
        stages = [2, 3, 4]

        pruned_configs = []
        for (bm, w), sk, s in itertools.product(block_m_and_warps, step_k, stages):
            pruned_configs.append(
                triton.Config(
                    {
                        "BLOCK_SIZE_M": bm,
                        "BLOCK_SIZE_K": block_k,
                        "STEP_SIZE_K": sk,
                    },
                    num_warps=w,
                    num_stages=s,
                )
            )
    # Triton will skip calling prune function if the autotune returns only one config, which breaks the determinism override here
    # So we need to apply NVTE_DISABLE_TRITON_AUTOTUNING in the pruner instead
    if os.environ.get("NVTE_DISABLE_TRITON_AUTOTUNING", "0") == "1":
        pruned_configs = pruned_configs[:1]
    return pruned_configs


@triton.autotune(
    configs=projection_config_fwd(),
    key=["M", "K", "USE_TMA", "USE_SPLIT_K"],
    reset_to_zero=["h_ptr", "ms_ptr"],
    prune_configs_by={"early_config_prune": projection_prune_fwd},
)
@triton.jit
def _mhc_projection_fwd_fused(
    x_ptr,  # (M, K)
    phi_ptr,  # (N, K)
    h_ptr,  # (M, 32)
    ms_ptr,  # (M,)
    M,
    N,
    K,
    stride_xm,
    stride_xk: tl.constexpr,
    stride_phin,
    stride_phik: tl.constexpr,
    stride_hm: tl.constexpr,
    stride_hn: tl.constexpr,
    stride_ms: tl.constexpr,
    stride_norm_weight: tl.constexpr,
    # Meta-parameters
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    STEP_SIZE_K: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    precision: tl.constexpr,
    USE_SPLIT_K: tl.constexpr,  # If True, reduce over split-K blocks via atomic_add (non-deterministic); else a single K block stores its result.
    USE_TMA: tl.constexpr,  # If True, load x and phi via TMA tensor descriptors (Hopper+ only). Falls back to pointer-arith tl.load otherwise.
):
    pid_m = tl.program_id(axis=0)
    pid_k = tl.program_id(axis=1)

    tl.assume(pid_m >= 0)
    tl.assume(pid_k >= 0)
    tl.assume(stride_xm > 0)
    tl.assume(stride_xk == 1)
    tl.assume(stride_phin == K)
    tl.assume(stride_phik == 1)
    tl.assume(stride_hm == 32)
    tl.assume(stride_hn == 1)
    tl.assume(stride_ms == 1)
    tl.assume(stride_norm_weight == 1)

    tl.assume(BLOCK_SIZE_M % 8 == 0)
    tl.assume(BLOCK_SIZE_K % 32 == 0)
    tl.assume(BLOCK_SIZE_N == 32)

    offs_m = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offs_n_full = tl.arange(0, BLOCK_SIZE_N)
    mask_m = offs_m < M

    h_acc = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
    ms_acc = tl.zeros((BLOCK_SIZE_M,), dtype=tl.float32)

    if USE_TMA:
        x_desc = tl.make_tensor_descriptor(
            x_ptr,
            shape=[M, K],
            strides=[stride_xm, 1],
            block_shape=[BLOCK_SIZE_M, STEP_SIZE_K],
        )
        phi_desc = tl.make_tensor_descriptor(
            phi_ptr,
            shape=[N, K],
            strides=[stride_phin, 1],
            block_shape=[BLOCK_SIZE_N, STEP_SIZE_K],
        )

    k_base = pid_k * BLOCK_SIZE_K
    for k_start in range(0, tl.cdiv(BLOCK_SIZE_K, STEP_SIZE_K)):
        k_off = k_base + k_start * STEP_SIZE_K
        k_offs = k_off + tl.arange(0, STEP_SIZE_K)
        mask_k = k_offs < K

        if USE_TMA:
            x = tl.load_tensor_descriptor(x_desc, [pid_m * BLOCK_SIZE_M, k_off])
            phi = tl.load_tensor_descriptor(phi_desc, [0, k_off])
        else:
            x_ptrs = x_ptr + offs_m[:, None] * stride_xm + k_offs[None, :] * stride_xk
            x = tl.load(
                x_ptrs, mask=mask_m[:, None] & mask_k[None, :], other=0.0
            )  # (BLOCK_SIZE_M, BLOCK_SIZE_K)
            phi_ptrs = phi_ptr + offs_n_full[:, None] * stride_phin + k_offs[None, :] * stride_phik
            phi = tl.load(
                phi_ptrs,
                mask=(offs_n_full[:, None] < N) & mask_k[None, :],
                other=0.0,
                cache_modifier=".ca",
            )  # (BLOCK_SIZE_N, BLOCK_SIZE_K)

        ms_acc += tl.sum(x.to(tl.float32) * x.to(tl.float32), axis=1)

        # Currently triton has a bug where for small block size, tl.dot(x, phi.T) will use SMEM to transpose the matrix
        # instead of emit a ldmatrix instruction with `.trans` modifier, which leads bank conflicts and performance regression
        # See https://github.com/triton-lang/triton/issues/6569#issuecomment-2841739082
        h_acc = tl.dot(
            x.to(phi.dtype),
            tl.trans(phi, (1, 0)),
            h_acc,
            input_precision=precision,
            out_dtype=tl.float32,
        )

    h_ptrs = h_ptr + offs_m[:, None] * stride_hm + offs_n_full[None, :] * stride_hn
    if USE_SPLIT_K:
        tl.atomic_add(h_ptrs, h_acc, mask=mask_m[:, None], sem="relaxed")
    else:
        tl.store(h_ptrs, h_acc, mask=mask_m[:, None])

    offs_ms = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    masks_ms = offs_ms < M
    offs_ms %= M
    ms_ptrs = ms_ptr + offs_ms * stride_ms
    ms = ms_acc / tl.cast(K, tl.float32)
    if USE_SPLIT_K:
        tl.atomic_add(ms_ptrs, ms, mask=masks_ms, sem="relaxed")
    else:
        tl.store(ms_ptrs, ms, mask=masks_ms)


def projection_config_bwd_dx():
    block_m = [32, 128]
    block_k = [128]
    warps = [2]
    stages = [2, 3, 4]

    configs = []
    for m, bk, w, s in itertools.product(block_m, block_k, warps, stages):
        configs.append(
            triton.Config({"BLOCK_SIZE_M": m, "BLOCK_SIZE_K": bk}, num_warps=w, num_stages=s)
        )
    if os.environ.get("NVTE_DISABLE_TRITON_AUTOTUNING", "0") == "1":
        configs = configs[:1]
    return configs


@triton.autotune(
    configs=projection_config_bwd_dx(),
    key=["M", "K"],
    # When FUSE_GRAD_X_ACC=True the kernel does a read-modify-write on grad_x_ptr; without
    # restore_value the autotune timing trials accumulate onto the buffer and corrupt it.
    restore_value=["grad_x_ptr"],
)
@triton.jit
def _mhc_projection_bwd_fused_dx(
    x_ptr,
    grad_x_ptr,  # (M, K)
    phi_ptr,  # (N, K)
    norm_weight_ptr,  # (K,)
    grad_h_ptr,  # (M, N)
    grad_ms_ptr,  # (M,)
    M,
    N,
    K,
    stride_xm,
    stride_xk: tl.constexpr,
    stride_grad_xm,
    stride_grad_xk: tl.constexpr,
    stride_phin,
    stride_phik: tl.constexpr,
    stride_norm_weight: tl.constexpr,
    stride_grad_phin,
    stride_grad_phik: tl.constexpr,
    stride_grad_hm: tl.constexpr,
    stride_grad_hn: tl.constexpr,
    stride_grad_ms: tl.constexpr,
    # Meta-parameters
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    precision: tl.constexpr,
    FUSE_GRAD_X_ACC: tl.constexpr,
    HAS_NORM_WEIGHT: tl.constexpr,
):
    pid_m = tl.program_id(axis=0)
    pid_k = tl.program_id(axis=1)

    tl.assume(pid_m >= 0)
    tl.assume(pid_k >= 0)
    tl.assume(stride_xm > 0)
    tl.assume(stride_xk == 1)
    tl.assume(stride_grad_hm == 32)
    tl.assume(stride_grad_hn == 1)
    tl.assume(stride_phin == K)
    tl.assume(stride_phik == 1)
    tl.assume(stride_grad_phin == K)
    tl.assume(stride_grad_phik == 1)
    tl.assume(stride_grad_ms == 1)
    tl.assume(stride_norm_weight == 1)

    tl.assume(BLOCK_SIZE_M % 32 == 0)
    tl.assume(BLOCK_SIZE_K % 32 == 0)
    tl.assume(BLOCK_SIZE_N == 32)

    offs_m = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offs_k = pid_k * BLOCK_SIZE_K + tl.arange(0, BLOCK_SIZE_K)
    offs_n_full = tl.arange(0, BLOCK_SIZE_N)
    mask_m = offs_m < M
    mask_k = offs_k < K

    x_ptrs = x_ptr + offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk
    x = tl.load(
        x_ptrs, mask=mask_m[:, None] & mask_k[None, :], other=0.0
    )  # (BLOCK_SIZE_M, BLOCK_SIZE_K)

    grad_h_ptrs = (
        grad_h_ptr + offs_m[:, None] * stride_grad_hm + offs_n_full[None, :] * stride_grad_hn
    )
    grad_h = tl.load(
        grad_h_ptrs, mask=mask_m[:, None] & (offs_n_full[None, :] < N), other=0.0
    )  # (BLOCK_SIZE_M, BLOCK_SIZE_N)

    phi_ptrs = phi_ptr + offs_n_full[:, None] * stride_phin + offs_k[None, :] * stride_phik
    offs_ms = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    grad_ms_ptrs = grad_ms_ptr + offs_ms * stride_grad_ms

    phi = tl.load(
        phi_ptrs, mask=(offs_n_full[:, None] < N) & mask_k[None, :], other=0.0
    )  # (BLOCK_SIZE_N, BLOCK_SIZE_K)

    if HAS_NORM_WEIGHT:
        norm_weight_ptrs = norm_weight_ptr + offs_k * stride_norm_weight
        norm_weight = tl.load(norm_weight_ptrs, mask=mask_k, other=0.0, cache_modifier=".ca").to(
            phi.dtype
        )  # (BLOCK_SIZE_K,)
        phi = phi.to(tl.float32) * norm_weight.to(tl.float32)[None, :]

    grad_ms = tl.load(
        grad_ms_ptrs, mask=offs_ms < M, other=0.0, cache_modifier=".ca"
    )  # (BLOCK_SIZE_M,)

    grad_x = x * (grad_ms * 2 / tl.cast(K, tl.float32))[:, None]
    grad_x = tl.dot(
        grad_h.to(phi.dtype), phi, acc=grad_x, input_precision=precision, out_dtype=tl.float32
    )  # (BLOCK_SIZE_M, BLOCK_SIZE_K)
    grad_x_ptrs = grad_x_ptr + offs_m[:, None] * stride_grad_xm + offs_k[None, :] * stride_grad_xk
    if FUSE_GRAD_X_ACC:  # If fused gradient accumulation is enabled, the buffer is always fp32
        grad_x_acc = tl.load(grad_x_ptrs, mask=mask_m[:, None] & mask_k[None, :], other=0.0)
        grad_x = grad_x.to(tl.float32) + grad_x_acc
    else:
        grad_x = grad_x.to(x.dtype)
    tl.store(grad_x_ptrs, grad_x, mask=mask_m[:, None] & mask_k[None, :])


def projection_config_bwd_dphi():
    block_m = [512, 1024, 2048]
    step_m = [32]
    block_k = [128, 256]
    warps = [2]
    stages = [4, 3, 2]

    configs = []
    for bm, sm, bk, w, s in itertools.product(block_m, step_m, block_k, warps, stages):
        configs.append(
            triton.Config(
                {"BLOCK_SIZE_M": bm, "STEP_SIZE_M": sm, "BLOCK_SIZE_K": bk},
                num_warps=w,
                num_stages=s,
            )
        )
    return configs


def _max_shared_mem():
    """Opt-in shared memory per block of the current device."""
    try:
        driver = triton.runtime.driver.active
        return driver.utils.get_device_properties(driver.get_current_device())["max_shared_mem"]
    except Exception:  # pylint: disable=broad-exception-caught
        # Triton < 3.8 imports torch to create the CUDA driver, but CudaUtils doesn't. Without
        # torch the current device is unknown, so use device 0 like triton_call_lowering.
        pass
    try:
        from triton.backends.nvidia.driver import (
            CudaUtils,
        )  # pylint: disable=import-outside-toplevel

        return CudaUtils().get_device_properties(0)["max_shared_mem"]
    except Exception as e:  # pylint: disable=broad-exception-caught
        raise RuntimeError(
            "Failed to query the device's max_shared_mem through Triton. Triton >= 3.2 is"
            f" required for mHC, got {triton.__version__}."
        ) from e


def projection_prune_bwd_dphi(configs, named_args, **kwargs):
    USE_SPLIT_M = named_args.get("USE_SPLIT_M", kwargs.get("USE_SPLIT_M", None))
    M = named_args.get("M", kwargs.get("M", None))

    if USE_SPLIT_M:
        pruned_configs = configs
    else:
        # Deterministic path: a single M block covers the whole reduction, so each program
        # stores grad_phi/grad_norm_weight instead of atomic-adding across split-M blocks.
        block_k = [128]
        block_m = align_to(M, 128)
        step_m = [32]
        warps = [4]
        # Descending so that when autotuning is disabled (first config taken below), we pick
        # the deepest pipeline that fits in shared memory. stages=2 fits on any supported GPU.
        stages = [8, 6, 4, 2]

        pruned_configs = []
        for bk, sm, w, s in itertools.product(block_k, step_m, warps, stages):
            pruned_configs.append(
                triton.Config(
                    {"BLOCK_SIZE_M": block_m, "STEP_SIZE_M": sm, "BLOCK_SIZE_K": bk},
                    num_warps=w,
                    num_stages=s,
                )
            )

    # Drop configs that exceed the grid Y limit or the device's shared memory
    x = named_args.get("x_ptr", kwargs.get("x_ptr", None))
    x_element_size = x.element_size() if x is not None else 4
    max_shared_mem = _max_shared_mem()

    def smem_bytes(config):
        step_m = config.kwargs["STEP_SIZE_M"]
        block_k = config.kwargs["BLOCK_SIZE_K"]
        per_stage = step_m * (block_k * x_element_size + 32 * 4)
        epilogue = 32 * block_k * 4 + block_k * 4
        return config.num_stages * per_stage + epilogue

    pruned_configs = [
        config
        for config in pruned_configs
        if triton.cdiv(M, config.kwargs["BLOCK_SIZE_M"]) <= MAX_GRID_DIM_Y
        and smem_bytes(config) <= max_shared_mem
    ]

    if not pruned_configs:
        raise ValueError(f"M={M} exceeds the maximum supported M dimension for this kernel.")

    # Triton will skip calling prune function if the autotune returns only one config, which breaks the determinism override here
    # So we need to apply NVTE_DISABLE_TRITON_AUTOTUNING in the pruner instead
    if os.environ.get("NVTE_DISABLE_TRITON_AUTOTUNING", "0") == "1":
        pruned_configs = pruned_configs[:1]
    return pruned_configs


@triton.autotune(
    configs=projection_config_bwd_dphi(),
    key=["M", "K", "USE_SPLIT_M"],
    reset_to_zero=["grad_phi_ptr", "grad_norm_weight_ptr"],
    prune_configs_by={"early_config_prune": projection_prune_bwd_dphi},
)
@triton.jit
def _mhc_projection_bwd_fused_dphi(
    x_ptr,  # (M, K)
    grad_H_ptr,  # (M, 32)
    phi_ptr,  # (N, K), N=24 in our case since n = 4
    norm_weight_ptr,  # (K,)
    grad_phi_ptr,  # (N, K), N=24 in our case since n = 4
    grad_norm_weight_ptr,  # (K,)
    M,
    N,
    K,
    stride_xm,
    stride_xk: tl.constexpr,
    stride_grad_Hm: tl.constexpr,
    stride_grad_Hn: tl.constexpr,
    stride_phin,
    stride_phik: tl.constexpr,
    stride_norm_weight: tl.constexpr,
    stride_grad_phin,
    stride_grad_phik: tl.constexpr,
    stride_grad_norm_weight: tl.constexpr,
    # Meta-parameters
    BLOCK_SIZE_M: tl.constexpr,
    STEP_SIZE_M: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    precision: tl.constexpr,
    USE_SPLIT_M: tl.constexpr,  # If True, reduce over split-M blocks via atomic_add (non-deterministic); else a single M block stores its result.
):
    pid_k = tl.program_id(axis=0)
    pid_m = tl.program_id(axis=1)

    tl.assume(pid_k >= 0)
    tl.assume(stride_xm > 0)
    tl.assume(stride_xk == 1)
    tl.assume(stride_grad_Hm == 32)
    tl.assume(stride_grad_Hn == 1)
    tl.assume(stride_phin == K)
    tl.assume(stride_phik == 1)
    tl.assume(stride_grad_phin == K)
    tl.assume(stride_grad_phin == stride_phin)
    tl.assume(stride_grad_phik == 1)
    tl.assume(stride_grad_norm_weight == 1)
    tl.assume(stride_norm_weight == 1)

    tl.assume(BLOCK_SIZE_M % 128 == 0)
    tl.assume(BLOCK_SIZE_K % 64 == 0)
    tl.assume(BLOCK_SIZE_N == 32)
    tl.assume(STEP_SIZE_M % 32 == 0)

    offs_k = pid_k * BLOCK_SIZE_K + tl.arange(0, BLOCK_SIZE_K)
    mask_k = offs_k < K
    offs_n_full = tl.arange(0, BLOCK_SIZE_N)
    mask_n = offs_n_full < N

    grad_psi_acc = tl.zeros((BLOCK_SIZE_N, BLOCK_SIZE_K), dtype=tl.float32)

    m_start = pid_m * BLOCK_SIZE_M
    m_end = tl.minimum(m_start + BLOCK_SIZE_M, M)
    for m_idx in range(0, tl.cdiv(m_end - m_start, STEP_SIZE_M)):
        offs_m = m_start + m_idx * STEP_SIZE_M + tl.arange(0, STEP_SIZE_M)
        mask_m = offs_m < M
        x_ptrs = x_ptr + offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk
        x = tl.load(
            x_ptrs, mask=mask_m[:, None] & mask_k[None, :], other=0.0
        )  # (STEP_SIZE_M, BLOCK_SIZE_K)
        grad_H_ptrs = (
            grad_H_ptr + offs_m[:, None] * stride_grad_Hm + offs_n_full[None, :] * stride_grad_Hn
        )
        grad_H = tl.load(
            grad_H_ptrs, mask=mask_m[:, None] & mask_n[None, :], other=0.0
        )  # (STEP_SIZE_M, BLOCK_SIZE_N)

        grad_psi_acc = tl.dot(
            tl.trans(grad_H, (1, 0)),
            x.to(grad_H.dtype),
            acc=grad_psi_acc,
            out_dtype=tl.float32,
            input_precision=precision,
        )

    phi_ptrs = phi_ptr + offs_n_full[:, None] * stride_phin + offs_k[None, :] * stride_phik
    phi = tl.load(
        phi_ptrs, mask=(offs_n_full[:, None] < N) & mask_k[None, :], other=0.0
    )  # (BLOCK_SIZE_N, BLOCK_SIZE_K)
    norm_weight_ptrs = norm_weight_ptr + offs_k * stride_norm_weight
    norm_weight = tl.load(
        norm_weight_ptrs, mask=mask_k, other=0.0, cache_modifier=".cg"
    )  # (BLOCK_SIZE_K,)
    phi = phi.to(tl.float32)
    norm_weight = norm_weight.to(tl.float32)

    # Keep grad_psi in SRAM and get grad_phi & grad_norm_weight
    grad_phi = grad_psi_acc * norm_weight[None, :].to(grad_psi_acc.dtype)  # (32, BLOCK_SIZE_K)
    grad_norm_weight = tl.sum(grad_psi_acc * phi.to(grad_psi_acc.dtype), axis=0)  # (BLOCK_SIZE_K,)

    grad_phi_ptrs = (
        grad_phi_ptr + offs_n_full[:, None] * stride_grad_phin + offs_k[None, :] * stride_grad_phik
    )
    grad_norm_weight_ptrs = grad_norm_weight_ptr + offs_k * stride_grad_norm_weight

    if USE_SPLIT_M:
        tl.atomic_add(
            grad_phi_ptrs,
            grad_phi,
            mask=(offs_n_full[:, None] < N) & mask_k[None, :],
            sem="relaxed",
        )
        tl.atomic_add(grad_norm_weight_ptrs, grad_norm_weight, mask=mask_k, sem="relaxed")
    else:
        tl.store(
            grad_phi_ptrs, grad_phi.to(phi.dtype), mask=(offs_n_full[:, None] < N) & mask_k[None, :]
        )
        tl.store(grad_norm_weight_ptrs, grad_norm_weight.to(norm_weight.dtype), mask=mask_k)


# (BLOCK_SIZE_M, BLOCK_SIZE_K, PROGRAMS_PER_SM, num_warps, num_stages) of `_mhc_bwd_fused_dx_dphi`.
# The kernel streams x once and is fastest with one wave of two resident programs per SM (the
# second hides the serial load -> MMA -> store chain of the first). Whether two fit depends on the
# GPU, the call site (an fp32 grad_x_add tile needs more shared memory) and on how deeply the
# Triton version pipelines the x tile (Triton 3.9 uses ~20 KB more than 3.8 for the same config).
# PROGRAMS_PER_SM is therefore a config parameter (one wave of PROGRAMS_PER_SM programs per SM,
# see `bwd_fused_grid`) and the autotuner picks it. The first config runs with
# NVTE_DISABLE_TRITON_AUTOTUNING=1.
BWD_FUSED_DX_DPHI_CONFIGS = [(64, 128, 2, 4, 2), (64, 128, 1, 4, 2)]


def bwd_fused_dx_dphi_configs():
    configs = [
        triton.Config(
            {"BLOCK_SIZE_M": m, "BLOCK_SIZE_K": bk, "PROGRAMS_PER_SM": pps},
            num_warps=w,
            num_stages=s,
        )
        for m, bk, pps, w, s in BWD_FUSED_DX_DPHI_CONFIGS
    ]
    if os.environ.get("NVTE_DISABLE_TRITON_AUTOTUNING", "0") == "1":
        configs = configs[:1]
    return configs


def bwd_fused_grid(M, K, num_sms):
    """Launch grid of `_mhc_bwd_fused_dx_dphi` on a GPU with `num_sms` SMs.

    (cdiv(K, BLOCK_SIZE_K), num_m_progs): one wave of PROGRAMS_PER_SM programs per SM in total
    (at least one per K slab, at most one per M tile). Each program loops over the M tiles
    pid_m, pid_m + num_m_progs, ... and writes its partial grad_psi to workspace row pid_m.
    """

    def grid(meta):
        num_k = triton.cdiv(K, meta["BLOCK_SIZE_K"])
        num_m = meta["PROGRAMS_PER_SM"] * num_sms // num_k
        return (num_k, max(1, min(num_m, triton.cdiv(M, meta["BLOCK_SIZE_M"]))))

    return grid


def bwd_fused_num_psi_rows(M, K, num_sms):
    """Rows of the (rows, 32, K) partial grad_psi workspace of `_mhc_bwd_fused_dx_dphi`.

    The workspace is allocated before the autotuner picks a config, so it is sized for the config
    with the most programs along M. A launch with fewer programs zero-fills the rows it does not
    own, so the sum over all rows is exact and its order (hence the result) is deterministic.
    """
    return max(bwd_fused_grid(M, K, num_sms)(c.kwargs)[1] for c in bwd_fused_dx_dphi_configs())


@triton.jit
def _split4(t):
    """(B, 4) -> its 4 columns, each (B,)."""
    lo, hi = tl.split(
        tl.reshape(t, (t.shape[0], 2, 2))
    )  # last index 0 / 1: columns {0, 2} / {1, 3}
    c0, c2 = tl.split(lo)
    c1, c3 = tl.split(hi)
    return c0, c1, c2, c3


@triton.jit
def _load_agg_tile(grad_agg_ptr, h_pre_ptr, offs_m, offs_c, M, C, n: tl.constexpr):
    mask_m = offs_m < M
    grad_agg = tl.load(
        grad_agg_ptr + offs_m[:, None] * C + offs_c[None, :],
        mask=mask_m[:, None] & (offs_c < C)[None, :],
        other=0.0,
    )  # (BLOCK_SIZE_M, BLOCK_SIZE_C)
    h_pre = tl.load(
        h_pre_ptr + offs_m[:, None] * n + tl.arange(0, n)[None, :], mask=mask_m[:, None], other=0.0
    )  # (BLOCK_SIZE_M, n)
    return grad_agg, h_pre


@triton.autotune(
    configs=bwd_fused_dx_dphi_configs(),
    key=["M", "K", "HAS_AGG", "HAS_ADD", "USE_TMA"],
)
@triton.jit
def _mhc_bwd_fused_dx_dphi(
    x_ptr,  # (M, K), K = C * n in the flattened (C, n) order
    phi_ptr,  # (N, K)
    norm_weight_ptr,  # (K,), not read if HAS_NORM_WEIGHT is False
    grad_h_ptr,  # (M, 32) fp32, gradient of the projection output H
    grad_ms_ptr,  # (M,) fp32, gradient of the mean square
    grad_agg_ptr,  # (M, C), gradient of the aggregate output (layer_input); read if HAS_AGG
    h_pre_ptr,  # (M, n) fp32, H_pre as used by the aggregate; read if HAS_AGG
    grad_x_add_ptr,  # (M, K), another x-gradient term (e.g. of expand-combine); read if HAS_ADD
    grad_x_ptr,  # (M, K) output, total gradient of x
    grad_psi_ptr,  # (num_psi_rows, 32, K) fp32 output, partial grad_H^T @ x
    num_psi_rows,  # >= num_programs(1); rows >= num_programs(1) are zero-filled
    M,
    N,
    K,
    n: tl.constexpr,
    # Meta-parameters
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    # Only used by the launch grid, see `bwd_fused_grid`.
    PROGRAMS_PER_SM: tl.constexpr,  # pylint: disable=unused-argument
    precision: tl.constexpr,  # of grad_H @ (phi * norm_weight)
    # of grad_H^T @ x: "bf16x2" computes x^T @ grad_H as two bf16 MMAs with grad_H split into bf16
    # hi + lo parts (~16 mantissa bits of grad_H, more accurate than tf32; x^T is the A operand so
    # the MMA reads the bf16 x tile directly); otherwise a tl.dot input precision on fp32 x.
    precision_dphi: tl.constexpr,
    HAS_NORM_WEIGHT: tl.constexpr,
    HAS_AGG: tl.constexpr,
    HAS_ADD: tl.constexpr,
    USE_TMA: tl.constexpr,
):
    """
    One pass over x for the whole x gradient of an mHC block and the phi gradient:

        grad_x = 2 * x * grad_ms / K + grad_H @ (phi * norm_weight)   (projection + RMS term)
               + grad_agg[:, c] * H_pre[:, k]                           (aggregate, HAS_AGG)
               + grad_x_add                                             (HAS_ADD)
        grad_psi[pid_m] = sum over this program's M tiles of grad_H^T @ x

    at the flattened index c * n + k of x. grad_phi = sum(grad_psi) * norm_weight and
    grad_norm_weight = sum(sum(grad_psi) * phi, 0) are finished in the wrapper.
    """
    pid_k = tl.program_id(axis=0)
    pid_m = tl.program_id(axis=1)

    tl.static_assert(n == 4)
    tl.static_assert(BLOCK_SIZE_N == 32)
    tl.static_assert(BLOCK_SIZE_K % (n * 32) == 0)
    tl.assume(pid_m >= 0)
    tl.assume(pid_k >= 0)
    tl.assume(M > 0)
    tl.assume(K > 0)
    BLOCK_SIZE_C: tl.constexpr = BLOCK_SIZE_K // n
    C = K // n

    offs_k = pid_k * BLOCK_SIZE_K + tl.arange(0, BLOCK_SIZE_K)
    offs_c = pid_k * BLOCK_SIZE_C + tl.arange(0, BLOCK_SIZE_C)
    offs_n = tl.arange(0, BLOCK_SIZE_N)
    mask_k = offs_k < K

    # (phi * norm_weight) for this K slab, loaded and scaled once per program.
    phi = tl.load(
        phi_ptr + offs_n[:, None] * K + offs_k[None, :],
        mask=(offs_n[:, None] < N) & mask_k[None, :],
        other=0.0,
    )  # (BLOCK_SIZE_N, BLOCK_SIZE_K)
    if HAS_NORM_WEIGHT:
        norm_weight = tl.load(norm_weight_ptr + offs_k, mask=mask_k, other=0.0)
        phi = phi.to(tl.float32) * norm_weight.to(tl.float32)[None, :]

    if USE_TMA:
        x_desc = tl.make_tensor_descriptor(
            x_ptr, shape=[M, K], strides=[K, 1], block_shape=[BLOCK_SIZE_M, BLOCK_SIZE_K]
        )
        # Shape N, not BLOCK_SIZE_N: TMA zero-fills the padding columns, as the pointer path does.
        grad_h_desc = tl.make_tensor_descriptor(
            grad_h_ptr,
            shape=[M, N],
            strides=[BLOCK_SIZE_N, 1],
            block_shape=[BLOCK_SIZE_M, BLOCK_SIZE_N],
        )
        if HAS_ADD:
            grad_x_add_desc = tl.make_tensor_descriptor(
                grad_x_add_ptr,
                shape=[M, K],
                strides=[K, 1],
                block_shape=[BLOCK_SIZE_M, BLOCK_SIZE_K],
            )

    if precision_dphi == "bf16x2":
        grad_psi_acc = tl.zeros((BLOCK_SIZE_K, BLOCK_SIZE_N), dtype=tl.float32)  # transposed
    else:
        grad_psi_acc = tl.zeros((BLOCK_SIZE_N, BLOCK_SIZE_K), dtype=tl.float32)

    # The aggregate-term operands are register-prefetched one M tile ahead: the software
    # pipeliner only pipelines the loads that feed the MMAs, and these loads otherwise stall.
    if HAS_AGG:
        offs_m = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
        grad_agg_next, h_pre_next = _load_agg_tile(grad_agg_ptr, h_pre_ptr, offs_m, offs_c, M, C, n)

    inv_k2 = 2 / tl.cast(K, tl.float32)
    num_m_progs = tl.num_programs(axis=1)
    for m_tile in tl.range(pid_m, tl.cdiv(M, BLOCK_SIZE_M), num_m_progs):
        m0 = m_tile * BLOCK_SIZE_M
        offs_m = m0 + tl.arange(0, BLOCK_SIZE_M)
        mask_m = offs_m < M
        if HAS_AGG:
            grad_agg = grad_agg_next
            h_pre = h_pre_next
            grad_agg_next, h_pre_next = _load_agg_tile(
                grad_agg_ptr, h_pre_ptr, offs_m + num_m_progs * BLOCK_SIZE_M, offs_c, M, C, n
            )
        if USE_TMA:
            x = tl.load_tensor_descriptor(x_desc, [m0, pid_k * BLOCK_SIZE_K])
            grad_h = tl.load_tensor_descriptor(grad_h_desc, [m0, 0])
        else:
            x = tl.load(
                x_ptr + offs_m[:, None] * K + offs_k[None, :],
                mask=mask_m[:, None] & mask_k[None, :],
                other=0.0,
            )  # (BLOCK_SIZE_M, BLOCK_SIZE_K)
            grad_h = tl.load(
                grad_h_ptr + offs_m[:, None] * BLOCK_SIZE_N + offs_n[None, :],
                mask=mask_m[:, None] & (offs_n[None, :] < N),
                other=0.0,
            )  # (BLOCK_SIZE_M, BLOCK_SIZE_N); columns >= N are zero
        grad_ms = tl.load(grad_ms_ptr + offs_m, mask=mask_m, other=0.0)  # (BLOCK_SIZE_M,)

        if precision_dphi == "bf16x2":
            # grad_psi^T += x^T @ grad_H, x^T (BLOCK_SIZE_K rows) being the MMA's A operand.
            grad_h_hi = grad_h.to(tl.bfloat16)
            grad_h_lo = (grad_h - grad_h_hi.to(tl.float32)).to(tl.bfloat16)
            grad_psi_acc = tl.dot(
                tl.trans(x, (1, 0)), grad_h_hi, acc=grad_psi_acc, out_dtype=tl.float32
            )
            grad_psi_acc = tl.dot(
                tl.trans(x, (1, 0)), grad_h_lo, acc=grad_psi_acc, out_dtype=tl.float32
            )
        else:
            grad_psi_acc = tl.dot(
                tl.trans(grad_h, (1, 0)),
                x.to(grad_h.dtype),
                acc=grad_psi_acc,
                input_precision=precision_dphi,
                out_dtype=tl.float32,
            )  # (BLOCK_SIZE_N, BLOCK_SIZE_K)

        grad_x = x * (grad_ms * inv_k2)[:, None]
        if HAS_ADD:
            if USE_TMA:
                grad_x_add = tl.load_tensor_descriptor(grad_x_add_desc, [m0, pid_k * BLOCK_SIZE_K])
            else:
                grad_x_add = tl.load(
                    grad_x_add_ptr + offs_m[:, None] * K + offs_k[None, :],
                    mask=mask_m[:, None] & mask_k[None, :],
                    other=0.0,
                )
            grad_x = grad_x + grad_x_add.to(tl.float32)
        grad_x = tl.dot(
            grad_h.to(phi.dtype), phi, acc=grad_x, input_precision=precision, out_dtype=tl.float32
        )  # (BLOCK_SIZE_M, BLOCK_SIZE_K)

        if HAS_AGG:
            # grad_agg[:, c] * H_pre[:, k] as (BLOCK_SIZE_M, BLOCK_SIZE_C) planes of the stream
            # index k (n = 4 is too small for tl.dot), then interleaved back to c * n + k.
            grad_agg = grad_agg.to(tl.float32)
            h_pre0, h_pre1, h_pre2, h_pre3 = _split4(h_pre)
            e0 = grad_agg * h_pre0[:, None]
            e1 = grad_agg * h_pre1[:, None]
            e2 = grad_agg * h_pre2[:, None]
            e3 = grad_agg * h_pre3[:, None]
            # (BLOCK_SIZE_M, BLOCK_SIZE_C, a, b) with k = 2 * a + b
            e = tl.join(tl.join(e0, e2), tl.join(e1, e3))
            grad_x = grad_x + tl.reshape(e, (BLOCK_SIZE_M, BLOCK_SIZE_K))

        # A plain store, also with USE_TMA: a TMA store needs a (BLOCK_SIZE_M, BLOCK_SIZE_K) shared
        # memory staging tile, which costs occupancy and was never faster (measured on GB300).
        tl.store(
            grad_x_ptr + offs_m[:, None] * K + offs_k[None, :],
            grad_x.to(x.dtype),
            mask=mask_m[:, None] & mask_k[None, :],
        )

    grad_psi_ptr += pid_m * (BLOCK_SIZE_N * K)
    if precision_dphi == "bf16x2":
        tl.store(
            grad_psi_ptr + offs_n[None, :] * K + offs_k[:, None],
            grad_psi_acc,
            mask=mask_k[:, None],
        )
    else:
        tl.store(
            grad_psi_ptr + offs_n[:, None] * K + offs_k[None, :],
            grad_psi_acc,
            mask=mask_k[None, :],
        )
    # Zero the workspace rows that no program of this launch owns (the workspace is sized for the
    # config with the most programs along M, see `bwd_fused_num_psi_rows`).
    zeros = tl.zeros((BLOCK_SIZE_N, BLOCK_SIZE_K), dtype=tl.float32)
    for row in tl.range(pid_m + num_m_progs, num_psi_rows, num_m_progs):
        row_ptr = grad_psi_ptr + (row - pid_m) * (BLOCK_SIZE_N * K)
        tl.store(row_ptr + offs_n[:, None] * K + offs_k[None, :], zeros, mask=mask_k[None, :])


def scale_config():
    block_m = [128]
    warps = [4]
    stages = [1, 2, 4]

    configs = []
    for m, w, s in itertools.product(block_m, warps, stages):
        configs.append(triton.Config({"BLOCK_SIZE_M": m}, num_warps=w, num_stages=s))

    if os.environ.get("NVTE_DISABLE_TRITON_AUTOTUNING", "0") == "1":
        configs = configs[:1]
    return configs


@triton.autotune(
    configs=scale_config(),
    key=["M"],
)
@triton.jit
def _mhc_scale_fwd_fused(
    h_ptr,  # (M, 2n + n^2), which is padded to (M, 32) in the last dimension
    a_ptr,  # (3,)
    b_ptr,  # (2n + n^2)
    ms_ptr,  # (M,)
    out_ptr,  # (M, 2n + n^2), which is padded to (M, 32) in the last dimension
    M,
    n,
    stride_hm,
    stride_hn,
    stride_a,
    stride_b,
    stride_ms,
    stride_out_m,
    stride_out_n,
    # Meta-parameters
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    eps: tl.constexpr,
):
    pid = tl.program_id(0)

    tl.assume(M > 0)
    tl.assume(n == 4)
    tl.assume(stride_hm == 32)
    tl.assume(stride_hn == 1)
    tl.assume(stride_out_m == 32)
    tl.assume(stride_out_n == 1)
    tl.assume(stride_a == 1)
    tl.assume(stride_b == 1)
    tl.assume(stride_ms == 1)
    tl.assume(BLOCK_SIZE_N == 32)

    N = 2 * n + n * n

    offs_m = pid * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    cols = tl.arange(0, BLOCK_SIZE_N)
    mask_m = offs_m < M

    # Expand a to BLOCK_SIZE_N length
    offs_a = tl.zeros_like(cols)
    offs_a = tl.where((cols >= n) & (cols < 2 * n), 1, offs_a)
    offs_a = tl.where((cols >= 2 * n) & (cols < 2 * n + n * n), 2, offs_a)
    # Pick a[0] from a for the first 4 columns, a[1] for the next 4 columns, and a[2] for the rest of the columns
    a = tl.load(
        a_ptr + offs_a * stride_a, mask=offs_a < 3, other=0.0
    )  # a[2*n + n*n:] is filled with garbage
    a = tl.where(cols < N, a, 0.0)  # Mask out the garbage values in a

    b = tl.load(b_ptr + cols * stride_b, mask=cols < N, other=0.0)  # (BLOCK_SIZE_N,)
    ms = tl.load(ms_ptr + offs_m * stride_ms, mask=mask_m, other=0.0)  # (BLOCK_SIZE_M,)
    # In projection kernel we use split-K so we only have the accumulated ms,
    # and now we need to take sqrt on the accumulated ms to obtain the RMSNorm denominator.
    rms = tl.sqrt(ms + eps)

    h = tl.load(
        h_ptr + offs_m[:, None] * stride_hm + cols[None, :] * stride_hn,
        mask=mask_m[:, None],
        other=0.0,
    )  # (BLOCK_SIZE_M, BLOCK_SIZE_N)

    h = a[None, :] * h
    h = tl.fma(
        h, 1.0 / rms[:, None], b[None, :]
    )  # (BLOCK_SIZE_M, BLOCK_SIZE_N), where the first 2n columns are H_pre and H_post, and the rest are H_res
    h_sigmoid_pre = tl.sigmoid(h)
    h_sigmoid_post = 2 * h_sigmoid_pre

    # Use this mask to select h[:, :2n]
    h = tl.where(cols[None, :] < n, h_sigmoid_pre, h)
    h = tl.where((cols[None, :] >= n) & (cols[None, :] < 2 * n), h_sigmoid_post, h)

    tl.store(
        out_ptr + offs_m[:, None] * stride_out_m + cols[None, :] * stride_out_n,
        h,
        mask=mask_m[:, None],
    )


@triton.autotune(
    configs=scale_config(),
    key=["M"],
    reset_to_zero=["grad_a_ptr", "grad_b_ptr"],
)
@triton.jit
def _mhc_scale_bwd_fused(
    grad_out_ptr,
    out_ptr,  # (M, 2n + n^2), which is padded to (M, 32) in the last dimension
    grad_h_ptr,
    h_ptr,  # (M, 2n + n^2), which is padded to (M, 32) in the last dimension
    grad_a_ptr,
    a_ptr,  # (3,)
    grad_b_ptr,  # (2n + n^2,)
    grad_ms_ptr,
    ms_ptr,  # (M,)
    ws_grad_a_ptr,  # Temporary workspace for a with shape (grid, 4), or None if DETERMINISTIC is False
    ws_grad_b_ptr,  # Temporary workspace for b with shape (grid, 32), or None if DETERMINISTIC is False
    M,
    n,
    stride_grad_out_m,
    stride_grad_out_n,
    stride_out_m,
    stride_out_n,
    stride_grad_hm,
    stride_grad_hn,
    stride_hm,
    stride_hn,
    stride_grad_a,
    stride_a,
    stride_grad_b,
    stride_grad_ms,
    stride_ms,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    eps: tl.constexpr,
    DETERMINISTIC: tl.constexpr,  # If True, write per-block partials to a workspace (reduced in the wrapper) instead of atomic_add.
):
    pid = tl.program_id(0)

    tl.assume(M > 0)
    tl.assume(n == 4)
    tl.assume(stride_grad_out_m == 32)
    tl.assume(stride_grad_out_n == 1)
    tl.assume(stride_out_m == 32)
    tl.assume(stride_out_n == 1)
    tl.assume(stride_grad_hm == 32)
    tl.assume(stride_grad_hn == 1)
    tl.assume(stride_hm == 32)
    tl.assume(stride_hn == 1)
    tl.assume(stride_grad_a == 1)
    tl.assume(stride_a == 1)
    tl.assume(stride_grad_b == 1)
    tl.assume(stride_grad_ms == 1)
    tl.assume(stride_ms == 1)
    tl.assume(BLOCK_SIZE_N == 32)

    N = 2 * n + n * n

    offs_m = pid * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    cols = tl.arange(0, BLOCK_SIZE_N)
    mask_m = offs_m < M
    mask_n = cols < N

    # Expand a to BLOCK_SIZE_N length
    offs_a = tl.zeros_like(cols)
    offs_a = tl.where((cols >= n) & (cols < 2 * n), 1, offs_a)
    offs_a = tl.where((cols >= 2 * n) & (cols < 2 * n + n * n), 2, offs_a)
    # Pick a[0] from a for the first 4 columns, a[1] for the next 4 columns, and a[2] for the rest of the columns
    a = tl.load(
        a_ptr + offs_a * stride_a, mask=offs_a < 3, other=0.0
    )  # a[2*n + n*n:] is filled with garbage
    a = tl.where(cols < N, a, 0.0)  # Mask out the garbage values in a

    ms_offsets = offs_m
    ms_mask = mask_m
    ms = tl.load(ms_ptr + ms_offsets * stride_ms, mask=ms_mask, other=1.0)  # (BLOCK_SIZE_M,)
    rms = tl.sqrt(ms + eps)

    grad_out = tl.load(
        grad_out_ptr + offs_m[:, None] * stride_grad_out_m + cols[None, :] * stride_grad_out_n,
        mask=mask_m[:, None] & mask_n[None, :],
        other=0.0,
    )  # (BLOCK_SIZE_M, BLOCK_SIZE_N)
    out = tl.load(
        out_ptr + offs_m[:, None] * stride_out_m + cols[None, :] * stride_out_n,
        mask=mask_m[:, None] & mask_n[None, :],
        other=0.0,
    )  # (BLOCK_SIZE_M, BLOCK_SIZE_N)
    h = tl.load(
        h_ptr + offs_m[:, None] * stride_hm + cols[None, :] * stride_hn,
        mask=mask_m[:, None] & mask_n[None, :],
        other=0.0,
    )  # (BLOCK_SIZE_M, BLOCK_SIZE_N)

    # Gradiient of H before H_pre and H_post go through sigmoid
    grad_out_out = grad_out * out
    grad_h_pre = grad_out_out * (1 - out)
    grad_h_post = grad_out_out * 0.5 * (2 - out)
    grad_h = grad_out
    grad_h = tl.where(cols[None, :] < n, grad_h_pre, grad_h)
    grad_h = tl.where((cols[None, :] >= n) & (cols[None, :] < 2 * n), grad_h_post, grad_h)

    grad_a = tl.sum(h * grad_h / rms[:, None], axis=0).to(a.dtype)
    grad_b = tl.sum(grad_h, axis=0).to(a.dtype)

    if DETERMINISTIC:
        # Deterministic path: each block writes its partials to a workspace row; the wrapper
        # sums across blocks. Avoids the non-associative atomic_add reduction over M.
        ws_grad_a_ptrs = ws_grad_a_ptr + pid * 4
        # Write grad_a[0:4].sum to ws[pid, 0], grad_a[4:8].sum to ws[pid, 1], grad_a[8:24].sum to ws[pid, 2]
        tl.store(ws_grad_a_ptrs, tl.where(cols[None, :] < n, grad_a, 0.0).sum())
        tl.store(
            ws_grad_a_ptrs + 1,
            tl.where((cols[None, :] >= n) & (cols[None, :] < 2 * n), grad_a, 0.0).sum(),
        )
        tl.store(
            ws_grad_a_ptrs + 2,
            tl.where((cols[None, :] >= 2 * n) & (cols[None, :] < 2 * n + n * n), grad_a, 0.0).sum(),
        )
        ws_grad_b_ptrs = ws_grad_b_ptr + pid * 32 + cols
        tl.store(ws_grad_b_ptrs, grad_b, mask=cols < N)
    else:
        # Write grad_a[0:4].sum to grad_a_ptr[0], grad_a[4:8].sum to grad_a_ptr[1], and grad_a[8:24].sum to grad_a_ptr[2]
        tl.atomic_add(grad_a_ptr, tl.where(cols[None, :] < n, grad_a, 0.0).sum(), sem="relaxed")
        tl.atomic_add(
            grad_a_ptr + stride_grad_a,
            tl.where((cols[None, :] >= n) & (cols[None, :] < 2 * n), grad_a, 0.0).sum(),
            sem="relaxed",
        )
        tl.atomic_add(
            grad_a_ptr + 2 * stride_grad_a,
            tl.where((cols[None, :] >= 2 * n) & (cols[None, :] < 2 * n + n * n), grad_a, 0.0).sum(),
            sem="relaxed",
        )
        tl.atomic_add(grad_b_ptr + cols * stride_grad_b, grad_b, mask=cols < N, sem="relaxed")

    grad_rms = (tl.sum((-grad_h * h * a[None, :]), axis=1) / (rms * rms)).to(rms.dtype)
    grad_ms = grad_rms / (2 * rms)
    tl.store(grad_ms_ptr + ms_offsets * stride_grad_ms, grad_ms, mask=ms_mask)

    grad_h = a[None, :] * grad_h / rms[:, None]
    tl.store(
        grad_h_ptr + offs_m[:, None] * stride_grad_hm + cols[None, :] * stride_grad_hn,
        grad_h,
        mask=mask_m[:, None] & mask_n[None, :],
    )


def sinkhorn_config():
    block = [256, 1024]
    warps = [2, 8]
    stages = [2, 4]
    configs = []
    for b, w, s in itertools.product(block, warps, stages):
        configs.append(triton.Config({"BLOCK_SIZE": b}, num_warps=w, num_stages=s))
    if os.environ.get("NVTE_DISABLE_TRITON_AUTOTUNING", "0") == "1":
        configs = configs[:1]
    return configs


@triton.autotune(
    configs=sinkhorn_config(),
    key=["M"],
)
@triton.jit
def _mhc_sinkhorn_fwd_fused_recompute(
    x_ptr,  # (M, n*n)
    output_ptr,  # (M, n*n)
    stride_xm,
    stride_xn,
    stride_out_m,
    stride_out_n,
    M,
    n: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    iters,
):
    pid = tl.program_id(0)

    tl.static_assert(BLOCK_SIZE % (n * n) == 0, "BLOCK_SIZE must be divisible by n*n")
    tl.assume(M > 0 and iters > 0)
    tl.assume(n == 4)

    BATCH_SIZE: tl.constexpr = BLOCK_SIZE // (n * n)

    offs_batch = pid * BATCH_SIZE + tl.arange(0, BATCH_SIZE)
    offs_nn = tl.arange(0, n * n)
    mask_batch = offs_batch < M

    x_ptrs = x_ptr + offs_batch[:, None] * stride_xm + offs_nn[None, :] * stride_xn
    x = tl.load(x_ptrs, mask=mask_batch[:, None], other=0.0)  # (BATCH_SIZE, n*n)
    x = tl.reshape(x, (BATCH_SIZE, n, n))  # (BATCH_SIZE, n, n)

    log_mu = tl.zeros((BATCH_SIZE, n), dtype=x.dtype)  # (BATCH_SIZE, n)
    log_nu = tl.zeros((BATCH_SIZE, n), dtype=x.dtype)  # (BATCH_SIZE, n)

    f = tl.zeros((BATCH_SIZE, n), dtype=x.dtype)  # (BATCH_SIZE, n)
    g = tl.zeros((BATCH_SIZE, n), dtype=x.dtype)  # (BATCH_SIZE, n)

    for _ in range(iters):
        # Update f: logsumexp over the column dimension (1)
        f = x + g[:, None, :]  # Broadcast g to (BATCH_SIZE, n, n)
        f_max = tl.max(f, axis=2)
        f = tl.log(tl.sum(tl.exp(f - f_max[:, :, None]), axis=2))  # logsumexp over columns
        f = log_mu - f - f_max

        # Update g: logsumexp over the row dimension (2)
        g = x + f[:, :, None]  # Broadcast f to (BATCH_SIZE, n, n)
        g_max = tl.max(g, axis=1)
        g = tl.log(tl.sum(tl.exp(g - g_max[:, None, :]), axis=1))  # logsumexp over rows
        g = log_nu - g - g_max

    log_P = f[:, :, None] + x + g[:, None, :]
    log_P = tl.reshape(
        log_P,
        (
            BATCH_SIZE,
            n * n,
        ),
    )
    P = tl.exp(log_P)

    output_ptrs = output_ptr + offs_batch[:, None] * stride_out_m + offs_nn[None, :] * stride_out_n
    tl.store(output_ptrs, P, mask=mask_batch[:, None])


@triton.autotune(
    configs=sinkhorn_config(),
    key=["M"],
)
@triton.jit
def _mhc_sinkhorn_bwd_fused_recompute(
    grad_out_ptr,
    output_ptr,
    grad_x_ptr,
    x_ptr,
    hist_f_ptr,
    hist_g_ptr,
    stride_grad_out_m,
    stride_grad_out_n,
    stride_out_m,
    stride_out_n,
    stride_grad_xm,
    stride_grad_xn,
    stride_xm,
    stride_xn,
    M,
    n: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    iters,
):
    pid = tl.program_id(0)

    tl.static_assert(BLOCK_SIZE % (n * n) == 0, "BLOCK_SIZE must be divisible by n*n")
    tl.assume(M > 0 and iters > 0)
    tl.assume(n == 4)

    BATCH_SIZE: tl.constexpr = BLOCK_SIZE // (n * n)  # Assume there's no remainder for simplicity

    offs_batch = pid * BATCH_SIZE + tl.arange(0, BATCH_SIZE)
    offs_nn = tl.arange(0, n * n)
    offs_n_hist = tl.arange(0, n)
    mask_batch = offs_batch < M

    x_ptrs = x_ptr + offs_batch[:, None] * stride_xm + offs_nn[None, :] * stride_xn
    x = tl.load(x_ptrs, mask=mask_batch[:, None], other=0.0)  # (BATCH_SIZE, n*n)
    x = tl.reshape(x, (BATCH_SIZE, n, n))  # (BATCH_SIZE, n, n)

    P_ptrs = output_ptr + offs_batch[:, None] * stride_out_m + offs_nn[None, :] * stride_out_n
    P = tl.load(P_ptrs, mask=mask_batch[:, None], other=0.0)  # (BATCH_SIZE, n*n)
    P = tl.reshape(P, (BATCH_SIZE, n, n))

    grad_out_ptrs = (
        grad_out_ptr
        + offs_batch[:, None] * stride_grad_out_m
        + offs_nn[None, :] * stride_grad_out_n
    )
    grad_out = tl.load(grad_out_ptrs, mask=mask_batch[:, None], other=0.0)  # (BATCH_SIZE, n*n)
    grad_out = tl.reshape(grad_out, (BATCH_SIZE, n, n))  # (BATCH_SIZE, n, n)

    sbn = M * n

    # Recompute the full history of f and g
    log_mu = tl.zeros((BATCH_SIZE, n), dtype=x.dtype)  # (BATCH_SIZE, n)
    log_nu = tl.zeros((BATCH_SIZE, n), dtype=x.dtype)  # (BATCH_SIZE, n)

    f = tl.zeros((BATCH_SIZE, n), dtype=x.dtype)  # (BATCH_SIZE, n)
    g = tl.zeros((BATCH_SIZE, n), dtype=x.dtype)  # (BATCH_SIZE, n)

    f_hist_ptrs = hist_f_ptr + offs_batch[:, None] * n + offs_n_hist[None, :]
    g_hist_ptrs = hist_g_ptr + offs_batch[:, None] * n + offs_n_hist[None, :]
    tl.store(f_hist_ptrs, f, mask=mask_batch[:, None])
    tl.store(g_hist_ptrs, g, mask=mask_batch[:, None])

    for iter_idx in range(iters):
        # Update f: logsumexp over the column dimension (1)
        f = x + g[:, None, :]  # Broadcast g to (BATCH_SIZE, n, n)
        f_max = tl.max(f, axis=2)
        f = tl.log(tl.sum(tl.exp(f - f_max[:, :, None]), axis=2))  # logsumexp over columns
        f = log_mu - f - f_max

        f_hist_ptrs = (
            hist_f_ptr + (iter_idx + 1) * sbn + offs_batch[:, None] * n + offs_n_hist[None, :]
        )
        tl.store(f_hist_ptrs, f, mask=mask_batch[:, None])

        # Update g: logsumexp over the row dimension (2)
        g = x + f[:, :, None]  # Broadcast f to (BATCH_SIZE, n, n)
        g_max = tl.max(g, axis=1)
        g = tl.log(tl.sum(tl.exp(g - g_max[:, None, :]), axis=1))  # logsumexp over rows
        g = log_nu - g - g_max

        g_hist_ptrs = (
            hist_g_ptr + (iter_idx + 1) * sbn + offs_batch[:, None] * n + offs_n_hist[None, :]
        )
        tl.store(g_hist_ptrs, g, mask=mask_batch[:, None])

    # The history is read back below by threads other than those that stored it, so the stores
    # must be visible to the whole block first.
    tl.debug_barrier()

    # Backward pass
    grad_log_P = grad_out * P  # (BATCH_SIZE, n, n)
    zeros = tl.zeros_like(grad_log_P)
    grad_g = tl.sum(grad_log_P, axis=1)  # (BATCH_SIZE, n)
    grad_x = grad_log_P

    g_hist_ptrs = hist_g_ptr + iters * sbn + offs_batch[:, None] * n + offs_n_hist[None, :]
    g = tl.load(g_hist_ptrs, mask=mask_batch[:, None], other=0.0)
    g = tl.reshape(g, (BATCH_SIZE, n))

    for iter_idx in range(iters, 0, -1):
        f_hist_ptrs = hist_f_ptr + iter_idx * sbn + offs_batch[:, None] * n + offs_n_hist[None, :]
        f = tl.load(f_hist_ptrs, mask=mask_batch[:, None], other=0.0)
        f = tl.reshape(f, (BATCH_SIZE, n))

        g_hist_ptrs = (
            hist_g_ptr + (iter_idx - 1) * sbn + offs_batch[:, None] * n + offs_n_hist[None, :]
        )
        g_next = tl.load(g_hist_ptrs, mask=mask_batch[:, None], other=0.0)
        g_next = tl.reshape(g_next, (BATCH_SIZE, n))

        term_g = -grad_g[:, None, :] * tl.exp(f[:, :, None] + x + g[:, None, :])
        grad_f = tl.sum(term_g + grad_log_P, axis=2)  # (BATCH_SIZE, n)
        # Only the last iteration's f will contribute to gradients with both grad_g1 and grad_log_P
        grad_log_P = zeros  # Zero out grad_log_P for next iterations

        g = g_next

        term_f = -grad_f[:, :, None] * tl.exp(f[:, :, None] + x + g[:, None, :])
        grad_g = tl.sum(term_f, axis=1)  # (BATCH_SIZE, n)

        grad_x += term_f + term_g

    grad_x_ptrs = (
        grad_x_ptr + offs_batch[:, None] * stride_grad_xm + offs_nn[None, :] * stride_grad_xn
    )
    tl.store(
        grad_x_ptrs,
        tl.reshape(
            grad_x,
            (
                BATCH_SIZE,
                n * n,
            ),
        ),
        mask=mask_batch[:, None],
    )


@triton.autotune(
    configs=sinkhorn_config(),
    key=["M"],
)
@triton.jit
def _mhc_sinkhorn_fwd_fused(
    x_ptr,  # (M, n*n)
    output_ptr,  # (M, n*n)
    hist_f_ptr,  # (iters+1, M, n)
    hist_g_ptr,  # (iters+1, M, n)
    stride_xm,
    stride_xn,
    stride_out_m,
    stride_out_n,
    M,
    n: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    iters,
):
    pid = tl.program_id(0)

    tl.static_assert(BLOCK_SIZE % (n * n) == 0, "BLOCK_SIZE must be divisible by n*n")
    tl.assume(M > 0 and iters > 0)
    tl.assume(n == 4)

    BATCH_SIZE: tl.constexpr = BLOCK_SIZE // (n * n)  # Assume there's no remainder for simplicity

    offs_batch = pid * BATCH_SIZE + tl.arange(0, BATCH_SIZE)
    offs_nn = tl.arange(0, n * n)
    offs_n_hist = tl.arange(0, n)
    mask_batch = offs_batch < M

    x_ptrs = x_ptr + offs_batch[:, None] * stride_xm + offs_nn[None, :] * stride_xn
    x = tl.load(x_ptrs, mask=mask_batch[:, None], other=0.0)  # (BATCH_SIZE, n*n)
    x = tl.reshape(x, (BATCH_SIZE, n, n))  # (BATCH_SIZE, n, n)

    log_mu = tl.zeros((BATCH_SIZE, n), dtype=x.dtype)  # (BATCH_SIZE, n)
    log_nu = tl.zeros((BATCH_SIZE, n), dtype=x.dtype)  # (BATCH_SIZE, n)

    f = tl.zeros((BATCH_SIZE, n), dtype=x.dtype)  # (BATCH_SIZE, n)
    g = tl.zeros((BATCH_SIZE, n), dtype=x.dtype)  # (BATCH_SIZE, n)

    sbn = M * n

    # Store the initial f and g to history
    f_hist_ptrs = hist_f_ptr + offs_batch[:, None] * n + offs_n_hist[None, :]
    g_hist_ptrs = hist_g_ptr + offs_batch[:, None] * n + offs_n_hist[None, :]
    tl.store(f_hist_ptrs, f, mask=mask_batch[:, None])
    tl.store(g_hist_ptrs, g, mask=mask_batch[:, None])

    for iter_idx in range(iters):
        # Update f: logsumexp over the column dimension (1)
        f = x + g[:, None, :]  # Broadcast g to (BATCH_SIZE, n, n)
        f_max = tl.max(f, axis=2)
        f = tl.log(tl.sum(tl.exp(f - f_max[:, :, None]), axis=2))  # logsumexp over columns
        f = log_mu - f - f_max

        f_hist_ptrs = (
            hist_f_ptr + (iter_idx + 1) * sbn + offs_batch[:, None] * n + offs_n_hist[None, :]
        )
        tl.store(f_hist_ptrs, f, mask=mask_batch[:, None])

        # Update g: logsumexp over the row dimension (2)
        g = x + f[:, :, None]  # Broadcast f to (BATCH_SIZE, n, n)
        g_max = tl.max(g, axis=1)
        g = tl.log(tl.sum(tl.exp(g - g_max[:, None, :]), axis=1))  # logsumexp over rows
        g = log_nu - g - g_max

        g_hist_ptrs = (
            hist_g_ptr + (iter_idx + 1) * sbn + offs_batch[:, None] * n + offs_n_hist[None, :]
        )
        tl.store(g_hist_ptrs, g, mask=mask_batch[:, None])

    log_P = f[:, :, None] + x + g[:, None, :]
    log_P = tl.reshape(
        log_P,
        (
            BATCH_SIZE,
            n * n,
        ),
    )
    P = tl.exp(log_P)

    output_ptrs = output_ptr + offs_batch[:, None] * stride_out_m + offs_nn[None, :] * stride_out_n
    tl.store(output_ptrs, P, mask=mask_batch[:, None])


@triton.autotune(
    configs=sinkhorn_config(),
    key=["M"],
)
@triton.jit
def _mhc_sinkhorn_bwd_fused(
    grad_out_ptr,  # (M, n*n)
    output_ptr,  # (M, n*n)
    grad_x_ptr,  # (M, n*n)
    x_ptr,  # (M, n*n)
    hist_f_ptr,  # (iters+1, M, n)
    hist_g_ptr,  # (iters+1, M, n)
    stride_grad_out_m,
    stride_grad_out_n,
    stride_out_m,
    stride_out_n,
    stride_grad_xm,
    stride_grad_xn,
    stride_xm,
    stride_xn,
    M,
    n: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    iters,
):
    pid = tl.program_id(0)

    tl.static_assert(BLOCK_SIZE % (n * n) == 0, "BLOCK_SIZE must be divisible by n*n")
    tl.assume(M > 0 and iters > 0)
    tl.assume(n == 4)

    BATCH_SIZE: tl.constexpr = BLOCK_SIZE // (n * n)  # Assume there's no remainder for simplicity

    offs_batch = pid * BATCH_SIZE + tl.arange(0, BATCH_SIZE)
    offs_nn = tl.arange(0, n * n)
    offs_n_hist = tl.arange(0, n)
    mask_batch = offs_batch < M

    x_ptrs = x_ptr + offs_batch[:, None] * stride_xm + offs_nn[None, :] * stride_xn
    x = tl.load(x_ptrs, mask=mask_batch[:, None], other=0.0)  # (BATCH_SIZE, n*n)
    x = tl.reshape(x, (BATCH_SIZE, n, n))  # (BATCH_SIZE, n, n)

    P_ptrs = output_ptr + offs_batch[:, None] * stride_out_m + offs_nn[None, :] * stride_out_n
    P = tl.load(P_ptrs, mask=mask_batch[:, None], other=0.0)  # (BATCH_SIZE, n*n)
    P = tl.reshape(P, (BATCH_SIZE, n, n))

    grad_out_ptrs = (
        grad_out_ptr
        + offs_batch[:, None] * stride_grad_out_m
        + offs_nn[None, :] * stride_grad_out_n
    )
    grad_out = tl.load(grad_out_ptrs, mask=mask_batch[:, None], other=0.0)  # (BATCH_SIZE, n*n)
    grad_out = tl.reshape(grad_out, (BATCH_SIZE, n, n))  # (BATCH_SIZE, n, n)

    sbn = M * n

    # Backward pass
    grad_log_P = grad_out * P  # (BATCH_SIZE, n, n)
    zeros = tl.zeros_like(grad_log_P)
    grad_g = tl.sum(grad_log_P, axis=1)  # (BATCH_SIZE, n)
    grad_x = grad_log_P

    g_hist_ptrs = hist_g_ptr + iters * sbn + offs_batch[:, None] * n + offs_n_hist[None, :]
    g = tl.load(g_hist_ptrs, mask=mask_batch[:, None], other=0.0)
    g = tl.reshape(g, (BATCH_SIZE, n))

    for iter_idx in range(iters, 0, -1):
        f_hist_ptrs = hist_f_ptr + iter_idx * sbn + offs_batch[:, None] * n + offs_n_hist[None, :]
        f = tl.load(f_hist_ptrs, mask=mask_batch[:, None], other=0.0)
        f = tl.reshape(f, (BATCH_SIZE, n))

        g_hist_ptrs = (
            hist_g_ptr + (iter_idx - 1) * sbn + offs_batch[:, None] * n + offs_n_hist[None, :]
        )
        g_next = tl.load(g_hist_ptrs, mask=mask_batch[:, None], other=0.0)
        g_next = tl.reshape(g_next, (BATCH_SIZE, n))

        term_g = -grad_g[:, None, :] * tl.exp(f[:, :, None] + x + g[:, None, :])
        grad_f = tl.sum(term_g + grad_log_P, axis=2)  # (BATCH_SIZE, n)
        # Only the last iteration's f will contribute to gradients with both grad_g1 and grad_log_P
        grad_log_P = zeros  # Zero out grad_log_P for next iterations

        g = g_next

        term_f = -grad_f[:, :, None] * tl.exp(f[:, :, None] + x + g[:, None, :])
        grad_g = tl.sum(term_f, axis=1)  # (BATCH_SIZE, n)

        grad_x += term_f + term_g

    grad_x_ptrs = (
        grad_x_ptr + offs_batch[:, None] * stride_grad_xm + offs_nn[None, :] * stride_grad_xn
    )
    tl.store(
        grad_x_ptrs,
        tl.reshape(
            grad_x,
            (
                BATCH_SIZE,
                n * n,
            ),
        ),
        mask=mask_batch[:, None],
    )


def aggregate_config_fwd():
    block_m = [2, 4]
    block_c = [256]
    warps = [1, 2]
    stages = [1, 2, 3]

    configs = []
    for m, c, w, s in itertools.product(block_m, block_c, warps, stages):
        configs.append(
            triton.Config({"BLOCK_SIZE_M": m, "BLOCK_SIZE_C": c}, num_warps=w, num_stages=s)
        )
    return configs


def aggregate_prune_fwd(configs, named_args, **kwargs):
    M = named_args.get("M", kwargs.get("M", None))

    pruned_configs = list(
        filter(
            lambda config: triton.cdiv(M, config.kwargs["BLOCK_SIZE_M"]) <= MAX_GRID_DIM_Y, configs
        )
    )

    if not pruned_configs:
        raise ValueError(f"M={M} exceeds the maximum supported M dimension for this kernel.")

    # Triton will skip calling prune function if the autotune returns only one config, which breaks the determinism override here
    # So we need to apply NVTE_DISABLE_TRITON_AUTOTUNING in the pruner instead
    if os.environ.get("NVTE_DISABLE_TRITON_AUTOTUNING", "0") == "1":
        pruned_configs = pruned_configs[:1]
    return pruned_configs


@triton.autotune(
    configs=aggregate_config_fwd(),
    key=["M", "C"],
    prune_configs_by={"early_config_prune": aggregate_prune_fwd},
)
@triton.jit
def _mhc_aggregate_fwd(
    x_ptr,  # # (M, C, n)
    H_pre_ptr,  # (M, n)
    output_ptr,  # (M, C)
    M,
    C,
    n: tl.constexpr,
    stride_xm,
    stride_xCn,
    stride_output_m,
    stride_output_c,
    # Meta-parameters
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_C: tl.constexpr,
):
    """
    output = x @ H_pre: (M, C, n) @ (M, n, 1) = (M, C, 1)
    """
    pid_m = tl.program_id(1)
    pid_c = tl.program_id(0)

    tl.static_assert(n == 4)
    tl.assume(M > 0)
    tl.assume(C > 0)
    tl.assume(n == 4)
    tl.assume(stride_xm > 0 and stride_xCn == 1)
    tl.assume(stride_output_m > 0 and stride_output_c == 1)

    tl.assume(BLOCK_SIZE_C % 32 == 0)

    offs_m = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offs_c = pid_c * BLOCK_SIZE_C + tl.arange(0, BLOCK_SIZE_C)
    offs_cn = pid_c * BLOCK_SIZE_C * n + tl.arange(0, BLOCK_SIZE_C * n)
    mask_m = offs_m < M
    mask_c = offs_c < C
    mask_cn = offs_cn < C * n

    offs_H_pre = pid_m * BLOCK_SIZE_M * n + tl.arange(0, BLOCK_SIZE_M * n)
    H_pre = tl.load(
        H_pre_ptr + offs_H_pre, mask=offs_H_pre < M * n, other=0.0, cache_modifier=".ca"
    )  # (BLOCK_SIZE_M * n)
    H_pre = H_pre.reshape(BLOCK_SIZE_M, 2, 2)
    H_pre01, H_pre23 = tl.split(H_pre)
    H_pre0, H_pre1 = tl.split(H_pre01)
    H_pre2, H_pre3 = tl.split(H_pre23)  # (BLOCK_SIZE_M, 1)

    x_ptrs = x_ptr + offs_m[:, None] * stride_xm + offs_cn[None, :] * stride_xCn
    x = tl.load(
        x_ptrs, mask=mask_m[:, None] & mask_cn[None, :], other=0.0
    )  # (BLOCK_SIZE_M, BLOCK_SIZE_C * n)

    x = tl.reshape(x, (BLOCK_SIZE_M, BLOCK_SIZE_C, 2, 2))
    x01, x23 = tl.split(x)
    x0, x1 = tl.split(x01)
    x2, x3 = tl.split(x23)  # (BLOCK_SIZE_M, BLOCK_SIZE_C)

    # x @ H_pre: (BLOCK_SIZE_M, BLOCK_SIZE_C, n) @ (BLOCK_SIZE_M, n, 1)
    # triton doesn't support dot prod with inner dimension < 16, so we need to manually unroll the computation for n=4:
    # x @ H_pre = x[:, :, 0] * H_pre[:, 0]
    #           + x[:, :, 1] * H_pre[:, 1]
    #           + x[:, :, 2] * H_pre[:, 2]
    #           + x[:, :, 3] * H_pre[:, 3]
    out_acc = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_C), dtype=tl.float32)
    out_acc = tl.fma(x0, H_pre0[:, None], out_acc)
    out_acc = tl.fma(x1, H_pre1[:, None], out_acc)
    out_acc = tl.fma(x2, H_pre2[:, None], out_acc)
    out_acc = tl.fma(x3, H_pre3[:, None], out_acc)

    out = out_acc.to(x.dtype)

    output_ptrs = output_ptr + offs_m[:, None] * stride_output_m + offs_c[None, :] * stride_output_c
    tl.store(output_ptrs, out, mask=mask_m[:, None] & mask_c[None, :])


def aggregate_config_bwd():
    # The real configs are built in `aggregate_prune_bwd` (BLOCK_SIZE_C depends on C at runtime).
    # Return a placeholder config so triton won't skip pruning which returns the real configs.
    return [
        triton.Config(
            {"BLOCK_SIZE_M": 4, "BLOCK_SIZE_C": 256, "STEP_SIZE_C": 64}, num_warps=w, num_stages=2
        )
        for w in (1, 2)
    ]


def aggregate_prune_bwd(_, named_args, **kwargs):
    M = named_args.get("M", kwargs.get("M", None))
    C = named_args.get("C", kwargs.get("C", None))
    block_m = [4]
    block_c = align_to(C, 64)
    step_c = [64]
    warps = [1]
    stages = [2, 3, 4]

    pruned_configs = []
    for bm, sc, w, s in itertools.product(block_m, step_c, warps, stages):
        pruned_configs.append(
            triton.Config(
                {
                    "BLOCK_SIZE_M": bm,
                    "BLOCK_SIZE_C": block_c,
                    "STEP_SIZE_C": sc,
                },
                num_warps=w,
                num_stages=s,
            )
        )

    pruned_configs = list(
        filter(
            lambda config: triton.cdiv(M, config.kwargs["BLOCK_SIZE_M"]) <= MAX_GRID_DIM_Y,
            pruned_configs,
        )
    )

    if not pruned_configs:
        raise ValueError(f"M={M} exceeds the maximum supported M dimension for this kernel.")

    # Triton will skip calling prune function if the autotune returns only one config, which breaks the determinism override here
    # So we need to apply NVTE_DISABLE_TRITON_AUTOTUNING in the pruner instead
    if os.environ.get("NVTE_DISABLE_TRITON_AUTOTUNING", "0") == "1":
        pruned_configs = pruned_configs[:1]
    return pruned_configs


@triton.autotune(
    configs=aggregate_config_bwd(),
    key=["M", "C"],
    reset_to_zero=["grad_H_pre_ptr"],
    # When FUSE_GRAD_X_ACC=True the kernel does a read-modify-write on grad_x_ptr; without
    # restore_value the autotune timing trials accumulate onto the buffer and corrupt it.
    restore_value=["grad_x_ptr"],
    prune_configs_by={"early_config_prune": aggregate_prune_bwd},
)
@triton.jit
def _mhc_aggregate_bwd(
    grad_output_ptr,  # (M, C)
    H_pre_ptr,  # (M, n)
    grad_H_pre_ptr,  # (M, n)
    x_ptr,  # (M, C, n)
    grad_x_ptr,  # # (M, C, n)
    M,
    C,
    n: tl.constexpr,
    stride_grad_output_m,
    stride_grad_output_c,
    stride_xm,
    stride_xCn,
    stride_grad_xm,
    stride_grad_xCn,
    # Meta-parameters
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_C: tl.constexpr,
    STEP_SIZE_C: tl.constexpr,
    precision: tl.constexpr,
    FUSE_GRAD_X_ACC: tl.constexpr,
    # If False, only grad_H_pre is computed and grad_x_ptr is never written: the x gradient
    # (grad_out * H_pre) is then added by the fused `_mhc_bwd_fused_dx_dphi` kernel instead.
    WRITE_GRAD_X: tl.constexpr = True,
):
    """
    Forward:
        out = x @ H_pre: (BLOCK_SIZE_M, BLOCK_SIZE_C, n) @ (BLOCK_SIZE_M, n, 1) = (BLOCK_SIZE_M, BLOCK_SIZE_C, 1)
    Backward:
        grad_H_pre = x.T @ grad_output: (BLOCK_SIZE_M, n, BLOCK_SIZE_C) @ (BLOCK_SIZE_M, BLOCK_SIZE_C, 1) = (BLOCK_SIZE_M, n, 1)
        grad_H_pre.T = grad_output.T @ x: (BLOCK_SIZE_M, 1, BLOCK_SIZE_C) @ (BLOCK_SIZE_M, BLOCK_SIZE_C, n) = (BLOCK_SIZE_M, 1, n)
            which is easier to compute since transposing grad_H_pre and grad_output is just view change
        grad_x = grad_output @ H_pre.T: (BLOCK_SIZE_M, BLOCK_SIZE_C, 1) @ (BLOCK_SIZE_M, 1, n) = (BLOCK_SIZE_M, BLOCK_SIZE_C, n)
    """
    pid_m = tl.program_id(1)
    pid_c = tl.program_id(0)

    tl.static_assert(n == 4)
    tl.assume(M > 0)
    tl.assume(C > 0)
    tl.assume(n == 4)
    tl.assume(stride_xm > 0 and stride_xCn == 1)
    tl.assume(stride_grad_xm > 0 and stride_grad_xCn == 1)
    tl.assume(stride_grad_output_m > 0 and stride_grad_output_c == 1)

    tl.assume(BLOCK_SIZE_C % 32 == 0)
    tl.assume(STEP_SIZE_C % 32 == 0)
    tl.assume(BLOCK_SIZE_C % STEP_SIZE_C == 0)

    offs_m = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    mask_m = offs_m < M

    offs_c_start = pid_c * BLOCK_SIZE_C
    offs_cn_start = pid_c * BLOCK_SIZE_C * n

    H_pre_offs = pid_m * BLOCK_SIZE_M * n + tl.arange(0, BLOCK_SIZE_M * n)
    H_pre = tl.load(
        H_pre_ptr + H_pre_offs, mask=H_pre_offs < M * n, other=0.0, cache_modifier=".ca"
    )  # (BLOCK_SIZE_M * n)
    H_pre = tl.reshape(H_pre, (BLOCK_SIZE_M, n))  # (BLOCK_SIZE_M, n)

    grad_H_pre_acc = tl.zeros((BLOCK_SIZE_M, 1, n), dtype=tl.float32)
    for i in tl.range(0, BLOCK_SIZE_C, STEP_SIZE_C, loop_unroll_factor=2):
        offs_c = offs_c_start + i + tl.arange(0, STEP_SIZE_C)
        offs_cn = offs_cn_start + i * n + tl.arange(0, STEP_SIZE_C * n)
        mask_c = offs_c < C
        mask_cn = offs_cn < C * n

        grad_output_ptrs = (
            grad_output_ptr
            + offs_m[:, None] * stride_grad_output_m
            + offs_c[None, :] * stride_grad_output_c
        )
        grad_output = tl.load(
            grad_output_ptrs, mask=mask_m[:, None] & mask_c[None, :], other=0.0
        )  # (BLOCK_SIZE_M, STEP_SIZE_C)

        x_ptrs = x_ptr + offs_m[:, None] * stride_xm + offs_cn[None, :] * stride_xCn
        x = tl.load(
            x_ptrs, mask=mask_m[:, None] & mask_cn[None, :], other=0.0
        )  # (BLOCK_SIZE_M, STEP_SIZE_C * n)

        grad_H_pre_acc = tl.dot(
            tl.reshape(grad_output, (BLOCK_SIZE_M, 1, STEP_SIZE_C)),
            tl.reshape(x, (BLOCK_SIZE_M, STEP_SIZE_C, n)),
            acc=grad_H_pre_acc,
            input_precision=precision,
            out_dtype=tl.float32,
        )

        if WRITE_GRAD_X:
            # grad_x = grad_output @ H_pre.T: (BLOCK_SIZE_M, STEP_SIZE_C, 1) @ (BLOCK_SIZE_M, 1, n) = (BLOCK_SIZE_M, STEP_SIZE_C, n)
            grad_x = grad_output[:, :, None] * H_pre[:, None, :]  # (BLOCK_SIZE_M, STEP_SIZE_C, n)
            grad_x = tl.reshape(grad_x, (BLOCK_SIZE_M, STEP_SIZE_C * n))

            grad_x_ptrs = (
                grad_x_ptr + offs_m[:, None] * stride_grad_xm + offs_cn[None, :] * stride_grad_xCn
            )

            if (
                FUSE_GRAD_X_ACC
            ):  # If fused gradient accumulation is enabled, the buffer is always fp32
                grad_x_acc = tl.load(
                    grad_x_ptrs, mask=mask_m[:, None] & mask_cn[None, :], other=0.0
                )
                grad_x = grad_x.to(tl.float32) + grad_x_acc
            tl.store(
                grad_x_ptrs,
                grad_x,
                mask=mask_m[:, None] & mask_cn[None, :],
            )

    grad_H_pre = tl.reshape(grad_H_pre_acc, (BLOCK_SIZE_M * n,))  # (BLOCK_SIZE_M * n)
    offs_grad_H_pre = pid_m * BLOCK_SIZE_M * n + tl.arange(0, BLOCK_SIZE_M * n)
    grad_H_pre_ptrs = grad_H_pre_ptr + offs_grad_H_pre
    # A single C block covers the reduction, so no atomic_add is needed.
    tl.store(grad_H_pre_ptrs, grad_H_pre.to(H_pre.dtype), mask=offs_grad_H_pre < M * n)


def expand_combine_config_fwd():
    block_m = [2, 4]
    block_c = [256]
    warps = [1, 2]
    stages = [1, 2, 3]

    configs = []
    for m, c, w, s in itertools.product(block_m, block_c, warps, stages):
        configs.append(
            triton.Config({"BLOCK_SIZE_M": m, "BLOCK_SIZE_C": c}, num_warps=w, num_stages=s)
        )
    return configs


def expand_combine_prune_fwd(configs, named_args, **kwargs):
    M = named_args.get("M", kwargs.get("M", None))

    pruned_configs = list(
        filter(
            lambda config: triton.cdiv(M, config.kwargs["BLOCK_SIZE_M"]) <= MAX_GRID_DIM_Y, configs
        )
    )

    if not pruned_configs:
        raise ValueError(f"M={M} exceeds the maximum supported M dimension for this kernel.")

    # Triton will skip calling prune function if the autotune returns only one config, which breaks the determinism override here
    # So we need to apply NVTE_DISABLE_TRITON_AUTOTUNING in the pruner instead
    if os.environ.get("NVTE_DISABLE_TRITON_AUTOTUNING", "0") == "1":
        pruned_configs = pruned_configs[:1]
    return pruned_configs


@triton.autotune(
    configs=expand_combine_config_fwd(),
    key=["M", "C"],
    prune_configs_by={"early_config_prune": expand_combine_prune_fwd},
)
@triton.jit
def _mhc_expand_combine_fwd(
    f_ptr,  # (M, C)
    bias_ptr,  # (C,), or None if HAS_BIAS is False
    H_post_ptr,  # (M, n)
    x_ptr,  # (M, C, n)
    H_res_ptr,  # (M, n, n)
    output_ptr,  # # (M, C, n)
    M,
    C,
    n: tl.constexpr,
    stride_fm,
    stride_fc,
    stride_bias,  # Not used if HAS_BIAS is False
    stride_xm,
    stride_xCn,
    stride_output_m,
    stride_output_Cn,
    # Meta-parameters
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_C: tl.constexpr,
    HAS_BIAS: tl.constexpr,
):
    """
    output = (f + bias[None, :, None]) @ H_post: (BLOCK_SIZE_M, BLOCK_SIZE_C, 1) @ (BLOCK_SIZE_M, 1, n)  = (BLOCK_SIZE_M, BLOCK_SIZE_C, n)
           + x @ H_res: (BLOCK_SIZE_M, BLOCK_SIZE_C, n) @ (BLOCK_SIZE_M, n, n) = (BLOCK_SIZE_M, BLOCK_SIZE_C, n)
    """
    pid_m = tl.program_id(1)
    pid_c = tl.program_id(0)

    tl.static_assert(n == 4)
    tl.assume(M > 0)
    tl.assume(C > 0)
    tl.assume(n == 4)
    tl.assume(stride_fm > 0 and stride_fc == 1)
    tl.assume(stride_bias == 1)
    tl.assume(stride_xm > 0 and stride_xCn == 1)
    tl.assume(stride_output_m > 0 and stride_output_Cn == 1)

    tl.assume(BLOCK_SIZE_C % 32 == 0)

    offs_m = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offs_c = pid_c * BLOCK_SIZE_C + tl.arange(0, BLOCK_SIZE_C)
    offs_cn = pid_c * BLOCK_SIZE_C * n + tl.arange(0, BLOCK_SIZE_C * n)
    mask_m = offs_m < M
    mask_c = offs_c < C
    mask_cn = offs_cn < C * n

    f_ptrs = f_ptr + offs_m[:, None] * stride_fm + offs_c[None, :] * stride_fc
    f = tl.load(f_ptrs, mask=mask_m[:, None] & mask_c[None, :], other=0.0)
    if HAS_BIAS:
        bias = tl.load(bias_ptr + offs_c * stride_bias, mask=mask_c, other=0.0)  # (BLOCK_SIZE_C,)

    offs_H_post = pid_m * BLOCK_SIZE_M * n + tl.arange(0, BLOCK_SIZE_M * n)
    H_post = tl.load(
        H_post_ptr + offs_H_post, mask=offs_H_post < M * n, other=0.0, cache_modifier=".ca"
    )
    H_post = tl.reshape(H_post, (BLOCK_SIZE_M, n))  # (BLOCK_SIZE_M, n)

    # Residual connection path: res_out = f @ H_post + bias @ H_post:
    # (BLOCK_SIZE_M, BLOCK_SIZE_C, 1) @ (BLOCK_SIZE_M, 1, n)  = (BLOCK_SIZE_M, n, BLOCK_SIZE_C)
    # Due to broadcasting, it's equivalent to a multiplicaiton
    out_acc = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_C, n), dtype=tl.float32)
    if HAS_BIAS:
        out_acc = tl.fma(bias[None, :, None], H_post[:, None, :], out_acc)
    out_acc = tl.fma(f[:, :, None], H_post[:, None, :], out_acc)

    H_res_offs = pid_m * BLOCK_SIZE_M * n * n + tl.arange(0, BLOCK_SIZE_M * n * n)
    H_res = tl.load(
        H_res_ptr + H_res_offs, mask=H_res_offs < M * n * n, other=0.0, cache_modifier=".ca"
    )
    H_res = tl.reshape(H_res, (BLOCK_SIZE_M, n, n))  # (BLOCK_SIZE_M, n, n)

    x_ptrs = x_ptr + offs_m[:, None] * stride_xm + offs_cn[None, :] * stride_xCn
    x = tl.load(
        x_ptrs, mask=mask_m[:, None] & mask_cn[None, :], other=0.0
    )  # (BLOCK_SIZE_M, BLOCK_SIZE_C, n)

    # Manifold connection path: manifold_out = H_res @ x:
    # (BLOCK_SIZE_M, BLOCK_SIZE_C, n) @ (BLOCK_SIZE_M, n, n) = (BLOCK_SIZE_M, BLOCK_SIZE_C, n)
    # triton doesn't support dot prod with inner dimension < 16, so we need to manually unroll the computation for n=4:
    # x @ H_res = x[:, :, 0] @ H_res[:, 0, :]
    #           + x[:, :, 1] @ H_res[:, 1, :]
    #           + x[:, :, 2] @ H_res[:, 2, :]
    #           + x[:, :, 3] @ H_res[:, 3, :]

    x_reshape = tl.reshape(x, (BLOCK_SIZE_M, BLOCK_SIZE_C, 2, 2))
    x01, x23 = tl.split(
        x_reshape
    )  # (BLOCK_SIZE_M, BLOCK_SIZE_C, 2), (BLOCK_SIZE_M, BLOCK_SIZE_C, 2)
    x0, x1 = tl.split(x01)  # (BLOCK_SIZE_M, BLOCK_SIZE_C), (BLOCK_SIZE_M, BLOCK_SIZE_C)
    x2, x3 = tl.split(x23)  # (BLOCK_SIZE_M, BLOCK_SIZE_C), (BLOCK_SIZE_M, BLOCK_SIZE_C)

    H_resT = tl.reshape(tl.trans(H_res, (0, 2, 1)), (BLOCK_SIZE_M, n, 2, 2))
    H_res01, H_res23 = tl.split(H_resT)  # (BLOCK_SIZE_M, n, 2), (BLOCK_SIZE_M, n, 2)
    H_res0, H_res1 = tl.split(H_res01)  # (BLOCK_SIZE_M, n), (BLOCK_SIZE_M, n)
    H_res2, H_res3 = tl.split(H_res23)  # (BLOCK_SIZE_M, n), (BLOCK_SIZE_M, n)

    out_acc = tl.fma(x0[:, :, None], H_res0[:, None, :], out_acc)
    out_acc = tl.fma(x1[:, :, None], H_res1[:, None, :], out_acc)
    out_acc = tl.fma(x2[:, :, None], H_res2[:, None, :], out_acc)
    out_acc = tl.fma(x3[:, :, None], H_res3[:, None, :], out_acc)

    out = out_acc.to(x.dtype)
    out = tl.reshape(out, (BLOCK_SIZE_M, BLOCK_SIZE_C * n))  # (BLOCK_SIZE_M, BLOCK_SIZE_C*n)

    output_ptrs = (
        output_ptr + offs_m[:, None] * stride_output_m + offs_cn[None, :] * stride_output_Cn
    )
    tl.store(output_ptrs, out, mask=mask_m[:, None] & mask_cn[None, :])


def expand_combine_config_bwd():
    # The real configs are built in `expand_combine_prune_bwd` (BLOCK_SIZE_C depends on C at runtime).
    # Return a placeholder config so triton won't skip pruning which returns the real configs.
    return [
        triton.Config(
            {"BLOCK_SIZE_M": 4, "BLOCK_SIZE_C": 256, "STEP_SIZE_C": 64}, num_warps=w, num_stages=2
        )
        for w in (1, 2)
    ]


def expand_combine_prune_bwd(_, named_args, **kwargs):
    M = named_args.get("M", kwargs.get("M", None))
    C = named_args.get("C", kwargs.get("C", None))
    block_m = [4]
    block_c = align_to(C, 32)
    step_c = [64, 128]
    warps = [1, 2]
    stages = [2, 3]

    pruned_configs = []
    for bm, sc, w, s in itertools.product(block_m, step_c, warps, stages):
        pruned_configs.append(
            triton.Config(
                {
                    "BLOCK_SIZE_M": bm,
                    "BLOCK_SIZE_C": block_c,
                    "STEP_SIZE_C": sc,
                },
                num_warps=w,
                num_stages=s,
            )
        )

    pruned_configs = list(
        filter(
            lambda config: triton.cdiv(M, config.kwargs["BLOCK_SIZE_M"]) <= MAX_GRID_DIM_Y,
            pruned_configs,
        )
    )

    if not pruned_configs:
        raise ValueError(f"M={M} exceeds the maximum supported M dimension for this kernel.")

    # Triton will skip calling prune function if the autotune returns only one config, which breaks the determinism override here
    # So we need to apply NVTE_DISABLE_TRITON_AUTOTUNING in the pruner instead
    if os.environ.get("NVTE_DISABLE_TRITON_AUTOTUNING", "0") == "1":
        pruned_configs = pruned_configs[:1]
    return pruned_configs


@triton.autotune(
    configs=expand_combine_config_bwd(),
    key=["M", "C", "DETERMINISTIC"],
    reset_to_zero=["grad_H_post_ptr", "grad_H_res_ptr", "grad_bias_ptr"],
    prune_configs_by={"early_config_prune": expand_combine_prune_bwd},
)
@triton.jit
def _mhc_expand_combine_bwd(
    grad_output_ptr,  # (M, C, n)
    f_ptr,  # (M, C)
    bias_ptr,  # (C,), or None if HAS_BIAS is False
    H_post_ptr,  # (M, n)
    x_ptr,  # (M, C, n)
    H_res_ptr,  # (M, n, n)
    grad_H_post_ptr,  # (M, n)
    grad_f_ptr,  # (M, C)
    grad_bias_ptr,  # (C,), or None if HAS_BIAS is False
    grad_bias_ws_ptr,  # (grid_m, C), or None if HAS_BIAS is False or DETERMINISTIC is False
    grad_H_res_ptr,  # (M, n, n)
    grad_x_ptr,  # (M, C, n)
    M,
    C,
    n: tl.constexpr,
    stride_grad_output_m,
    stride_grad_output_Cn,
    stride_fm,
    stride_fc,
    stride_bias,  # Not used if HAS_BIAS is False
    stride_xm,
    stride_xCn,
    stride_grad_fm,
    stride_grad_fc,
    stride_grad_bias,  # Not used if HAS_BIAS is False
    stride_grad_bias_ws_m,  # Not used if HAS_BIAS is False or DETERMINISTIC is False
    stride_grad_bias_ws_c,  # Not used if HAS_BIAS is False or DETERMINISTIC is False
    stride_grad_xm,
    stride_grad_xCn,
    # Meta-parameters
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_C: tl.constexpr,
    STEP_SIZE_C: tl.constexpr,
    precision: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    FUSE_GRAD_X_ACC: tl.constexpr,
    DETERMINISTIC: tl.constexpr,  # If True, grad_bias partials go to a workspace (reduced in the wrapper) instead of atomic_add.
):
    """
    Each block
    It reads
    - (BLOCK_SIZE_M, BLOCK_SIZE_C) of f, which is the output of the attention / FFN module
    - (BLOCK_SIZE_M, n) of H_post, which is applied for the transformation of the attention / FFN output
    - (BLOCK_SIZE_M, BLOCK_SIZE_C, n) of x, which is the skip connection's input
    - (BLOCK_SIZE_M, n*n) of H_res, which is applied for the transformation of the skip connection
    and writes
    - (BLOCK_SIZE_M, n) of grad_H_post
    - (BLOCK_SIZE_M, BLOCK_SIZE_C) of grad_f
    - (BLOCK_SIZE_M, n, n) of grad_H_res
    - (BLOCK_SIZE_M, BLOCK_SIZE_C, n) of grad_x

    Forward:
        out = f @ H_post + x @ H_res
    Backward:
        GEMM:
        grad_H_post = f.T @ grad_output: (BLOCK_SIZE_M, 1, BLOCK_SIZE_C) @ (BLOCK_SIZE_M, BLOCK_SIZE_C, n) = (BLOCK_SIZE_M, 1, n)
        grad_H_res = x.T @ grad_output: (BLOCK_SIZE_M, n, BLOCK_SIZE_C) @ (BLOCK_SIZE_M, BLOCK_SIZE_C, n) = (BLOCK_SIZE_M, n, n)
        Not GEMM:
        grad_f = grad_output @ H_post.T: (BLOCK_SIZE_M, BLOCK_SIZE_C, n) @ (BLOCK_SIZE_M, n, 1) = (BLOCK_SIZE_M, BLOCK_SIZE_C, 1)
        grad_x = grad_output @ H_res.T: (BLOCK_SIZE_M, BLOCK_SIZE_C, n) @ (BLOCK_SIZE_M, n, n) = (BLOCK_SIZE_M, BLOCK_SIZE_C, n)
    """

    pid_m = tl.program_id(1)
    pid_c = tl.program_id(0)

    tl.static_assert(n == 4)
    tl.assume(M > 0)
    tl.assume(C > 0)
    tl.assume(n == 4)
    tl.assume(stride_fm > 0 and stride_fc == 1)
    tl.assume(stride_bias == 1)
    tl.assume(stride_xm > 0 and stride_xCn == 1)
    tl.assume(stride_grad_output_m > 0 and stride_grad_output_Cn == 1)
    tl.assume(stride_grad_fm > 0 and stride_grad_fc == 1)
    tl.assume(stride_grad_bias == 1)
    tl.assume(stride_grad_xm > 0 and stride_grad_xCn == 1)

    tl.assume(BLOCK_SIZE_C % 32 == 0)

    offs_m = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    mask_m = offs_m < M

    offs_c_start = pid_c * BLOCK_SIZE_C
    offs_cn_start = pid_c * BLOCK_SIZE_C * n

    grad_H_post_acc = tl.zeros((BLOCK_SIZE_M, 1, n), dtype=tl.float32)
    grad_H_res_acc = tl.zeros((BLOCK_SIZE_M, n, n), dtype=tl.float32)

    H_post_offs = pid_m * BLOCK_SIZE_M * n + tl.arange(0, BLOCK_SIZE_M * n)
    H_post = tl.load(H_post_ptr + H_post_offs, mask=H_post_offs < M * n, other=0.0)
    H_post_reshape = tl.reshape(H_post, (BLOCK_SIZE_M, 2, 2))
    H_post01, H_post23 = tl.split(H_post_reshape)  # (BLOCK_SIZE_M, 2), (BLOCK_SIZE_M, 2)
    H_post0, H_post1 = tl.split(H_post01)  # (BLOCK_SIZE_M,), (BLOCK_SIZE_M,)
    H_post2, H_post3 = tl.split(H_post23)  # (BLOCK_SIZE_M,), (BLOCK_SIZE_M,)

    H_res_offs = pid_m * BLOCK_SIZE_M * n * n + tl.arange(0, BLOCK_SIZE_M * n * n)
    H_res = tl.load(
        H_res_ptr + H_res_offs, mask=H_res_offs < M * n * n, other=0.0
    )  # (BLOCK_SIZE_M, n, n)
    H_res = tl.reshape(H_res, (BLOCK_SIZE_M, n, n))  # (BLOCK_SIZE_M, n, n)
    H_res_reshape = tl.reshape(H_res, (BLOCK_SIZE_M, n, 2, 2))  # (BLOCK_SIZE_M, n, 2, 2)
    H_res01, H_res23 = tl.split(H_res_reshape)  # (BLOCK_SIZE_M, n, 2), (BLOCK_SIZE_M, n, 2)
    H_res0, H_res1 = tl.split(H_res01)  # (BLOCK_SIZE_M, n), (BLOCK_SIZE_M, n)
    H_res2, H_res3 = tl.split(H_res23)  # (BLOCK_SIZE_M, n), (BLOCK_SIZE_M, n)

    for i in tl.range(0, BLOCK_SIZE_C, STEP_SIZE_C, loop_unroll_factor=2):
        offs_c = offs_c_start + i + tl.arange(0, STEP_SIZE_C)
        offs_cn = offs_cn_start + i * n + tl.arange(0, STEP_SIZE_C * n)
        mask_c = offs_c < C
        mask_cn = offs_cn < C * n

        f_ptrs = f_ptr + offs_m[:, None] * stride_fm + offs_c[None, :] * stride_fc
        f = tl.load(f_ptrs, mask=mask_m[:, None] & mask_c[None, :], other=0.0)

        if HAS_BIAS:
            bias = tl.load(
                bias_ptr + offs_c * stride_bias, mask=mask_c, other=0.0
            )  # (STEP_SIZE_C,)

        grad_out_ptrs = (
            grad_output_ptr
            + offs_m[:, None] * stride_grad_output_m
            + offs_cn[None, :] * stride_grad_output_Cn
        )
        grad_out = tl.load(
            grad_out_ptrs, mask=mask_m[:, None] & mask_cn[None, :], other=0.0
        )  # (BLOCK_SIZE_M, STEP_SIZE_C * n)
        grad_out = tl.reshape(
            grad_out, (BLOCK_SIZE_M, STEP_SIZE_C, n)
        )  # (BLOCK_SIZE_M, STEP_SIZE_C, n)

        # grad_H_post =  f.T @ grad_output # (BLOCK_SIZE_M, 1, STEP_SIZE_C) @ (BLOCK_SIZE_M, STEP_SIZE_C, n) = (BLOCK_SIZE_M, 1, n)
        grad_H_post_acc = tl.dot(
            tl.reshape(f, (BLOCK_SIZE_M, 1, STEP_SIZE_C)),
            tl.reshape(grad_out, (BLOCK_SIZE_M, STEP_SIZE_C, n)),
            acc=grad_H_post_acc,
            input_precision=precision,
            out_dtype=tl.float32,
        )  # (BLOCK_SIZE_M, 1, n)
        if HAS_BIAS:
            grad_H_post_acc = tl.dot(
                tl.broadcast_to(bias[None, None, :], (BLOCK_SIZE_M, 1, STEP_SIZE_C)),
                tl.reshape(grad_out, (BLOCK_SIZE_M, STEP_SIZE_C, n)),
                acc=grad_H_post_acc,
                input_precision=precision,
                out_dtype=tl.float32,
            )  # (BLOCK_SIZE_M, 1, n)

        x_ptrs = x_ptr + offs_m[:, None] * stride_xm + offs_cn[None, :] * stride_xCn
        x = tl.load(
            x_ptrs, mask=mask_m[:, None] & mask_cn[None, :], other=0.0
        )  # (BLOCK_SIZE_M, STEP_SIZE_C*n)
        x = tl.reshape(x, (BLOCK_SIZE_M, STEP_SIZE_C, n))  # (BLOCK_SIZE_M, STEP_SIZE_C, n)

        # grad_H_res = x.T @ grad_output: (BLOCK_SIZE_M, n, STEP_SIZE_C) @ (BLOCK_SIZE_M, STEP_SIZE_C, n) = (BLOCK_SIZE_M, n, n)
        grad_H_res_acc = tl.dot(
            tl.trans(x, (0, 2, 1)),
            grad_out,
            acc=grad_H_res_acc,
            input_precision=precision,
            out_dtype=tl.float32,
        )  # (BLOCK_SIZE_M, n, n)

        grad_out_reshape = tl.reshape(
            grad_out, (BLOCK_SIZE_M, STEP_SIZE_C, 2, 2)
        )  # (BLOCK_SIZE_M, STEP_SIZE_C, 2, 2)
        grad_out01, grad_out23 = tl.split(
            grad_out_reshape
        )  # (BLOCK_SIZE_M, STEP_SIZE_C, 2), (BLOCK_SIZE_M, STEP_SIZE_C, 2)
        grad_out0, grad_out1 = tl.split(
            grad_out01
        )  # (BLOCK_SIZE_M, STEP_SIZE_C), (BLOCK_SIZE_M, STEP_SIZE_C)
        grad_out2, grad_out3 = tl.split(
            grad_out23
        )  # (BLOCK_SIZE_M, STEP_SIZE_C), (BLOCK_SIZE_M, STEP_SIZE_C)

        # grad_f = grad_output @ H_post.T: (BLOCK_SIZE_M, 1, n) @ (BLOCK_SIZE_M, n, STEP_SIZE_C) = (BLOCK_SIZE_M, 1, STEP_SIZE_C)
        # Triton doesn't support dot prod with inner dimension < 16, so we need to hack this:
        #        = grad_out[:, :, 0] @ H_post.T[:, 0, :] (BLOCK_SIZE_M, STEP_SIZE_C, 1) @ (BLOCK_SIZE_M, 1, 1)
        #        + grad_out[:, :, 1] @ H_post.T[:, 1, :]
        #        + grad_out[:, :, 2] @ H_post.T[:, 2, :]
        #        + grad_out[:, :, 3] @ H_post.T[:, 3, :]
        # where H_post.T[:, i, :] = H_post[:, :, i]

        grad_f_acc = tl.zeros((BLOCK_SIZE_M, STEP_SIZE_C), dtype=tl.float32)
        # (BLOCK_SIZE_M, STEP_SIZE_C) * (BLOCK_SIZE_M, 1) -> (BLOCK_SIZE_M, STEP_SIZE_C)
        grad_f_acc = tl.fma(grad_out0, H_post0[:, None], grad_f_acc)
        grad_f_acc = tl.fma(grad_out1, H_post1[:, None], grad_f_acc)
        grad_f_acc = tl.fma(grad_out2, H_post2[:, None], grad_f_acc)
        grad_f_acc = tl.fma(grad_out3, H_post3[:, None], grad_f_acc)
        grad_f = grad_f_acc.to(f.dtype)

        grad_f_ptrs = (
            grad_f_ptr + offs_m[:, None] * stride_grad_fm + offs_c[None, :] * stride_grad_fc
        )
        tl.store(grad_f_ptrs, grad_f, mask=mask_m[:, None] & mask_c[None, :])

        if HAS_BIAS:
            grad_bias = tl.sum(grad_f_acc, axis=0)  # (STEP_SIZE_C,)
            # This is reduction over M dimension, so it has nothing to do with whether we use split-C. It only depends on determinism or not.
            if DETERMINISTIC:
                grad_bias_ws_ptrs = (
                    grad_bias_ws_ptr
                    + pid_m * stride_grad_bias_ws_m
                    + offs_c * stride_grad_bias_ws_c
                )
                tl.store(grad_bias_ws_ptrs, grad_bias, mask=mask_c)
            else:
                grad_bias_ptrs = grad_bias_ptr + offs_c * stride_grad_bias
                tl.atomic_add(grad_bias_ptrs, grad_bias, mask=mask_c, sem="relaxed")

        # grad_x = grad_output @ H_res.T: (BLOCK_SIZE_M, STEP_SIZE_C, n) @ (BLOCK_SIZE_M, n, n) = (BLOCK_SIZE_M, n, STEP_SIZE_C)
        # The inner dim is n=4 which is too small for triton, so we will manually unroll the matmul
        # grad_x = grad_out[:, :, 0] @ H_res.T[:, 0, :]
        #        + grad_out[:, :, 1] @ H_res.T[:, 1, :]
        #        + grad_out[:, :, 2] @ H_res.T[:, 2, :]
        #        + grad_out[:, :, 3] @ H_res.T[:, 3, :]
        # where H_res.T[:, i, :] = H_res[:, :, i]
        # Due to broadcasting, it's equivalent to multiplying each H_res[:, i, :].T with grad_out[:, i, :]

        grad_x_acc = tl.zeros((BLOCK_SIZE_M, STEP_SIZE_C, n), dtype=tl.float32)
        grad_x_acc = tl.fma(grad_out0[:, :, None], H_res0[:, None, :], grad_x_acc)
        grad_x_acc = tl.fma(grad_out1[:, :, None], H_res1[:, None, :], grad_x_acc)
        grad_x_acc = tl.fma(grad_out2[:, :, None], H_res2[:, None, :], grad_x_acc)
        grad_x_acc = tl.fma(grad_out3[:, :, None], H_res3[:, None, :], grad_x_acc)

        if FUSE_GRAD_X_ACC:
            grad_x = grad_x_acc  # If fusing gradient accumulation, the buffer should be always fp32 so we don't cast here
        else:
            grad_x = grad_x_acc.to(x.dtype)
        grad_x = tl.reshape(
            grad_x, (BLOCK_SIZE_M, STEP_SIZE_C * n)
        )  # (BLOCK_SIZE_M, STEP_SIZE_C*n)

        grad_x_ptrs = (
            grad_x_ptr + offs_m[:, None] * stride_grad_xm + offs_cn[None, :] * stride_grad_xCn
        )
        tl.store(grad_x_ptrs, grad_x, mask=mask_m[:, None] & mask_cn[None, :])

    grad_H_post = tl.reshape(grad_H_post_acc, (BLOCK_SIZE_M * n,))  # (BLOCK_SIZE_M * n)
    offs_grad_H_post = pid_m * BLOCK_SIZE_M * n + tl.arange(0, BLOCK_SIZE_M * n)
    grad_H_post_ptrs = grad_H_post_ptr + offs_grad_H_post

    grad_H_res = tl.reshape(grad_H_res_acc, (BLOCK_SIZE_M * n * n,))  # (BLOCK_SIZE_M * n * n)
    offs_grad_H_res = pid_m * BLOCK_SIZE_M * n * n + tl.arange(0, BLOCK_SIZE_M * n * n)
    grad_H_res_ptrs = grad_H_res_ptr + offs_grad_H_res

    # A single C block covers the reduction, so no atomic_add is needed.
    tl.store(grad_H_post_ptrs, grad_H_post.to(H_post.dtype), mask=offs_grad_H_post < M * n)
    tl.store(grad_H_res_ptrs, grad_H_res.to(H_res.dtype), mask=offs_grad_H_res < M * n * n)
