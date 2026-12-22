# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.
"""PyTorch Expert Parallelism (EP) API."""

from __future__ import annotations

import atexit
import math
import os
import warnings
from dataclasses import asdict, dataclass, fields, replace
from typing import Optional, TYPE_CHECKING

import torch
import torch.distributed as dist

import transformer_engine_torch as tex

from ..common import ep_gemm_backends_registered
from .constants import DType
from .cpu_offload import mark_not_offload
from .distributed import symm_mem_alloc, release_symm_mem_pool
from .quantized_tensor import QuantizedTensor, QuantizedTensorStorage
from .tensor.storage.mxfp8_tensor_storage import MXFP8TensorStorage
from .utils import get_device_compute_capability, round_up_to_nearest_multiple

# Type-hint-only import; keeps the ``Recipe`` annotation without a runtime import of
# common.recipe (the concrete recipe classes are imported lazily where used).
if TYPE_CHECKING:
    from ..common.recipe import Recipe
    from .quantized_tensor import Quantizer
    from .tensor.mxfp8_tensor import MXFP8Quantizer

__all__ = [
    "EpConfig",
    "EpBuffer",
    "EpSmConfig",
    "ep_bootstrap",
    "get_ep_drop_on_overflow",
    "get_ep_group",
    "is_ep_bootstrapped",
    "ep_finalize",
    "ep_dispatch",
    "ep_combine",
    "symm_mem_alloc",
    "release_symm_mem_pool",
    "is_symm_backed",
]


# ``symm_mem_alloc`` (imported from .distributed) allocates the symm-mem buffers
# used by the zero-copy IO path. Set ``ep_bootstrap(zero_copy=True)`` to opt in;
# the C++ backend then operates the EP group in zero-copy mode.


# Bootstrap


# NCCL EP requires NCCL >= 2.30.4 (matches the C++ backend's runtime check).
_MIN_NCCL_VERSION = (2, 30, 4)


def _check_non_negative_int(owner: str, name: str, value) -> None:
    """Raise if ``value`` is not a non-negative int."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{owner}.{name} must be a non-negative int (got {value!r}).")


def _check_non_negative_ints(config) -> None:
    """Raise if a field of a dataclass of SM settings is not a non-negative int."""
    for field in fields(config):
        _check_non_negative_int(type(config).__name__, field.name, getattr(config, field.name))


def _check_nccl_runtime_version() -> None:
    """Raise with a clear message if the loaded libnccl is too old for NCCL EP."""
    import ctypes

    try:
        lib = ctypes.CDLL("libnccl.so.2", mode=ctypes.RTLD_GLOBAL)
        v = ctypes.c_int(0)
        if lib.ncclGetVersion(ctypes.byref(v)) != 0:
            warnings.warn("ncclGetVersion failed; skipping NCCL EP version check.")
            return
    except OSError:  # libnccl not findable; let the C++ side error
        return
    n = v.value
    # NCCL packs as (major*10000 + minor*100 + patch) up to ~2.x; newer
    # builds use the same scheme. Decode defensively.
    major, minor, patch = n // 10000, (n // 100) % 100, n % 100
    if (major, minor, patch) < _MIN_NCCL_VERSION:
        min_str = ".".join(str(x) for x in _MIN_NCCL_VERSION)
        raise RuntimeError(
            f"NCCL EP requires NCCL >= {min_str}, found {major}.{minor}.{patch} at runtime. "
            "Set LD_LIBRARY_PATH to a newer libnccl.so before launching."
        )


_BOOTSTRAPPED = False
_ATEXIT_REGISTERED = False
# EP group captured at bootstrap; used by the zero-copy symm-mem pool allocator.
_EP_GROUP: Optional[dist.ProcessGroup] = None
# Communication SMs of the overlapped MoE ops when ep_bootstrap picks them.
_OVERLAP_COMM_SMS = 24
# Eager-mode toggle captured at bootstrap (set when recv_capacity_per_rank is
# omitted); ep_dispatch reads it to size the recv outputs from the per-step
# recv-token total instead of a fixed recv_capacity_per_rank.
_EAGER = False
_BOOTSTRAP_SETTINGS: Optional[dict[str, object]] = None
# Flat (1-D) uint8 symm-mem data and scale buffers the overlapped MoE ops quantize their MXFP8
# dispatch inputs into. Allocated once; reshaped per input shape in _dispatch_window_view.
_SYM_DISPATCH_BUFFERS: Optional[tuple[torch.Tensor, torch.Tensor]] = None
# Input shape and dtype, and storage, of the last input quantized into _SYM_DISPATCH_BUFFERS.
_SYM_DISPATCH_VIEW: Optional[tuple[tuple[torch.Size, torch.dtype], MXFP8TensorStorage]] = None


@dataclass(frozen=True, slots=True)
class EpConfig:
    """Immutable configuration shared by EP MoE operations.

    The configuration describes the routing that expert parallelism performs and
    the format of the data it moves. It describes no particular transport: the
    ops in ``transformer_engine.pytorch.ops.basic`` accept it whichever backend
    carries the tokens, and a backend that needs transport settings of its own
    (an ``EpBuffer``'s receive capacity, alignment, payload dtype, zero-copy and
    overflow policy) is configured with them directly.

    ``alignment`` defaults to 256 tokens per expert to support grouped MLP
    fusion. Configure the backend with the same alignment and include padding
    in ``recv_capacity_per_rank``.
    """

    top_k: int
    hidden_dim: int
    num_local_experts: int
    max_tokens_per_rank: int
    recv_capacity_per_rank: Optional[int]
    ep_group: dist.ProcessGroup
    alignment: int = 256
    payload_dtype: torch.dtype = torch.bfloat16
    zero_copy: bool = False
    drop_on_overflow: bool = False
    # Quantization recipes used to move the dispatched tokens forward and the
    # combined gradient backward; ``None`` moves BF16 both ways.
    dispatch_fwd_quant_recipe: Optional["Recipe"] = None
    combine_bwd_quant_recipe: Optional["Recipe"] = None
    # Hidden columns per combine flag of the signaled ``te.ops`` MoE overlap ops; the plain EP ops
    # ignore it. 0 takes one push tile (<= 1024), else a multiple of the push tile within the
    # hidden dimension or a 256-multiple divisor of it. Use the same value on every rank.
    combine_chunk_hidden: int = 0

    def __post_init__(self):
        _check_non_negative_int("EpConfig", "combine_chunk_hidden", self.combine_chunk_hidden)


def _atexit_finalize() -> None:
    """Best-effort teardown at interpreter shutdown; swallows errors."""
    global _BOOTSTRAPPED, _EP_GROUP, _EAGER, _BOOTSTRAP_SETTINGS, _SYM_DISPATCH_BUFFERS
    global _SYM_DISPATCH_VIEW
    if _BOOTSTRAPPED:
        try:
            _SYM_DISPATCH_BUFFERS = _SYM_DISPATCH_VIEW = None
            tex.ep_finalize()
        except Exception:  # pylint: disable=broad-exception-caught
            import traceback

            traceback.print_exc()
        finally:
            _BOOTSTRAPPED = False
            _EP_GROUP = None
            _EAGER = False
            _BOOTSTRAP_SETTINGS = None


@dataclass
class EpSmConfig:
    """SM budgets of the NCCL EP kernels of an EP group.

    0 leaves a forward, shuffle or preprocess budget to NCCL EP; a backward budget inherits the
    forward one. Mutually exclusive with ``max_num_sms`` of ``ep_bootstrap``.

    ``reserved_sms`` leaves that many SMs available to other streams during overlapped MoE
    operations. The default, 0, reserves none.
    """

    dispatch_fwd_num_sms: int = 0
    combine_fwd_num_sms: int = 0
    dispatch_bwd_num_sms: int = 0
    combine_bwd_num_sms: int = 0
    shuffle_num_sms: int = 0
    preprocess_num_sms: int = 0
    # SMs the overlapped ops leave free for other streams; 0 (default) uses all.
    reserved_sms: int = 0


def ep_bootstrap(
    ep_group: dist.ProcessGroup,
    num_experts: int,
    max_tokens_per_rank: int,
    hidden_dim: int,
    num_topk: int,
    recv_capacity_per_rank: Optional[int] = None,
    max_num_sms: int = 0,
    zero_copy: bool = False,
    drop_on_overflow: bool = False,
    max_token_dtype: torch.dtype = torch.bfloat16,
    deterministic: Optional[bool] = None,
    sm_config: Optional[EpSmConfig] = None,
) -> None:
    """Initialize EP by borrowing ep_group's NCCL comm. Call once per process.

    ``max_token_dtype`` is the widest token dtype this EP group will dispatch; it sizes NCCL EP
    staging buffers.

    ``recv_capacity_per_rank`` bounds the tokens one rank receives per step and
    sizes the recv outputs. Omit it (``None``) for eager mode, which sizes recv
    outputs from the per-step recv total instead; eager needs a host sync each
    step and is not CUDA-graph capturable.

    ``zero_copy`` opts the EP group into the symm-mem zero-copy IO path; pass
    ``True`` only when payload tensors are allocated via ``symm_mem_alloc``.
    Requires ``recv_capacity_per_rank``. For zero-copy graph capture, supply persistent receive
    and gradient buffers.

    ``num_topk`` is the upper bound on the per-layer ``top_k``; it sizes NCCL EP internal buffers.

    ``drop_on_overflow`` drops tokens exceeding ``recv_capacity_per_rank`` instead
    of trapping. Requires ``recv_capacity_per_rank``.

    ``max_num_sms`` caps the SMs of the forward dispatch and combine kernels, which the backward
    ones inherit; ``sm_config`` (an ``EpSmConfig``) sets the SM budgets of the NCCL EP kernels.
    Zero budgets are left to NCCL EP, except the forward dispatch and combine budgets under the
    overlapped MoE ops, which default to 24 SMs. Set at most one of the two.

    ``deterministic`` makes EP outputs and gradients reproducible by fixing the token delivery and
    accumulation order (with a slight performance overhead). When ``None`` (default), it is enabled
    if ``NVTE_ALLOW_NONDETERMINISTIC_ALGO=0`` or ``torch.are_deterministic_algorithms_enabled()``.
    """
    global _BOOTSTRAPPED, _ATEXIT_REGISTERED, _EP_GROUP, _EAGER, _BOOTSTRAP_SETTINGS
    if deterministic is None:
        deterministic = _deterministic_requested()
    eager = recv_capacity_per_rank is None
    moe_overlap = _moe_overlap_available() and not zero_copy
    if max_num_sms and sm_config is not None:
        raise ValueError("max_num_sms and sm_config are mutually exclusive; set only one")
    if max_num_sms:
        sm_config = EpSmConfig(dispatch_fwd_num_sms=max_num_sms, combine_fwd_num_sms=max_num_sms)
    sm_config = sm_config or EpSmConfig()
    _check_non_negative_ints(sm_config)
    if moe_overlap:
        # The overlapped ops split the SMs by these budgets, so an unset one takes the default.
        sm_config = replace(
            sm_config,
            dispatch_fwd_num_sms=sm_config.dispatch_fwd_num_sms or _OVERLAP_COMM_SMS,
            combine_fwd_num_sms=sm_config.combine_fwd_num_sms or _OVERLAP_COMM_SMS,
        )
    if recv_capacity_per_rank is not None and recv_capacity_per_rank < 1:
        raise ValueError(
            "ep_bootstrap: recv_capacity_per_rank must be positive; pass None for eager mode"
            f" (got {recv_capacity_per_rank})."
        )
    if _BOOTSTRAPPED:
        raise RuntimeError("ep_bootstrap was already called in this process")
    if ep_group.size() < 2:
        raise ValueError(f"ep_bootstrap requires ep_group.size() >= 2 (got {ep_group.size()}).")
    if num_topk < 1:
        raise ValueError(f"ep_bootstrap requires num_topk >= 1 (got {num_topk}).")
    if zero_copy and eager:
        raise ValueError("ep_bootstrap: zero_copy requires recv_capacity_per_rank")
    if drop_on_overflow and eager:
        raise ValueError("ep_bootstrap: drop_on_overflow requires recv_capacity_per_rank")
    _check_nccl_runtime_version()
    if zero_copy:
        if not tex.ep_zero_copy_supported():
            raise RuntimeError(
                "ep_bootstrap: zero_copy=True requires the Transformer Engine torch extension "
                "built with NCCL symm-mem support (torch >= 2.11 with USE_NCCL)."
            )
        warnings.warn(
            "ep_bootstrap(zero_copy=True) is experimental; the symm-mem IO path "
            "and its alias contracts on EpBuffer slots are subject to change.",
            stacklevel=2,
        )

    # Materialize the PG's NCCL comm before borrowing its raw handle.
    dist.barrier(group=ep_group, device_ids=[torch.cuda.current_device()])
    comm_ptr = tex.get_nccl_comm_ptr(ep_group)

    tex.ep_initialize(
        int(comm_ptr),
        str(ep_group.group_name),
        int(num_experts),
        int(max_tokens_per_rank),
        # Eager mode (recv_capacity_per_rank=None) sizes recv buffers per routing,
        # so the group uses the library-derived bound (0 = NCCL_EP_AUTO).
        int(recv_capacity_per_rank or 0),
        int(hidden_dim),
        max_token_dtype,
        bool(zero_copy),
        int(num_topk),
        bool(drop_on_overflow),
        bool(deterministic),
        **{name: int(value) for name, value in asdict(sm_config).items()},
        overlap=moe_overlap,
    )
    _BOOTSTRAPPED = True
    _EP_GROUP = ep_group
    _EAGER = bool(eager)
    _BOOTSTRAP_SETTINGS = {
        "top_k": int(num_topk),
        "hidden_dim": int(hidden_dim),
        "num_local_experts": int(num_experts) // ep_group.size(),
        "max_tokens_per_rank": int(max_tokens_per_rank),
        "recv_capacity_per_rank": (
            None if recv_capacity_per_rank is None else int(recv_capacity_per_rank)
        ),
        "payload_dtype": max_token_dtype,
        "zero_copy": bool(zero_copy),
        "drop_on_overflow": bool(drop_on_overflow),
        "deterministic": bool(deterministic),
    }
    if not _ATEXIT_REGISTERED:
        atexit.register(_atexit_finalize)
        _ATEXIT_REGISTERED = True


def is_ep_bootstrapped() -> bool:
    """Whether EP has been initialized in this process."""
    return _BOOTSTRAPPED


def get_ep_group() -> Optional[dist.ProcessGroup]:
    """Return the process group registered by :func:`ep_bootstrap`."""
    return _EP_GROUP


def get_ep_drop_on_overflow() -> Optional[bool]:
    """Return the overflow policy registered by :func:`ep_bootstrap`."""
    if _BOOTSTRAP_SETTINGS is None:
        return None
    return bool(_BOOTSTRAP_SETTINGS["drop_on_overflow"])


def _moe_overlap_enabled() -> bool:
    """Whether ``NVTE_MOE_OVERLAP`` asks for the overlapped MoE GEMMs."""
    return os.environ.get("NVTE_MOE_OVERLAP", "0") == "1"


def _deterministic_requested() -> bool:
    """Whether bit-exact reproducibility is asked for, via ``NVTE_ALLOW_NONDETERMINISTIC_ALGO=0``
    or ``torch.use_deterministic_algorithms``. Uncached: both knobs can change during the process.
    """
    return (
        not bool(int(os.getenv("NVTE_ALLOW_NONDETERMINISTIC_ALGO", "1")))
        or torch.are_deterministic_algorithms_enabled()
    )


def _group_deterministic() -> bool:
    """Whether the bootstrapped EP group fixes the token delivery and accumulation order."""
    return bool(_BOOTSTRAP_SETTINGS and _BOOTSTRAP_SETTINGS.get("deterministic"))


def _moe_overlap_available() -> bool:
    """Whether the overlapped MoE GEMMs can run: SM 10.0, 10.3 or 10.7 (tcgen05 kernels, no
    Hopper), registered EP GEMM backends and ``NVTE_MOE_OVERLAP`` on."""
    return (
        _moe_overlap_enabled()
        and torch.cuda.is_available()
        and get_device_compute_capability() in ((10, 0), (10, 3), (10, 7))
        and ep_gemm_backends_registered()
    )


def _ep_is_eager() -> bool:
    """Return whether the bootstrapped EP group uses variable-size eager buffers."""
    return _EAGER


def ep_finalize() -> None:
    """Optional explicit EP teardown; idempotent.

    An atexit handler covers normal interpreter shutdown, so most users do not
    need to call this. Call it explicitly only before
    ``dist.destroy_process_group()``, since the borrowed NCCL comm becomes
    invalid once the PG is destroyed. This also releases the symm-mem pool, so
    a caller that used ``symm_mem_alloc(use_pool=True)`` does not need a separate
    ``release_symm_mem_pool()`` before destroying the PG.
    """
    global _BOOTSTRAPPED, _EP_GROUP, _EAGER, _BOOTSTRAP_SETTINGS, _SYM_DISPATCH_BUFFERS
    global _SYM_DISPATCH_VIEW
    if not _BOOTSTRAPPED:
        return
    try:
        _SYM_DISPATCH_BUFFERS = _SYM_DISPATCH_VIEW = None
        # Deregister pooled symm-mem windows while the group's comm is still valid.
        release_symm_mem_pool()
        tex.ep_finalize()
    finally:
        _BOOTSTRAPPED = False
        _EP_GROUP = None
        _EAGER = False
        _BOOTSTRAP_SETTINGS = None


def is_symm_backed(t: torch.Tensor) -> bool:
    """Whether ``t`` is symm-mem-backed on the EP group. Prefer torch's local ``is_symm_mem_tensor``
    when the build provides it (no collective, no exception); otherwise fall back to the rendezvous
    probe the C++ ep kernel uses (``maybe_make_window``): cached for an already-registered tensor,
    raises for a plain one."""
    from torch.distributed import _symmetric_memory as _symm

    if hasattr(_symm, "is_symm_mem_tensor"):
        return bool(_symm.is_symm_mem_tensor(t))
    if _EP_GROUP is None:
        raise RuntimeError(
            "is_symm_backed called before ensure_nccl_ep_bootstrapped(); no EP group registered."
        )
    try:
        _symm.rendezvous(t, _EP_GROUP.group_name)
        return True
    except Exception:  # pylint: disable=broad-exception-caught
        return False


# Buffer


class EpBuffer:
    """Per-microbatch EP layer state: handle_mem, tokens_per_expert, and shape/dtype config.

    Use one EpBuffer per concurrently-in-flight call (e.g. per PP-1F1B microbatch).
    ``alignment`` defaults to 256 tokens per expert to support grouped MLP
    fusion. ``recv_capacity_per_rank`` must accommodate the padded token counts.
    """

    __slots__ = (
        "handle_mem",
        "top_k",
        "alignment",
        "topk_idx_dtype",
        "max_tokens_per_rank",
        "recv_capacity_per_rank",
        "hidden_dim",
        "num_local_experts",
        "payload_dtype",
        "device",
        "tokens_per_expert",
        "num_local_tokens",
        "zero_copy",
        "eager",
        "total_recv_tokens",
        "dispatch_fwd_quant_recipe",
        "combine_bwd_quant_recipe",
        "nvfp4_packed_scratch",
    )

    def __init__(
        self,
        top_k: int,
        max_tokens_per_rank: int,
        hidden_dim: int,
        num_local_experts: int,
        recv_capacity_per_rank: Optional[int] = None,
        alignment: int = 256,
        payload_dtype: torch.dtype = torch.bfloat16,
        device: Optional[torch.device] = None,
        dispatch_fwd_quant_recipe: Optional["Recipe"] = None,
        combine_bwd_quant_recipe: Optional["Recipe"] = None,
    ) -> None:
        if not _BOOTSTRAPPED:
            raise RuntimeError("EpBuffer requires ep_bootstrap() to be called first.")
        if device is None:
            device = torch.device("cuda", torch.cuda.current_device())
        alignment = int(alignment)
        if alignment > 1 and (alignment & (alignment - 1)) != 0:
            raise ValueError(f"alignment must be 0, 1, or a power of two (got {alignment}).")
        self.eager = _EAGER
        if not self.eager and recv_capacity_per_rank is None:
            raise ValueError(
                "EpBuffer requires recv_capacity_per_rank unless the EP group was "
                "bootstrapped in eager mode (recv_capacity_per_rank omitted)."
            )
        self.top_k = int(top_k)
        self.alignment = alignment
        self.topk_idx_dtype = torch.int32
        self.max_tokens_per_rank = int(max_tokens_per_rank)
        self.recv_capacity_per_rank = (
            None if recv_capacity_per_rank is None else int(recv_capacity_per_rank)
        )
        max_token_dtype = _BOOTSTRAP_SETTINGS["payload_dtype"]
        if payload_dtype.itemsize > max_token_dtype.itemsize:
            raise ValueError(
                f"EpBuffer payload_dtype={payload_dtype} is wider than the group's"
                f" bootstrap-time max_token_dtype={max_token_dtype}; staging buffers were"
                " not sized for it."
            )
        self.hidden_dim = int(hidden_dim)
        self.num_local_experts = int(num_local_experts)
        self.payload_dtype = payload_dtype
        self.device = device
        self.zero_copy = bool(tex.ep_get_zero_copy())
        self.dispatch_fwd_quant_recipe = dispatch_fwd_quant_recipe
        self.combine_bwd_quant_recipe = combine_bwd_quant_recipe
        # Zero-copy landing for NVFP4 rows that are decoded to BF16 (see _nvfp4_landing).
        self.nvfp4_packed_scratch = None

        size_bytes = tex.ep_handle_mem_size(self.top_k, self.alignment)
        self.handle_mem = torch.empty(int(size_bytes), dtype=torch.uint8, device=device)
        self.tokens_per_expert = torch.empty(
            self.num_local_experts, dtype=torch.int64, device=device
        )
        self.num_local_tokens = self.max_tokens_per_rank
        # Persistent tensor; keep resident if activation CPU offloading is on.
        mark_not_offload(self.handle_mem)
        # Per-step recv-token total (int64 [1]), written by ep_prepare. Eager reads it
        # host-side to size the recv outputs, so it lives in pinned host memory the prepare
        # kernel writes directly (UVA) — no D2H copy, just a stream sync. Graph mode keeps
        # it on device for the backend's post-replay overflow check. The eager tensor is host
        # memory, so activation CPU offloading (which targets device tensors) never touches it
        # and no mark_not_offload guard is needed.
        if self.eager:
            self.total_recv_tokens = torch.empty(1, dtype=torch.int64, pin_memory=True)
        else:
            self.total_recv_tokens = torch.empty(1, dtype=torch.int64, device=device)
            mark_not_offload(self.total_recv_tokens)


# torch.library custom ops (so they don't graph-break under torch.compile)

_LIB = "transformer_engine_ep"


@torch.library.custom_op(
    f"{_LIB}::prepare",
    mutates_args=("handle_mem", "tokens_per_expert", "total_recv_tokens"),
    device_types="cuda",
)
def _prepare_op(
    handle_mem: torch.Tensor,
    top_k: int,
    topk_idx: torch.Tensor,
    tokens_per_expert: torch.Tensor,
    alignment: int,
    total_recv_tokens: torch.Tensor,
) -> None:
    tex.ep_prepare(handle_mem, topk_idx, tokens_per_expert, top_k, alignment, total_recv_tokens)


@_prepare_op.register_fake
def _(*_args, **_kw):
    return None


@torch.library.custom_op(
    f"{_LIB}::dispatch",
    mutates_args=("recv_tokens", "recv_topk_weights", "recv_scale_inv"),
    device_types="cuda",
)
def _dispatch_op(
    handle_mem: torch.Tensor,
    topk_idx: torch.Tensor,
    tokens: torch.Tensor,
    topk_weights: torch.Tensor,
    recv_tokens: torch.Tensor,
    recv_topk_weights: torch.Tensor,
    top_k: int,
    alignment: int,
    tokens_scale_inv: Optional[torch.Tensor],
    recv_scale_inv: Optional[torch.Tensor],
) -> None:
    tex.ep_dispatch(
        handle_mem,
        topk_idx,
        tokens,
        topk_weights,
        recv_tokens,
        recv_topk_weights,
        top_k,
        alignment,
        tokens_scale_inv,
        recv_scale_inv,
    )


@_dispatch_op.register_fake
def _(*_args, **_kw):
    return None


@torch.library.custom_op(
    f"{_LIB}::prepare_and_dispatch",
    mutates_args=(
        "handle_mem",
        "tokens_per_expert",
        "total_recv_tokens",
        "recv_tokens",
        "recv_topk_weights",
        "recv_scale_inv",
    ),
    device_types="cuda",
)
def _prepare_and_dispatch_op(
    handle_mem: torch.Tensor,
    topk_idx: torch.Tensor,
    tokens: torch.Tensor,
    topk_weights: torch.Tensor,
    tokens_per_expert: torch.Tensor,
    total_recv_tokens: torch.Tensor,
    top_k: int,
    alignment: int,
    recv_tokens: torch.Tensor,
    recv_topk_weights: torch.Tensor,
    recv_scale_inv: Optional[torch.Tensor],
    tokens_scale_inv: Optional[torch.Tensor],
) -> None:
    tex.ep_prepare_and_dispatch(
        handle_mem,
        topk_idx,
        tokens,
        topk_weights,
        tokens_per_expert,
        total_recv_tokens,
        top_k,
        alignment,
        recv_tokens,
        recv_topk_weights,
        recv_scale_inv,
        tokens_scale_inv,
    )


@_prepare_and_dispatch_op.register_fake
def _(*_args, **_kw):
    return None


@torch.library.custom_op(
    f"{_LIB}::combine",
    mutates_args=("result",),
    device_types="cuda",
)
def _combine_op(
    handle_mem: torch.Tensor,
    expert_out: torch.Tensor,
    result: torch.Tensor,
    top_k: int,
    alignment: int,
    topk_idx_dtype: torch.dtype,
) -> None:
    tex.ep_combine(handle_mem, expert_out, result, top_k, alignment, topk_idx_dtype)


@_combine_op.register_fake
def _(*_args, **_kw):
    return None


@torch.library.custom_op(
    f"{_LIB}::dispatch_bwd",
    mutates_args=("grad_tokens", "grad_topk_weights"),
    device_types="cuda",
)
def _dispatch_bwd_op(
    handle_mem: torch.Tensor,
    grad: torch.Tensor,
    g_recv_topk_weights: torch.Tensor,
    grad_tokens: torch.Tensor,
    grad_topk_weights: torch.Tensor,
    top_k: int,
    alignment: int,
    topk_idx_dtype: torch.dtype,
) -> None:
    tex.ep_dispatch_bwd(
        handle_mem,
        grad,
        g_recv_topk_weights,
        grad_tokens,
        grad_topk_weights,
        top_k,
        alignment,
        topk_idx_dtype,
    )


@_dispatch_bwd_op.register_fake
def _(*_args, **_kw):
    return None


@torch.library.custom_op(
    f"{_LIB}::combine_bwd",
    mutates_args=("grad_expert_out", "grad_expert_out_scale_inv"),
    device_types="cuda",
)
def _combine_bwd_op(
    handle_mem: torch.Tensor,
    grad: torch.Tensor,
    grad_expert_out: torch.Tensor,
    top_k: int,
    alignment: int,
    topk_idx_dtype: torch.dtype,
    grad_scale_inv: Optional[torch.Tensor],
    grad_expert_out_scale_inv: Optional[torch.Tensor],
) -> None:
    tex.ep_combine_bwd(
        handle_mem,
        grad,
        grad_expert_out,
        top_k,
        alignment,
        topk_idx_dtype,
        grad_scale_inv,
        grad_expert_out_scale_inv,
    )


@_combine_bwd_op.register_fake
def _(*_args, **_kw):
    return None


# Non-autograd primitives


def ep_prepare(buffer: "EpBuffer", topk_idx: torch.Tensor) -> torch.Tensor:
    """Compute the routing plan; fills ``buffer.handle_mem`` and returns
    ``buffer.tokens_per_expert`` (int64, shape [num_local_experts]). topk_idx must
    be int32 or int64.

    Also fills ``buffer.total_recv_tokens`` (int64 [1]; pinned host in eager mode,
    device otherwise) with the per-step recv total; graph mode reads it device-side
    to detect overflow.
    """
    buffer.topk_idx_dtype = topk_idx.dtype
    torch.ops.transformer_engine_ep.prepare(
        buffer.handle_mem,
        buffer.top_k,
        topk_idx,
        buffer.tokens_per_expert,
        buffer.alignment,
        buffer.total_recv_tokens,
    )
    return buffer.tokens_per_expert


def _ep_dispatch_raw(
    buffer: "EpBuffer",
    topk_idx: torch.Tensor,
    tokens: torch.Tensor,
    topk_weights: torch.Tensor,
    recv_tokens: torch.Tensor,
    recv_topk_weights: torch.Tensor,
) -> None:
    """Raw dispatch; no autograd, no prepare. Caller must run ep_prepare first."""
    tex.ep_dispatch(
        buffer.handle_mem,
        topk_idx,
        tokens,
        topk_weights,
        recv_tokens,
        recv_topk_weights,
        buffer.top_k,
        buffer.alignment,
    )


def _ep_combine_raw(buffer: "EpBuffer", expert_out: torch.Tensor, result: torch.Tensor) -> None:
    """Raw combine; no autograd. Caller pre-weights expert_out."""
    tex.ep_combine(
        buffer.handle_mem, expert_out, result, buffer.top_k, buffer.alignment, buffer.topk_idx_dtype
    )


# NVFP4 token rows
#
# One packed row per token: [H/2 bytes of E2M1 pairs | H/16 E4M3 block scales | FP32 token
# scale], zero-padded to 16 bytes. The second-level scale is per token (a power of two) instead of
# per tensor, so every token decodes on its own and ranks need no scale agreement. The rows travel
# as an unscaled payload (a BF16 view: dispatch and combine backward only copy bytes). The receiver
# either decodes them to BF16 or builds the expert GEMM's NVFP4 GroupedTensor directly: the
# rowwise operand reuses the sender's E2M1 codes and the columnwise RHT operand is quantized in
# the same pass (see transformer_engine/common/ep/nvfp4_ep_rows.cu).

_NVFP4_DIRECT_RECEIVE_ALIGNMENT = 128
_NVFP4_DIRECT_RECEIVE_MAX_EXPERTS = 128


def _nvfp4_row_bytes(hidden: int) -> int:
    """Bytes of one packed NVFP4 token row, padded to the 16-byte EP row alignment."""
    return (hidden // 2 + hidden // 16 + 4 + 15) // 16 * 16


def _is_nvfp4_recipe(recipe) -> bool:
    if recipe is None:
        return False
    from ..common.recipe import NVFP4BlockScaling

    return isinstance(recipe, NVFP4BlockScaling)


def _check_quant_recipe(recipe, what: str) -> None:
    """EP quantizes on the wire with MXFP8BlockScaling or NVFP4BlockScaling."""
    from ..common.recipe import MXFP8BlockScaling

    if not isinstance(recipe, MXFP8BlockScaling) and not _is_nvfp4_recipe(recipe):
        raise NotImplementedError(
            f"{what} supports MXFP8BlockScaling and NVFP4BlockScaling only; got "
            f"{type(recipe).__name__}."
        )
    if _is_nvfp4_recipe(recipe):
        from ..common.recipe import Format

        if recipe.fp8_format != Format.E4M3:
            raise NotImplementedError(f"{what} with NVFP4 supports E4M3 block scales only.")


def _check_nvfp4_hidden(hidden: int) -> None:
    if hidden % 512 != 0 or hidden > 16384:
        raise ValueError(
            f"NVFP4 EP quantization requires hidden % 512 == 0 and hidden <= 16384, got {hidden}."
        )


def _nvfp4_gemm_recipe(buffer: "EpBuffer", rows: int, grad: bool):
    """The active NVFP4 autocast recipe when the receiver can hand the expert GEMMs an NVFP4
    GroupedTensor directly, else None (the receiver decodes to BF16). ``grad`` selects the
    gradient quantization (combine backward) instead of the forward input (dispatch).

    Needs graph mode (static recv capacity), NVFP4 autocast with the RHT columnwise operand that
    the direct receive produces, per-expert groups aligned to 128 rows, and at most 128 local
    experts. Evaluated in the forward pass, where the autocast state is visible."""
    from .quantization import FP8GlobalStateManager
    from ..common.recipe import Format

    if buffer.eager or not FP8GlobalStateManager.is_fp8_enabled():
        return None
    recipe = FP8GlobalStateManager.get_fp8_recipe()
    if not recipe.nvfp4() or recipe.fp8_format != Format.E4M3:
        return None
    qparams = recipe.fp4_quant_bwd_grad if grad else recipe.fp4_quant_fwd_inp
    if not qparams.random_hadamard_transform or qparams.fp4_2d_quantization:
        return None
    if not grad and (recipe.row_scaled_activation or recipe.nvfp4_4over6 in ("activations", "all")):
        return None
    if (
        buffer.alignment < _NVFP4_DIRECT_RECEIVE_ALIGNMENT
        or buffer.num_local_experts > _NVFP4_DIRECT_RECEIVE_MAX_EXPERTS
        or rows % _NVFP4_DIRECT_RECEIVE_ALIGNMENT != 0
    ):
        return None
    return recipe


def _nvfp4_landing(
    buf, rows: int, row_bytes: int, device, zero_copy: bool, buffer: Optional["EpBuffer"] = None
) -> torch.Tensor:
    """Receive buffer for ``rows`` packed NVFP4 rows, as the BF16 view the EP ops copy. Carved from
    a caller buffer when given (so a persistent or symm-mem buffer backs it). Otherwise, under
    zero-copy with ``buffer`` given (the rows are decoded to BF16 right after the receive), a
    persistent symm-mem scratch kept on ``buffer``: allocated on first use outside capture and
    reused after, so a captured decode path allocates nothing from the symm-mem pool. Else
    allocated."""
    if buf is None:
        if not zero_copy or buffer is None:
            return _alloc_io((rows, row_bytes // 2), torch.bfloat16, device, zero_copy)
        need = rows * row_bytes
        scratch = buffer.nvfp4_packed_scratch
        if scratch is None or scratch.numel() < need:
            capacity = max(rows, buffer.recv_capacity_per_rank or 0) * row_bytes
            scratch = _alloc_io((capacity,), torch.uint8, device, zero_copy)
            buffer.nvfp4_packed_scratch = scratch
        return scratch[:need].view(torch.bfloat16).view(rows, row_bytes // 2)
    if not buf.is_contiguous():
        raise ValueError("NVFP4 receive buffer must be contiguous.")
    flat = buf.view(-1).view(torch.uint8)
    need = rows * row_bytes
    if flat.numel() < need:
        raise ValueError(f"NVFP4 receive buffer too small: need {need} bytes, got {flat.numel()}.")
    return flat[:need].view(torch.bfloat16).view(rows, row_bytes // 2)


def _nvfp4_direct_receive(
    recv_packed: torch.Tensor,
    hidden: int,
    counts: torch.Tensor,
    fake_dtype: torch.dtype,
    stochastic: bool,
):
    """Per-expert NVFP4 GroupedTensor (rowwise + columnwise RHT operands, GEMM-swizzled scales)
    built in one pass from packed rows (uint8 [capacity, row_bytes]) grouped by ``counts``.
    Second-level scales are per expert: rowwise ``6 * 448 * G`` and columnwise ``4 * 6 * 448 * G``
    with ``G`` the largest token scale of the expert. ``stochastic`` rounds the columnwise
    operand stochastically (gradients)."""
    from .tensor.grouped_tensor import GroupedTensor
    from .tensor.nvfp4_tensor import NVFP4Quantizer, get_random_sign_mask_for_rht

    row_data, row_scale, col_data, col_scale, row_amax, col_amax = tex.ep_nvfp4_direct_receive(
        recv_packed,
        hidden,
        counts,
        get_random_sign_mask_for_rht(True, recv_packed.device.index),
        stochastic,
    )
    quantizer = NVFP4Quantizer(
        rowwise=True,
        columnwise=True,
        with_rht=True,
        with_post_rht_amax=True,
        stochastic_rounding=stochastic,
    )
    quantizer.optimize_for_gemm = True
    quantizer.internal = True
    return GroupedTensor(
        shape=(recv_packed.shape[0], hidden),
        dtype=fake_dtype,
        num_tensors=counts.numel(),
        quantizer=quantizer,
        data=row_data,
        columnwise_data=col_data,
        scale_inv=row_scale,
        columnwise_scale_inv=col_scale,
        amax=row_amax,
        columnwise_amax=col_amax,
        first_dims=counts,
        tensor_offsets=tex.splits_to_offsets(counts, hidden),
        with_gemm_swizzled_scales=True,
    )


# autograd.Function wrappers


@dataclass(slots=True)
class _DispatchState:
    """Backward state + output-shaping flags for the prepare-and-dispatch op. ``handle_mem`` is
    buffer-owned and mutated in place, so it rides here as a plain attribute rather than through
    save_for_backward (which would version-track it). The autograd wrapper stashes this on ctx;
    other callers keep it however they manage backward state."""

    handle_mem: torch.Tensor
    tokens_shape: torch.Size
    topk_weights_shape: torch.Size
    tokens_T_flat: int
    topk_T_flat: int
    top_k: int
    layer_args: tuple
    hidden_dim: int
    eager: bool
    is_scaled: bool


def _ep_prepare_and_dispatch_fwd(
    tokens: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_idx: torch.Tensor,
    buffer: "EpBuffer",
    recv_tokens: Optional[torch.Tensor],
    recv_topk_weights: Optional[torch.Tensor],
):
    """Validate inputs, size/allocate the recv outputs, and run prepare+dispatch. Eager sizes recv
    from the host count; otherwise recv uses the buffer static recv capacity. Returns the recv
    output (a per-expert GroupedTensor for MXFP8, else the raw recv tokens), the recv topk weights,
    and a _DispatchState for backward. No autograd; the caller owns context handling."""
    if _is_nvfp4_recipe(buffer.dispatch_fwd_quant_recipe):
        # Packed NVFP4 rows are built from BF16 tokens.
        _require_payload_dtype("dispatch input", tokens, torch.bfloat16)
        return _ep_prepare_and_dispatch_nvfp4_fwd(
            tokens, topk_weights, topk_idx, buffer, recv_tokens, recv_topk_weights
        )
    _require_payload_dtype("dispatch input", tokens, buffer.payload_dtype)
    tokens_scale_inv = None
    if buffer.dispatch_fwd_quant_recipe is not None:
        from .tensor.mxfp8_tensor import MXFP8Quantizer

        quantizer = MXFP8Quantizer(
            DType.kFloat8E4M3,
            rowwise=True,
            columnwise=False,
        )
        quantizer.internal = True
        tokens, tokens_scale_inv = quantize_for_ep(tokens, quantizer)

    handle_mem = buffer.handle_mem
    tokens_per_expert = buffer.tokens_per_expert
    total_recv_tokens = buffer.total_recv_tokens
    top_k = buffer.top_k
    alignment = buffer.alignment
    buffer.topk_idx_dtype = topk_idx.dtype
    eager = buffer.eager
    num_recv_tokens = buffer.recv_capacity_per_rank
    payload_dtype = buffer.payload_dtype
    is_scaled = tokens_scale_inv is not None
    tokens_data = tokens._rowwise_data if isinstance(tokens, MXFP8TensorStorage) else tokens
    assert tokens_data.dim() == 2, "EP dispatch tokens must be 2D [num_tokens, hidden]"
    hidden = tokens_data.shape[-1]
    if is_scaled and tokens._fp8_dtype != DType.kFloat8E4M3:
        raise NotImplementedError("EP dispatch supports only E4M3 MXFP8 tokens for now.")
    # Reinterpret byte-backed FP8 data as the fp8 dtype so the backend sees a scaled tensor.
    dispatch_tokens = tokens_data.view(torch.float8_e4m3fn) if is_scaled else tokens_data

    recv_scale_inv = None
    if eager:
        # The C++ op sizes and allocates the recv outputs from the host recv-count and returns
        # them (called directly, not via torch.library: eager forbids graph capture).
        outs = tex.ep_prepare_and_dispatch(
            handle_mem,
            topk_idx,
            dispatch_tokens,
            topk_weights,
            tokens_per_expert,
            total_recv_tokens,
            top_k,
            alignment,
            tokens_scale_inv=tokens_scale_inv,
        )
        recv_tokens, recv_topk_weights = outs[0], outs[1]
        recv_scale_inv = outs[2] if is_scaled else None
    else:
        device = tokens_data.device
        zero_copy = buffer.zero_copy
        if is_scaled:
            # recv data + scales share one buffer (data then scales); carve or allocate here.
            recv_tokens, recv_scale_inv = _scale_alloc_io(
                recv_tokens,
                num_recv_tokens,
                hidden,
                tokens_scale_inv.shape[-1],
                tokens_data.dtype,
                tokens_scale_inv.dtype,
                device,
                zero_copy,
            )
        elif recv_tokens is None:
            recv_tokens = _alloc_io((num_recv_tokens, hidden), payload_dtype, device, zero_copy)
        if recv_topk_weights is None:
            recv_topk_weights = _alloc_io((num_recv_tokens,), torch.float32, device, zero_copy)
        dispatch_recv = recv_tokens.view(torch.float8_e4m3fn) if is_scaled else recv_tokens
        torch.ops.transformer_engine_ep.prepare_and_dispatch(
            handle_mem,
            topk_idx,
            dispatch_tokens,
            topk_weights,
            tokens_per_expert,
            total_recv_tokens,
            top_k,
            alignment,
            dispatch_recv,
            recv_topk_weights,
            recv_scale_inv,
            tokens_scale_inv,
        )
    state = _DispatchState(
        handle_mem=handle_mem,
        tokens_shape=tokens.shape,
        topk_weights_shape=topk_weights.shape,
        tokens_T_flat=tokens_data.shape[0],
        topk_T_flat=topk_weights.numel() // topk_weights.shape[-1],
        top_k=topk_weights.shape[-1],
        layer_args=(top_k, alignment, topk_idx.dtype),
        hidden_dim=hidden,
        eager=eager,
        is_scaled=is_scaled,
    )
    # For scaled inputs the expert-major recv data + scales are wrapped into a per-expert
    # GroupedTensor so downstream grouped GEMM and autograd see a proper quantized grouped tensor.
    if is_scaled:
        recv_out = _make_grouped_mxfp8(
            recv_tokens.view(tokens._rowwise_data.dtype),
            recv_scale_inv,
            tokens_per_expert,
            tokens._fp8_dtype,
            tokens._dtype,
        )
        return recv_out, recv_topk_weights, state
    return recv_tokens, recv_topk_weights, state


def _ep_prepare_and_dispatch_nvfp4_fwd(
    tokens: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_idx: torch.Tensor,
    buffer: "EpBuffer",
    recv_tokens: Optional[torch.Tensor],
    recv_topk_weights: Optional[torch.Tensor],
):
    """NVFP4 dispatch: pack each token into an NVFP4 row and move the rows as an unscaled payload.
    Under NVFP4 autocast (graph mode, see ``_nvfp4_gemm_recipe``) the receiver returns the expert
    GEMM's NVFP4 GroupedTensor, with the packed rows landing in ``recv_tokens`` when given;
    otherwise it decodes to BF16 recv tokens (into ``recv_tokens`` when given). The backward is a
    straight-through BF16 gradient."""
    tokens_2d = tokens.reshape(-1, tokens.shape[-1])
    hidden = tokens_2d.shape[-1]
    packed = tex.ep_nvfp4_pack(tokens_2d, False)
    row_bytes = packed.shape[-1]
    handle_mem = buffer.handle_mem
    tokens_per_expert = buffer.tokens_per_expert
    direct = False
    if buffer.eager:
        recv_packed, recv_topk_weights = tex.ep_prepare_and_dispatch(
            handle_mem,
            topk_idx,
            packed.view(torch.bfloat16),
            topk_weights,
            tokens_per_expert,
            buffer.total_recv_tokens,
            buffer.top_k,
            buffer.alignment,
        )
        recv_out = tex.ep_nvfp4_unpack(recv_packed.view(torch.uint8), hidden)
    else:
        device = tokens_2d.device
        num_recv_tokens = buffer.recv_capacity_per_rank
        gemm_recipe = _nvfp4_gemm_recipe(buffer, num_recv_tokens, grad=False)
        direct = gemm_recipe is not None
        recv_packed = _nvfp4_landing(
            recv_tokens if direct else None,
            num_recv_tokens,
            row_bytes,
            device,
            buffer.zero_copy,
            buffer=None if direct else buffer,
        )
        if recv_topk_weights is None:
            recv_topk_weights = _alloc_io(
                (num_recv_tokens,), torch.float32, device, buffer.zero_copy
            )
        torch.ops.transformer_engine_ep.prepare_and_dispatch(
            handle_mem,
            topk_idx,
            packed.view(torch.bfloat16),
            topk_weights,
            tokens_per_expert,
            buffer.total_recv_tokens,
            buffer.top_k,
            buffer.alignment,
            recv_packed,
            recv_topk_weights,
            None,
            None,
        )
        if direct:
            recv_out = _nvfp4_direct_receive(
                recv_packed.view(torch.uint8),
                hidden,
                tokens_per_expert,
                tokens.dtype,
                stochastic=False,
            )
        else:
            # Decode only the live rows (device-side count, so CUDA graph replays see it).
            recv_out = tex.ep_nvfp4_unpack(
                recv_packed.view(torch.uint8), hidden, tokens_per_expert, recv_tokens
            )
    state = _DispatchState(
        handle_mem=handle_mem,
        tokens_shape=tokens.shape,
        topk_weights_shape=topk_weights.shape,
        tokens_T_flat=tokens_2d.shape[0],
        topk_T_flat=topk_weights.numel() // topk_weights.shape[-1],
        top_k=topk_weights.shape[-1],
        layer_args=(buffer.top_k, buffer.alignment, topk_idx.dtype),
        hidden_dim=hidden,
        eager=buffer.eager,
        # The GroupedTensor is returned like the MXFP8 one (not detached).
        is_scaled=direct,
    )
    return recv_out, recv_topk_weights, state


def _ep_dispatch_bwd(
    state: "_DispatchState",
    g_recv_tokens: torch.Tensor,
    g_recv_topk_weights: torch.Tensor,
):
    """Run dispatch_bwd and reshape the grads to the forward input layout. Returns
    ``(grad_tokens, grad_topk_weights)``. No autograd; the caller owns context handling."""
    handle_mem = state.handle_mem
    device = handle_mem.device
    g_recv_tokens = g_recv_tokens.contiguous()
    g_recv_topk_weights = g_recv_topk_weights.contiguous()
    # Dispatch grad follows the recv grad's (high-precision) dtype; the quantizer's STE
    # owns the fp8 boundary for scaled inputs.
    grad_tokens = torch.empty(
        state.tokens_T_flat, state.hidden_dim, dtype=g_recv_tokens.dtype, device=device
    )
    grad_topk_weights = torch.empty(
        state.topk_T_flat, state.top_k, dtype=torch.float32, device=device
    )
    # Eager is not graph-capturable, so call the backend op directly and skip torch.library.
    if state.eager:
        tex.ep_dispatch_bwd(
            handle_mem,
            g_recv_tokens,
            g_recv_topk_weights,
            grad_tokens,
            grad_topk_weights,
            *state.layer_args,
        )
    else:
        torch.ops.transformer_engine_ep.dispatch_bwd(
            handle_mem,
            g_recv_tokens,
            g_recv_topk_weights,
            grad_tokens,
            grad_topk_weights,
            *state.layer_args,
        )
    return (
        grad_tokens.view(state.tokens_shape),
        grad_topk_weights.view(state.topk_weights_shape),
    )


class _EpPrepareAndDispatch(torch.autograd.Function):
    """Autograd prepare and dispatch grouped into one C++ op (two kernel launches, not a fused
    kernel). In eager mode the op sizes and allocates the recv outputs from the per-step host
    recv-count, so no Python runs between the count read and the dispatch launch; caller-supplied
    buffers and zero-copy are then forbidden. Otherwise the recv outputs are allocated here to the
    static recv capacity (caller-supplied or symm-mem-backed under zero-copy) and passed in. When
    MXFP8 is configured, forward quantizes ``tokens`` to lightweight storage locally while
    keeping the high-precision tensor as the autograd operand. The compute lives in
    ``_ep_prepare_and_dispatch_fwd`` / ``_ep_dispatch_bwd``; this wrapper only bridges autograd
    context handling."""

    @staticmethod
    def forward(  # type: ignore[override]
        ctx,
        tokens: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_idx: torch.Tensor,
        buffer: "EpBuffer",
        recv_tokens: Optional[torch.Tensor] = None,
        recv_topk_weights: Optional[torch.Tensor] = None,
    ):
        """Only tokens and topk_weights are differentiable, so the non-diff buffer tensors ride on
        the buffer object to keep the autograd operand list short."""
        recv_out, recv_topk_weights, state = _ep_prepare_and_dispatch_fwd(
            tokens,
            topk_weights,
            topk_idx,
            buffer,
            recv_tokens,
            recv_topk_weights,
        )
        ctx.state = state
        # Detach so the long-lived buffers aren't tracked as differentiable outputs; autograd
        # re-attaches grad_fn pointing back at this Function. Eager recv tensors are freshly built
        # in C++ (requires_grad=False, no input alias), so skip detach and its Python->C++ hop. The
        # scaled recv is a freshly built GroupedTensor, so only its topk weights need detaching.
        if state.is_scaled:
            return recv_out, recv_topk_weights if state.eager else recv_topk_weights.detach()
        if state.eager:
            return recv_out, recv_topk_weights
        return recv_out.detach(), recv_topk_weights.detach()

    @staticmethod
    def backward(ctx, g_recv_tokens, g_recv_topk_weights):  # type: ignore[override]
        """Dispatch bwd: run dispatch_bwd and reshape grads to the fwd input layout."""
        grad_tokens, grad_topk_weights = _ep_dispatch_bwd(
            ctx.state, g_recv_tokens, g_recv_topk_weights
        )
        return (
            grad_tokens,
            grad_topk_weights,
            None,  # topk_idx
            None,  # buffer
            None,  # recv_tokens
            None,  # recv_topk_weights
        )


@dataclass(slots=True)
class _CombineState:
    """Backward state for the combine op. ``grad_out`` and ``handle_mem`` ride here as plain
    attributes rather than through save_for_backward, which would version-track tensors we mutate.
    The autograd wrapper stashes this on ctx; other callers keep it however they manage state."""

    handle_mem: torch.Tensor
    layer_args: tuple
    grad_out: Optional[torch.Tensor]
    bwd_quant_recipe: object
    token_counts: torch.Tensor
    expert_out_shape: torch.Size
    expert_out_dtype: torch.dtype
    device: torch.device
    eager: bool
    zero_copy: bool
    # NVFP4 combine backward: the NVFP4 autocast recipe when the backward returns FC2's
    # grad_output as a GroupedTensor (decided in the forward, where autocast is visible).
    nvfp4_gemm_recipe: object = None
    # NVFP4 combine backward: the EpBuffer whose persistent zero-copy scratch receives the packed
    # rows when they are decoded to BF16 (see _nvfp4_landing).
    nvfp4_buffer: object = None


def _ep_combine_fwd(
    expert_out: torch.Tensor,
    grad_out: Optional[torch.Tensor],
    buffer: "EpBuffer",
    num_local_tokens: int,
    bwd_quant_recipe,
    nvfp4_grad_direct_receive: bool = True,
):
    """Run combine and return ``(result, _CombineState)``. Eager mode is not graph-capturable, so
    it calls the backend op directly and skips the torch.library dispatch. No autograd; the caller
    owns context handling."""

    handle_mem = buffer.handle_mem
    layer_args = (buffer.top_k, buffer.alignment, buffer.topk_idx_dtype)
    eager = buffer.eager
    device = expert_out.device
    result = torch.empty(num_local_tokens, buffer.hidden_dim, dtype=expert_out.dtype, device=device)
    if eager:
        tex.ep_combine(handle_mem, expert_out, result, *layer_args)
    else:
        torch.ops.transformer_engine_ep.combine(handle_mem, expert_out, result, *layer_args)
    state = _CombineState(
        handle_mem=handle_mem,
        layer_args=layer_args,
        grad_out=grad_out,
        bwd_quant_recipe=bwd_quant_recipe,
        token_counts=buffer.tokens_per_expert,
        expert_out_shape=expert_out.shape,
        expert_out_dtype=expert_out.dtype,
        device=device,
        eager=eager,
        zero_copy=buffer.zero_copy,
    )
    if _is_nvfp4_recipe(bwd_quant_recipe):
        if nvfp4_grad_direct_receive:
            state.nvfp4_gemm_recipe = _nvfp4_gemm_recipe(buffer, expert_out.shape[0], grad=True)
        state.nvfp4_buffer = buffer
    return result, state


def _ep_combine_bwd(state: "_CombineState", g_result: torch.Tensor):
    """Scatter the result-grad to expert positions and return the expert_out grad. High-precision
    sends the grad as-is; MXFP8 quantizes it and returns a per-expert GroupedTensor; NVFP4 see
    ``_ep_combine_bwd_nvfp4``. No autograd; the caller owns context handling."""
    if _is_nvfp4_recipe(state.bwd_quant_recipe):
        _require_payload_dtype("combine backward grad_output", g_result, torch.bfloat16)
    else:
        _require_payload_dtype("combine backward grad_output", g_result, state.expert_out_dtype)
    if not g_result.is_contiguous():
        g_result = g_result.contiguous()
    handle_mem = state.handle_mem

    if _is_nvfp4_recipe(state.bwd_quant_recipe):
        grad_expert_out = _ep_combine_bwd_nvfp4(state, g_result)
    elif state.bwd_quant_recipe is None:
        grad_expert_out = state.grad_out
        if grad_expert_out is None:
            grad_expert_out = _alloc_io(
                state.expert_out_shape, state.expert_out_dtype, state.device, state.zero_copy
            )
        if state.eager:
            tex.ep_combine_bwd(handle_mem, g_result, grad_expert_out, *state.layer_args, None, None)
        else:
            torch.ops.transformer_engine_ep.combine_bwd(
                handle_mem, g_result, grad_expert_out, *state.layer_args, None, None
            )
    else:
        from .tensor.mxfp8_tensor import MXFP8Quantizer

        quantizer = MXFP8Quantizer(
            DType.kFloat8E4M3,
            rowwise=True,
            columnwise=False,
        )
        quantizer.internal = True
        mx, grad_scale_inv = quantize_for_ep(g_result, quantizer)
        g_data = mx._rowwise_data
        recv_pr, hidden = state.expert_out_shape[0], state.expert_out_shape[-1]
        ge_data, ge_scale_inv = _scale_alloc_io(
            state.grad_out,
            recv_pr,
            hidden,
            grad_scale_inv.shape[-1],
            g_data.dtype,
            grad_scale_inv.dtype,
            state.device,
            state.zero_copy,
        )
        # The backend keys on the fp8 scaling mode; reinterpret the byte-backed data as fp8.
        g_data_fp8 = g_data.view(torch.float8_e4m3fn)
        ge_data_fp8 = ge_data.view(torch.float8_e4m3fn)
        if state.eager:
            tex.ep_combine_bwd(
                handle_mem,
                g_data_fp8,
                ge_data_fp8,
                *state.layer_args,
                grad_scale_inv,
                ge_scale_inv,
            )
        else:
            torch.ops.transformer_engine_ep.combine_bwd(
                handle_mem,
                g_data_fp8,
                ge_data_fp8,
                *state.layer_args,
                grad_scale_inv,
                ge_scale_inv,
            )
        grad_expert_out = _make_grouped_mxfp8(
            ge_data, ge_scale_inv, state.token_counts, mx._fp8_dtype, state.expert_out_dtype
        )
    return grad_expert_out


def _ep_combine_bwd_nvfp4(state: "_CombineState", g_result: torch.Tensor):
    """NVFP4 combine backward: pack the result-grad rows to NVFP4 (stochastic rounding per the
    recipe) and scatter them as an unscaled payload. Under NVFP4 autocast the receiver returns FC2's
    grad_output as an NVFP4 GroupedTensor, with the packed rows landing in ``grad_out`` when given;
    otherwise it decodes them to the BF16 expert_out grad (into ``grad_out`` when given), bounded
    by the device-side per-expert counts so CUDA graph replays see the live count."""
    recv_rows, hidden = state.expert_out_shape[0], state.expert_out_shape[-1]
    stochastic = state.bwd_quant_recipe.fp4_quant_bwd_grad.stochastic_rounding
    packed = tex.ep_nvfp4_pack(g_result.reshape(-1, hidden), stochastic)
    gemm_recipe = state.nvfp4_gemm_recipe
    ge_packed = _nvfp4_landing(
        state.grad_out if gemm_recipe is not None else None,
        recv_rows,
        packed.shape[-1],
        state.device,
        state.zero_copy,
        buffer=None if gemm_recipe is not None else state.nvfp4_buffer,
    )
    if state.eager:
        tex.ep_combine_bwd(
            state.handle_mem,
            packed.view(torch.bfloat16),
            ge_packed,
            *state.layer_args,
            None,
            None,
        )
    else:
        torch.ops.transformer_engine_ep.combine_bwd(
            state.handle_mem,
            packed.view(torch.bfloat16),
            ge_packed,
            *state.layer_args,
            None,
            None,
        )
    if gemm_recipe is not None:
        return _nvfp4_direct_receive(
            ge_packed.view(torch.uint8),
            hidden,
            state.token_counts,
            state.expert_out_dtype,
            stochastic=gemm_recipe.fp4_quant_bwd_grad.stochastic_rounding,
        )
    grad_expert_out = state.grad_out
    if grad_expert_out is None:
        grad_expert_out = torch.empty(
            state.expert_out_shape, dtype=state.expert_out_dtype, device=state.device
        )
    return tex.ep_nvfp4_unpack(
        ge_packed.view(torch.uint8),
        hidden,
        None if state.eager else state.token_counts,
        grad_expert_out.view(-1, hidden),
    ).view(state.expert_out_shape)


class _EpCombine(torch.autograd.Function):
    """Autograd combine; bwd scatters the expert_out grad into ``grad_out``. When the caller
    supplies it that buffer is used as-is; otherwise it is allocated in the backward from the
    symm-mem pool in zero-copy mode (one-sided target) or a plain tensor in normal mode (keeps
    allocation torch.compile / CUDA-graph safe and lets autograd own the grad's lifetime).

    Only ``expert_out`` is differentiable; the non-diff buffer tensors ride on ``buffer`` to keep
    the operand list short. The compute lives in ``_ep_combine_fwd`` / ``_ep_combine_bwd``; this
    wrapper only bridges autograd context handling."""

    @staticmethod
    def forward(  # type: ignore[override]
        ctx,
        expert_out: torch.Tensor,
        grad_out: Optional[torch.Tensor],
        buffer: "EpBuffer",
        num_local_tokens: int,
        bwd_quant_recipe=None,
        nvfp4_grad_direct_receive: bool = True,
    ):
        """Combine fwd; stashes the backward state on ctx. When ``bwd_quant_recipe`` is set, the
        backward sends the result-grad as MXFP8 or NVFP4."""
        result, ctx.state = _ep_combine_fwd(
            expert_out,
            grad_out,
            buffer,
            num_local_tokens,
            bwd_quant_recipe,
            nvfp4_grad_direct_receive,
        )
        return result

    @staticmethod
    def backward(ctx, g_result):  # type: ignore[override]
        """Combine bwd; scatters the result-grad to expert positions."""
        grad_expert_out = _ep_combine_bwd(ctx.state, g_result)
        return (
            grad_expert_out,
            None,  # grad_out
            None,  # buffer
            None,  # num_local_tokens
            None,  # bwd_quant_recipe
            None,  # nvfp4_grad_direct_receive
        )


# Public high-level wrappers


# NCCL EP payloads carry the buffer's configured payload_dtype (recv/combine buffers are allocated
# as it); MXFP8 is applied internally via the buffer's dispatch_fwd_quant_recipe.
def _require_payload_dtype(name: str, t: torch.Tensor, expected: torch.dtype) -> None:
    if (
        not isinstance(t, torch.Tensor)
        or isinstance(t, QuantizedTensorStorage)
        or t.dtype is not expected
    ):
        raise TypeError(
            f"NCCL EP requires {name} to be a plain tensor of the buffer's payload_dtype "
            f"({expected}), got {type(t).__name__} with dtype={getattr(t, 'dtype', None)}."
        )


def _alloc_io(shape, dtype: torch.dtype, device, zero_copy: bool) -> torch.Tensor:
    """Allocate a dispatch/combine IO tensor the caller did not supply: from the symm-mem pool in
    zero-copy mode (auto-registered segment, lifecycle managed by torch refcount), else plain.

    The zero-copy pool path is not CUDA-graph capturable; supply persistent recv_tokens / grad_out
    buffers to capture a graph."""
    if zero_copy:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "EP zero-copy pool allocation is not CUDA-graph capturable; supply persistent "
                "recv_tokens / grad_out buffers (allocated once via symm_mem_alloc) before capture."
            )
        t = symm_mem_alloc(shape, dtype, _EP_GROUP, device=device, use_pool=True)
        # symm-mem storage is non-resizable; exempt it from CPU activation offloading (which
        # releases via storage.resize_(0)). Matters for bf16 recv_tokens (the saved activation).
        mark_not_offload(t)
        return t
    return torch.empty(*shape, dtype=dtype, device=device)


def _get_or_create_dispatch_window(
    device, quantizer: "Quantizer"
) -> Optional[tuple[torch.Tensor, torch.Tensor]]:
    """Flat symm-mem data and scale buffers for one dispatch input quantized by ``quantizer``, or
    None without symm-mem support. Allocated collectively on first use and shared by every layer and
    direction, so the EP calls of the group must share one stream."""
    global _SYM_DISPATCH_BUFFERS
    from .tensor.mxfp8_tensor import MXFP8Quantizer

    if not isinstance(quantizer, MXFP8Quantizer):
        raise NotImplementedError(
            f"The EP dispatch buffers support only MXFP8; got {type(quantizer).__name__}."
        )
    if _SYM_DISPATCH_BUFFERS is None:
        if not tex.ep_zero_copy_supported():
            return None
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "The EP dispatch window is allocated on first use; run a warmup step before "
                "CUDA graph capture."
            )

        shape = (_BOOTSTRAP_SETTINGS["max_tokens_per_rank"], _BOOTSTRAP_SETTINGS["hidden_dim"])
        data_bytes = round_up_to_nearest_multiple(math.prod(shape), 256)
        scale_shape = quantizer.get_scale_shape(shape, False)
        window = symm_mem_alloc(
            (data_bytes + math.prod(scale_shape),), torch.uint8, _EP_GROUP, device=device
        )
        mark_not_offload(window)
        # The slices are 1-D and contiguous by construction; _dispatch_window_view reshapes them.
        _SYM_DISPATCH_BUFFERS = (window[:data_bytes], window[data_bytes:])
    return _SYM_DISPATCH_BUFFERS


def _dispatch_window_view(shape, dtype, quantizer: "MXFP8Quantizer") -> MXFP8TensorStorage:
    """Storage of an input of ``shape`` and ``dtype`` quantized by the rowwise-only ``quantizer``
    into the symm-mem dispatch buffers. Kept for the next input of the same shape and dtype."""
    global _SYM_DISPATCH_VIEW
    key = (shape, dtype)
    if _SYM_DISPATCH_VIEW is None or _SYM_DISPATCH_VIEW[0] != key:
        storage = _mxfp8_storage(_SYM_DISPATCH_BUFFERS, shape, quantizer, dtype)
        _SYM_DISPATCH_VIEW = (key, storage)
    return _SYM_DISPATCH_VIEW[1]


def _mxfp8_storage(
    buffers, shape, quantizer: "MXFP8Quantizer", fake_dtype=None
) -> MXFP8TensorStorage:
    """Rowwise MXFP8 storage of ``shape`` over the flat uint8 data and scale ``buffers``, in the
    layout of ``quantizer``. It holds no quantizer."""
    data, scales = buffers
    scale_shape = quantizer.get_scale_shape(shape, False)
    if data.numel() < math.prod(shape) or scales.numel() < math.prod(scale_shape):
        raise ValueError(f"MXFP8 output buffers too small for {tuple(shape)}.")
    return MXFP8TensorStorage(
        data[: math.prod(shape)].view(shape),
        scales[: math.prod(scale_shape)].view(scale_shape),
        None,
        None,
        quantizer.dtype,
        None,
        False,
        fake_dtype=fake_dtype,
    )


def quantize_for_ep(
    input_: torch.Tensor | QuantizedTensorStorage,
    quantizer: Optional["Quantizer"],
) -> tuple[MXFP8TensorStorage, torch.Tensor]:
    """Quantize an EP input with a supported quantizer."""
    from .tensor.mxfp8_tensor import MXFP8Quantizer

    if quantizer is None:
        raise ValueError("EP quantization requires a quantizer.")
    if isinstance(quantizer, MXFP8Quantizer):
        return _quantize_mxfp8(input_, quantizer)
    raise NotImplementedError(
        "EP dispatch/combine quantization currently supports only MXFP8; "
        f"got {type(quantizer).__name__}."
    )


def _quantize_mxfp8(
    input_: torch.Tensor | QuantizedTensorStorage,
    quantizer: "MXFP8Quantizer",
) -> tuple[MXFP8TensorStorage, torch.Tensor]:
    """Return E4M3 MXFP8 storage and compact rowwise scales for EP."""
    from .constants import MXFP8_BLOCK_SCALING_SIZE

    if quantizer.dtype != DType.kFloat8E4M3:
        raise NotImplementedError("EP supports only E4M3 MXFP8 data.")
    if isinstance(input_, MXFP8TensorStorage):
        quantized = input_
    elif isinstance(input_, QuantizedTensorStorage):
        raise TypeError(f"EP requires an MXFP8 input, got {type(input_).__name__}.")
    else:
        if not quantizer.internal:
            quantizer = quantizer.copy()
            quantizer.internal = True
        quantized = quantizer(input_)

    if quantized._fp8_dtype != DType.kFloat8E4M3:
        raise NotImplementedError("EP supports only E4M3 MXFP8 data.")
    if quantized._with_gemm_swizzled_scales:
        raise ValueError("EP requires unswizzled MXFP8 scales.")
    data = quantized._rowwise_data
    scale_inv = quantized._rowwise_scale_inv
    if data is None or scale_inv is None:
        raise ValueError("EP requires rowwise MXFP8 data and scales.")
    t_flat, hidden = input_.shape
    scale_cols = hidden // MXFP8_BLOCK_SCALING_SIZE
    # The backend forwards each token's scale row with a 16-byte-aligned store, so the row
    # (cols * dtype bytes) must be a multiple of 16.
    scale_row_bytes = scale_cols * scale_inv.element_size()
    if scale_row_bytes % 16 != 0:
        raise ValueError(
            f"MXFP8 dispatch requires a 16-byte-aligned scale row; hidden={hidden} gives "
            f"{scale_row_bytes} bytes. Use a hidden size that is a multiple of "
            f"{16 * MXFP8_BLOCK_SCALING_SIZE}."
        )
    # scale_inv is 2D [round_up(T, 128), cols]; drop the row padding to the logical [T, H/block]
    # the backend expects. cols is a multiple of 4 (16-byte row), so no column padding and the
    # slice stays contiguous; assert rather than force a copy.
    scale_inv = scale_inv[:t_flat, :scale_cols]
    if not scale_inv.is_contiguous():
        raise ValueError("EP requires compact contiguous MXFP8 scales.")
    return quantized, scale_inv


def _scale_alloc_io(buf, rows, data_cols, scale_cols, data_dtype, scale_dtype, device, zero_copy):
    """Block-scaled output data + scale buffers, each ``rows`` tall, laid out back-to-back
    (``[rows, data_cols]`` data of ``data_dtype`` then ``[rows, scale_cols]`` scales of
    ``scale_dtype``). Carve both from a single caller ``buf`` when it is large enough, so one
    symm-mem window backs both views; else allocate them (symm-mem pool under zero-copy, else
    plain). Recipe-agnostic: byte sizes come from the element sizes."""
    data_bytes = rows * data_cols * data_dtype.itemsize
    scale_bytes = rows * scale_cols * scale_dtype.itemsize
    if buf is not None:
        # Reinterpret in place; a non-contiguous buf would force a copy and leave the caller's
        # buffer unwritten, so require contiguous and view rather than reshape.
        if not buf.is_contiguous():
            raise ValueError("scaled output buffer must be contiguous.")
        flat = buf.view(-1).view(torch.uint8)
        if flat.numel() < data_bytes + scale_bytes:
            raise ValueError(
                f"scaled output buffer too small: need {data_bytes + scale_bytes} bytes "
                f"(data + scales), got {flat.numel()}."
            )
        data = flat[:data_bytes].view(data_dtype).view(rows, data_cols)
        scale_inv = (
            flat[data_bytes : data_bytes + scale_bytes].view(scale_dtype).view(rows, scale_cols)
        )
        return data, scale_inv
    data = _alloc_io((rows, data_cols), data_dtype, device, zero_copy)
    scale_inv = _alloc_io((rows, scale_cols), scale_dtype, device, zero_copy)
    return data, scale_inv


def _make_grouped_mxfp8(data, scale_inv, token_counts, fp8_dtype, fake_dtype):
    """Wrap expert-major MXFP8 recv data + compact e8m0 scales as a per-expert ``GroupedTensor``.

    ``token_counts`` (int64 [num_local_experts]) is the padded per-expert row counts (128-aligned),
    used as the group sizes. Grouping is device-side (first_dims/tensor_offsets), so the counts never
    sync to host; the outer shape is the static recv capacity, bounded per expert by first_dims.
    """
    from .tensor.grouped_tensor import GroupedTensor
    from .tensor.mxfp8_tensor import MXFP8Quantizer

    assert data.dim() == 2, "recv data must be 2D [capacity_rows, hidden]"
    capacity_rows, hidden = data.shape
    quantizer = MXFP8Quantizer(fp8_dtype, rowwise=True, columnwise=False)
    return GroupedTensor(
        shape=(capacity_rows, hidden),
        dtype=fake_dtype,
        num_tensors=token_counts.numel(),
        quantizer=quantizer,
        data=data.view(-1).detach(),
        scale_inv=scale_inv.view(-1).detach(),
        first_dims=token_counts,
        tensor_offsets=tex.splits_to_offsets(token_counts, hidden),
    )


def ep_dispatch(
    buffer: EpBuffer,
    tokens: torch.Tensor,
    topk_idx: torch.Tensor,
    topk_weights: torch.Tensor,
    *,
    recv_tokens: Optional[torch.Tensor] = None,
    recv_topk_weights: Optional[torch.Tensor] = None,
):
    """Prepare + dispatch with autograd. ``tokens`` matches the buffer's ``payload_dtype`` (bf16 by
    default; fp16/fp32 when the EP group and buffer were configured for it); ``topk_idx`` is int32 or
    int64.

    When the buffer's ``dispatch_fwd_quant_recipe`` is ``MXFP8BlockScaling``, tokens are quantized
    internally and recv is returned as a per-expert ``GroupedTensor``; otherwise recv stays the
    buffer's payload dtype. With ``NVFP4BlockScaling`` (bfloat16 tokens only) tokens travel as packed
    NVFP4 rows (hidden % 512 == 0); under NVFP4 autocast in graph mode, with an alignment of at
    least 128 and at most 128 local experts, recv is the expert GEMM's NVFP4 ``GroupedTensor``
    (rowwise and columnwise RHT operands, built in one pass from the received rows), else the
    decoded bfloat16 tokens. A pre-quantized ``tokens`` is not accepted.

    ``recv_tokens`` / ``recv_topk_weights`` are the recv outputs: pass caller-owned buffers
    (symm-mem-backed under zero-copy) or leave them None to allocate. For MXFP8 the recv data and
    scales share ``recv_tokens`` (data then scales), so size it to at least
    ``recv_capacity_per_rank * (hidden + hidden/block)`` bytes; an NVFP4 ``GroupedTensor`` recv
    lands the packed rows in it. Eager mode sizes the recv outputs
    per step and forbids caller-supplied buffers. Under zero-copy, leaving them None allocates from
    the symm-mem pool, which is not CUDA-graph capturable; pass persistent buffers to capture a graph.
    When NVFP4 recv is decoded to bfloat16 under zero-copy, the packed rows land in a persistent
    symm-mem scratch on ``buffer``, allocated by the first call, so run one step before capture.

    Returns (recv_tokens, recv_topk_weights, tokens_per_expert); tokens_per_expert is non-diff. See
    ``buffer.total_recv_tokens`` for the per-step recv total.
    """
    if topk_weights.dtype is not torch.float32:
        raise TypeError(
            f"topk_weights must be float32; got dtype={topk_weights.dtype}. "
            "Cast with topk_weights.float() before calling."
        )
    if isinstance(tokens, QuantizedTensor):
        raise NotImplementedError(
            "NCCL EP dispatch takes a high-precision input and quantizes internally when the "
            "buffer's dispatch_fwd_quant_recipe is set; a pre-quantized tensor is not accepted."
        )
    _require_payload_dtype("tokens", tokens, buffer.payload_dtype)
    if buffer.eager and (recv_tokens is not None or recv_topk_weights is not None):
        raise ValueError(
            "eager mode sizes the recv outputs from the per-step recv-token total "
            "and cannot use caller-supplied recv_tokens / recv_topk_weights"
        )

    if buffer.dispatch_fwd_quant_recipe is not None:
        _check_quant_recipe(buffer.dispatch_fwd_quant_recipe, "EP block-scaled dispatch")
        if _is_nvfp4_recipe(buffer.dispatch_fwd_quant_recipe):
            _check_nvfp4_hidden(tokens.shape[-1])

    # Fused prepare + dispatch in one C++ op. Eager sizes the recv outputs from the per-step host
    # recv-count (allocated in C++, no caller buffers); non-eager sizes them to the static recv
    # capacity here (caller-supplied or symm-mem-backed under zero-copy) and passes them in.
    recv_out, recv_topk_weights = _EpPrepareAndDispatch.apply(
        tokens,
        topk_weights,
        topk_idx,
        buffer,
        recv_tokens,
        recv_topk_weights,
    )
    return recv_out, recv_topk_weights, buffer.tokens_per_expert


def ep_combine(
    buffer: EpBuffer,
    expert_out: torch.Tensor,
    *,
    num_local_tokens: Optional[int] = None,
    grad_out: Optional[torch.Tensor] = None,
    nvfp4_grad_direct_receive: bool = True,
):
    """Combine with autograd; caller pre-applies topk weighting.

    ``expert_out`` is the combine input (symm-mem-backed under zero-copy). ``grad_out`` is the
    backward's grad target: pass a caller-owned buffer or leave it None to allocate. For MXFP8 the
    grad data and scales share ``grad_out`` (data then scales), so size it to at least
    ``recv_capacity_per_rank * (hidden + hidden/block)`` bytes (non-zero-copy only). For NVFP4 the
    backward returns FC2's grad_output as an NVFP4 ``GroupedTensor`` under NVFP4 autocast (see
    ``ep_dispatch``; the packed rows land in ``grad_out``), else a bfloat16 grad decoded into
    ``grad_out``. The NVFP4 ``GroupedTensor`` holds only GEMM operands (swizzled scales), so a
    consumer that needs the decoded gradient, such as a grouped linear with a bias (bias gradient),
    must pass ``nvfp4_grad_direct_receive=False`` to get the bfloat16 grad instead. Eager mode
    sizes the grad target per step and forbids a caller-supplied buffer. Under zero-copy, leaving it None
    allocates from the symm-mem pool, which is not CUDA-graph capturable; pass a persistent buffer to
    capture a graph (the NVFP4 bfloat16 decode path also needs one step before capture, see
    ``ep_dispatch``). Result shape is (num_local_tokens, hidden_dim); num_local_tokens defaults to
    buffer.max_tokens_per_rank.
    """
    _require_payload_dtype("expert_out", expert_out, buffer.payload_dtype)
    if buffer.eager and grad_out is not None:
        raise ValueError(
            "eager mode sizes the combine grad target per step and cannot use a "
            "caller-supplied grad_out"
        )
    if num_local_tokens is None:
        num_local_tokens = buffer.max_tokens_per_rank
    # When combine_bwd_quant_recipe is set the combine backward sends the result-grad over the
    # wire quantized: MXFP8 returns the expert_out grad as a GroupedTensor; NVFP4 returns it as an
    # NVFP4 GroupedTensor under NVFP4 autocast and as BF16 otherwise.
    bwd_quant_recipe = None
    if buffer.combine_bwd_quant_recipe is not None:
        _check_quant_recipe(buffer.combine_bwd_quant_recipe, "EP combine backward")
        if _is_nvfp4_recipe(buffer.combine_bwd_quant_recipe):
            _check_nvfp4_hidden(expert_out.shape[-1])
        bwd_quant_recipe = buffer.combine_bwd_quant_recipe
    return _EpCombine.apply(
        expert_out,
        grad_out,
        buffer,
        num_local_tokens,
        bwd_quant_recipe,
        nvfp4_grad_direct_receive,
    )
