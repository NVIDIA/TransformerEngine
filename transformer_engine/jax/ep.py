# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.
"""JAX Expert Parallelism (EP) API."""

import atexit
import ctypes
from dataclasses import asdict, dataclass
from functools import partial

import jax
import jax.numpy as jnp
import jax.experimental.multihost_utils as jmu
import numpy as np

import transformer_engine_jax
import transformer_engine.jax.cpp_extensions as tex
from transformer_engine.jax.cpp_extensions.ep import _normalize_ep_axes
from transformer_engine.jax.cpp_extensions.misc import jax_dtype_to_te_dtype
from transformer_engine.jax.sharding import (
    MeshResource,
    _get_mesh,
    get_num_devices_in_mesh,
    global_mesh_resource,
    get_mesh_axis_size,
    with_sharding_constraint,
)

ep_prepare = tex.ep_prepare
EpLayerConfig = tex.EpLayerConfig
ep_handle_mem_size = tex.ep_handle_mem_size

__all__ = [
    "EpLayerConfig",
    "EpSmConfig",
    "ep_bootstrap",
    "ep_finalize",
    "ep_handle_mem_size",
    "ep_prepare",
    "ep_dispatch",
    "ep_combine",
]

_atexit_registered = False

# Forward dispatch/combine SM budget of the bootstrapped group (the smaller of the two); the
# overlap path needs it > 0. None before bootstrap.
_bootstrap_comm_sms = None
# num_topk of the bootstrapped group (0 = unset; the overlap path needs the layer's top-k).
_bootstrap_num_topk = 0
# Whether the group was bootstrapped for the overlapped calls (ep_bootstrap(overlap=True)).
_bootstrap_overlap = False


def ep_overlap_group() -> bool:
    """Whether the EP group was bootstrapped with ``overlap=True``."""
    return _bootstrap_overlap


def ep_overlap_num_topk() -> int:
    """num_topk the EP group was bootstrapped with (0 = unset)."""
    return _bootstrap_num_topk


def ep_overlap_comm_sms() -> int:
    """Communication SMs of the bootstrapped EP group (0: the overlap path cannot run)."""
    if _bootstrap_comm_sms is None:
        raise RuntimeError("EP overlap needs ep_bootstrap() first.")
    return _bootstrap_comm_sms


def _allgather_uid(uid_arr, world_size, uid_size):
    """Allgather UID bytes across all processes.

    Tries ``jax.experimental.multihost_utils.process_allgather`` first;
    falls back to an XLA collective (process-local sharded global array
    replicated via ``jax.jit``) when the multihost helper returns a
    short buffer, which has been observed under some launchers.
    """
    try:
        gathered = jmu.process_allgather(uid_arr, tiled=True)
        if gathered.size == world_size * uid_size:
            return np.asarray(gathered).reshape(world_size, uid_size)
    except Exception:  # pylint: disable=broad-except
        pass
    devices = np.asarray(jax.devices())
    if devices.size != world_size:
        raise RuntimeError(
            f"_allgather_uid fallback expected {world_size} global devices, got {devices.size}."
        )
    mesh = jax.sharding.Mesh(devices, ("_uid_all",))
    sharded = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("_uid_all", None))
    replicated = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
    local = np.asarray(uid_arr).reshape(1, uid_size)
    g_in = jax.make_array_from_process_local_data(sharded, local, (world_size, uid_size))
    g_out = jax.jit(lambda x: x, out_shardings=replicated)(g_in)
    return np.asarray(g_out).reshape(world_size, uid_size)


# ── Bootstrap ────────────────────────────────────────────────────────────────


def _ep_domain_for_rank(mesh, ep_resource, rank, device_to_rank=None):
    """Resolve the EP domain (NCCL comm) for ``rank`` from the mesh layout.

    One domain groups ranks sharing all non-ep coordinates, so any orthogonal
    axis (tp, pp, cp, ...) yields its own domains. Returns
    ``(root_rank, rank_within_group, num_domains)``; ``root_rank`` (ep
    coordinate 0) posts the domain's NCCL unique id.
    """
    if device_to_rank is None:

        def device_to_rank(d):
            return d.process_index

    ep_axes = _normalize_ep_axes(ep_resource)
    ep_positions = tuple(mesh.axis_names.index(axis) for axis in ep_axes)
    non_ep_positions = tuple(i for i in range(len(mesh.axis_names)) if i not in ep_positions)
    ep_size = int(np.prod([mesh.shape[axis] for axis in ep_axes]))
    ranks = np.vectorize(device_to_rank, otypes=[np.int64])(mesh.devices)
    # Move EP axes last in their declared order and flatten them into one domain.
    grid = np.transpose(ranks, non_ep_positions + ep_positions).reshape(-1, ep_size)
    loc = np.argwhere(grid == rank)
    if loc.shape[0] != 1:
        raise ValueError(
            f"ep_bootstrap: rank {rank} must appear exactly once in the mesh device"
            f" grid; found {loc.shape[0]} occurrences."
        )
    row, col = int(loc[0, 0]), int(loc[0, 1])
    return int(grid[row, 0]), col, int(grid.shape[0])


def _ep_flattened_replica_groups(mesh, ep_resource):
    """FLATTENED_ID replica groups for the EP axis, as a flat int64 array.

    Each group fixes all non-EP mesh coordinates and varies the ordered EP
    axes. Returns ``(flat_groups, ep_size)``.
    """
    shape = tuple(mesh.shape[a] for a in mesh.axis_names)
    ep_axes = _normalize_ep_axes(ep_resource)
    ep_pos = tuple(mesh.axis_names.index(axis) for axis in ep_axes)
    non_ep_pos = tuple(i for i in range(len(shape)) if i not in ep_pos)
    ep_size = int(np.prod([shape[i] for i in ep_pos]))
    world = int(np.prod(shape))
    grid = np.arange(world, dtype=np.int64).reshape(shape)
    groups = np.transpose(grid, non_ep_pos + ep_pos).reshape(-1, ep_size)
    return groups.reshape(-1), ep_size


@dataclass
class EpSmConfig:
    """SM budgets of the NCCL EP kernels of an EP group.

    0 leaves a forward, shuffle or preprocess budget to NCCL EP; a backward budget inherits the
    forward one. Mutually exclusive with ``max_num_sms`` of ``ep_bootstrap``.
    """

    dispatch_fwd_num_sms: int = 0
    combine_fwd_num_sms: int = 0
    dispatch_bwd_num_sms: int = 0
    combine_bwd_num_sms: int = 0
    shuffle_num_sms: int = 0
    preprocess_num_sms: int = 0


def ep_bootstrap(
    world_size,
    rank,
    num_experts,
    max_tokens_per_rank,
    recv_capacity_per_rank,
    hidden_dim,
    max_token_dtype=jnp.bfloat16,
    max_num_sms=0,
    drop_on_overflow=False,
    mesh_resource=None,
    deterministic=True,
    num_topk=0,
    sm_config=None,
    overlap=False,
):
    """Initialize the EP communicator. Call once per process before any EP op.

    Must run inside an active JAX Mesh. ``mesh_resource`` names the EP and
    outer DP/FSDP mesh axes, as for ``moe``; axes outside the ordered EP axes
    form separate EP domains. The communicator is auto-selected between
    self-hosted NCCL and XLA's borrowed comm (see
    ``tex.ep.use_nccl_comm_from_xla``).
    At EP>1, multiple local devices require the XLA borrowed communicator path.

    Args:
        world_size: Total number of devices (product of all mesh axes).
            Pass None to use the active mesh size; an explicit value must match it.
        rank: Global rank of the calling process. Unused on the borrowed-comm
            path, where each device's identity comes from its mesh position.
            Pass None to use jax.process_index().
        num_experts: Total experts across the EP group.
        max_tokens_per_rank: Max tokens one rank dispatches per step (sizes send buffers).
        recv_capacity_per_rank: Max tokens one rank receives per step; set to
            at least ep_size * max_tokens_per_rank * top_k to avoid drops. Unused
            at EP=1, where dispatch sizes its receive buffer to the dropless bound
            of its local token count and cannot overflow.
        hidden_dim: Feature dimension of token tensors passed to ep_dispatch.
        max_token_dtype: Widest dtype the group will dispatch; sizes staging buffers.
            Per-dispatch tensors may use any dtype with element size <= this.
        max_num_sms: SM budget for the forward dispatch/combine kernels, which the backward
            ones inherit; 0 = left to NCCL EP. Mutually exclusive with sm_config. The MoE
            block's EP/GEMM overlap path (``enable_ep_overlap``) needs an explicit budget > 0.
        drop_on_overflow: Drop tokens exceeding recv_capacity_per_rank instead of
            trapping on overflow. Dropped tokens are still counted in
            total_recv_tokens, so callers can detect overflow from it. Unused
            at EP=1.
        mesh_resource: MeshResource naming the EP and outer DP/FSDP mesh axes.
            ``None`` uses the active global_shard_guard.
        deterministic: Make EP dispatch/combine outputs deterministic. Required
            when dispatch can be recomputed in backward, as under a selective
            remat policy. Set False for up to ~4% faster dispatch when running
            without remat or with full remat. Unused at EP=1.
        num_topk: Max per-token top-k the group will use; sizes NCCL EP internal
            buffers and lets NCCL EP pick its HT algorithm. 0 = unset. Required by the
            MoE block's EP/GEMM overlap path (``enable_ep_overlap``): it lets NCCL EP select the
            HT pull-push flow whose readiness signals the overlapped GEMMs follow.
        sm_config: EpSmConfig setting the SM budgets of the NCCL EP kernels; zero budgets
            are left to NCCL EP (see EpSmConfig).
        overlap: Set when a MoE layer runs the EP/GEMM overlap (``enable_ep_overlap``) on this
            group. With ``deterministic``, it makes NCCL EP exchange the routing metadata in the
            fixed (scan) order the overlapped weight gradients need. Required by the overlap path.
    """
    if mesh_resource is not None and not isinstance(mesh_resource, MeshResource):
        raise TypeError("mesh_resource must be a MeshResource or None.")
    if max_num_sms and sm_config is not None:
        raise ValueError("max_num_sms and sm_config are mutually exclusive; set only one")
    if max_num_sms:
        sm_config = EpSmConfig(dispatch_fwd_num_sms=max_num_sms, combine_fwd_num_sms=max_num_sms)
    sm_config = sm_config or EpSmConfig()
    sm_kwargs = {name: int(value) for name, value in asdict(sm_config).items()}
    if rank is None:
        rank = jax.process_index()
    global _bootstrap_comm_sms, _bootstrap_num_topk, _bootstrap_overlap
    _bootstrap_num_topk = int(num_topk)
    _bootstrap_comm_sms = min(
        int(sm_config.dispatch_fwd_num_sms), int(sm_config.combine_fwd_num_sms)
    )
    _bootstrap_overlap = bool(overlap)

    resource = global_mesh_resource() if mesh_resource is None else mesh_resource
    ep_resource = resource.ep_resource
    if ep_resource is None:
        raise ValueError(
            "ep_bootstrap requires MeshResource.ep_resource to be set; pass"
            " mesh_resource=MeshResource(..., ep_resource=<axis name>) or enter a"
            " global_shard_guard before bootstrap."
        )
    mesh = _get_mesh()
    if mesh.empty:
        raise ValueError(
            "ep_bootstrap must run inside an active jax.sharding.Mesh; enter"
            " `with mesh:` (or jax.set_mesh(mesh)) before calling it."
        )
    if world_size is None:
        world_size = get_num_devices_in_mesh(mesh)
    if get_num_devices_in_mesh(mesh) != world_size:
        raise ValueError(
            f"ep_bootstrap: mesh device count ({get_num_devices_in_mesh(mesh)}) must equal"
            f" world_size ({world_size})."
        )
    ep_axes = _normalize_ep_axes(ep_resource)
    ep_size = int(np.prod([mesh.shape[axis] for axis in ep_axes]))
    # num_ep_groups counts only the distinct-token (dp/fsdp) axes; replicated
    # axes (tp, pp, ...) do not create distinct EP-output slabs.
    _, outer_axes = tex.ep._capture_ep_resource_axes(resource)
    num_ep_groups = int(np.prod([get_mesh_axis_size(a) for a in outer_axes]))
    if num_experts % ep_size != 0:
        raise ValueError(f"num_experts ({num_experts}) must be divisible by ep_size ({ep_size}).")

    common_cfg = {
        "world_size": world_size,
        "rank": rank,
        "ep_size": ep_size,
        "num_ep_groups": num_ep_groups,
        "num_experts": num_experts,
        "num_local_experts": num_experts // ep_size,
        "max_tokens_per_rank": max_tokens_per_rank,
        "recv_capacity_per_rank": recv_capacity_per_rank,
        "hidden_dim": hidden_dim,
        "deterministic": bool(deterministic),
    }

    # EP=1 is entirely local. Keep the same bootstrap contract and config so
    # callers can use the EP APIs unchanged, but do not initialize NCCL EP.
    if ep_size == 1:
        tex.ep.set_ep_config(tex.ep.EpConfig(**common_cfg))
        return

    if jax.local_device_count() != 1 and not tex.ep.use_nccl_comm_from_xla():
        raise RuntimeError(
            "ep_bootstrap: multiple local devices require the XLA-borrowed-comm EP path"
            " (tex.ep.use_nccl_comm_from_xla), which is unavailable here -- rebuild TE with"
            " XLA collectives FFI support, or launch one process per GPU instead."
        )

    # Borrowed-comm path (auto-selected by tex.ep.use_nccl_comm_from_xla): XLA
    # owns the EP communicator, so a one-shot bootstrap op fetches it and
    # initializes EPBackend instead of a host-side UID exchange.
    if tex.ep.use_nccl_comm_from_xla():
        replica_groups, ep_group_size = _ep_flattened_replica_groups(mesh, ep_resource)
        communication_id = tex.ep.EP_COMMUNICATION_ID
        transformer_engine_jax.set_ep_bootstrap_params(
            bytes(128),
            ep_size,
            0,
            num_experts,
            max_tokens_per_rank,
            recv_capacity_per_rank,
            hidden_dim,
            max_token_dtype=int(jax_dtype_to_te_dtype(max_token_dtype)),
            drop_on_overflow=bool(drop_on_overflow),
            borrowed_comm=True,
            deterministic=bool(deterministic),
            num_topk=int(num_topk),
            **sm_kwargs,
            overlap=bool(overlap),
        )
        tex.ep.set_ep_config(tex.ep.EpConfig(**common_cfg))
        # Initialize EPBackend now so trace-time handle_mem_size finds it ready.
        tex.ep.run_borrowed_comm_bootstrap(mesh, replica_groups, ep_group_size, communication_id)
        return

    UID_SIZE = 128
    root_rank, rank_within_group, _num_domains = _ep_domain_for_rank(mesh, ep_resource, rank)
    is_color_root = rank_within_group == 0
    if is_color_root:
        libnccl = ctypes.CDLL("libnccl.so.2", use_errno=True)
        uid_arr = (ctypes.c_uint8 * UID_SIZE)()
        ret = libnccl.ncclGetUniqueId(ctypes.cast(uid_arr, ctypes.c_void_p))
        assert ret == 0, f"ncclGetUniqueId failed with code {ret}"
        uid_bytes = bytes(uid_arr)
    else:
        uid_bytes = bytes(UID_SIZE)

    uid_arr = jnp.frombuffer(uid_bytes, dtype=jnp.uint8)
    all_uids = _allgather_uid(uid_arr, world_size, UID_SIZE)
    uid_bytes = bytes(np.asarray(all_uids[root_rank]).tolist())

    # Eager NCCL init while ranks are barrier-synced by the UID broadcast above.
    transformer_engine_jax.set_ep_bootstrap_params(
        uid_bytes,
        ep_size,
        rank_within_group,
        num_experts,
        max_tokens_per_rank,
        recv_capacity_per_rank,
        hidden_dim,
        max_token_dtype=int(jax_dtype_to_te_dtype(max_token_dtype)),
        drop_on_overflow=bool(drop_on_overflow),
        deterministic=bool(deterministic),
        num_topk=int(num_topk),
        **sm_kwargs,
        overlap=bool(overlap),
    )

    # Release the C++ anchor at interpreter shutdown so RAII can tear down NCCL.
    # release_ep_resources_at_exit (not release_ep_resources): a later
    # ep_finalize + borrowed-comm ep_bootstrap in this same process must not
    # leave this self-hosted-registered hook shutting down the borrowed
    # backend at exit (see ReleaseEpResourcesAtExit).
    global _atexit_registered
    if not _atexit_registered:
        atexit.register(transformer_engine_jax.release_ep_resources_at_exit)
        _atexit_registered = True

    tex.ep.set_ep_config(tex.ep.EpConfig(**common_cfg))


def ep_finalize():
    """Tear down the EP communicator so ``ep_bootstrap`` can run again.

    Only for killing and re-bootstrapping EP mid-program (e.g. tests sweeping
    configs); a normal run just exits without calling this. Self-hosted NCCL
    also tears down via atexit; the borrowed-comm path has no atexit hook, so
    use this for mid-process teardown there. Calls the process-global
    ``jax.clear_caches()`` so every cached executable releases the NCCL comm
    it pins, then frees the EP resources. Call outside any active EP
    computation.

    Reinitialization must use the same communicator mode; switching modes
    requires a process restart.

    Calling this before bootstrap or after an earlier finalize is a no-op.
    """
    global _bootstrap_comm_sms, _bootstrap_overlap
    try:
        ep_size = tex.ep.get_ep_config().ep_size
    except RuntimeError:
        # No configuration means there is no initialized EP state to finalize.
        return
    jax.clear_caches()
    _bootstrap_comm_sms = None
    _bootstrap_overlap = False
    # The overlap's per-layer workspace size (ep_overlap_prepare) is per EP group.
    from .cpp_extensions.ep_overlap import ep_overlap_prepare

    ep_overlap_prepare.cache_clear()
    # EP=1 never initialized the C++/NCCL backend.
    if ep_size > 1:
        transformer_engine_jax.release_ep_resources()
    tex.ep.reset_ep_config()


def _default_out_partition_spec():
    """Leading-axis default: every DP/FSDP outer axis, then EP, as counted by ``ep_bootstrap``."""
    _, outer_axes = tex.ep._capture_ep_resource_axes()
    leading_axes = (*outer_axes, *tex.ep._resolve_ep_axes())
    leading = leading_axes[0] if len(leading_axes) == 1 else leading_axes
    return (leading,)


# ── ep_dispatch (custom_vjp) ─────────────────────────────────────────────────


@partial(jax.custom_vjp, nondiff_argnums=(0, 4))
def ep_dispatch(cfg, topk_idx, tokens, topk_weights, recv_capacity_per_rank):
    """Scatter tokens and weights to expert ranks.

    ``cfg`` is a per-layer ``EpLayerConfig``; distinct layers may share a
    ``cfg``. ``handle_mem`` may be relocated between calls (e.g. under ``lax.scan``).
    Inputs are ``[..., H]`` with only the leading dim sharded as ``ep`` or
    ``(dp, ep)``. Returns
    ``(recv_tokens, recv_topk_weights, handle_mem, token_counts, total_recv_tokens)``;
    pass ``handle_mem`` and ``token_counts`` to the matching ``ep_combine``.

    ``total_recv_tokens`` is the per-rank pre-drop recv-slot count (a
    ``[num_procs, 1]`` sharded array); it counts dropped tokens too when
    ``drop_on_overflow`` is set. When ``recv_capacity_per_rank`` is not sized for
    the worst case, detect overflow by ``process_allgather``-ing it, then
    ``max(...) > recv_capacity_per_rank`` flags an overflowing step. At EP=1,
    ``recv_capacity_per_rank`` is unused: the receive buffer holds the dropless
    bound of the local token count, which assumes each token's ``top_k`` indices
    are distinct.
    """
    return _dispatch_fwd(cfg, topk_idx, tokens, topk_weights, recv_capacity_per_rank)[0]


def _dispatch_fwd(cfg, topk_idx, tokens, topk_weights, recv_capacity_per_rank):
    if not jnp.issubdtype(topk_weights.dtype, jnp.floating):
        raise TypeError(
            f"ep_dispatch: topk_weights must be a floating dtype; got {topk_weights.dtype}."
        )
    recv_tokens, recv_topk_weights, token_counts, total_recv_tokens, handle_mem = (
        tex.ep_prepare_and_dispatch_fwd(cfg, topk_idx, tokens, topk_weights, recv_capacity_per_rank)
    )
    out_leading = tuple(tokens.shape[:-1])
    primal = (
        recv_tokens,
        recv_topk_weights,
        handle_mem,
        token_counts,
        total_recv_tokens,
    )
    return primal, (handle_mem, out_leading)


def _dispatch_bwd(cfg, recv_capacity_per_rank, res, g_outputs):
    del recv_capacity_per_rank
    handle_mem, out_leading = res
    # Re-pin cotangent: XLA transpose can drop the EP axis and feed the FFI a global tensor.
    out_spec = _default_out_partition_spec()
    spec = jax.sharding.PartitionSpec(*out_spec)
    g_recv_tokens = with_sharding_constraint(g_outputs[0], spec)
    g_recv_topk_weights = with_sharding_constraint(g_outputs[1], spec)
    grad_tokens, grad_topk_weights = tex.ep_dispatch_bwd(
        cfg,
        handle_mem,
        g_recv_tokens,
        g_recv_topk_weights,
        out_leading,
        out_partition_spec=out_spec,
    )
    return (None, grad_tokens, grad_topk_weights)


ep_dispatch.defvjp(_dispatch_fwd, _dispatch_bwd)


# ── ep_combine (custom_vjp) ──────────────────────────────────────────────────


@partial(jax.custom_vjp, nondiff_argnums=(0, 4, 5))
def ep_combine(
    cfg,
    handle_mem,
    token_counts,
    expert_out,
    num_local_tokens,
    out_sharding=None,
):
    """Scatter-sum expert outputs back to source ranks. **Unweighted.**

    Caller must pre-multiply ``expert_out`` by ``recv_topk_weights`` (and
    zero padded slots); gradients w.r.t. weights flow through that hadamard,
    not through this op. ``num_local_tokens`` is STATIC: int -> ``[T, H]``,
    tuple -> ``[*tuple, H]``. ``out_sharding`` defaults via
    ``_default_out_partition_spec``; only the leading dim may be sharded.
    """
    return _combine_fwd(
        cfg,
        handle_mem,
        token_counts,
        expert_out,
        num_local_tokens,
        out_sharding,
    )[0]


def _combine_fwd(
    cfg,
    handle_mem,
    token_counts,
    expert_out,
    num_local_tokens,
    out_sharding,
):
    del token_counts
    if out_sharding is None:
        out_sharding = _default_out_partition_spec()
    result = tex.ep_combine_fwd(
        cfg, handle_mem, expert_out, num_local_tokens, out_partition_spec=out_sharding
    )
    return result, (handle_mem, expert_out.shape[-2])


def _combine_bwd(cfg, _num_local_tokens, _out_sharding, res, g_result):
    handle_mem, recv_capacity_per_rank = res
    # Re-pin cotangent (same XLA-transpose workaround as _dispatch_bwd).
    if _out_sharding is None:
        _out_sharding = _default_out_partition_spec()
    spec = jax.sharding.PartitionSpec(*_out_sharding)
    g_result = with_sharding_constraint(g_result, spec)
    grad_expert_out = tex.ep_combine_bwd(cfg, handle_mem, g_result, recv_capacity_per_rank)
    return (None, None, grad_expert_out)


ep_combine.defvjp(_combine_fwd, _combine_bwd)
